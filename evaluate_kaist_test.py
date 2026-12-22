#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate_kaist_test.py -- evaluates a trained checkpoint on the KAIST test split with the same test
loader and evaluate_model() as the final test of train.py.

  1. builds the network from the given configuration and loads the checkpoint with strict=True
     (a missing, unexpected or reshaped parameter stops the script);
  2. prints the stored bypass ratios of the post-processing modules (0.5 for FMA-Refined);
  3. prints PSNR, SSIM, MS-LMAE (8/16/32), mean error and MRIE (energy_error) on the full test split;
  4. with --reference <file>, prints the difference to every metric listed there as "name: value".

Note: the test printed at the end of train.py uses the weights after the last epoch
(checkpoint_epoch_0150.pth), not best.pth.

Usage:
  python evaluate_kaist_test.py --config configs.fma_refined --data_root data/KAIST \
      --ckpt checkpoints/fma_refined/fma_complete_seed88888_scale4/best.pth
Options: --device cpu, --seed, --scale, --reference.
"""
import argparse
import copy
import importlib
import os
import re
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.dataset.build_loaders import create_loaders   # noqa: E402
from src.fma.build_model import create_stable_model     # noqa: E402
from src.utils.env import setup_environment            # noqa: E402
from src.utils.metrics import evaluate_model            # noqa: E402

KEYS = ["psnr", "ssim", "local_mae_8", "local_mae_16", "local_mae_32", "mean_error", "energy_error"]
TOL = 1e-4


def load_weights(model, path, device):
    obj = torch.load(path, map_location=device, weights_only=False)
    info = ""
    if isinstance(obj, dict) and "model_state_dict" in obj:
        info = f"format model_state_dict, epoch={obj.get('epoch', '?')}"
        sd = obj["model_state_dict"]
    elif isinstance(obj, dict) and all(torch.is_tensor(v) for v in obj.values()):
        info = "format plain state_dict"
        sd = obj
    else:
        sys.exit(f"[eval] ERROR: unrecognised checkpoint layout in {path}")
    sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
    sd = {k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k: v for k, v in sd.items()}
    # train.py profiles the network with thop, which registers total_ops / total_params counters on
    # every module; they are saved with the weights but are not network parameters.
    sd = {k: v for k, v in sd.items() if k.rsplit(".", 1)[-1] not in ("total_ops", "total_params")}
    res = model.load_state_dict(sd, strict=False)
    if res.missing_keys or res.unexpected_keys:
        print(f"[eval] missing keys    : {res.missing_keys[:10]}{' ...' if len(res.missing_keys) > 10 else ''}")
        print(f"[eval] unexpected keys : {res.unexpected_keys[:10]}{' ...' if len(res.unexpected_keys) > 10 else ''}")
        sys.exit("[eval] ERROR: the release architecture does not match this checkpoint")
    bypass = {k: float(v) for k, v in sd.items() if "bypass" in k.lower() and torch.is_tensor(v) and v.numel() == 1}
    return info, len(sd), bypass


def read_reference(path):
    vals = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.match(r"^\s*([A-Za-z_][A-Za-z0-9_\-]*)\s*[:=]\s*([-+0-9.eE]+)", line)
            if m:
                vals[m.group(1).lower()] = float(m.group(2))
    return vals


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True, nargs="+")
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--reference", default=None)
    ap.add_argument("--seed", type=int, default=88888)
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()

    config = copy.deepcopy(importlib.import_module(a.config).CONFIG)
    config["data_root"] = a.data_root
    if a.device:
        config["device"] = a.device
    config["seed"], config["scale"] = a.seed, a.scale
    device = config["device"]
    setup_environment(config, a.seed)
    _, _, test_loader = create_loaders(config, a.seed, a.scale)
    print(f"[eval] test images: {len(test_loader.dataset)}")

    ref = read_reference(a.reference) if a.reference else {}
    if a.reference:
        print(f"[eval] reference {a.reference}: {', '.join(f'{k}={ref[k]}' for k in KEYS if k in ref) or 'no known keys found'}")

    for path in a.ckpt:
        print("\n" + "=" * 90 + f"\n[eval] {path}")
        model = create_stable_model(a.scale, config["model"]).to(device)
        info, n, bypass = load_weights(model, path, device)
        print(f"[eval] loaded strictly ({info}, {n} tensors)")
        if bypass:
            print(f"[eval] stored bypass ratios: {bypass}")
        model = model.to(device).to(memory_format=torch.channels_last)
        model.eval()
        with torch.no_grad():
            m = evaluate_model(model, test_loader, device, save_ring=False, out_dir=None, epoch=999,
                               lpips_mode="none")
        m = {k: float(v) for k, v in m.items() if isinstance(v, (int, float)) or torch.is_tensor(v)}
        for k in KEYS:
            if k not in m:
                continue
            line = f"  {k:13s} {m[k]:.6f}"
            if k in ref:
                d = m[k] - ref[k]
                line += f"   reference {ref[k]:.6f}   diff {d:+.6f}   {'MATCH' if abs(d) <= TOL else 'differs'}"
            print(line)


if __name__ == "__main__":
    main()
