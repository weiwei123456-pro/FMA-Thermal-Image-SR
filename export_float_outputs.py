# -*- coding: utf-8 -*-
"""
export_float_outputs.py
=======================
Run a trained FMA checkpoint on a folder of (RGB, LR thermal[, HR thermal]) images and
export the outputs needed by the leakage/fidelity protocol.

For every image the script can write
  - float_raw/<stem>.npy      raw float32 model output, [H, W], clipped to [0, 1]
  - float_aligned/<stem>.npy  the same output after the per-image oracle affine alignment
                              (eval_align.affine_align), used by leakage_analysis.py
  - <stem>_sr.png             8-bit image of the evaluated output (display only)
and, when HR thermal images are given, per-image metrics in metrics_summary.csv.

The model structure must match the checkpoint:
  --post_mode full     HF modulation ON,  edge refinement ON   (FMA-Refined)
  --post_mode no_post  HF modulation OFF, edge refinement OFF  (FMA-Core)
  --gate_mode full | no_phase | no_amp | no_gate               (gate ablations)

LPIPS protocol: AlexNet by default; grayscale [0,1] images are repeated to three channels
and passed with normalize=True, so lpips maps them to [-1,1] internally.

Example (leakage protocol, LLVIP):
  python export_float_outputs.py --mode folder \\
      --rgb_dir data/LLVIP/test/RGB --ir_lr_dir data/LLVIP/test/lrir_real \\
      --ir_hr_dir data/LLVIP/test/HRIR \\
      --ckpt_path checkpoints/fma_refined/fma_complete_seed88888_scale4/best.pth \\
      --output_dir outputs/llvip/FMA_Refined \\
      --post_mode full --gate_mode full \\
      --norm_eval --export_leakage_float --no_sharpen --no_lpips
"""

import os
import sys
import csv
import time
import argparse
import glob
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
import torch
import torch.nn.functional as F
from torchvision import transforms

from configs.fma_refined import CONFIG as FMA_REFINED
from src.fma.build_model import create_stable_model
from src.utils.metrics import (
    psnr, ssim, gmsd,
    compute_fourier_distance, phase_consistency_stable,
    psnr_band_fixed, tim_measurement_metrics,
    compute_local_mae, compute_range_error,
)
from src.utils.laplacian_variance import compute_laplacian_variance
from eval_align import affine_align

# global LPIPS handle
_lpips_fn = None
_lpips_device = None
_lpips_normalize = True   # default normalize=True (inputs in [0,1], mapped to [-1,1] internally)
_to_tensor = transforms.ToTensor()


def build_model(scale, *, use_phase_gate, use_amplitude_gate,
                use_hf_enhancement, use_edge_refinement):
    """The FMA-Refined architecture of configs/fma_refined.py with the selected gates and
    post-processing modules (the variants of the paper differ only in these four switches)."""
    model_cfg = dict(FMA_REFINED["model"],
                     use_phase_gate=use_phase_gate, use_amplitude_gate=use_amplitude_gate,
                     use_hf_enhancement=use_hf_enhancement, use_edge_refinement=use_edge_refinement)
    return create_stable_model(scale, model_cfg)


def load_checkpoint(ckpt_path, model, device):
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"[ERROR] not found: {ckpt_path}")
    print(f"[INFO] loading: {ckpt_path}  ({os.path.getsize(ckpt_path)/1024/1024:.1f} MB)")
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    if isinstance(ckpt, dict):
        for key in ('model_state', 'state_dict', 'model_state_dict'):
            if key in ckpt:
                state_dict = ckpt[key]
                print(f"[INFO] format: '{key}'")
                break
        else:
            state_dict = ckpt
        for meta in ('epoch', 'psnr', 'ssim'):
            if meta in ckpt:
                print(f"[INFO]   {meta}: {ckpt[meta]}")
    else:
        state_dict = ckpt
    state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()
                  if 'total_ops' not in k and 'total_params' not in k}
    current = model.state_dict()
    current = {k: v for k, v in current.items() if 'total_ops' not in k and 'total_params' not in k}
    unexpected = [k for k in state_dict if k not in current]
    missing = [k for k in current if k not in state_dict]
    if unexpected or missing:
        raise RuntimeError(
            f"checkpoint does not match the model built with --post_mode/--gate_mode: "
            f"{len(missing)} missing (e.g. {missing[:3]}), {len(unexpected)} unexpected "
            f"(e.g. {unexpected[:3]})")
    model.load_state_dict(state_dict, strict=False)   # strict=False only for the thop counters
    print(f"[INFO] loaded {len(state_dict)} checkpoint keys (exact match)")
    model.to(device).eval()
    # The bypass ratio stored in the checkpoint is used as is (it must equal the training value).
    _b = next((float(_m.bypass_ratio) for _n, _m in model.named_modules()
               if hasattr(_m, 'bypass_ratio')), None)
    print(f"[INFO] bypass_ratio (from checkpoint) = {_b}")
    return model


def load_rgb(path):
    return _to_tensor(Image.open(path).convert("RGB")).unsqueeze(0)

def load_ir(path):
    return _to_tensor(Image.open(path).convert("L")).unsqueeze(0)

def apply_sharpen(tensor):
    """UnsharpMask on a [1,1,H,W] tensor (display only); returns [1,1,H,W]."""
    arr = (torch.clamp(tensor.squeeze(), 0, 1).numpy() * 255).astype(np.uint8)
    img = Image.fromarray(arr).filter(
        ImageFilter.UnsharpMask(radius=0.7, percent=120, threshold=2))
    return _to_tensor(img).unsqueeze(0)

def save_sr(tensor, save_path, sharpen=True):
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    t = apply_sharpen(tensor) if sharpen else tensor
    arr = (torch.clamp(t.squeeze(), 0, 1).numpy() * 255).astype(np.uint8)
    Image.fromarray(arr).save(save_path)


def save_float_npy(tensor, save_path):
    """Save the unquantised, unsharpened float32 grayscale output as an [H,W] .npy."""
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    arr = tensor.detach().float().cpu().numpy()
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError(f"Expected grayscale tensor, got shape={arr.shape}")
    arr = np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)
    np.save(save_path, arr, allow_pickle=False)


def export_leakage_float(sr_raw, sr_aligned, output_dir, stem):
    """Export both the raw output and the ground-truth-assisted affine-aligned output."""
    save_float_npy(sr_raw, os.path.join(output_dir, "float_raw", f"{stem}.npy"))
    save_float_npy(sr_aligned, os.path.join(output_dir, "float_aligned", f"{stem}.npy"))


def infer_one(model, rgb, ir_lr, device, scale=4):
    """Return the raw model output [1,1,H,W] without any post-processing."""
    rgb, ir_lr = rgb.to(device), ir_lr.to(device)
    H_lr, W_lr = ir_lr.shape[-2:]
    if rgb.shape[-2:] != (H_lr*scale, W_lr*scale):
        rgb = F.interpolate(rgb, size=(H_lr*scale, W_lr*scale),
                            mode='bilinear', align_corners=False)
    with torch.no_grad():
        sr = model(rgb, ir_lr)
    return sr.cpu()


# =========================================================================
# LPIPS: global singleton on the evaluation device
# =========================================================================

def _init_lpips(device, net='alex', normalize=True):
    """
    Initialise the global LPIPS model.
    net: 'alex' (default, fastest) | 'vgg' | 'squeeze'
    normalize: True  -> inputs in [0,1], mapped to [-1,1] inside lpips (recommended)
               False -> inputs are passed unchanged
    """
    global _lpips_fn, _lpips_device, _lpips_normalize
    if _lpips_fn is not None:
        return _lpips_fn

    try:
        import lpips
    except ImportError:
        print("[ERROR] the lpips package is not installed: pip install lpips")
        sys.exit(1)

    print(f"[INFO] LPIPS net={net} device={device} normalize={normalize}")
    _lpips_fn = lpips.LPIPS(net=net, verbose=False).to(device).eval()
    for p in _lpips_fn.parameters():
        p.requires_grad_(False)
    _lpips_device = device
    _lpips_normalize = normalize
    return _lpips_fn


def _lpips_compute(sr, hr):
    """
    sr, hr: [1,1,H,W] in [0,1] on CPU.
    Returns the LPIPS value (float).
    """
    if _lpips_fn is None:
        return float('nan')
    # repeat to three channels (LPIPS expects RGB)
    sr3 = sr.repeat(1, 3, 1, 1).float().to(_lpips_device)
    hr3 = hr.repeat(1, 3, 1, 1).float().to(_lpips_device)
    with torch.no_grad():
        d = _lpips_fn(sr3, hr3, normalize=_lpips_normalize)
    return float(d.mean().item())


def compute_single_metrics(sr, hr, sr_raw, device,
                           compute_lpips=True, aligned_mode=False):
    """
    sr:     output used for the metrics (affine-aligned when aligned_mode is True)
    hr:     ground truth [1,1,H,W] in [0,1]
    sr_raw: raw model output, used for the Laplacian variance
    In aligned_mode the energy and range errors are not defined and are reported as N/A.
    """
    sr_d, hr_d, raw_d = sr.to(device), hr.to(device), sr_raw.to(device)
    mae, rmse, rel, snr, corr = tim_measurement_metrics(sr_d, hr_d)
    energy_error = (float('nan') if aligned_mode else
                    abs(sr_d.sum().item() - hr_d.sum().item()) / (hr_d.sum().item() + 1e-8) * 100.0)
    lap_var = compute_laplacian_variance(raw_d)

    m = {
        "psnr":         psnr(sr_d, hr_d),
        "ssim":         ssim(sr_d, hr_d),
        "gmsd":         gmsd(sr_d, hr_d),
        "fourier":      compute_fourier_distance(sr_d, hr_d),
        "phase":        phase_consistency_stable(sr_d, hr_d),
        "psnr_hf":      psnr_band_fixed(sr_d, hr_d, "high"),
        "psnr_lf":      psnr_band_fixed(sr_d, hr_d, "low"),
        "energy_error": energy_error,
        "tim_mae":      mae,
        "tim_rmse":     rmse,
        "tim_rel":      rel,
        "tim_snr":      snr,
        "tim_corr":     corr,
        "local_mae_8":  compute_local_mae(sr_d, hr_d, block_size=8),
        "local_mae_16": compute_local_mae(sr_d, hr_d, block_size=16),
        "local_mae_32": compute_local_mae(sr_d, hr_d, block_size=32),
        "range_error":  float('nan') if aligned_mode else compute_range_error(sr_d, hr_d),
        "laplacian_var": lap_var,
        "lpips":        float('nan'),
    }
    if compute_lpips:
        m["lpips"] = _lpips_compute(sr, hr)
    return m


def _print_metrics_table(avg, title="Mean metrics"):
    print(f"\n{'='*56}\n  {title}\n{'='*56}")
    order = ["psnr","ssim","lpips","laplacian_var","energy_error",
             "psnr_hf","psnr_lf","gmsd","fourier","phase",
             "tim_mae","tim_rmse","tim_rel","tim_snr","tim_corr",
             "local_mae_8","local_mae_16","local_mae_32","range_error"]
    for k in order:
        if k not in avg: continue
        v = avg[k]
        if isinstance(v, float) and v != v:
            print(f"  {k:<18s}: N/A")
        elif isinstance(v, float):
            print(f"  {k:<18s}: {v:.6f}")
    print(f"{'='*56}\n")


def _save_metrics_csv(rows, csv_path, avg):
    if not rows: return
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    fieldnames = ["filename"] + list(rows[0].keys())[1:]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows: w.writerow(r)
        avg_row = {"filename": "AVERAGE"}
        avg_row.update({k: f"{v:.6f}" if isinstance(v,float) and v==v else "N/A"
                        for k,v in avg.items()})
        w.writerow(avg_row)
    print(f"[INFO] CSV saved: {csv_path}")


def run_single(args, model, device):
    print("\n---- single image ----")
    rgb, ir_lr = load_rgb(args.rgb_path), load_ir(args.ir_lr_path)
    if device.type == 'cuda': torch.cuda.synchronize()
    t0 = time.perf_counter()
    sr = infer_one(model, rgb, ir_lr, device, args.scale)
    if device.type == 'cuda': torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    print(f"time {elapsed*1000:.1f} ms  ({1/elapsed:.2f} FPS)")
    save_sr(sr, args.output_path, sharpen=not args.no_sharpen)
    print(f"saved {args.output_path}")
    if args.ir_hr_path and os.path.exists(args.ir_hr_path):
        hr = load_ir(args.ir_hr_path)
        sr_eval = affine_align(sr, hr) if args.norm_eval else sr
        m = compute_single_metrics(sr_eval, hr, sr, device,
                                   compute_lpips=not args.no_lpips,
                                   aligned_mode=args.norm_eval)
        _print_metrics_table(m, "Single-image metrics")


EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}

def find_pairs(rgb_dir, ir_lr_dir, ir_hr_dir=None):
    def scan(d):
        return {Path(p).stem: p for p in glob.glob(os.path.join(d,'*'))
                if Path(p).suffix.lower() in EXTS}
    rgb_map, ir_map = scan(rgb_dir), scan(ir_lr_dir)
    hr_map = scan(ir_hr_dir) if ir_hr_dir else {}
    common = sorted(set(rgb_map) & set(ir_map))
    if not common:
        raise ValueError(f"[ERROR] no image pairs with matching names. First RGB stems: {list(rgb_map)[:5]}")
    return [(rgb_map[s], ir_map[s], hr_map.get(s)) for s in common]


def run_folder(args, model, device):
    print("\n---- folder ----")
    has_gt = bool(args.ir_hr_dir and os.path.isdir(args.ir_hr_dir))
    pairs  = find_pairs(args.rgb_dir, args.ir_lr_dir, args.ir_hr_dir if has_gt else None)
    lp_str = (f"LPIPS=ON({args.lpips_net},"
              f"{'norm' if not args.lpips_no_normalize else 'no-norm'})"
              if not args.no_lpips else "LPIPS=OFF")
    print(f"pairs: {len(pairs)}  GT: {'yes' if has_gt else 'no'}  "
          f"norm_eval={'ON' if args.norm_eval else 'OFF'}  {lp_str}")
    os.makedirs(args.output_dir, exist_ok=True)
    times, metric_rows, metric_acc = [], [], {}

    # LPIPS init (only if GT available and not disabled)
    if has_gt and not args.no_lpips:
        _init_lpips(device, net=args.lpips_net,
                    normalize=not args.lpips_no_normalize)

    for i, (rgb_path, ir_lr_path, ir_hr_path) in enumerate(pairs):
        stem = Path(rgb_path).stem
        rgb, ir_lr = load_rgb(rgb_path), load_ir(ir_lr_path)
        if device.type == 'cuda': torch.cuda.synchronize()
        t0 = time.perf_counter()
        sr = infer_one(model, rgb, ir_lr, device, args.scale)
        if device.type == 'cuda': torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)

        if has_gt and ir_hr_path:
            hr = load_ir(ir_hr_path)

            # Leakage protocol: save the float model output directly (no PNG round trip, no sharpening).
            aligned_for_leakage = None
            if args.export_leakage_float:
                aligned_for_leakage = affine_align(sr, hr)
                export_leakage_float(
                    sr_raw=sr,
                    sr_aligned=aligned_for_leakage,
                    output_dir=args.output_dir,
                    stem=stem,
                )

            if args.norm_eval:
                sr_eval = (aligned_for_leakage if aligned_for_leakage is not None
                           else affine_align(sr, hr))
            else:
                sr_eval = sr
            # save the evaluated image (aligned when --norm_eval), consistent with the reported metrics
            save_sr(sr_eval, os.path.join(args.output_dir, f"{stem}_sr.png"),
                    sharpen=not args.no_sharpen)
            m = compute_single_metrics(sr_eval, hr, sr, device,
                                       compute_lpips=not args.no_lpips,
                                       aligned_mode=args.norm_eval)
            row = {"filename": stem}
            row.update({k: f"{v:.6f}" if isinstance(v,float) and v==v else "N/A"
                        for k,v in m.items()})
            metric_rows.append(row)
            for k,v in m.items():
                if isinstance(v,float) and v==v:
                    metric_acc[k] = metric_acc.get(k, 0.0) + v

        if (i+1) % 50 == 0 or (i+1) == len(pairs):
            fps = len(times)/sum(times)
            extra = ""
            if metric_rows:
                avg_psnr = metric_acc.get('psnr',0)/len(metric_rows)
                avg_lpips = metric_acc.get('lpips',0)/len(metric_rows)
                extra = f"  PSNR={avg_psnr:.3f}"
                if not args.no_lpips:
                    extra += f"  LPIPS={avg_lpips:.4f}"
            print(f"  [{i+1:>4}/{len(pairs)}]  {1000*sum(times)/len(times):.1f} ms/img  {fps:.2f} FPS{extra}")

    total = sum(times)
    print(f"\ndone: {len(times)} images  {total:.1f}s  {1000*total/len(times):.1f} ms/img  {len(times)/total:.2f} FPS")
    if metric_rows:
        n = len(metric_rows)
        avg = {k: v/n for k,v in metric_acc.items()}
        _print_metrics_table(avg, f"Mean metrics ({n} images)")
        _save_metrics_csv(metric_rows, os.path.join(args.output_dir,"metrics_summary.csv"), avg)


def parse_args():
    p = argparse.ArgumentParser(description="Export FMA outputs for the leakage/fidelity protocol",
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--mode",      choices=["single","folder"], default="folder")
    p.add_argument("--ckpt_path", type=str, required=True)
    p.add_argument("--scale",     type=int, default=4, choices=[2,4,8])
    p.add_argument("--device",    type=str, default="auto")
    p.add_argument("--no_sharpen", action="store_true",
                   help="disable unsharp masking of the saved PNG (metrics always use the unsharpened output)")
    p.add_argument("--gate_mode",
                   choices=["full", "no_phase", "no_amp", "no_gate"],
                   default="full",
                   help="gate configuration; must match the checkpoint:\n"
                        "  full     = phase gate ON,  amplitude gate ON  (FMA-Core / FMA-Refined)\n"
                        "  no_phase = phase gate OFF, amplitude gate ON\n"
                        "  no_amp   = phase gate ON,  amplitude gate OFF\n"
                        "  no_gate  = both high-frequency gates OFF")
    p.add_argument("--post_mode",
                   choices=["full", "no_post", "no_hf", "no_edge"],
                   default="full",
                   help="post-processing configuration; must match the checkpoint:\n"
                        "  full    = HF modulation ON,  edge refinement ON  (FMA-Refined)\n"
                        "  no_post = HF modulation OFF, edge refinement OFF (FMA-Core)\n"
                        "  no_hf   = HF modulation OFF, edge refinement ON\n"
                        "  no_edge = HF modulation ON,  edge refinement OFF")
    p.add_argument("--norm_eval", action="store_true",
                   help="evaluation only: per-image affine gain/offset fitted to the ground truth\n"
                        "before computing metrics (apply identically to all methods).\n"
                        "range_error / energy_error are reported as N/A in this mode.")
    p.add_argument("--export_leakage_float", action="store_true",
                   help="export float32 .npy outputs for the leakage protocol:\n"
                        "float_raw/ and float_aligned/ (no sharpening, no uint8 quantisation)")
    p.add_argument("--no_lpips", action="store_true",
                   help="disable LPIPS (enabled by default)")
    p.add_argument("--lpips_net", default="alex",
                   choices=["alex", "vgg", "squeeze"],
                   help="LPIPS backbone (default alex)")
    p.add_argument("--lpips_no_normalize", action="store_true",
                   help="pass [0,1] inputs to LPIPS without the internal [0,1]->[-1,1] mapping")

    sg = p.add_argument_group("single")
    sg.add_argument("--rgb_path");   sg.add_argument("--ir_lr_path")
    sg.add_argument("--ir_hr_path"); sg.add_argument("--output_path")

    fg = p.add_argument_group("folder")
    fg.add_argument("--rgb_dir");  fg.add_argument("--ir_lr_dir")
    fg.add_argument("--ir_hr_dir"); fg.add_argument("--output_dir")
    return p.parse_args()


def main():
    args = parse_args()
    device = (torch.device("cuda" if torch.cuda.is_available() else "cpu")
              if args.device == "auto" else torch.device(args.device))
    print(f"[INFO] device: {device}"
          + (f"  ({torch.cuda.get_device_name(device)})" if device.type=='cuda' else ""))

    if (args.mode == "single" and args.ir_hr_path and not args.no_lpips):
        _init_lpips(device, net=args.lpips_net,
                    normalize=not args.lpips_no_normalize)

    _gm = {
        "full":     (True,  True),
        "no_phase": (False, True),
        "no_amp":   (True,  False),
        "no_gate":  (False, False),
    }
    use_phase_gate, use_amplitude_gate = _gm[args.gate_mode]
    print(f"[INFO] gate configuration: {args.gate_mode}  "
          f"(use_phase_gate={use_phase_gate}, use_amplitude_gate={use_amplitude_gate})")

    _pm = {
        "full":    (True,  True),
        "no_post": (False, False),
        "no_hf":   (False, True),
        "no_edge": (True,  False),
    }
    use_hf_enhancement, use_edge_refinement = _pm[args.post_mode]
    print(f"[INFO] post-processing: {args.post_mode}  "
          f"(use_hf_enhancement={use_hf_enhancement}, "
          f"use_edge_refinement={use_edge_refinement}, "
          f"use_detail_enhancement=False)")

    model = build_model(args.scale,
                        use_phase_gate=use_phase_gate,
                        use_amplitude_gate=use_amplitude_gate,
                        use_hf_enhancement=use_hf_enhancement,
                        use_edge_refinement=use_edge_refinement)
    model = load_checkpoint(args.ckpt_path, model, device)
    if args.mode == "single":
        run_single(args, model, device)
    else:
        run_folder(args, model, device)


if __name__ == "__main__":
    main()
