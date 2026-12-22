# filter_m3fd_clean.py
# -*- coding: utf-8 -*-
"""
M3FD evaluation subset.
======================
Keeps only images whose LR size (HR size / scale) is divisible by window_size (8), so all
methods (including window-based Transformers) are evaluated on the same 283 images
without padding.

The original data are not modified: the kept images are copied into new directories with
the suffix "_clean", and inference is then pointed at those directories.

Criterion: H and W of the LR image (= HR / scale) are divisible by window_size, and the
HR thermal, RGB and LR files can all be paired.

Usage:
  python tools/filter_m3fd.py --ir_dir data/M3FD/Ir --rgb_dir data/M3FD/Vis \
         --lr_dir data/M3FD/lrir_real

Output (next to the inputs, suffix "_clean"):
  data/M3FD/Ir_clean/        (HR thermal)
  data/M3FD/Vis_clean/       (RGB)
  data/M3FD/lrir_real_clean/ (pre-generated LR)
  and a list of kept and excluded images.
"""

import os
import glob
import shutil
import argparse

try:
    from PIL import Image
except ImportError:
    raise SystemExit("Pillow is required: pip install pillow")


def main():
    p = argparse.ArgumentParser(description="M3FD evaluation subset (excludes irregular sizes)")
    p.add_argument("--ir_dir",  type=str, default="data/M3FD/Ir",   help="HR thermal directory")
    p.add_argument("--rgb_dir", type=str, default="data/M3FD/Vis",  help="RGB directory")
    p.add_argument("--lr_dir",  type=str, default="data/M3FD/lrir_real", help="pre-generated LR directory")
    p.add_argument("--window",  type=int, default=8,  help="window size of window-based models (e.g. SwinFuSR)")
    p.add_argument("--scale",   type=int, default=4)
    p.add_argument("--suffix",  type=str, default="_clean", help="output directory suffix")
    p.add_argument("--dry_run", action="store_true", help="check only, do not copy")
    args = p.parse_args()

    WS = args.window
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

    ir_files = sorted(f for f in glob.glob(os.path.join(args.ir_dir, "*"))
                      if f.lower().endswith(exts))
    if not ir_files:
        raise SystemExit(f"[ERROR] no images found in {args.ir_dir}")

    # output directories
    out_ir  = args.ir_dir.rstrip("/\\")  + args.suffix
    out_rgb = args.rgb_dir.rstrip("/\\") + args.suffix
    out_lr  = args.lr_dir.rstrip("/\\")  + args.suffix

    if not args.dry_run:
        for d in (out_ir, out_rgb, out_lr):
            os.makedirs(d, exist_ok=True)

    def find_match(directory, stem):
        """Find a file by stem in a directory (extension may differ)"""
        for e in exts:
            cand = os.path.join(directory, stem + e)
            if os.path.exists(cand):
                return cand
        hits = glob.glob(os.path.join(directory, stem + ".*"))
        return hits[0] if hits else None

    kept, excluded, missing = [], [], []

    for f in ir_files:
        name = os.path.basename(f)
        stem = os.path.splitext(name)[0]
        w, h = Image.open(f).size
        lr_w, lr_h = w // args.scale, h // args.scale
        divisible = (lr_w % WS == 0 and lr_h % WS == 0)

        # find the matching RGB and LR files
        rgb_path = find_match(args.rgb_dir, stem)
        lr_path  = find_match(args.lr_dir,  stem)

        if rgb_path is None or lr_path is None:
            missing.append((name, rgb_path is not None, lr_path is not None))
            continue

        if not divisible:
            excluded.append((name, w, h, lr_w, lr_h))
            continue

        kept.append((name, f, rgb_path, lr_path))

    # === copy ===
    if not args.dry_run:
        for name, ir_p, rgb_p, lr_p in kept:
            shutil.copy2(ir_p,  os.path.join(out_ir,  os.path.basename(ir_p)))
            shutil.copy2(rgb_p, os.path.join(out_rgb, os.path.basename(rgb_p)))
            shutil.copy2(lr_p,  os.path.join(out_lr,  os.path.basename(lr_p)))

    # === report ===
    print("=" * 64)
    print(f"  M3FD evaluation subset{' (DRY RUN, nothing copied)' if args.dry_run else ''}")
    print("=" * 64)
    print(f"total: {len(ir_files)}")
    print(f"kept (LR divisible by {WS}): {len(kept)}")
    print(f"excluded (irregular size): {len(excluded)}")
    if missing:
        print(f"unpaired (RGB/LR missing): {len(missing)}")
    print()

    print(f"=== {len(excluded)} excluded (irregular size) ===")
    for name, w, h, lw, lh in excluded:
        print(f"  {name}: HR {w}x{h} -> LR {lw}x{lh}")
    print()

    if missing:
        print(f"=== {len(missing)} unpaired (please check) ===")
        for name, has_rgb, has_lr in missing:
            print(f"  {name}: RGB found={has_rgb}, LR found={has_lr}")
        print()

    if not args.dry_run:
        print("=== output directories (for inference) ===")
        print(f"  HR : {out_ir}  ({len(kept)} images)")
        print(f"  RGB: {out_rgb}  ({len(kept)} images)")
        print(f"  LR : {out_lr}  ({len(kept)} images)")
        print()
        print("=== next: run all methods on the _clean directories ===")
        print(f"  --rgb_dir \"{out_rgb}\" --ir_lr_dir \"{out_lr}\" --ir_hr_dir \"{out_ir}\"")
        print(f"  (single-modality methods do not need --rgb_dir)")
    else:
        print("DRY RUN finished. Remove --dry_run to copy.")
    print("=" * 64)
    print(f"M3FD evaluation uses {len(kept)} images with regular sizes")
    print(f"  ({len(excluded)} images excluded because their LR size is not divisible by the window size).")
    print("=" * 64)


if __name__ == "__main__":
    main()
