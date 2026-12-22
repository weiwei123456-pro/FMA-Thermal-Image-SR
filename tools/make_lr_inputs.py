# make_lr_inputs.py
# -*- coding: utf-8 -*-
"""
Generate LR thermal inputs for folder-based evaluation (LLVIP, M3FD).
====================================================================
Reproduces the val/test degradation of src/dataset/fma_dataset.py line by line, so that
the pre-generated LR images of LLVIP / M3FD follow the same degradation as the LR images
that the dataset generates on the fly for the KAIST test split.

Alignment with fma_dataset.py:
  1. blur: copy of the dataset's _gaussian_blur_tensor (separable 1D convolution,
           kernel_size = 2*ceil(3*radius)+1, fixed radius = 1.5)
  2. downsample: F.interpolate(scale_factor=1/4, mode='area'), as in the dataset
  3. noise: copy of the dataset's _gaussian_noise
           (torch.manual_seed(seed) + randn_like, not a Generator)
           fixed sigma = (0.035+0.045)/2 = 0.040 (midpoint of noise_range for val/test)
           seed = global_seed + idx + 9999, as in the dataset
  4. global_seed = 2025, as enforced by the dataset for val/test

val/test branch (as opposed to training):
  - blur radius fixed to psf_radius (not randomised)
  - noise sigma fixed to the midpoint of noise_range (not randomised)

File names: each LR file has the same stem as its HR file (pairs are matched by stem).
Format: single-channel grayscale PNG.

Note on quantisation: the dataset keeps the KAIST test LR in float, whereas this script
stores uint8 PNGs, which introduces 256-level quantisation (typically < 0.05 dB PSNR).

Usage:
  python tools/make_lr_inputs.py \
      --input_dir  data/LLVIP/test/HRIR \
      --output_dir data/LLVIP/test/lrir_real
  (M3FD in the same way)
"""

import os
import math
import argparse
import glob
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

_to_tensor = transforms.ToTensor()
EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}


# ================================================================
# The two functions below are verbatim copies from fma_dataset.py, so the result matches
# the dataset pixel for pixel. Keep them in sync if fma_dataset.py changes.
# ================================================================

def _gaussian_noise(x: torch.Tensor, sigma: float, seed: int) -> torch.Tensor:
    """Add Gaussian noise (copy of fma_dataset.py: global manual_seed + randn_like)."""
    if sigma <= 0:
        return x
    torch.manual_seed(seed)
    noise = torch.randn_like(x) * sigma
    return torch.clamp(x + noise, 0.0, 1.0)


def _gaussian_blur_tensor(x: torch.Tensor, radius: float) -> torch.Tensor:
    """Gaussian blur (copy of fma_dataset.py: separable 1D convolution, radius = sigma)."""
    if radius <= 0:
        return x

    device = x.device
    x = x.cpu()

    # 1D Gaussian kernel
    kernel_size = int(2 * math.ceil(3 * radius) + 1)
    ax = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
    gauss = torch.exp(-0.5 * (ax / radius) ** 2)
    gauss = gauss / gauss.sum()

    kernel_1d = gauss.unsqueeze(0).unsqueeze(0)  # [1, 1, K]

    # vertical pass
    pad_v = kernel_size // 2
    x_pad = F.pad(x, (0, 0, pad_v, pad_v), mode='reflect')
    x_vert = F.conv2d(x_pad, kernel_1d.unsqueeze(-1), groups=1)

    # horizontal pass
    pad_h = kernel_size // 2
    x_pad = F.pad(x_vert, (pad_h, pad_h, 0, 0), mode='reflect')
    kernel_2d = kernel_1d.unsqueeze(-1).transpose(-1, -2)
    x_blur = F.conv2d(x_pad, kernel_2d, groups=1)

    return x_blur.to(device)


# ================================================================
# Degradation: reproduces the val/test (is_train=False) branch of _generate_lr_from_hr
# ================================================================

def generate_lr_from_hr_valtest(hrir: torch.Tensor, idx: int,
                                scale: int = 4,
                                psf_radius: float = 1.5,
                                noise_min: float = 0.035,
                                noise_max: float = 0.045,
                                global_seed: int = 2025) -> torch.Tensor:
    """Line-by-line reproduction of the is_train=False branch of fma_dataset._generate_lr_from_hr.

    Input hrir: [1, H, W] float [0,1]
    Output lr: [1, H/scale, W/scale] float [0,1]
    """
    seed = global_seed + idx          # identical to the dataset

    # 1. blur (val/test: fixed radius)
    if psf_radius > 0:
        radius = psf_radius           # is_train=False -> fixed value
        hr_blur = _gaussian_blur_tensor(hrir, radius)
    else:
        hr_blur = hrir

    # 2. area downsampling
    lr = F.interpolate(
        hr_blur.unsqueeze(0),
        scale_factor=1.0 / scale,
        mode='area'
    ).squeeze(0)

    # 3. noise (val/test: fixed sigma = midpoint of noise_range)
    if noise_max > 0:
        sigma = (noise_min + noise_max) / 2     # = 0.040
        lr = _gaussian_noise(lr, sigma, seed + 9999)   # seed+9999 as in the dataset

    return lr


def main():
    p = argparse.ArgumentParser(
        description="Generate LR thermal inputs from HR (reproduces the fma_dataset.py val/test degradation)",
        formatter_class=argparse.RawTextHelpFormatter
    )
    p.add_argument("--input_dir",   type=str, required=True,
                   help="input HR thermal directory (e.g. .../test/HRIR)")
    p.add_argument("--output_dir",  type=str, required=True,
                   help="output LR directory")
    p.add_argument("--scale",       type=int,   default=4,
                   help="downsampling factor (default 4, as in training)")
    p.add_argument("--psf_radius",  type=float, default=1.5,
                   help="Gaussian blur radius/sigma (default 1.5 = REALISTIC psf_radius)")
    p.add_argument("--noise_min",   type=float, default=0.035,
                   help="lower bound of noise_range (default 0.035 = REALISTIC)")
    p.add_argument("--noise_max",   type=float, default=0.045,
                   help="upper bound of noise_range (default 0.045 = REALISTIC); sigma is the midpoint 0.040")
    p.add_argument("--global_seed", type=int,   default=2025,
                   help="global seed (default 2025, the value enforced for val/test)")
    p.add_argument("--ext",         type=str,   default="png",
                   help="output format (default png)")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    files = sorted([fp for fp in glob.glob(os.path.join(args.input_dir, '*'))
                    if Path(fp).suffix.lower() in EXTS])
    if not files:
        raise ValueError(f"[ERROR] no supported image files in: {args.input_dir}")

    sigma_eff = (args.noise_min + args.noise_max) / 2
    print(f"input (HR)  : {args.input_dir}")
    print(f"output (LR) : {args.output_dir}")
    print(f"files       : {len(files)}")
    print(f"degradation : scale=x{args.scale}, blur radius={args.psf_radius}, "
          f"noise sigma={sigma_eff:.3f} (midpoint of [{args.noise_min},{args.noise_max}])")
    print(f"seeds       : global_seed={args.global_seed}, noise_seed=global_seed+idx+9999")
    print(f"pipeline    : HR -> gauss_blur(1D sep) -> area_down(x{args.scale}) -> gauss_noise")
    print(f"reference   : val/test (is_train=False) branch of fma_dataset.py")
    print()

    # Files are visited in sorted order with idx starting at 0, matching the dataset's
    # triplet indices (the dataset also sorts its files), so idx-based seeds agree.
    for i, fpath in enumerate(files):
        stem = Path(fpath).stem
        hr = _to_tensor(Image.open(fpath).convert("L"))   # [1, H, W] float[0,1]

        lr = generate_lr_from_hr_valtest(
            hr, idx=i,
            scale=args.scale,
            psf_radius=args.psf_radius,
            noise_min=args.noise_min,
            noise_max=args.noise_max,
            global_seed=args.global_seed,
        )

        arr = (torch.clamp(lr.squeeze(0), 0, 1).numpy() * 255.0).round().astype(np.uint8)
        out_path = os.path.join(args.output_dir, f"{stem}.{args.ext}")
        Image.fromarray(arr).save(out_path)

        if (i + 1) % 500 == 0 or (i + 1) == len(files):
            print(f"  [{i+1:>5}/{len(files)}]  {stem}.{args.ext}")

    print(f"\nDone. LR images saved to: {args.output_dir}")
    print("Use this directory as --ir_lr_dir of export_float_outputs.py --mode folder.")
    print()
    print("-" * 60)
    print("Note: LR images are stored as uint8 PNG (256-level quantisation, < 0.05 dB).")
    print("-" * 60)


if __name__ == "__main__":
    main()
