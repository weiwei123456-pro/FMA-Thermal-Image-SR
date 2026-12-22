#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
leakage_analysis.py

RGB texture leakage / fidelity analysis (Section "Leakage" of the paper).

Principles
----------
1. The SR input should be the raw float32 .npy output of the model.
2. Display PNGs (e.g. with unsharp masking) are never used as the main input.
3. The main leakage metric is absolute_leak_corr = |corr(SR_hf, RGB_hf)|.
4. signed_leak_corr is kept as a diagnostic.
5. Metrics are computed per image and then aggregated over the dataset.
6. By default a leakage/fidelity mask must contain at least 256 pixels.
7. No silent resizing; size mismatches raise an error unless --allow_resize is given.
8. The script can be run on raw float outputs and on affine-aligned float outputs.

Example
-------
python leakage_analysis.py \
  --rgb_dir data/LLVIP/test/RGB \
  --gt_dir data/LLVIP/test/HRIR \
  --methods FMA_Core=outputs/llvip/FMA_Core/float_aligned \
            FMA_Refined=outputs/llvip/FMA_Refined/float_aligned \
  --out_dir results/leakage_llvip \
  --reference FMA_Core \
  --sigma 2 --rgb_pct 85 --gt_low_pct 50 --gt_high_pct 85 \
  --min_pixels 256 --bootstrap 10000 --seed 2026
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

import cv2   # required: the Gaussian high-pass and the image reader below are OpenCV's


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
ARRAY_EXTS = {".npy"}


def _squeeze_to_2d(arr: np.ndarray, path: str) -> np.ndarray:
    """Accepts [H,W], [1,H,W] or [1,1,H,W]; returns float32 [H,W]."""
    arr = np.asarray(arr)
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError(f"{path}: expected 2-D grayscale array, got shape={arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{path}: contains NaN or Inf")
    return arr.astype(np.float32, copy=False)


def load_gray(path: str, require_float_npy: bool = False) -> np.ndarray:
    """
    .npy: read as float32 without quantisation.
    image files: converted to grayscale and normalised to [0,1]; suitable for RGB/GT data,
    not recommended as the main SR input.
    """
    ext = Path(path).suffix.lower()

    if ext == ".npy":
        arr = np.load(path, allow_pickle=False)
        arr = _squeeze_to_2d(arr, path)
        return arr

    if require_float_npy:
        raise ValueError(
            f"{path}: SR main evaluation requires .npy float output. "
            "Do not use quantized/sharpened PNG."
        )

    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"cannot read {path}")
    if img.ndim == 3:
        # OpenCV BGR -> Rec.601 luminance
        b = img[..., 0].astype(np.float32)
        g = img[..., 1].astype(np.float32)
        r = img[..., 2].astype(np.float32)
        img = 0.299 * r + 0.587 * g + 0.114 * b
    else:
        img = img.astype(np.float32)

    maxv = float(np.nanmax(img))
    if maxv > 255.0:
        img = img / 65535.0
    elif maxv > 1.0:
        img = img / 255.0
    return _squeeze_to_2d(img, path)


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    k = int(2 * round(3 * sigma) + 1)
    k = max(k, 3)
    if k % 2 == 0:
        k += 1
    return cv2.GaussianBlur(
        img, (k, k), sigmaX=sigma, sigmaY=sigma,
        borderType=cv2.BORDER_REFLECT
    )


def high_freq(img: np.ndarray, sigma: float) -> np.ndarray:
    return img - gaussian_blur(img, sigma)


def resize_float(img: np.ndarray, target_hw) -> np.ndarray:
    h, w = target_hw
    if img.shape == (h, w):
        return img
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def safe_corr(a: np.ndarray, b: np.ndarray, mask: np.ndarray, min_pixels: int) -> float:
    m = mask.astype(bool)
    if int(m.sum()) < min_pixels:
        return float("nan")

    x = a[m].astype(np.float64)
    y = b[m].astype(np.float64)

    x = x - x.mean()
    y = y - y.mean()
    denom = np.sqrt(np.sum(x * x) * np.sum(y * y))
    if not np.isfinite(denom) or denom < 1e-12:
        return float("nan")
    return float(np.sum(x * y) / denom)


def analyze_pair(
    sr: np.ndarray,
    rgb: np.ndarray,
    gt: np.ndarray,
    sigma: float,
    rgb_pct: float,
    gt_low_pct: float,
    gt_high_pct: float,
    min_pixels: int,
):
    sr_hf = high_freq(sr, sigma)
    rgb_hf = high_freq(rgb, sigma)
    gt_hf = high_freq(gt, sigma)

    a_sr = np.abs(sr_hf)
    a_rgb = np.abs(rgb_hf)
    a_gt = np.abs(gt_hf)

    rgb_thr = np.percentile(a_rgb, rgb_pct)
    gt_low_thr = np.percentile(a_gt, gt_low_pct)
    gt_high_thr = np.percentile(a_gt, gt_high_pct)

    leak_mask = (a_rgb >= rgb_thr) & (a_gt <= gt_low_thr)
    shared_mask = a_gt >= gt_high_thr

    n_leak = int(leak_mask.sum())
    n_shared = int(shared_mask.sum())

    leak_energy = (
        float(a_sr[leak_mask].mean()) if n_leak >= min_pixels else float("nan")
    )
    leak_gt_ref = (
        float(a_gt[leak_mask].mean()) if n_leak >= min_pixels else float("nan")
    )

    signed_corr = safe_corr(sr_hf, rgb_hf, leak_mask, min_pixels)
    absolute_corr = abs(signed_corr) if np.isfinite(signed_corr) else float("nan")

    fidelity_corr = safe_corr(sr_hf, gt_hf, shared_mask, min_pixels)
    sr_shared_energy = (
        float(a_sr[shared_mask].mean()) if n_shared >= min_pixels else float("nan")
    )
    gt_shared_energy = (
        float(a_gt[shared_mask].mean()) if n_shared >= min_pixels else float("nan")
    )
    fidelity_ratio = (
        sr_shared_energy / gt_shared_energy
        if np.isfinite(gt_shared_energy) and gt_shared_energy > 1e-12
        else float("nan")
    )

    return {
        "signed_leak_corr": signed_corr,
        "absolute_leak_corr": absolute_corr,
        "leak_energy": leak_energy,
        "leak_gt_ref": leak_gt_ref,
        "fidelity_corr": fidelity_corr,
        "fidelity_ratio": fidelity_ratio,
        "n_leak_px": n_leak,
        "n_shared_px": n_shared,
        "leak_mask_fraction": float(n_leak / leak_mask.size),
        "shared_mask_fraction": float(n_shared / shared_mask.size),
        "valid_leak": int(n_leak >= min_pixels and np.isfinite(absolute_corr)),
        "valid_shared": int(n_shared >= min_pixels and np.isfinite(fidelity_corr)),
    }


def normalize_stem(stem: str) -> str:
    for suffix in ("_sr", "_out", "_pred", "_SR", "_raw", "_aligned"):
        if stem.endswith(suffix):
            return stem[:-len(suffix)]
    return stem


def list_files(directory: str, *, sr_mode: bool = False):
    result = {}
    if not os.path.isdir(directory):
        return result

    for filename in os.listdir(directory):
        path = os.path.join(directory, filename)
        if not os.path.isfile(path):
            continue
        ext = Path(filename).suffix.lower()
        allowed = ARRAY_EXTS if sr_mode else (ARRAY_EXTS | IMAGE_EXTS)
        if ext not in allowed:
            continue
        stem = normalize_stem(Path(filename).stem)
        if stem in result:
            raise RuntimeError(
                f"duplicate normalized stem '{stem}' in {directory}: "
                f"{result[stem]} and {path}"
            )
        result[stem] = path
    return result


def bootstrap_mean_ci(values, n_boot: int, seed: int, alpha: float = 0.05):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(values.mean())
    if values.size == 1 or n_boot <= 0:
        return mean, float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot, dtype=np.float64)
    n = values.size
    for i in range(n_boot):
        sample = values[rng.integers(0, n, size=n)]
        boot[i] = sample.mean()
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return mean, float(lo), float(hi)


def run_method(name, sr_dir, rgb_map, gt_map, args):
    sr_map = list_files(sr_dir, sr_mode=True)
    stems = sorted(set(sr_map) & set(rgb_map) & set(gt_map))
    if not stems:
        raise FileNotFoundError(f"[{name}] no file names shared by SR ({len(sr_map)}), "
                                f"RGB ({len(rgb_map)}) and GT ({len(gt_map)})")

    print(f"[{name}] matched {len(stems)} images")
    rows = []

    for idx, stem in enumerate(stems):
        sr = load_gray(sr_map[stem], require_float_npy=True)
        rgb = load_gray(rgb_map[stem], require_float_npy=False)
        gt = load_gray(gt_map[stem], require_float_npy=False)

        target_hw = gt.shape
        if sr.shape != target_hw or rgb.shape != target_hw:
            if not args.allow_resize:
                raise ValueError(
                    f"shape mismatch: SR={sr.shape}, RGB={rgb.shape}, GT={gt.shape}. "
                    "Fix the export/alignment pipeline or use --allow_resize only as a sensitivity check."
                )
            sr = resize_float(sr, target_hw)
            rgb = resize_float(rgb, target_hw)

        # SR should already be model output in [0,1].
        # Clamp is explicit and identical for all methods.
        sr = np.clip(sr.astype(np.float32), 0.0, 1.0)
        rgb = np.clip(rgb.astype(np.float32), 0.0, 1.0)
        gt = np.clip(gt.astype(np.float32), 0.0, 1.0)

        metrics = analyze_pair(
            sr, rgb, gt,
            sigma=args.sigma,
            rgb_pct=args.rgb_pct,
            gt_low_pct=args.gt_low_pct,
            gt_high_pct=args.gt_high_pct,
            min_pixels=args.min_pixels,
        )
        metrics["stem"] = stem
        metrics["sr_path"] = sr_map[stem]
        rows.append(metrics)

        if (idx + 1) % 200 == 0 or (idx + 1) == len(stems):
            print(f"  {idx + 1}/{len(stems)}")

    if not rows:
        return None, []

    os.makedirs(args.out_dir, exist_ok=True)
    per_image_path = os.path.join(args.out_dir, f"hf_leakage_{name}.csv")
    fieldnames = [
        "stem", "sr_path",
        "signed_leak_corr", "absolute_leak_corr",
        "leak_energy", "leak_gt_ref",
        "fidelity_corr", "fidelity_ratio",
        "n_leak_px", "n_shared_px",
        "leak_mask_fraction", "shared_mask_fraction",
        "valid_leak", "valid_shared",
    ]
    with open(per_image_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "method": name,
        "n_images": len(rows),
        "n_valid_leak": int(sum(r["valid_leak"] for r in rows)),
        "n_valid_shared": int(sum(r["valid_shared"] for r in rows)),
    }

    metric_keys = [
        "signed_leak_corr",
        "absolute_leak_corr",
        "leak_energy",
        "leak_gt_ref",
        "fidelity_corr",
        "fidelity_ratio",
    ]
    for offset, key in enumerate(metric_keys):
        vals = [r[key] for r in rows]
        mean, lo, hi = bootstrap_mean_ci(
            vals, n_boot=args.bootstrap, seed=args.seed + offset
        )
        summary[f"{key}_mean"] = mean
        summary[f"{key}_ci95_low"] = lo
        summary[f"{key}_ci95_high"] = hi

    print(f"[{name}] per-image CSV -> {per_image_path}")
    return summary, rows


def paired_bootstrap_difference(
    rows_a,
    rows_b,
    key: str,
    n_boot: int,
    seed: int,
):
    a = {r["stem"]: r[key] for r in rows_a}
    b = {r["stem"]: r[key] for r in rows_b}
    stems = sorted(set(a) & set(b))

    diffs = np.array(
        [a[s] - b[s] for s in stems if np.isfinite(a[s]) and np.isfinite(b[s])],
        dtype=np.float64,
    )
    if diffs.size == 0:
        return {
            "metric": key,
            "n_pairs": 0,
            "mean_difference_method_minus_reference": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
        }

    mean = float(diffs.mean())
    if n_boot <= 0 or diffs.size == 1:
        lo = hi = float("nan")
    else:
        rng = np.random.default_rng(seed)
        boot = np.empty(n_boot, dtype=np.float64)
        n = diffs.size
        for i in range(n_boot):
            boot[i] = diffs[rng.integers(0, n, size=n)].mean()
        lo, hi = np.quantile(boot, [0.025, 0.975])
        lo, hi = float(lo), float(hi)

    return {
        "metric": key,
        "n_pairs": int(diffs.size),
        "mean_difference_method_minus_reference": mean,
        "ci95_low": lo,
        "ci95_high": hi,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb_dir", required=True)
    parser.add_argument("--gt_dir", required=True)
    parser.add_argument(
        "--methods", nargs="+", required=True,
        help="NAME=DIR, where DIR contains raw float32 .npy SR outputs"
    )
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--reference", default=None)
    parser.add_argument("--sigma", type=float, default=2.0)
    parser.add_argument("--rgb_pct", type=float, default=85.0)
    parser.add_argument("--gt_low_pct", type=float, default=50.0)
    parser.add_argument("--gt_high_pct", type=float, default=85.0)
    parser.add_argument("--min_pixels", type=int, default=256)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--allow_resize", action="store_true",
        help="Only for sensitivity checks. Main result should not require resizing."
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    rgb_map = list_files(args.rgb_dir, sr_mode=False)
    gt_map = list_files(args.gt_dir, sr_mode=False)

    method_dirs = []
    for item in args.methods:
        if "=" not in item:
            print(f"invalid --methods item: {item}")
            sys.exit(1)
        name, directory = item.split("=", 1)
        method_dirs.append((name, directory))

    summaries = []
    all_rows = {}

    for name, directory in method_dirs:
        summary, rows = run_method(name, directory, rgb_map, gt_map, args)
        if summary is not None:
            summaries.append(summary)
            all_rows[name] = rows

    if not summaries:
        raise RuntimeError("No method was evaluated successfully.")

    summary_path = os.path.join(args.out_dir, "hf_leakage_summary.csv")
    summary_fields = list(summaries[0].keys())
    with open(summary_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summaries)

    comparisons = []
    reference = args.reference
    if reference:
        if reference not in all_rows:
            raise ValueError(f"reference method '{reference}' was not evaluated")
        for method_name, _ in method_dirs:
            if method_name == reference or method_name not in all_rows:
                continue
            for metric_offset, metric in enumerate(
                ["absolute_leak_corr", "leak_energy", "fidelity_corr", "fidelity_ratio"]
            ):
                result = paired_bootstrap_difference(
                    all_rows[method_name],
                    all_rows[reference],
                    key=metric,
                    n_boot=args.bootstrap,
                    seed=args.seed + 100 + metric_offset,
                )
                result["method"] = method_name
                result["reference"] = reference
                comparisons.append(result)

    if comparisons:
        comparison_path = os.path.join(args.out_dir, "paired_comparisons.csv")
        fields = [
            "method", "reference", "metric", "n_pairs",
            "mean_difference_method_minus_reference",
            "ci95_low", "ci95_high",
        ]
        with open(comparison_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(comparisons)
        print(f"paired comparisons -> {comparison_path}")

    metadata = {
        "sr_input": "float32_npy_required",
        "clamp": "[0,1]",
        "sigma": args.sigma,
        "rgb_percentile": args.rgb_pct,
        "gt_low_percentile": args.gt_low_pct,
        "gt_high_percentile": args.gt_high_pct,
        "min_pixels": args.min_pixels,
        "bootstrap": args.bootstrap,
        "seed": args.seed,
        "allow_resize": args.allow_resize,
        "methods": dict(method_dirs),
        "rgb_dir": args.rgb_dir,
        "gt_dir": args.gt_dir,
    }
    with open(
        os.path.join(args.out_dir, "hf_leakage_metadata.json"),
        "w", encoding="utf-8"
    ) as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)

    print("\n" + "=" * 96)
    print("HF leakage summary")
    print("=" * 96)
    print(
        f"{'method':<14}{'|corr|':>12}{'signed corr':>14}"
        f"{'leak energy':>15}{'fid corr':>12}{'fid ratio':>12}"
    )
    for s in summaries:
        print(
            f"{s['method']:<14}"
            f"{s['absolute_leak_corr_mean']:>12.4f}"
            f"{s['signed_leak_corr_mean']:>14.4f}"
            f"{s['leak_energy_mean']:>15.6f}"
            f"{s['fidelity_corr_mean']:>12.4f}"
            f"{s['fidelity_ratio_mean']:>12.4f}"
        )
    print("=" * 96)
    print(f"summary -> {summary_path}")


if __name__ == "__main__":
    main()
