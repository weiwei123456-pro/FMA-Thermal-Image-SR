# -*- coding: utf-8 -*-
"""
metrics.py
Evaluation metrics:
- PSNR / SSIM / MS-SSIM / GMSD
- Fourier-domain metrics
- intensity-fidelity metrics (local-block MAE, intensity range, energy error)
- compute_metrics entry point
"""
import os
import torch
import torch.nn.functional as F
import numpy as np
import math
from tqdm import tqdm
from .laplacian_variance import compute_laplacian_variance


# ============================================================
# PSNR
# ============================================================

def psnr(pred, target, eps=1e-12):
    mse = torch.mean((pred - target) ** 2).item()
    return 100 if mse < eps else (20 * math.log10(1.0) - 10 * math.log10(mse))


# ============================================================
# SSIM / MS-SSIM (logic strictly preserved)
# The Gaussian-window construction (gaussian, create_window) follows the widely used
# pytorch-ssim implementation by Po-Hsun Su (MIT License).
# ============================================================

def gaussian(window_size, sigma):
    gauss = torch.tensor(
        [math.exp(-(float(x) - window_size // 2) ** 2 / float(2 * sigma ** 2))
         for x in range(window_size)]
    )
    return gauss / gauss.sum()


def create_window(window_size, channel):
    _1D = gaussian(window_size, 1.5).unsqueeze(1)
    _2D = (_1D @ _1D.t()).float().unsqueeze(0).unsqueeze(0)
    return _2D.expand(channel, 1, window_size, window_size).contiguous()


def ssim(img1, img2, window_size=11, eps=1e-8):
    if img1.shape[1] == 3:
        img1 = torch.mean(img1, dim=1, keepdim=True)
    if img2.shape[1] == 3:
        img2 = torch.mean(img2, dim=1, keepdim=True)

    (_, channel, _, _) = img1.size()
    window = create_window(window_size, 1).to(img1.device)
    C1, C2 = 0.01 ** 2, 0.03 ** 2

    mu1 = F.conv2d(img1, window, padding=window_size // 2)
    mu2 = F.conv2d(img2, window, padding=window_size // 2)

    mu1_sq, mu2_sq = mu1 * mu1, mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2) - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2) + eps)

    return ssim_map.mean().item()


def ms_ssim(pred, target):
    return ssim(pred, target)  # -> was already just a call to ssim; kept identical.


# ============================================================
# GMSD (original formula unchanged)
# ============================================================

def gmsd(pred, target, eps=1e-12):
    pred_gray = pred.mean(dim=1, keepdim=True)
    tgt_gray = target.mean(dim=1, keepdim=True)

    gx = torch.tensor([[-1, 1], [-1, 1]]).float().unsqueeze(0).unsqueeze(0).to(pred.device)
    gy = torch.tensor([[1, 1], [-1, -1]]).float().unsqueeze(0).unsqueeze(0).to(pred.device)

    grad_pred_x = F.conv2d(pred_gray, gx, padding=0)
    grad_pred_y = F.conv2d(pred_gray, gy, padding=0)
    grad_tgt_x = F.conv2d(tgt_gray, gx, padding=0)
    grad_tgt_y = F.conv2d(tgt_gray, gy, padding=0)

    mag_pred = torch.sqrt(grad_pred_x ** 2 + grad_pred_y ** 2 + eps)
    mag_tgt = torch.sqrt(grad_tgt_x ** 2 + grad_tgt_y ** 2 + eps)

    quality_map = (2 * mag_pred * mag_tgt + eps) / (mag_pred ** 2 + mag_tgt ** 2 + eps)
    return 1 - quality_map.mean().item()


def edge_orient_sim(pred, target, edge_thresh=0.05, eps=1e-6):
    """
    EAS: mean cosine similarity between predicted and GT gradient orientations inside the GT
    Sobel edge mask (mask = |Sobel(I_HR)| > 0.05, the same mask as L_dir in L_EAG). Higher is
    better. Measures orientation agreement, complementary to GMSD (magnitude agreement).
    """
    pred_gray = pred.mean(dim=1, keepdim=True).float()
    tgt_gray = target.mean(dim=1, keepdim=True).float()

    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                      dtype=pred_gray.dtype, device=pred_gray.device).view(1, 1, 3, 3)
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                      dtype=pred_gray.dtype, device=pred_gray.device).view(1, 1, 3, 3)

    gx_p = F.conv2d(pred_gray, kx, padding=1)
    gy_p = F.conv2d(pred_gray, ky, padding=1)
    gx_g = F.conv2d(tgt_gray, kx, padding=1)
    gy_g = F.conv2d(tgt_gray, ky, padding=1)

    # GT gradient magnitude -> edge mask (matches the paper's 0.05 threshold)
    mag_g = torch.sqrt(gx_g ** 2 + gy_g ** 2 + eps)
    mask = (mag_g > edge_thresh).float()

    # Per-pixel direction cosine: <grad_p, grad_g> / (|grad_p||grad_g|)
    dot = gx_p * gx_g + gy_p * gy_g
    norm_p = torch.sqrt(gx_p ** 2 + gy_p ** 2 + eps)
    norm_g = torch.sqrt(gx_g ** 2 + gy_g ** 2 + eps)
    cos = dot / (norm_p * norm_g + eps)

    # Average over edge pixels only
    denom = mask.sum().clamp_min(1.0)
    return float((cos * mask).sum() / denom)


# ============================================================
# Fourier metrics
# ============================================================

def compute_fourier_distance(pred, target, eps=1e-12):
    # === Fix: FFT MUST run in float32 ===
    pred = pred.to(torch.float32)
    target = target.to(torch.float32)

    pred_fft = torch.fft.fft2(pred)
    tgt_fft = torch.fft.fft2(target)
    diff = torch.abs(pred_fft - tgt_fft)
    return diff.mean().item()


def fourier_ring_energy(pred, target=None, num_rings=5):
    """Fourier ring energy (stable + fast)"""
    pred = pred.to(torch.float32)
    fft_pred = torch.fft.fftshift(torch.fft.fft2(pred, norm="ortho"))
    mag = torch.abs(fft_pred)[0, 0].detach().cpu().numpy()

    H, W = mag.shape
    cy, cx = H // 2, W // 2
    Y, X = np.ogrid[:H, :W]
    r = np.sqrt((Y - cy) ** 2 + (X - cx) ** 2)

    rings = np.linspace(0, r.max(), num_rings + 1)
    energies = []

    for i in range(num_rings):
        mask = (r >= rings[i]) & (r < rings[i + 1])
        if mask.sum() == 0:
            energies.append(0.0)
        else:
            energies.append(float(mag[mask].mean()))

    return energies


def psnr_band_fixed(pred, target, band='high'):
    # Fix dtype
    pred = pred.to(torch.float32)
    target = target.to(torch.float32)

    B, C, H, W = pred.shape

    fft_pred = torch.fft.fft2(pred)
    fft_tgt = torch.fft.fft2(target)

    fft_pred = torch.fft.fftshift(fft_pred)
    fft_tgt = torch.fft.fftshift(fft_tgt)

    cy, cx = H // 2, W // 2
    Y, X = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')

    dist = torch.sqrt((Y - cy) ** 2 + (X - cx) ** 2).to(pred.device)
    radius = min(H, W) * 0.25

    if band == 'high':
        mask = (dist >= radius)
    else:
        mask = (dist < radius)

    mask = mask.float()[None, None]

    pred_masked = torch.fft.ifft2(torch.fft.ifftshift(fft_pred * mask)).real
    tgt_masked = torch.fft.ifft2(torch.fft.ifftshift(fft_tgt * mask)).real

    return psnr(pred_masked, tgt_masked)


def phase_consistency_stable(pred, target, eps=1e-12):
    pred = pred.to(torch.float32)
    target = target.to(torch.float32)

    pred_fft = torch.fft.fft2(pred)
    tgt_fft = torch.fft.fft2(target)

    phase_pred = torch.angle(pred_fft)
    phase_tgt = torch.angle(tgt_fft)

    dphi = torch.atan2(
        torch.sin(phase_pred - phase_tgt),
        torch.cos(phase_pred - phase_tgt)
    )
    return dphi.abs().mean().item()


# ============================================================
# measurement metrics
# ============================================================

def tim_measurement_metrics(pred, target):
    mask = (target > 1e-3).float()
    diff = (pred - target).abs()
    den = torch.clamp(target.abs(), min=1e-3)

    mae = diff.abs().mean().item()
    rmse = torch.sqrt((diff ** 2).mean()).item()
    rel_map = (diff / den) * mask
    rel = rel_map.sum().item() / (mask.sum().item() + 1e-6)
    SNR = 10 * math.log10((target ** 2).mean().item() / ((diff ** 2).mean().item() + 1e-12))
    corr = torch.corrcoef(torch.stack([pred.flatten(), target.flatten()]))[0, 1].item()
    return mae, rmse, rel, SNR, corr


# ============================================================
# New: Local MAE and Range Error (temperature-consistency metrics)
# ============================================================

def compute_local_mae(pred, target, block_size=16):
    """
    Mean absolute error over local blocks.

    Args:
        pred: predicted image [B, 1, H, W]
        target: target image [B, 1, H, W]
        block_size: block size (default 16x16)

    Returns:
        local_mae: mean MAE over all blocks
    """
    B, C, H, W = pred.shape

    # Ensure sizes are divisible
    H_blocks = H // block_size
    W_blocks = W // block_size

    if H_blocks == 0 or W_blocks == 0:
        return 0.0

    # Crop to the divisible size
    pred_crop = pred[:, :, :H_blocks * block_size, :W_blocks * block_size]
    target_crop = target[:, :, :H_blocks * block_size, :W_blocks * block_size]

    # Compute per-block means
    pred_blocks = pred_crop.unfold(2, block_size, block_size).unfold(3, block_size, block_size)
    target_blocks = target_crop.unfold(2, block_size, block_size).unfold(3, block_size, block_size)

    # pred_blocks: [B, C, H_blocks, W_blocks, block_size, block_size]
    pred_means = pred_blocks.mean(dim=(-2, -1))  # [B, C, H_blocks, W_blocks]
    target_means = target_blocks.mean(dim=(-2, -1))

    # MAE of the local means
    local_mae = (pred_means - target_means).abs().mean().item()

    return local_mae


def compute_range_error(pred, target):
    """
    Intensity-range error.

    Absolute difference between the dynamic ranges (max - min) of prediction and target.

    Args:
        pred: predicted image [B, 1, H, W]
        target: target image [B, 1, H, W]

    Returns:
        range_error: absolute range error
    """
    pred_range = pred.max() - pred.min()
    target_range = target.max() - target.min()

    range_error = (pred_range - target_range).abs().item()

    return range_error


def compute_composite_score(metrics):
    psnr = float(metrics.get("psnr", metrics.get("val_psnr", 0.0)))
    ssim = float(metrics.get("ssim", metrics.get("val_ssim", 0.0)))
    lpips = float(metrics.get("lpips", metrics.get("val_lpips", 1.0)))
    fourier = float(metrics.get("fourier", metrics.get("val_fourier", 0.0)))

    lpips_term = 1.0 - max(0.0, min(lpips, 1.0))

    score = (
            (psnr / 40.0) * 0.4 +
            (ssim) * 0.4 +
            (lpips_term) * 0.15 -
            (fourier * 10.0) * 0.05
    )
    return score


# ============================================================
# compute_metrics main entry point (preserved as-is)
# ============================================================
# ===== Cache variable added at the top of the file (before all function definitions) =====
_cached_lpips_fn = None
_cached_lpips_net = None  # used to check whether the network type matches


def evaluate_model(
        model,
        loader,
        device,
        epoch=None,
        val_ratio=1.0,
        save_ring=False,
        out_dir=None,
        lpips_mode="sample",  # "none" | "sample" | "full"
        lpips_sample_rate=0.05,  # proportional LPIPS sampling (e.g. 5%)
        lpips_batch_interval=20,  # compute LPIPS every N batches
        use_fast_lpips=True,  # CUDA+half accelerated LPIPS (legacy convention only)
        lpips_net="alex",  # <-- new parameter: LPIPS network type
        lpips_canonical=True  # True: official convention, [0,1] inputs are mapped to [-1,1] inside lpips
                              # False: legacy behaviour, [0,1] fed directly (lower values, non-standard)
):
    """
    Evaluate a model on a loader.
    -------------------------------------
    LPIPS modes:
        - lpips_mode="none"   -> LPIPS disabled (fastest)
        - lpips_mode="sample" -> LPIPS on a subset of batches (for training-time validation)
        - lpips_mode="full"   -> LPIPS on every batch (for final results)
    save_ring:
        whether to save the Fourier energy ring (once at epoch 1 is enough)
    """
    global _cached_lpips_fn, _cached_lpips_net
    model.eval()

    # -----------------------------
    # LPIPS initialization (singleton)
    # -----------------------------
    lpips_fn = None
    if lpips_mode != "none":
        # Re-initialize if the cache is empty or the requested network type / convention differs
        _cache_key = (lpips_net, bool(lpips_canonical), bool(use_fast_lpips), device)
        if _cached_lpips_fn is None or _cached_lpips_net != _cache_key:
            import lpips
            print(f"Setting up [LPIPS] perceptual loss: trunk [{lpips_net}], v[0.1], spatial [off]")
            _cached_lpips_fn = lpips.LPIPS(net=lpips_net)
            # with canonical [-1,1] inputs AlexNet activations overflow fp16 and give NaN, so force fp32
            if use_fast_lpips and device == "cuda" and not lpips_canonical:
                _cached_lpips_fn = _cached_lpips_fn.to(device).half()  # CUDA half precision
            elif device == "cuda":
                _cached_lpips_fn = _cached_lpips_fn.to(device).float()
            else:
                _cached_lpips_fn = _cached_lpips_fn.to("cpu").float()  # most stable
            _cached_lpips_fn.eval()
            _cached_lpips_net = _cache_key

        lpips_fn = _cached_lpips_fn
    # -----------------------------
    # Metric accumulators
    # -----------------------------
    psnr_list, ssim_list, msssim_list = [], [], []
    gmsd_list = []
    fourier_list, phase_list = [], []
    hf_list, lf_list = [], []
    lpips_list = []
    mae_list, rmse_list, rel_list, snr_list, corr_list = [], [], [], [], []
    # New: temperature-consistency metrics
    local_mae_8_list, local_mae_16_list, local_mae_32_list = [], [], []
    range_error_list = []
    laplacian_list = []
    eas_list = []

    total_batches = len(loader)
    max_batches = max(1, int(total_batches * val_ratio))

    saved_ring_once = False

    with torch.no_grad():
        pbar = tqdm(loader, desc=f"[Val][epoch {epoch}]", ncols=120)

        for batch_idx, (rgb, lr_ir, hr_ir) in enumerate(pbar):

            if batch_idx >= max_batches:
                break

            rgb, lr_ir, hr_ir = rgb.to(device), lr_ir.to(device), hr_ir.to(device)
            pred = model(rgb, lr_ir)

            # -----------------------------
            # Basic metrics (computed on every batch)
            # -----------------------------
            psnr_list.append(psnr(pred, hr_ir))
            ssim_list.append(ssim(pred, hr_ir))
            msssim_list.append(ms_ssim(pred, hr_ir))
            gmsd_list.append(gmsd(pred, hr_ir))
            fourier_list.append(compute_fourier_distance(pred, hr_ir))
            phase_list.append(phase_consistency_stable(pred, hr_ir))
            hf_list.append(psnr_band_fixed(pred, hr_ir, "high"))
            lf_list.append(psnr_band_fixed(pred, hr_ir, "low"))
            mae, rmse, rel, snr, corr = tim_measurement_metrics(pred, hr_ir)
            mae_list.append(mae)
            rmse_list.append(rmse)
            rel_list.append(rel)
            snr_list.append(snr)
            corr_list.append(corr)

            # New: temperature-consistency metrics
            local_mae_8_list.append(compute_local_mae(pred, hr_ir, block_size=8))
            local_mae_16_list.append(compute_local_mae(pred, hr_ir, block_size=16))
            local_mae_32_list.append(compute_local_mae(pred, hr_ir, block_size=32))
            range_error_list.append(compute_range_error(pred, hr_ir))
            laplacian_list.append(compute_laplacian_variance(pred))
            eas_list.append(edge_orient_sim(pred, hr_ir))

            # -----------------------------
            # LPIPS sampling logic (plan A+B)
            # -----------------------------
            compute_this_batch = False

            if lpips_mode == "sample":
                if batch_idx % lpips_batch_interval == 0:
                    compute_this_batch = True
                if np.random.rand() < lpips_sample_rate:
                    compute_this_batch = True

            elif lpips_mode == "full":
                compute_this_batch = True

            if compute_this_batch and lpips_fn is not None:
                pred_rgb = pred.repeat(1, 3, 1, 1)
                gt_rgb = hr_ir.repeat(1, 3, 1, 1)

                _half = use_fast_lpips and device == "cuda" and not lpips_canonical
                if _half:
                    pred_rgb = pred_rgb.to(device).half()
                    gt_rgb = gt_rgb.to(device).half()
                elif device == "cuda":
                    pred_rgb = pred_rgb.to(device).float()
                    gt_rgb = gt_rgb.to(device).float()
                else:
                    pred_rgb = pred_rgb.cpu().float()
                    gt_rgb = gt_rgb.cpu().float()

                # normalize=True: [0,1] inputs are mapped to the [-1,1] range expected by the network
                lp = lpips_fn(pred_rgb, gt_rgb, normalize=lpips_canonical).mean().item()
                lpips_list.append(lp)

            # -----------------------------
            # save_ring: save the Fourier energy ring (only once)
            # -----------------------------
            if save_ring and (not saved_ring_once) and out_dir and epoch is not None:
                rings = fourier_ring_energy(pred[:1], hr_ir[:1], 5)
                os.makedirs(f"{out_dir}/rings", exist_ok=True)
                np.savetxt(f"{out_dir}/rings/epoch{epoch:03d}.txt", rings, fmt="%.6f")
                saved_ring_once = True

    # -----------------------------
    # Averaged statistics output
    # -----------------------------
    metrics = {
        "psnr": float(np.mean(psnr_list)),
        "ssim": float(np.mean(ssim_list)),
        "ms-ssim": float(np.mean(msssim_list)),
        "gmsd": float(np.mean(gmsd_list)),
        "fourier": float(np.mean(fourier_list)),
        "phase": float(np.mean(phase_list)),
        "psnr_hf": float(np.mean(hf_list)),
        "psnr_lf": float(np.mean(lf_list)),
        "lpips": float(np.mean(lpips_list)) if len(lpips_list) else 0.0,
        "tim_mae": float(np.mean(mae_list)),
        "tim_rmse": float(np.mean(rmse_list)),
        "tim_rel": float(np.mean(rel_list)),
        "tim_snr": float(np.mean(snr_list)),
        "tim_corr": float(np.mean(corr_list)),
        # Temperature-consistency metrics
        "mean_error": float(np.mean(mae_list)),  # mean error
        "energy_error": float(np.mean(rel_list)) * 100,  # energy error %
        # New: local mean error and range error
        "local_mae_8": float(np.mean(local_mae_8_list)),
        "local_mae_16": float(np.mean(local_mae_16_list)),
        "local_mae_32": float(np.mean(local_mae_32_list)),
        "range_error": float(np.mean(range_error_list)),
        "laplacian_var": float(np.mean(laplacian_list)),
        "edge_orient_sim": float(np.mean(eas_list)),
    }

    # -----------------------------
    # Print the metric table after each validation round
    # -----------------------------
    print("\n====== Validation Results (Epoch: %d) ======" % epoch)
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"{k:12s}: {v:.6f}")
        else:
            print(f"{k:12s}: {v}")
    print("========================================\n")

    return metrics