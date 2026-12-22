# src/losses/complete_loss.py
# -*- coding: utf-8 -*-
"""
Complete FMA training objective.

Provides compute_complete_loss, which combines (each term weighted by the
stage-specific config; terms with zero weight are skipped):
- Charbonnier reconstruction and SSIM terms
- intensity-consistency terms (local mean, global mean, intensity range)
- edge-frequency term (Sobel gradient + RFFT high-frequency + phase components)
- RFFT low-frequency term, optional Laplacian term
- edge-aware directional gradient loss
- optional RGB-guided and phase-consistency terms
- FMA block-diversity regulariser on the learnable cutoffs
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional
# Import the new loss modules
from .base_losses import charbonnier_loss, SSIMLoss

# Gaussian-window SSIM: more sensitive to structural change than the avg_pool version, stronger constraint
# Module-level singleton avoids rebuilding every forward (the window buffer .to(device)'s automatically in forward)
_ssim_loss_fn = SSIMLoss(window_size=11, sigma=1.5)
from .temperature_losses import local_mean_loss, global_mean_loss, temperature_range_loss
from .texture_losses import laplacian_loss
from .frequency_losses import stable_fourier_mag_loss
from .rgb_guided_losses import rgb_guided_edge_loss
from .phase_consistency_loss import phase_consistency_loss
from .edge_aware_directional_gradient_loss import compute_edge_aware_directional_loss
from .fma_diversity_loss import fma_diversity_loss, get_fma_cutoffs

# ============================================================
# Gate regularization (original preserved)
# ============================================================
def gate_regularization_loss(model) -> torch.Tensor:
    """Gate parameter regularization"""
    device = next(model.parameters()).device
    loss = torch.tensor(0.0, device=device)
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "res_scale" in name:
            loss = loss + torch.clamp(torch.abs(param) - 2.0, min=0).mean() * 0.001
        elif "rho" in name or "beta" in name:
            loss = loss + torch.clamp(torch.abs(param) - 10.0, min=0).mean() * 0.0001
    return loss


# ============================================================
# High-frequency weight scheduling (improved)
# ============================================================
# ============================================================
# High-frequency weight scheduling (improved)
# ============================================================
def get_high_freq_weight(stage: str, epoch: int) -> float:
    """
    High-frequency loss weight schedule.
    Uses a smooth ramp to avoid unstable training.
    """
    if stage == "stage1":
        # Stage1: 0.3 -> 0.5, progressive increase
        progress = min(epoch / 6.0, 1.0)
        return 0.3 + progress * 0.2
    elif stage == "stage2":
        # Stage2: 0.5 -> 0.8
        progress = min((epoch - 6) / 18.0, 1.0)
        return 0.5 + progress * 0.3
    elif stage == "stage3":
        # Stage3: 0.8 -> 1.0
        progress = min((epoch - 24) / 12.0, 1.0)
        return 0.8 + progress * 0.2
    return 1.0


# ========== Helper: Frequency-Consistent Edge Loss ==========
def spatial_gradient(x):
    """Compute horizontal and vertical gradients"""
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                           dtype=torch.float32, device=x.device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                           dtype=torch.float32, device=x.device).view(1, 1, 3, 3)

    grad_x = F.conv2d(x, sobel_x, padding=1)
    grad_y = F.conv2d(x, sobel_y, padding=1)
    return torch.cat([grad_x, grad_y], dim=1)  # [B, 2, H, W]


def high_freq_mask(shape, r_threshold, device):
    """Build the annular high-frequency mask"""
    _, _, H, W = shape
    cy, cx = H // 2, W // 2
    y, x = torch.meshgrid(torch.arange(H, device=device),
                          torch.arange(W, device=device), indexing='ij')
    dist = torch.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    return (dist > r_threshold).float().unsqueeze(0).unsqueeze(0)  # [1,1,H,W]


# ============================================================
# Complete loss function (research-grade deblurring-enhanced version)
# ============================================================
# every stage's loss_weights must give all of these (0.0 disables a term)
LOSS_WEIGHT_KEYS = ("l1", "ssim", "local_mean", "global_mean", "temp_range", "edge_freq", "grad",
                    "freq_high", "laplacian", "edge_aware_grad", "freq_low", "rgb_guided",
                    "new_phase_consistency", "fma_diversity")


def compute_complete_loss(
        pred: torch.Tensor,
        target: torch.Tensor,
        model: nn.Module,
        loss_weights: Dict,
        fourier_config: Dict,
        epoch: int,
        stage_name: str,
        rgb: Optional[torch.Tensor] = None,
        edge_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict]:
    """
    Complete FMA training loss.
    Args:
        pred: predicted thermal image [B, 1, H, W]
        target: target thermal image [B, 1, H, W]
        model: the model
        loss_weights: loss weights (from the config)
        fourier_config: frequency-domain configuration
        epoch: current epoch
        stage_name: stage name ('stage1', 'stage2', 'stage3')
        rgb: RGB image [B, 3, H, W] (optional, for RGB guidance)
    Returns:
        total_loss: total loss
        loss_log: per-term loss log
    """
    missing = [k for k in LOSS_WEIGHT_KEYS if k not in loss_weights]
    if missing:
        raise KeyError(f"loss_weights is missing {missing} (every term must be given, 0 disables it)")

    device = pred.device
    # Input clipping
    pred = torch.clamp(pred, 0, 1)
    _, _, H_pred, W_pred = pred.shape
    _, _, H_target, W_target = target.shape
    min_H = min(H_pred, H_target)
    min_W = min(W_pred, W_target)
    if H_pred != H_target or W_pred != W_target:
        print(
            f"[WARN] Size mismatch detected! Pred: ({H_pred}, {W_pred}), Target: ({H_target}, {W_target}). Aligning to ({min_H}, {min_W}).")
        pred = pred[:, :, :min_H, :min_W]
        target = target[:, :, :min_H, :min_W]
        # If edge_mask exists, align it too
        if edge_mask is not None:
            edge_mask = edge_mask[:, :, :min_H, :min_W]
    target = torch.clamp(target, 0, 1)

    # ========== NaN safety: nan_to_num applied directly to val, preserving grad_fn ==========
    def safe(val):
        """torch.nan_to_num is differentiable: replaces NaN/Inf with 0 while preserving grad_fn"""
        return torch.nan_to_num(val, nan=0.0, posinf=0.0, neginf=0.0)

    # ========== Basic reconstruction losses ==========
    charb_val = safe(charbonnier_loss(pred, target) * loss_weights["l1"])

    # Gaussian-window SSIM, stronger constraint than the avg_pool version
    ssim_val = safe(_ssim_loss_fn(pred, target) * loss_weights["ssim"])

    # ========== Temperature-consistency losses (core innovation, unchanged) ==========
    local_mean_val = safe(local_mean_loss(pred, target) * loss_weights["local_mean"])

    global_mean_val = safe(global_mean_loss(pred, target) * loss_weights["global_mean"])

    temp_range_val = safe(temperature_range_loss(pred, target) * loss_weights["temp_range"])

    # ========== Research-grade deblurring: Frequency-Consistent Edge Loss ==========
    # Replaces part of the function of the previous grad, freq_high, freq_phase terms
    edge_freq_val = torch.tensor(0.0, device=device)
    grad_component = torch.tensor(0.0, device=device)
    hf_amp_component = torch.tensor(0.0, device=device)
    hf_phase_component = torch.tensor(0.0, device=device)

    # Frequency-Consistent Edge Loss (corrected logic)
    # edge_freq > 0 acts as the on/off switch; the value itself no longer enters the computation
    hf_final_weight = 0.0

    if loss_weights["edge_freq"] > 0:
        # 1. Fetch the dynamic multiplier (from the scheduler, 0.25~1.3)
        hf_multiplier = get_high_freq_weight(stage_name, epoch)

        # 2. Fetch the base weight from the config
        hf_base_weight = loss_weights["freq_high"]
        hf_final_weight = hf_base_weight * hf_multiplier

        # --- Bug Fix 1: grad_component computed independently, immune to FFT failures ---
        grad_pred = spatial_gradient(pred)
        grad_target = spatial_gradient(target)
        grad_component = F.l1_loss(grad_pred, grad_target)

        # grad contributes edge_freq_val independently (preserved even if FFT fails)
        edge_freq_val = loss_weights["grad"] * grad_component

        # --- Bug Fix 2: add fftshift so the high-frequency mask selects the right region ---
        # Unshifted FFT: DC at (0,0), high frequencies near (H/2,W/2)
        # high_freq_mask is centered at (H/2,W/2); dist > r_threshold would select LOW frequencies far from center
        # With fftshift, DC moves to (H/2,W/2) and the mask correctly selects high frequencies
        pred_fft   = torch.fft.fftshift(torch.fft.fft2(pred.squeeze(1).float()))
        target_fft = torch.fft.fftshift(torch.fft.fft2(target.squeeze(1).float()))

        amp_pred   = torch.abs(pred_fft).unsqueeze(1)
        amp_target = torch.abs(target_fft).unsqueeze(1)
        phase_pred   = torch.angle(pred_fft).unsqueeze(1)
        phase_target = torch.angle(target_fft).unsqueeze(1)

        r_threshold = fourier_config["r_threshold"]
        M_high = high_freq_mask(pred.shape, r_threshold, pred.device)

        hf_amp_component = F.l1_loss(M_high * amp_pred, M_high * amp_target)

        # Bug Fix 3: freq_phase has magnitude ~pi; excluded from the loss
        # kept for log monitoring only, weight forced to 0
        phase_diff = torch.abs(phase_pred - phase_target)
        hf_phase_component = (M_high * phase_diff).mean()

        # hf amplitude loss added onto edge_freq_val
        edge_freq_val = edge_freq_val + hf_final_weight * hf_amp_component


    # ========== Texture-sharpness loss (supplementary, optional) ==========
    # Laplacian retained as additional sharpness supervision
    lap_val = torch.tensor(0.0, device=device)
    if loss_weights["laplacian"] > 0:
        lap_val = safe(laplacian_loss(pred, target) * loss_weights["laplacian"])
    # === New: Edge-aware Directional Gradient Loss ===

    edge_aware_grad_loss = torch.tensor(0.0, device=device)
    if loss_weights["edge_aware_grad"] > 0:
        # Patch: if edge_mask was not passed in, generate it internally!
        current_mask = edge_mask
        if current_mask is None:
             # Use the existing spatial_gradient helper on the target image
            grad_target = spatial_gradient(target)
            # Threshold to extract the edge mask
            current_mask = (torch.sum(torch.abs(grad_target), dim=1, keepdim=True) > 0.05).float()

        loss_h, loss_v = compute_edge_aware_directional_loss(pred, target, current_mask)
        edge_aware_grad_loss = safe((loss_h + loss_v) * loss_weights["edge_aware_grad"])

    # ========== Low-frequency perceptual loss (unchanged) ==========
    cutoff = fourier_config["cutoff"]
    freq_low_val = torch.tensor(0.0, device=device)
    if loss_weights["freq_low"] > 0:
        freq_low_val = safe(stable_fourier_mag_loss(
            pred, target, band="low", cutoff=cutoff
        ) * loss_weights["freq_low"])

    # ========== RGB-guided loss (unchanged) ==========
    rgb_guided_val = torch.tensor(0.0, device=device)
    if rgb is None and hasattr(model, "last_rgb_input"):
        rgb = model.last_rgb_input
    if rgb is not None and stage_name != "stage1":
        rgb_weight = loss_weights["rgb_guided"]
        rgb_guided_val = rgb_guided_edge_loss(pred, target, rgb) * rgb_weight

    # ========== Phase Consistency Loss (optional) ==========
    new_phase_loss_weight = loss_weights["new_phase_consistency"]
    new_phase_loss_val = torch.tensor(0.0, device=device)
    if new_phase_loss_weight > 0:
        new_phase_loss_val = phase_consistency_loss(pred, target) * new_phase_loss_weight

    # ========== Gate regularization ==========
    gate_reg = safe(gate_regularization_loss(model))

    # ========== FMA frequency-diversification loss ==========
    diversity_weight = loss_weights["fma_diversity"]
    fma_div_val = fma_diversity_loss(
        model=model,
        target_gap=0.15,
        weight=diversity_weight,
    )
    # Fix: handle multi-element tensor or scalar safely
    if not torch.isfinite(fma_div_val).all():
        fma_div_val = torch.tensor(0.0, device=device, requires_grad=False)

    # Ensure scalar (take mean if multi-element)
    if fma_div_val.numel() > 1:
        fma_div_val = fma_div_val.mean()

    # ========== Combine the total loss ==========
    total_loss = (
            charb_val + ssim_val +
            local_mean_val + global_mean_val + temp_range_val +
            edge_freq_val +
            lap_val +
            edge_aware_grad_loss +
            freq_low_val +
            rgb_guided_val +
            gate_reg +
            new_phase_loss_val +
            fma_div_val
    )

    # ========== Safety check (final fallback) ==========
    if not torch.isfinite(total_loss):
        print("[WARN] Total loss is NaN, falling back to the basic loss")
        pred_clean = torch.nan_to_num(pred, nan=0.5, posinf=1.0, neginf=0.0)
        total_loss = safe(charbonnier_loss(pred_clean, target) * loss_weights["l1"])

    # ========== Cross-modal consistency (unchanged) ==========
    consistency_val = torch.tensor(0.0, device=device)
    # cross_modality_consistency is disabled:
    # forcing thermal pixel values to align with RGB luminance is physically unsound
    # hot dark objects are bright in thermal but dark in RGB; the loss would penalize correct physics
    #if stage_name != "stage1" and rgb is not None:
        #try:
            #consistency_val = cross_modality_consistency(rgb, pred, weight=0.03)
            #total_loss = total_loss + consistency_val
        #except Exception as e:
            #print(f"[WARN] consistency loss skipped: {e}")

    # ========== Build the log ==========
    loss_log = {
        "total": float(total_loss.detach().cpu()),
        # Basic reconstruction
        "charb": float(charb_val.detach().cpu()),
        "l1": float(charb_val.detach().cpu()),  # legacy log compatibility
        "ssim": float(ssim_val.detach().cpu()),
        # Temperature consistency
        "local_mean": float(local_mean_val.detach().cpu()),
        "global_mean": float(global_mean_val.detach().cpu()),
        "temp_range": float(temp_range_val.detach().cpu()),
        # Research-grade deblurring losses (new)
        "edge_freq": float(edge_freq_val.detach().cpu()),
        "grad": float(grad_component.detach().cpu()),
        "freq_high": float((hf_final_weight * hf_amp_component).detach().cpu()), # <-- log the weighted value
        "high_freq_weight": float(hf_final_weight), # <-- key renamed to what logger.py expects

        "freq_phase": float(hf_phase_component.detach().cpu()),
        # === New log entries ===
        "new_phase_consistency": float(new_phase_loss_val.detach().cpu()),
        # Supplementary texture loss
        "laplacian": float(lap_val.detach().cpu()),
        # Frequency-domain (low-frequency) term
        "freq_low": float(freq_low_val.detach().cpu()),
        "fmag": float((freq_low_val + hf_final_weight * hf_amp_component).detach().cpu()),
        "fphase": float(hf_phase_component.detach().cpu()),  # updated fphase
        # RGB guidance
        "rgb_guided": float(rgb_guided_val.detach().cpu()),
        # Misc
        "consistency": float(consistency_val.detach().cpu()),
        "perceptual": 0.0,  # explicitly marked unused
        "gate_reg": float(gate_reg.detach().cpu()),
        "edge_aware_grad": float(edge_aware_grad_loss.detach().cpu()),
        "fma_diversity": float(fma_div_val.detach().cpu()),
    }

    # FMA mode statistics
    n_fma = getattr(model, "num_fma_stages", 0)
    loss_log["fma_mode"] = ["NONE", "SINGLE", "DOUBLE", "TRIPLE"][min(n_fma, 3)]

    # FMA cutoff monitoring (verifies that the frequency division of labor works)
    cutoffs = get_fma_cutoffs(model)
    for i, c in enumerate(cutoffs):
        loss_log[f"fma_cutoff_{i}"] = c
    if len(cutoffs) >= 2:
        loss_log["fma_cutoff_gap"] = abs(cutoffs[-1] - cutoffs[0])

    # FMA output statistics
    if hasattr(model, "last_fma1") and model.last_fma1 is not None:
        loss_log["fma1"] = float(model.last_fma1.abs().mean().detach().cpu())
    else:
        loss_log["fma1"] = 0.0
    if hasattr(model, "last_fma2") and model.last_fma2 is not None:
        loss_log["fma2"] = float(model.last_fma2.abs().mean().detach().cpu())
    else:
        loss_log["fma2"] = 0.0

    return total_loss, loss_log
