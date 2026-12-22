# src/losses/frequency_losses.py
# -*- coding: utf-8 -*-
"""
Frequency-domain losses.

1. Low- and high-frequency components are constrained separately
2. Low frequencies carry the intensity (temperature) distribution
3. High frequencies carry edges and texture
4. RFFT is used for efficiency
5. An optional phase term constrains edge positions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple


class FrequencyMaskGenerator:
    """Frequency-mask generator (RFFT-based)"""

    @staticmethod
    def get_rfft_freq_grid(H: int, W: int, device: torch.device) -> torch.Tensor:
        """
        Build the RFFT frequency grid.

        RFFT output shape: [H, W//2+1]
        """
        w_rfft = W // 2 + 1

        # Horizontal frequencies: 0 to W//2 (non-negative only)
        fx = torch.arange(w_rfft, device=device, dtype=torch.float32)

        # Vertical frequencies: handle the negative-frequency fold
        fy = torch.arange(H, device=device, dtype=torch.float32)
        fy = torch.where(fy > H // 2, fy - H, fy)

        fy_grid, fx_grid = torch.meshgrid(fy, fx, indexing='ij')

        # Normalized frequencies
        r = torch.sqrt(fx_grid**2 + fy_grid**2) / (max(H, W) // 2)

        return r

    @staticmethod
    def get_low_freq_mask(H: int, W: int, device: torch.device, cutoff: float = 0.15) -> torch.Tensor:
        """Low-frequency mask (DC and low-frequency components)"""
        r = FrequencyMaskGenerator.get_rfft_freq_grid(H, W, device)
        # Soft boundary
        mask = torch.sigmoid((cutoff - r) * 20)
        return mask[None, None, :, :]

    @staticmethod
    def get_high_freq_mask(H: int, W: int, device: torch.device, cutoff: float = 0.15) -> torch.Tensor:
        """High-frequency mask"""
        r = FrequencyMaskGenerator.get_rfft_freq_grid(H, W, device)
        mask = torch.sigmoid((r - cutoff) * 20)
        return mask[None, None, :, :]

    @staticmethod
    def get_mid_freq_mask(H: int, W: int, device: torch.device,
                          low_cutoff: float = 0.08, high_cutoff: float = 0.25) -> torch.Tensor:
        """Mid-frequency mask"""
        r = FrequencyMaskGenerator.get_rfft_freq_grid(H, W, device)
        mask_low = torch.sigmoid((r - low_cutoff) * 20)
        mask_high = torch.sigmoid((high_cutoff - r) * 20)
        mask = mask_low * mask_high
        return mask[None, None, :, :]


class LowFrequencyLoss(nn.Module):
    """
    Low-frequency loss (intensity consistency).

    The low-frequency band contains the DC component (mean intensity) and the
    large-scale intensity distribution, and is matched strictly.
    """
    def __init__(self, cutoff: float = 0.15):
        super().__init__()
        self.cutoff = cutoff

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.cuda.amp.autocast(enabled=False):
            pred = pred.float()
            target = target.float()

            B, C, H, W = pred.shape

            # RFFT
            pred_fft = torch.fft.rfft2(pred, norm='ortho')
            target_fft = torch.fft.rfft2(target, norm='ortho')

            # Magnitude
            pred_mag = torch.abs(pred_fft)
            target_mag = torch.abs(target_fft)

            # Low-frequency mask
            low_mask = FrequencyMaskGenerator.get_low_freq_mask(
                H, W, pred.device, self.cutoff
            )

            # Low-frequency magnitude loss
            loss = F.l1_loss(pred_mag * low_mask, target_mag * low_mask)

            return loss


class HighFrequencyLoss(nn.Module):
    """
    High-frequency loss (texture sharpness).

    The high-frequency band contains edges, texture detail and noise, and is
    constrained moderately.
    """
    def __init__(self, cutoff: float = 0.15):
        super().__init__()
        self.cutoff = cutoff

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.cuda.amp.autocast(enabled=False):
            pred = pred.float()
            target = target.float()

            B, C, H, W = pred.shape

            # RFFT
            pred_fft = torch.fft.rfft2(pred, norm='ortho')
            target_fft = torch.fft.rfft2(target, norm='ortho')

            # Magnitude
            pred_mag = torch.abs(pred_fft)
            target_mag = torch.abs(target_fft)

            # High-frequency mask
            high_mask = FrequencyMaskGenerator.get_high_freq_mask(
                H, W, pred.device, self.cutoff
            )

            # High-frequency magnitude loss
            loss = F.l1_loss(pred_mag * high_mask, target_mag * high_mask)

            return loss


class FrequencyPhaseLoss(nn.Module):
    """
    Frequency-domain phase loss.

    Phase determines edge positions; it is constrained in the high-frequency band.
    """
    def __init__(self, cutoff: float = 0.15, temperature: float = 2.0):
        super().__init__()
        self.cutoff = cutoff
        self.temperature = temperature

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.cuda.amp.autocast(enabled=False):
            pred = pred.float()
            target = target.float()

            B, C, H, W = pred.shape

            # RFFT
            pred_fft = torch.fft.rfft2(pred, norm='ortho')
            target_fft = torch.fft.rfft2(target, norm='ortho')

            # Phase
            pred_phase = torch.angle(pred_fft)
            target_phase = torch.angle(target_fft)

            # Phase difference (period-safe computation)
            dphi = torch.atan2(
                torch.sin(pred_phase - target_phase),
                torch.cos(pred_phase - target_phase)
            )

            # High-frequency mask (phase constrained only in the high-frequency region)
            high_mask = FrequencyMaskGenerator.get_high_freq_mask(
                H, W, pred.device, self.cutoff
            )

            # Phase loss: 1 - cos(dphi / T)
            T = max(self.temperature, 1e-6)
            loss = ((1.0 - torch.cos(dphi / T)) * high_mask).mean()

            return torch.clamp(loss, 0.0, 10.0)


class MidFrequencyLoss(nn.Module):
    """
    Mid-frequency loss.

    The mid-frequency band carries important structural information.
    """
    def __init__(self, low_cutoff: float = 0.08, high_cutoff: float = 0.25):
        super().__init__()
        self.low_cutoff = low_cutoff
        self.high_cutoff = high_cutoff

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.cuda.amp.autocast(enabled=False):
            pred = pred.float()
            target = target.float()

            B, C, H, W = pred.shape

            # RFFT
            pred_fft = torch.fft.rfft2(pred, norm='ortho')
            target_fft = torch.fft.rfft2(target, norm='ortho')

            # Magnitude
            pred_mag = torch.abs(pred_fft)
            target_mag = torch.abs(target_fft)

            # Mid-frequency mask
            mid_mask = FrequencyMaskGenerator.get_mid_freq_mask(
                H, W, pred.device, self.low_cutoff, self.high_cutoff
            )

            # Mid-frequency magnitude loss
            loss = F.l1_loss(pred_mag * mid_mask, target_mag * mid_mask)

            return loss


class FrequencyAwareLoss(nn.Module):
    """
    Combined frequency-domain loss.

    Separate low-frequency, high-frequency and phase terms with their own weights.
    """
    def __init__(
        self,
        low_freq_weight: float = 1.5,    # high weight for low frequencies (temperature accuracy)
        high_freq_weight: float = 1.0,   # moderate high-frequency weight
        phase_weight: float = 0.5,       # phase weight
        mid_freq_weight: float = 0.5,    # mid-frequency weight
        cutoff: float = 0.15,
    ):
        super().__init__()

        self.weights = {
            'freq_low': low_freq_weight,
            'freq_high': high_freq_weight,
            'freq_phase': phase_weight,
            'freq_mid': mid_freq_weight,
        }

        self.low_freq = LowFrequencyLoss(cutoff)
        self.high_freq = HighFrequencyLoss(cutoff)
        self.phase = FrequencyPhaseLoss(cutoff)
        self.mid_freq = MidFrequencyLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        losses = {}

        losses['freq_low'] = self.low_freq(pred, target)
        losses['freq_high'] = self.high_freq(pred, target)
        losses['freq_phase'] = self.phase(pred, target)
        losses['freq_mid'] = self.mid_freq(pred, target)

        total = sum(self.weights[k] * v for k, v in losses.items())
        loss_dict = {k: v.item() for k, v in losses.items()}

        return total, loss_dict


# ============================================================
# Quick-use functions (legacy-compatible interfaces)
# ============================================================

def stable_fourier_mag_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    band: str = "high",
    cutoff: float = 0.25
) -> torch.Tensor:
    """
    Stable Fourier magnitude loss (legacy interface, uses RFFT internally).
    """
    with torch.cuda.amp.autocast(enabled=False):
        pred = pred.float().clamp(0, 1)
        gt = gt.float().clamp(0, 1)

        B, C, H, W = pred.shape

        # RFFT
        pred_fft = torch.fft.rfft2(pred, norm='ortho')
        gt_fft = torch.fft.rfft2(gt, norm='ortho')

        pred_mag = torch.abs(pred_fft)
        gt_mag = torch.abs(gt_fft)

        diff = torch.abs(pred_mag - gt_mag)

        # Frequency mask
        if band == "high":
            mask = FrequencyMaskGenerator.get_high_freq_mask(H, W, pred.device, cutoff)
        elif band == "low":
            mask = FrequencyMaskGenerator.get_low_freq_mask(H, W, pred.device, cutoff)
        else:
            mask = torch.ones_like(diff)

        loss = (diff * mask).mean()

        if torch.isfinite(loss):
            return loss
        else:
            return torch.tensor(0.0, device=pred.device)


def stable_fourier_phase_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    temperature: float = 2.0,
    band: str = "high",
    cutoff: float = 0.25
) -> torch.Tensor:
    """
    Stable Fourier phase loss (legacy interface, uses RFFT internally).
    """
    with torch.cuda.amp.autocast(enabled=False):
        pred = pred.float().clamp(0, 1)
        gt = gt.float().clamp(0, 1)

        B, C, H, W = pred.shape

        # RFFT
        pred_fft = torch.fft.rfft2(pred, norm='ortho')
        gt_fft = torch.fft.rfft2(gt, norm='ortho')

        pred_phase = torch.angle(pred_fft)
        gt_phase = torch.angle(gt_fft)

        # Phase difference
        dphi = torch.atan2(
            torch.sin(pred_phase - gt_phase),
            torch.cos(pred_phase - gt_phase)
        )

        # Frequency mask
        if band == "high":
            mask = FrequencyMaskGenerator.get_high_freq_mask(H, W, pred.device, cutoff)
        else:
            mask = torch.ones_like(dphi)

        T = max(temperature, 1e-6)
        loss = ((1.0 - torch.cos(dphi / T)) * mask).mean()

        if torch.isfinite(loss):
            return torch.clamp(loss, 0.0, 10.0)
        else:
            return torch.tensor(0.0, device=pred.device)


# ============================================================
# Test
# ============================================================

if __name__ == '__main__':
    pred = torch.randn(2, 1, 128, 128).sigmoid().cuda()
    target = torch.randn(2, 1, 128, 128).sigmoid().cuda()

    loss_fn = FrequencyAwareLoss().cuda()
    total, details = loss_fn(pred, target)

    print("Frequency Aware Loss:")
    print(f"  Total: {total.item():.6f}")
    for k, v in details.items():
        print(f"  {k}: {v:.6f}")

    # Test the compatible interface
    mag_loss = stable_fourier_mag_loss(pred, target)
    phase_loss = stable_fourier_phase_loss(pred, target)
    print(f"\nCompatible API:")
    print(f"  Mag Loss: {mag_loss.item():.6f}")
    print(f"  Phase Loss: {phase_loss.item():.6f}")
