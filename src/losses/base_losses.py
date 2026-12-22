# src/losses/base_losses.py
# -*- coding: utf-8 -*-
"""
Basic reconstruction losses.

1. Charbonnier loss (smooth L1 variant, robust to outliers)
2. SSIM loss with a Gaussian window
3. Multi-scale reconstruction loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CharbonnierLoss(nn.Module):
    """
    Charbonnier loss (smooth L1 variant).

    L_charb = sqrt((pred - target)^2 + eps^2)

    - Smoother than L1 (differentiable at zero)
    - More robust to outliers
    - More stable training
    """
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = pred - target
        loss = torch.sqrt(diff ** 2 + self.eps ** 2)
        return loss.mean()


class SSIMLoss(nn.Module):
    """
    SSIM loss (structural similarity).

    - Gaussian window instead of a mean window
    - Numerically stable computation
    """
    def __init__(self, window_size: int = 11, sigma: float = 1.5):
        super().__init__()
        self.window_size = window_size
        self.sigma = sigma
        self.C1 = 0.01 ** 2
        self.C2 = 0.03 ** 2

        # Build the Gaussian window
        gauss = torch.tensor([
            torch.exp(torch.tensor(-(x - window_size // 2) ** 2 / (2 * sigma ** 2)))
            for x in range(window_size)
        ])
        gauss = gauss / gauss.sum()
        window = gauss.unsqueeze(1) * gauss.unsqueeze(0)
        self.register_buffer('window', window.unsqueeze(0).unsqueeze(0))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = torch.clamp(pred, 0, 1)
        target = torch.clamp(target, 0, 1)

        # Ensure the window is on the right device and dtype
        window = self.window.to(pred.device).to(pred.dtype)

        # Compute local statistics
        mu1 = F.conv2d(pred, window, padding=self.window_size // 2)
        mu2 = F.conv2d(target, window, padding=self.window_size // 2)

        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(pred ** 2, window, padding=self.window_size // 2) - mu1_sq
        sigma2_sq = F.conv2d(target ** 2, window, padding=self.window_size // 2) - mu2_sq
        sigma12 = F.conv2d(pred * target, window, padding=self.window_size // 2) - mu1_mu2

        # SSIM
        ssim_n = (2 * mu1_mu2 + self.C1) * (2 * sigma12 + self.C2)
        ssim_d = (mu1_sq + mu2_sq + self.C1) * (sigma1_sq + sigma2_sq + self.C2)

        ssim_map = ssim_n / (ssim_d + 1e-8)

        return 1.0 - ssim_map.mean()


class MultiScaleLoss(nn.Module):
    """
    Multi-scale reconstruction loss.

    Computes the loss at several scales to recover detail at different frequencies.
    """
    def __init__(self, scales: list = [1, 2, 4], loss_type: str = 'charbonnier'):
        super().__init__()
        self.scales = scales

        if loss_type == 'charbonnier':
            self.loss_fn = CharbonnierLoss()
        else:
            self.loss_fn = nn.L1Loss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

        for scale in self.scales:
            if scale > 1:
                pred_scaled = F.avg_pool2d(pred, scale)
                target_scaled = F.avg_pool2d(target, scale)
            else:
                pred_scaled = pred
                target_scaled = target

            loss = loss + self.loss_fn(pred_scaled, target_scaled) / scale

        return loss / len(self.scales)


# ============================================================
# Quick-use functions (legacy-compatible interfaces)
# ============================================================

def l1_loss(pred: torch.Tensor, target: torch.Tensor, weight: float = 1.0) -> torch.Tensor:
    """L1 loss (legacy-compatible)"""
    return F.l1_loss(pred, target) * weight


def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Charbonnier loss (functional interface)"""
    diff = pred - target
    return torch.sqrt(diff ** 2 + eps ** 2).mean()


def stable_ssim_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Stable SSIM loss (legacy interface).
    """
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    pred = torch.clamp(pred, 0, 1)
    target = torch.clamp(target, 0, 1)

    mu_x = F.avg_pool2d(pred, 3, 1, 1)
    mu_y = F.avg_pool2d(target, 3, 1, 1)

    sigma_x = F.avg_pool2d(pred ** 2, 3, 1, 1) - mu_x ** 2
    sigma_y = F.avg_pool2d(target ** 2, 3, 1, 1) - mu_y ** 2
    sigma_xy = F.avg_pool2d(pred * target, 3, 1, 1) - mu_x * mu_y

    ssim_n = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
    ssim_d = (mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2)

    ssim_val = ssim_n / (ssim_d + 1e-8)

    return torch.clamp(1.0 - ssim_val.mean(), 0.0, 1.0)


def stable_gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Stable gradient loss (edge preservation).

    L1 difference of Sobel gradients.
    """
    # Sobel kernels
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                           dtype=pred.dtype, device=pred.device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                           dtype=pred.dtype, device=pred.device).view(1, 1, 3, 3)

    # Compute gradients
    pred_gx = F.conv2d(pred, sobel_x, padding=1)
    pred_gy = F.conv2d(pred, sobel_y, padding=1)
    target_gx = F.conv2d(target, sobel_x, padding=1)
    target_gy = F.conv2d(target, sobel_y, padding=1)

    # L1 gradient loss
    loss_x = F.l1_loss(pred_gx, target_gx)
    loss_y = F.l1_loss(pred_gy, target_gy)

    return loss_x + loss_y


def gradient_loss(pred: torch.Tensor, target: torch.Tensor, weight: float = 1.0) -> torch.Tensor:
    """Gradient loss (legacy-compatible interface)"""
    return stable_gradient_loss(pred, target) * weight


# ============================================================
# Test
# ============================================================

if __name__ == '__main__':
    pred = torch.randn(2, 1, 128, 128).sigmoid()
    target = torch.randn(2, 1, 128, 128).sigmoid()

    charb = CharbonnierLoss()
    ssim = SSIMLoss()
    multi = MultiScaleLoss()

    print("Base Losses:")
    print(f"  Charbonnier: {charb(pred, target).item():.6f}")
    print(f"  SSIM: {ssim(pred, target).item():.6f}")
    print(f"  MultiScale: {multi(pred, target).item():.6f}")
