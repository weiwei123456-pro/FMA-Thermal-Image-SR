# src/losses/texture_losses.py
# -*- coding: utf-8 -*-
"""
Texture-sharpness losses.

Recover edges and high-frequency detail present in the target:
- gradient loss: first derivative (edges)
- Laplacian loss: second derivative (fine detail and texture)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple


class GradientLoss(nn.Module):
    """
    Gradient loss.

    Matches Sobel gradient magnitudes; supports multi-scale gradients.
    """

    def __init__(self, multi_scale: bool = False):
        super().__init__()
        self.multi_scale = multi_scale

        # Sobel operators
        sobel_x = torch.tensor([[-1, 0, 1],
                                [-2, 0, 2],
                                [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1],
                                [0, 0, 0],
                                [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)

        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def compute_gradient(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute gradients in x and y"""
        gx = F.conv2d(x, self.sobel_x, padding=1)
        gy = F.conv2d(x, self.sobel_y, padding=1)
        return gx, gy

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: predicted thermal image [B, 1, H, W]
            target: target thermal image [B, 1, H, W]
        """
        pred = torch.clamp(pred, 0, 1)
        target = torch.clamp(target, 0, 1)

        pred_gx, pred_gy = self.compute_gradient(pred)
        target_gx, target_gy = self.compute_gradient(target)

        loss = F.l1_loss(pred_gx, target_gx) + F.l1_loss(pred_gy, target_gy)

        # Multi-scale (optional)
        if self.multi_scale:
            for scale in [2, 4]:
                pred_down = F.avg_pool2d(pred, scale)
                target_down = F.avg_pool2d(target, scale)

                pred_gx, pred_gy = self.compute_gradient(pred_down)
                target_gx, target_gy = self.compute_gradient(target_down)

                loss = loss + (F.l1_loss(pred_gx, target_gx) + F.l1_loss(pred_gy, target_gy)) / scale

        return loss


class LaplacianLoss(nn.Module):
    """
    Laplacian loss.

    Uses the Laplacian operator (second derivative), which is more sensitive to fine
    detail than the gradient loss.
    """

    def __init__(self):
        super().__init__()

        # Laplacian operator
        laplacian = torch.tensor([[0, -1, 0],
                                  [-1, 4, -1],
                                  [0, -1, 0]], dtype=torch.float32).view(1, 1, 3, 3)

        self.register_buffer('laplacian', laplacian)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = torch.clamp(pred, 0, 1)
        target = torch.clamp(target, 0, 1)

        pred_lap = F.conv2d(pred, self.laplacian, padding=1)
        target_lap = F.conv2d(target, self.laplacian, padding=1)

        return F.l1_loss(pred_lap, target_lap)


class GradientMagnitudeLoss(nn.Module):
    """
    Gradient-magnitude loss.

    Constrains the gradient magnitude (edge strength) rather than its direction.
    """

    def __init__(self):
        super().__init__()

        sobel_x = torch.tensor([[-1, 0, 1],
                                [-2, 0, 2],
                                [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1],
                                [0, 0, 0],
                                [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)

        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = torch.clamp(pred, 0, 1)
        target = torch.clamp(target, 0, 1)

        pred_gx = F.conv2d(pred, self.sobel_x, padding=1)
        pred_gy = F.conv2d(pred, self.sobel_y, padding=1)
        pred_mag = torch.sqrt(pred_gx ** 2 + pred_gy ** 2 + 1e-8)

        target_gx = F.conv2d(target, self.sobel_x, padding=1)
        target_gy = F.conv2d(target, self.sobel_y, padding=1)
        target_mag = torch.sqrt(target_gx ** 2 + target_gy ** 2 + 1e-8)

        return F.l1_loss(pred_mag, target_mag)


class TextureClarityLoss(nn.Module):
    """
    Combined texture-sharpness loss (gradient and Laplacian terms).
    """

    def __init__(
            self,
            gradient_weight: float = 1.0,
            laplacian_weight: float = 0.5,
            magnitude_weight: float = 0.5,
            multi_scale: bool = False,
    ):
        super().__init__()

        self.weights = {
            'gradient': gradient_weight,
            'laplacian': laplacian_weight,
            'magnitude': magnitude_weight,
        }

        self.gradient = GradientLoss(multi_scale=multi_scale)
        self.laplacian = LaplacianLoss()
        self.magnitude = GradientMagnitudeLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        losses = {}

        losses['gradient'] = self.gradient(pred, target)
        losses['laplacian'] = self.laplacian(pred, target)
        losses['magnitude'] = self.magnitude(pred, target)

        total = sum(self.weights[k] * v for k, v in losses.items())
        loss_dict = {k: v.item() for k, v in losses.items()}

        return total, loss_dict


# ============================================================
# Quick-use functions (legacy-compatible)
# ============================================================

def stable_gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Stable gradient loss (functional interface, legacy-compatible)"""
    pred = torch.clamp(pred, 0, 1)
    target = torch.clamp(target, 0, 1)

    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                           dtype=pred.dtype, device=pred.device).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                           dtype=pred.dtype, device=pred.device).view(1, 1, 3, 3)

    pred_gx = F.conv2d(pred, sobel_x, padding=1)
    pred_gy = F.conv2d(pred, sobel_y, padding=1)
    target_gx = F.conv2d(target, sobel_x, padding=1)
    target_gy = F.conv2d(target, sobel_y, padding=1)

    loss = torch.mean(torch.abs(pred_gx - target_gx) + torch.abs(pred_gy - target_gy))

    return torch.clamp(loss, 0, 10.0)


def laplacian_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Laplacian loss (functional interface)"""
    pred = torch.clamp(pred, 0, 1)
    target = torch.clamp(target, 0, 1)

    laplacian = torch.tensor([[0, -1, 0], [-1, 4, -1], [0, -1, 0]],
                             dtype=pred.dtype, device=pred.device).view(1, 1, 3, 3)

    pred_lap = F.conv2d(pred, laplacian, padding=1)
    target_lap = F.conv2d(target, laplacian, padding=1)

    return F.l1_loss(pred_lap, target_lap)


# ============================================================
# Test
# ============================================================

if __name__ == '__main__':
    pred = torch.randn(2, 1, 128, 128).sigmoid()
    target = torch.randn(2, 1, 128, 128).sigmoid()

    loss_fn = TextureClarityLoss()
    total, details = loss_fn(pred, target)

    print("Texture Clarity Loss:")
    print(f"  Total: {total.item():.6f}")
    for k, v in details.items():
        print(f"  {k}: {v:.6f}")