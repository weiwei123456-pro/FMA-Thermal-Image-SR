# src/losses/temperature_losses.py
# -*- coding: utf-8 -*-
"""
Temperature-consistency losses.

Thermal images encode a physical quantity, so super-resolution should not change it.
Three constraints:
- local mean: mean intensity of local regions is preserved
- global mean: mean intensity of the whole image is preserved
- range: maximum and minimum intensity are preserved
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple


class LocalMeanLoss(nn.Module):
    """
    Local-mean preservation loss.

    Splits the image into multi-scale patches and preserves the mean of each patch,
    so that super-resolution neither creates nor removes thermal energy locally.
    """
    def __init__(self, patch_sizes=[8, 16, 32]):
        super().__init__()
        self.patch_sizes = patch_sizes

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: predicted thermal image [B, 1, H, W]
            target: target thermal image [B, 1, H, W]
        Returns:
            loss: local-mean loss
        """
        loss = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

        for ps in self.patch_sizes:
            # Compute per-patch means
            pred_mean = F.avg_pool2d(pred, ps, stride=ps)
            target_mean = F.avg_pool2d(target, ps, stride=ps)

            # L1 loss
            loss = loss + F.l1_loss(pred_mean, target_mean)

        return loss / len(self.patch_sizes)


class GlobalMeanLoss(nn.Module):
    """
    Global-mean preservation loss.

    Preserves the mean intensity of the whole image.
    """
    def __init__(self):
        super().__init__()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_mean = pred.mean(dim=(-2, -1), keepdim=True)
        target_mean = target.mean(dim=(-2, -1), keepdim=True)
        return F.l1_loss(pred_mean, target_mean)


class TemperatureRangeLoss(nn.Module):
    """
    Intensity-range preservation loss.

    Preserves the predicted intensity range (maximum and minimum), so the dynamic
    range is neither compressed nor expanded.
    """
    def __init__(self):
        super().__init__()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        B = pred.shape[0]

        loss = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)

        for b in range(B):
            # Minimum constraint
            pred_min = pred[b].min()
            target_min = target[b].min()
            loss = loss + F.l1_loss(pred_min, target_min)

            # Maximum constraint
            pred_max = pred[b].max()
            target_max = target[b].max()
            loss = loss + F.l1_loss(pred_max, target_max)

            # Dynamic-range constraint
            pred_range = pred_max - pred_min
            target_range = target_max - target_min
            loss = loss + F.l1_loss(pred_range, target_range)

        return loss / (B * 3)


class EnergyConservationLoss(nn.Module):
    """
    Energy-conservation loss.

    Preserves the total energy (sum of all pixel intensities). Stricter than
    GlobalMeanLoss.
    """
    def __init__(self):
        super().__init__()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Total energy = sum over all pixels
        pred_energy = pred.sum(dim=(-2, -1))
        target_energy = target.sum(dim=(-2, -1))

        # Relative error
        relative_error = (pred_energy - target_energy).abs() / (target_energy.abs() + 1e-8)

        return relative_error.mean()


class TemperatureConsistencyLoss(nn.Module):
    """
    Combined temperature-consistency loss.
    """
    def __init__(
        self,
        local_weight: float = 1.0,
        global_weight: float = 1.0,
        range_weight: float = 0.5,
        energy_weight: float = 0.5,
        patch_sizes: list = [8, 16, 32],
    ):
        super().__init__()

        self.weights = {
            'local_mean': local_weight,
            'global_mean': global_weight,
            'temp_range': range_weight,
            'energy': energy_weight,
        }

        self.local_mean = LocalMeanLoss(patch_sizes)
        self.global_mean = GlobalMeanLoss()
        self.temp_range = TemperatureRangeLoss()
        self.energy = EnergyConservationLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute all temperature-consistency terms.

        Returns:
            total_loss: weighted total loss
            loss_dict: per-term details
        """
        losses = {}

        losses['local_mean'] = self.local_mean(pred, target)
        losses['global_mean'] = self.global_mean(pred, target)
        losses['temp_range'] = self.temp_range(pred, target)
        losses['energy'] = self.energy(pred, target)

        # Weighted sum
        total = sum(self.weights[k] * v for k, v in losses.items())

        # Convert to float for logging
        loss_dict = {k: v.item() for k, v in losses.items()}

        return total, loss_dict


# ============================================================
# Quick-use functions
# ============================================================

def local_mean_loss(pred: torch.Tensor, target: torch.Tensor, patch_sizes=[8, 16, 32]) -> torch.Tensor:
    """Local-mean loss (functional interface)"""
    loss = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
    for ps in patch_sizes:
        pred_mean = F.avg_pool2d(pred, ps, stride=ps)
        target_mean = F.avg_pool2d(target, ps, stride=ps)
        loss = loss + F.l1_loss(pred_mean, target_mean)
    return loss / len(patch_sizes)


def global_mean_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Global-mean loss (functional interface)"""
    pred_mean = pred.mean()
    target_mean = target.mean()
    return F.l1_loss(pred_mean, target_mean)


def temperature_range_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Temperature-range loss (functional interface)"""
    loss = F.l1_loss(pred.min(), target.min())
    loss = loss + F.l1_loss(pred.max(), target.max())
    loss = loss + F.l1_loss(pred.max() - pred.min(), target.max() - target.min())
    return loss / 3


# ============================================================
# Test
# ============================================================

if __name__ == '__main__':
    # Test
    pred = torch.randn(2, 1, 128, 128).sigmoid()
    target = torch.randn(2, 1, 128, 128).sigmoid()

    loss_fn = TemperatureConsistencyLoss()
    total, details = loss_fn(pred, target)

    print("Temperature Consistency Loss:")
    print(f"  Total: {total.item():.6f}")
    for k, v in details.items():
        print(f"  {k}: {v:.6f}")
