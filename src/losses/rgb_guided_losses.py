# src/losses/rgb_guided_losses.py
# -*- coding: utf-8 -*-
"""
RGB-guided losses.

The RGB image supplies edge locations only; edge magnitudes come from the thermal
target. Where the RGB image has strong edges, the thermal reconstruction is required
to match the thermal target more closely.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple


class RGBEdgeExtractor(nn.Module):
    """
    RGB edge extractor.

    Extracts an edge-weight map from the RGB image.
    """

    def __init__(self):
        super().__init__()

        # Sobel operators
        sobel_x = torch.tensor([[-1, 0, 1],
                                [-2, 0, 2],
                                [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1],
                                [0, 0, 0],
                                [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)

        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        """
        Extract the RGB edge-weight map.

        Args:
            rgb: RGB image [B, 3, H, W]
        Returns:
            edge_weight: edge-weight map [B, 1, H, W] in [0, 1]
        """
        # RGB to grayscale
        gray = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]

        # Compute gradients
        gx = F.conv2d(gray, self.sobel_x, padding=1)
        gy = F.conv2d(gray, self.sobel_y, padding=1)

        # Edge magnitude
        edge = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)

        # Normalize to [0, 1]
        edge_min = edge.min(dim=-1, keepdim=True)[0].min(dim=-2, keepdim=True)[0]
        edge_max = edge.max(dim=-1, keepdim=True)[0].max(dim=-2, keepdim=True)[0]
        edge_weight = (edge - edge_min) / (edge_max - edge_min + 1e-8)

        return edge_weight


class RGBGuidedEdgeLoss(nn.Module):
    """
    RGB-guided edge loss.

    Requires closer edge matching where the RGB edges are strong. Only edge locations
    are taken from the RGB image, never its values.
    """

    def __init__(self, edge_threshold: float = 0.3):
        super().__init__()
        self.edge_threshold = edge_threshold
        self.edge_extractor = RGBEdgeExtractor()

        # Sobel operators
        sobel_x = torch.tensor([[-1, 0, 1],
                                [-2, 0, 2],
                                [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1, -2, -1],
                                [0, 0, 0],
                                [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)

        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def forward(self, pred, target, rgb):
        edge_weight = self.edge_extractor(rgb)  # [B,1,H,W]

        pred_gx = F.conv2d(pred, self.sobel_x, padding=1)
        pred_gy = F.conv2d(pred, self.sobel_y, padding=1)
        target_gx = F.conv2d(target, self.sobel_x, padding=1)
        target_gy = F.conv2d(target, self.sobel_y, padding=1)

        pred_edge_mag = torch.sqrt(pred_gx ** 2 + pred_gy ** 2 + 1e-8)
        target_edge_mag = torch.sqrt(target_gx ** 2 + target_gy ** 2 + 1e-8)

        # -- Two-sided absolute-difference loss (safe version) --
        # relu removed in favor of a two-sided penalty on both under- and over-sharpening
        # normalized by the image-level mean, avoiding per-pixel division by target_mag exploding in flat regions
        abs_diff = torch.abs(pred_edge_mag - target_edge_mag)
        norm_factor = target_edge_mag.mean(dim=(-2, -1), keepdim=True) + 1e-6
        normalized_diff = abs_diff / norm_factor

        # RGB edge-region weight: 0.5 -> 2.5; flat regions get low weight and are not penalized unfairly
        weight = 0.5 + edge_weight * 2.0

        loss = (normalized_diff * weight).mean()
        return loss


class RGBStructureGuideLoss(nn.Module):
    """
    RGB structure-guided loss.

    Uses the RGB structure to weight the structural reconstruction of the thermal image.
    """

    def __init__(self):
        super().__init__()
        self.edge_extractor = RGBEdgeExtractor()

    def forward(self, pred: torch.Tensor, target: torch.Tensor, rgb: torch.Tensor) -> torch.Tensor:
        """
        Require pred and target to be closer in regions with strong RGB edges.
        """
        # RGB edge weights
        edge_weight = self.edge_extractor(rgb)

        # Strengthen the pixel-level constraint at edges
        weighted_diff = torch.abs(pred - target) * (1.0 + edge_weight * 3.0)

        return weighted_diff.mean()


class CrossModalityConsistencyLoss(nn.Module):
    """
    Cross-modal consistency loss.

    Encourages structural consistency with the RGB image without requiring equal values.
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

    def forward(self, pred: torch.Tensor, rgb: torch.Tensor) -> torch.Tensor:
        """
        Where the RGB image has an edge, the thermal image should also have one.
        """
        # RGB grayscale
        rgb_gray = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]

        # RGB edges
        rgb_gx = F.conv2d(rgb_gray, self.sobel_x, padding=1)
        rgb_gy = F.conv2d(rgb_gray, self.sobel_y, padding=1)
        rgb_edge = torch.sqrt(rgb_gx ** 2 + rgb_gy ** 2 + 1e-8)

        # Thermal edges
        pred_gx = F.conv2d(pred, self.sobel_x, padding=1)
        pred_gy = F.conv2d(pred, self.sobel_y, padding=1)
        pred_edge = torch.sqrt(pred_gx ** 2 + pred_gy ** 2 + 1e-8)

        # Normalize
        rgb_edge_norm = rgb_edge / (rgb_edge.amax(dim=(-2, -1), keepdim=True) + 1e-8)
        pred_edge_norm = pred_edge / (pred_edge.amax(dim=(-2, -1), keepdim=True) + 1e-8)

        # Compare only where RGB edges are salient
        mask = (rgb_edge_norm > rgb_edge_norm.mean()).float()

        # Loss: edge structural consistency (direction agreement, magnitude not required)
        loss = (torch.abs(rgb_edge_norm - pred_edge_norm) * mask).mean()

        return loss


class RGBGuidedLoss(nn.Module):
    """
    Combined RGB-guided loss.
    """

    def __init__(
            self,
            edge_weight: float = 1.0,
            structure_weight: float = 0.5,
            consistency_weight: float = 0.3,
    ):
        super().__init__()

        self.weights = {
            'rgb_edge': edge_weight,
            'rgb_structure': structure_weight,
            'rgb_consistency': consistency_weight,
        }

        self.edge_loss = RGBGuidedEdgeLoss()
        self.structure_loss = RGBStructureGuideLoss()
        self.consistency_loss = CrossModalityConsistencyLoss()

    def forward(
            self,
            pred: torch.Tensor,
            target: torch.Tensor,
            rgb: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        losses = {}

        losses['rgb_edge'] = self.edge_loss(pred, target, rgb)
        losses['rgb_structure'] = self.structure_loss(pred, target, rgb)
        losses['rgb_consistency'] = self.consistency_loss(pred, rgb)

        total = sum(self.weights[k] * v for k, v in losses.items())
        loss_dict = {k: v.item() for k, v in losses.items()}

        return total, loss_dict


# ============================================================
# Quick-use functions (legacy-compatible interfaces)
# ============================================================

def cross_modality_consistency(rgb: torch.Tensor, pred_th: torch.Tensor, weight: float = 0.05) -> torch.Tensor:
    """
    Cross-modal consistency loss (legacy interface).
    """
    with torch.autocast("cuda", enabled=False):
        rgb = rgb.float()
        pred_th = pred_th.float()

        # RGB grayscale
        rgb_y = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]

        # Normalize
        pred_norm = (pred_th - pred_th.min()) / (pred_th.max() - pred_th.min() + 1e-6)
        rgb_norm = (rgb_y - rgb_y.min()) / (rgb_y.max() - rgb_y.min() + 1e-6)

        loss = F.l1_loss(pred_norm, rgb_norm)

    return loss.to(pred_th.dtype) * weight


def rgb_guided_edge_loss(pred: torch.Tensor, target: torch.Tensor, rgb: torch.Tensor) -> torch.Tensor:
    """
    RGB-guided edge loss (functional interface).
    """
    loss_fn = RGBGuidedEdgeLoss()
    # Make sure the buffer is on the right device
    loss_fn = loss_fn.to(pred.device)
    return loss_fn(pred, target, rgb)


# ============================================================
# Test
# ============================================================

if __name__ == '__main__':
    pred = torch.randn(2, 1, 128, 128).sigmoid().cuda()
    target = torch.randn(2, 1, 128, 128).sigmoid().cuda()
    rgb = torch.randn(2, 3, 128, 128).sigmoid().cuda()

    loss_fn = RGBGuidedLoss().cuda()
    total, details = loss_fn(pred, target, rgb)

    print("RGB Guided Loss:")
    print(f"  Total: {total.item():.6f}")
    for k, v in details.items():
        print(f"  {k}: {v:.6f}")