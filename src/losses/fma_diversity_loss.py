# src/losses/fma_diversity_loss.py
# -*- coding: utf-8 -*-
"""
FMA frequency-diversity loss.

Penalises cutoff parameters of stacked FMA blocks that are too close, so that each
block specialises in a different frequency band.

  - Penalise adjacent cutoffs whose gap is smaller than target_gap
  - Hinge form: loss = max(0, target_gap - actual_gap)
  - Gradient only when the gap is too small; no constraint otherwise
"""

import torch
import torch.nn as nn


def fma_diversity_loss(
    model: nn.Module,
    target_gap: float = 0.15,
    weight: float = 0.05,
) -> torch.Tensor:
    """
    Compute the FMA frequency-diversity loss.

    Args:
        model: model containing fma_blocks
        target_gap: minimum target gap between adjacent cutoffs (default 0.15)
                    two blocks:   [0.20, 0.35+]
                    three blocks: [0.20, 0.35, 0.50+]
        weight: loss weight

    Returns:
        diversity_loss: scalar tensor with grad_fn (through the cutoff_raw parameters)
    """
    if not hasattr(model, 'fma_blocks') or len(model.fma_blocks) < 2:
        # No diversity constraint needed with one or zero FMAs
        return torch.tensor(0.0, requires_grad=False)

    # Collect all FMAs' current cutoff values
    cutoffs = []
    for block in model.fma_blocks:
        if hasattr(block, '_safe_cutoff'):
            cutoffs.append(block._safe_cutoff())
        elif hasattr(block, 'cutoff_raw'):
            # Computed directly from cutoff_raw, preserving grad_fn
            cutoffs.append(0.15 + 0.45 * torch.sigmoid(block.cutoff_raw))

    if len(cutoffs) < 2:
        return torch.tensor(0.0, requires_grad=False)

    # Sorting cutoffs (torch.sort keeps grad; Python sorted breaks it)
    # Adjacent differences taken in declared order without sorting (initialization already orders low-to-high)
    total_loss = torch.tensor(0.0, device=cutoffs[0].device)
    n_pairs = 0

    for i in range(len(cutoffs) - 1):
        # Gap between adjacent FMAs
        actual_gap = torch.abs(cutoffs[i + 1] - cutoffs[i])
        # Hinge loss: penalize only when the gap is below target_gap
        pair_loss = torch.clamp(target_gap - actual_gap, min=0.0)
        total_loss = total_loss + pair_loss
        n_pairs += 1

    # Normalization (divide by the count so 2-FMA and 3-FMA weights match)
    diversity_loss = (total_loss / n_pairs) * weight
    return diversity_loss


def get_fma_cutoffs(model: nn.Module) -> list:
    """
    Return the current cutoff values of all FMA blocks (for monitoring and logging).

    Returns:
        list of float
    """
    if not hasattr(model, 'fma_blocks'):
        return []

    cutoffs = []
    for block in model.fma_blocks:
        if hasattr(block, '_safe_cutoff'):
            cutoffs.append(float(block._safe_cutoff().detach().cpu().mean()))
        elif hasattr(block, 'cutoff_raw'):
            val = 0.15 + 0.45 * torch.sigmoid(block.cutoff_raw)
            cutoffs.append(float(val.detach().cpu()))
    return cutoffs
