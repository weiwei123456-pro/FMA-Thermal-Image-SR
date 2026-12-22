# eval_align.py
# -*- coding: utf-8 -*-
"""
Shared intensity alignment for cross-domain evaluation.
================================================================
All methods use this single function for the affine-aligned evaluation on LLVIP and
M3FD, so the alignment is identical across methods.

Method: global least-squares intensity alignment. A scalar gain a and offset b are
solved in closed form so that a*SR + b is closest to the ground truth in the
least-squares sense.
  - no tunable parameters; reproducible on any dataset
  - only two scalars, so the ground-truth distribution is not copied and structure is
    unchanged
  - standard scale/affine-invariant evaluation, used to separate sensor-level radiometric
    differences between datasets (e.g. KAIST vs LLVIP) from reconstruction error

Unlike histogram matching (which copies the full ground-truth histogram and is therefore
test-time ground-truth leakage), this alignment uses only two scalars. Because a and b
are fitted to the ground truth, it is an evaluation-only oracle diagnostic: apply it
identically to all methods and also report unaligned results.
"""

import torch


def affine_align(sr, hr):
    """Affine-invariant alignment: returns clamp(a*sr+b, 0, 1) with a, b from the closed-form least-squares fit.

    sr, hr: [1,1,H,W] tensors (or tensors that squeeze to 2D) with values in [0,1].
    Returns the aligned tensor with the same shape as sr.
    """
    s = sr.squeeze().flatten()
    h = hr.squeeze().flatten().to(s.device)
    s_mean, h_mean = s.mean(), h.mean()
    var_s = ((s - s_mean) ** 2).sum()
    if var_s < 1e-8:               # SR is nearly constant and cannot be aligned; return it unchanged
        return sr
    a = ((s - s_mean) * (h - h_mean)).sum() / (var_s + 1e-8)
    b = h_mean - a * s_mean
    return torch.clamp(a * sr + b, 0.0, 1.0)
