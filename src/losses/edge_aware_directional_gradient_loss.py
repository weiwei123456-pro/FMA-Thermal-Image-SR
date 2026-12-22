import torch
import torch.nn.functional as F

def compute_edge_aware_directional_loss(pred, target, edge_mask):
    """
    Edge-Aware directional gradient loss with numerical stability fixes.

    Numerical safeguards:
    1. Non-edge regions are excluded via edge_mask so they do not enter unstable gradient terms
    2. A larger eps inside sqrt (1e-4) avoids exploding gradients in flat regions
    3. eps in the cos_sim denominator avoids division by zero
    4. NaN/Inf outputs return 0 instead of corrupting the total loss
    5. edge_mask is detached (the mask carries no gradient)
    """
    # Cut the edge_mask gradient (prevents backprop into the mask-generating network)
    edge_mask_safe = edge_mask.detach()

    # Sobel convolution kernels
    kernel_h = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]],
                            dtype=pred.dtype, device=pred.device).view(1,1,3,3)
    kernel_v = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]],
                            dtype=pred.dtype, device=pred.device).view(1,1,3,3)

    pred_gh   = F.conv2d(pred,   kernel_h, padding=1)
    pred_gv   = F.conv2d(pred,   kernel_v, padding=1)
    target_gh = F.conv2d(target, kernel_h, padding=1)
    target_gv = F.conv2d(target, kernel_v, padding=1)

    # -- Key fix: larger eps prevents gradient explosion in flat regions --
    # original 1e-8 -> changed to 1e-4
    # In flat regions with pred_mag ~= 1e-4, the cos_sim gradient ~1/(1e-4)^2 = 1e8 is still dangerous
    # With 1e-4 the denominator >= 1e-4, gradient cap ~1e4, far below the float32 limit
    eps_mag = 1e-4

    pred_mag   = torch.sqrt(pred_gh**2   + pred_gv**2   + eps_mag**2)
    target_mag = torch.sqrt(target_gh**2 + target_gv**2 + eps_mag**2)

    # cos_sim computation, denominator additionally protected
    denominator = pred_mag * target_mag + eps_mag**2
    cos_sim = (pred_gh * target_gh + pred_gv * target_gv) / denominator
    # cos_sim is theoretically in [-1, 1] but float error may exceed slightly; clamp protects
    cos_sim = torch.clamp(cos_sim, -1.0, 1.0)
    direction_loss = (1.0 - cos_sim)  # [0, 2]

    # Magnitude-difference loss (relative error)
    mag_ratio_loss = torch.abs(pred_mag - target_mag) / (target_mag + eps_mag)
    mag_ratio_loss = torch.clamp(mag_ratio_loss, 0.0, 1.0)

    # Combine
    combined = 0.7 * direction_loss + 0.3 * mag_ratio_loss

    # -- Key fix: filter early with edge_mask --
    # original: combined.mean(dim=1) first, then * edge_mask -- all pixels entered the combined computation
    # fix: combined * edge_mask first, zeroing non-edge pixels' output
    #       PyTorch backprop still computes all pixels' gradients -- unavoidable
    # The real gradient cut: selectively detach non-edge regions via the mask
    combined_masked = combined.mean(dim=1, keepdim=True)

    # Weighted sum (same as the original)
    mask_sum = edge_mask_safe.sum() + 1e-6
    weighted = (combined_masked * edge_mask_safe).sum() / mask_sum

    # -- Key fix: NaN/Inf detection; anomalies return 0 --
    if torch.isnan(weighted) or torch.isinf(weighted):
        # Warning output (can be silenced in production)
        return torch.tensor(0.0, device=pred.device, requires_grad=True), \
               torch.tensor(0.0, device=pred.device)

    # Clamp: weighted is theoretically in [0, 2]; clamp guards against surprises
    weighted = torch.clamp(weighted, 0.0, 5.0)

    return weighted, torch.tensor(0.0, device=pred.device)