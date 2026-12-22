import torch


def phase_consistency_loss(pred, target, weight=1.0):
    # 1. Grayscale conversion (original logic kept)
    if pred.shape[1] == 3:
        pred = 0.299 * pred[:, 0:1] + 0.587 * pred[:, 1:2] + 0.114 * pred[:, 2:3]
        target = 0.299 * target[:, 0:1] + 0.587 * target[:, 1:2] + 0.114 * target[:, 2:3]

    # 2. Switched to rfft2, consistent with OptimizedFMA_SR
    # norm='ortho' guarantees energy conservation; keep it
    Fp = torch.fft.rfft2(pred, norm='ortho')
    Ft = torch.fft.rfft2(target, norm='ortho')

    # 3. Get the phase
    # torch.angle operates directly on complex tensors
    phase_p = torch.angle(Fp)
    phase_t = torch.angle(Ft)

    # 4. Compute the phase difference
    # 1 - cos(delta) is the safest form; no manual 2*pi wrap handling needed
    loss = (1.0 - torch.cos(phase_p - phase_t))

    # 5. Mask suggestion (optional)
    # Phase is unstable where magnitude is tiny (very noisy); usually paired with a magnitude mask
    # If training is currently stable, the status quo can stand

    return loss.mean() * weight