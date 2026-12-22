# src/trainer/reporting.py
# -*- coding: utf-8 -*-
"""Console reports: model complexity before training and the per-epoch summary."""

import math

import torch
from thop import profile, clever_format

# inference size used for the complexity figures in the paper: HR 480x640, LR 120x160 (x4)
FLOPS_HR_SIZE = (480, 640)


def report_model_complexity(model, model_cfg: dict, scale: int, device) -> None:
    """
    FLOPs and parameters for one 480x640 output. thop counts torch.fft as zero, so the FFTs
    are added analytically: 5*C*H*W*log2(H*W) per 2-D FFT, three per FMA block at LR size and
    two in the high-frequency enhancement module at HR size.

    Note: thop.profile registers total_ops / total_params buffers on every module; they are
    part of the model's state_dict from here on.
    """
    print("Computing model FLOPs and parameter count...")
    print("  [FLOPs] Using the inference size reported in the paper: HR=480x640, LR=120x160 (scale=4)")
    hr_h, hr_w = FLOPS_HR_SIZE
    lr_h, lr_w = hr_h // scale, hr_w // scale
    dummy_rgb = torch.randn(1, 3, hr_h, hr_w).to(device)
    dummy_lr = torch.randn(1, 1, lr_h, lr_w).to(device)
    macs, params = profile(model, inputs=(dummy_rgb, dummy_lr), verbose=False)
    thop_flops = 2 * macs

    feat_ch = model_cfg["feat_ch"]
    num_fma = model_cfg["num_fma_stages"]
    rfft_total = 5 * feat_ch * lr_h * lr_w * math.log2(lr_h * lr_w) * 3 * num_fma
    hf_rfft = (5 * feat_ch * hr_h * hr_w * math.log2(hr_h * hr_w) * 2
               if model_cfg["use_hf_enhancement"] else 0)
    total = thop_flops + rfft_total + hf_rfft

    flops_r, params_r = clever_format([total, params], "%.3f")
    thop_r, _ = clever_format([thop_flops, params], "%.3f")
    fft_r, _ = clever_format([rfft_total + hf_rfft, params], "%.3f")
    macs_r, _ = clever_format([macs, params], "%.3f")
    print(f"  thop MACs (conv/linear, as reported in the paper):  {macs_r}")
    print(f"  thop FLOPs (2 x MACs):  {thop_r}")
    print(f"  FFT compensation (analytic): {fft_r}  ({num_fma} FMA blocks x 3 FFTs"
          f"{' + HF enhancement' if model_cfg['use_hf_enhancement'] else ''})")
    print(f"Model FLOPs (total):   {flops_r}  ({total:.3e})")
    print(f"Model parameters:      {params_r} ({params:.0f})")
    print("=" * 80 + "\n")
    del dummy_rgb, dummy_lr
    torch.cuda.empty_cache()


def print_epoch_summary(*, model, epoch, total_epochs, stage, avg_losses, val_metrics,
                        tracker, lr, epoch_time_min, memory_alloc, memory_reserved) -> None:
    print(f"\n{'=' * 80}")
    print(f"Stage:{stage} | Epoch {epoch:03d}/{total_epochs} done")
    print(f" FMA Mode: {avg_losses.get('fma_mode', 'UNKNOWN')}")

    energies = model.get_fma_energy()
    for idx, energy in enumerate(energies):
        print(f"   - FMA({chr(ord('A') + idx)}) energy={energy:.4f}"
              f"{'' if energy > 1e-4 else '  [inactive]'}")

    stats = model.get_fma_stats()
    if stats:
        print("FMA Parameter Stats:")
    for s in stats:
        t = s["type"]
        if t == "fma":
            print(f"   - FMA[{s['idx']}] rho_m={s['rho_m']:.3f}, rho_p={s['rho_p']:.3f}, "
                  f"beta_m={s['beta_m']:.3f}, beta_p={s['beta_p']:.3f}, cutoff={s['cutoff']:.3f}")
        elif t == "hf_enhance":
            print(f"   - HF Enhance: cutoff={s['cutoff']:.3f}, alpha={s['alpha']:.3f}, "
                  f"bypass={s['bypass']:.3f}")
        elif t == "edge_refine":
            print(f"   - Edge Refine: bypass={s['bypass']:.3f}, "
                  f"texture_w={s['texture_weight']:.3f}, max_residual={s['max_residual']:.4f}")
        else:
            print(f"   - {t}: {s}")

    cutoffs = [avg_losses.get(f"fma_cutoff_{i}", 0) for i in range(3)]
    cutoff_str = " | ".join(f"[{i}]={c:.3f}" for i, c in enumerate(cutoffs) if c > 0)
    if cutoff_str:
        print(f"FMA Cutoffs: {cutoff_str}  gap={avg_losses.get('fma_cutoff_gap', 0):.3f}  "
              f"diversity_loss={avg_losses.get('fma_diversity', 0):.5f}")

    print(f"{'-' * 80}")
    print(f"{epoch_time_min:.2f} min | LR {lr:.2e}")
    print(f"Train: Total={avg_losses['total']:.4f} | Charb={avg_losses['charb']:.4f} | "
          f"LocalMean={avg_losses['local_mean']:.4f} | EdgeGrad={avg_losses['edge_aware_grad']:.4f} | "
          f"FreqLow={avg_losses['freq_low']:.4f} | RGB={avg_losses['rgb_guided']:.4f}")
    print(f"Valid: PSNR={val_metrics.get('psnr', 0):.2f} | SSIM={val_metrics.get('ssim', 0):.4f} | "
          f"MeanErr={val_metrics.get('mean_error', 0):.6f} | "
          f"EnergyErr={val_metrics.get('energy_error', 0):.4f}%")
    print(f"{tracker.summary(stage)} | Mem {memory_alloc:.2f}/{memory_reserved:.2f} GB")
    print(f"{'=' * 80}")
