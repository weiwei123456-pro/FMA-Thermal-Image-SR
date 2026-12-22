# src/trainer/validation.py
# -*- coding: utf-8 -*-
"""Per-epoch validation (training weights and, with use_ema, EMA weights) and health checks."""

import torch
from torch import amp

from src.utils.metrics import evaluate_model
from src.trainer.diversity_probe import quick_output_diversity

RING_EVERY = 40   # the Fourier energy ring is saved after epoch 1 and every 40 epochs


def _to_float(metrics: dict) -> dict:
    return {k: float(v) if hasattr(v, "item") else v for k, v in metrics.items()}


def _evaluate(model, val_loader, config, run_dir, epoch, **kw):
    with torch.no_grad():
        with amp.autocast("cuda", enabled=config["amp"], dtype=torch.bfloat16):
            return evaluate_model(model, val_loader, config["device"], save_ring=False,
                                  out_dir=run_dir, epoch=epoch, val_ratio=1.0, **kw)


def print_thermal_metrics(val_metrics: dict) -> None:
    print("\n[Temp] Temperature-consistency metrics:")
    print(f"   Mean Error:    {val_metrics.get('mean_error', 0):.6f}")
    print(f"   Energy Error:  {val_metrics.get('energy_error', 0):.4f}%")
    print(f"   Local MAE 16:  {val_metrics.get('local_mae_16', 0):.6f}")
    print(f"   Range Error:   {val_metrics.get('range_error', 0):.6f}")


def validate_epoch(*, model, val_loader, ema, config, run_dir, epoch, stage, stage_start_epoch):
    """Returns (val_metrics, val_metrics_ema); val_metrics_ema is {} without EMA."""
    if epoch == stage_start_epoch:
        print(f"Stage switch triggered a full validation (stage={stage}, epoch={epoch})")
    print(f"Starting validation (epoch={epoch}, stage={stage}, using 100% of samples)")

    model.eval()
    val_metrics = _to_float(_evaluate(model, val_loader, config, run_dir, epoch))
    model.train()
    print(f"Validation done: PSNR={val_metrics.get('psnr', 0):.2f} dB, "
          f"SSIM={val_metrics.get('ssim', 0):.4f}")
    if val_metrics.get("mean_error") is not None:
        print_thermal_metrics(val_metrics)

    val_metrics_ema = {}
    if ema is not None:
        ema.apply_to(model)
        try:
            model.eval()
            val_metrics_ema = _evaluate(model, val_loader, config, run_dir, epoch)
            print(f"[EMA Val] PSNR={val_metrics_ema.get('psnr', 0):.2f} dB, "
                  f"SSIM={val_metrics_ema.get('ssim', 0):.4f}, "
                  f"LPIPS={val_metrics_ema.get('lpips', float('nan')):.4f}")
        finally:
            ema.restore(model)
    model.eval()

    if epoch == 1 or epoch % RING_EVERY == 0:
        print(f"[FourierRing] Saving energy ring (epoch={epoch})")
        with torch.no_grad():
            evaluate_model(model, val_loader, config["device"], save_ring=True,
                           out_dir=run_dir, epoch=epoch, val_ratio=0.2)

    quick_output_diversity(model, val_loader, config["device"], current_stage=stage,
                           epoch=epoch, log_dir=config["log_dir"])
    return val_metrics, val_metrics_ema


def evaluate_test(model, test_loader, config, run_dir) -> dict:
    model.eval()
    with torch.no_grad(), amp.autocast("cuda", enabled=False):
        metrics = evaluate_model(model, test_loader, config["device"], save_ring=True,
                                 out_dir=run_dir, epoch=999)
    return _to_float(metrics)


def quick_sanity_check(model, val_loader, device):
    """Output statistics on the first validation batch after a stage switch (printing only)."""
    print(f"\n{'=' * 60}\nPost-stage-switch health check...\n{'=' * 60}")
    model.eval()
    with torch.no_grad():
        rgb, ir, hr = next(iter(val_loader))
        rgb, ir, hr = rgb.to(device), ir.to(device), hr.to(device)
        pred = model(rgb, ir)
        pred_min, pred_max = pred.min().item(), pred.max().item()
        pred_mean, pred_std = pred.mean().item(), pred.std().item()
        l1 = (pred - hr).abs().mean().item()
        mean_error = abs(pred.mean().item() - hr.mean().item())
        print(f"\nOutput statistics:\n  Range: [{pred_min:.3f}, {pred_max:.3f}]\n"
              f"  Mean: {pred_mean:.3f}, Std: {pred_std:.3f}\n  L1 Loss: {l1:.4f}\n"
              f"  Mean Error: {mean_error:.6f}")
        normal = (pred_min >= 0.0 and pred_max <= 1.0 and pred_std > 0.01
                  and l1 < 0.8 and mean_error < 0.1)
        print("\n[OK] Model output normal" if normal else "\n[WARN] Output statistics outside the expected range. The raw output is "
              "not clamped, so values slightly below 0 or above 1 are not an error.")
    model.train()
    print(f"{'=' * 60}\n")
