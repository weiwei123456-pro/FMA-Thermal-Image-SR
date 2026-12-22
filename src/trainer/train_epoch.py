# src/trainer/train_epoch.py
# -*- coding: utf-8 -*-
"""One training epoch: forward pass, loss, optimisation step, EMA and scheduler updates."""

import random

import numpy as np
import torch
from torch import amp
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from tqdm import tqdm

from src.losses.complete_loss import compute_complete_loss
from src.trainer.stages import stage_uses_mixup

MIXUP_PROB = 0.3
MIXUP_ALPHA = 0.3

# running averages reported per epoch (order = column order of the detailed loss log)
_LOSS_KEYS = (
    "total", "l1", "charb", "ssim",
    "local_mean", "global_mean", "temp_range",
    "grad", "laplacian", "edge_aware_grad",
    "freq_low", "freq_high", "freq_phase", "fmag", "fphase",
    "rgb_guided",
    "gate_reg", "high_freq_weight", "mid", "consistency", "perceptual", "fma1", "fma2",
    "fma_diversity", "fma_cutoff_0", "fma_cutoff_1", "fma_cutoff_2", "fma_cutoff_gap",
)


def apply_mixup(rgb, ir, hr, alpha=MIXUP_ALPHA):
    """Mix each sample with another sample of the batch; the original sample keeps weight >= 0.5."""
    batch_size = rgb.shape[0]
    if batch_size < 2:
        return rgb, ir, hr
    lam = np.random.beta(alpha, alpha)
    lam = max(lam, 1 - lam)
    index = torch.randperm(batch_size).to(rgb.device)
    return (lam * rgb + (1 - lam) * rgb[index],
            lam * ir + (1 - lam) * ir[index],
            lam * hr + (1 - lam) * hr[index])


def fma_energy_regulariser(model, stage, reg_cfg):
    """Penalises FMA blocks whose output energy falls below the target (keeps the fusion active)."""
    energy_weight = reg_cfg[{"stage1": "weight_stage1", "stage2": "weight_stage2",
                             "stage3": "weight_stage3"}[stage]]
    target_energy = reg_cfg["target_energy"]
    loss = 0.0
    for fma in model.fma_blocks:
        if hasattr(fma, "last_energy"):
            energy = fma.last_energy
            if energy < target_energy:
                loss += (target_energy - energy)
    return loss / len(model.fma_blocks) * energy_weight


def train_one_epoch(*, model, train_loader, optimizer, scheduler, ema, gradient_monitor,
                    memory_manager, config, epoch, stage, local_epoch, loss_weights,
                    fourier_config, loss_hook, run_dir) -> dict:
    device = config["device"]
    accum = config["accumulation_steps"]
    use_amp = config["amp"]
    reg_cfg = config["fma_energy_reg"]
    use_energy_reg = reg_cfg["enabled"] and hasattr(model, "fma_blocks")
    use_mixup = stage_uses_mixup(stage, local_epoch)

    model.train()
    optimizer.zero_grad(set_to_none=True)

    running = {k: 0.0 for k in _LOSS_KEYS}
    fma_mode = "UNKNOWN"
    batch_count = 0

    pbar = tqdm(train_loader, desc=f"[{stage}] Epoch {epoch}/{config['epochs']}", ncols=140)
    for i, (rgb, lr_ir, hr_ir) in enumerate(pbar):
        rgb = rgb.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        lr_ir = lr_ir.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        hr_ir = hr_ir.to(device, non_blocking=True).to(memory_format=torch.channels_last)

        if use_mixup and random.random() < MIXUP_PROB:
            rgb, lr_ir, hr_ir = apply_mixup(rgb, lr_ir, hr_ir)

        with amp.autocast("cuda", enabled=use_amp):
            pred = model(rgb, lr_ir)
            loss, loss_log = compute_complete_loss(
                pred=pred, target=hr_ir, model=model, loss_weights=loss_weights,
                fourier_config=fourier_config, epoch=epoch, stage_name=stage, rgb=rgb,
                edge_mask=getattr(model, "last_edge_mask", None),
            )
            if use_energy_reg and len(model.fma_blocks) > 0:
                energy_loss = fma_energy_regulariser(model, stage, reg_cfg)
                loss = loss + energy_loss
                if energy_loss > 0.001:
                    loss_log["fma_energy_reg"] = energy_loss
            if loss_hook is not None:
                loss = loss_hook(model=model, pred=pred, rgb=rgb, hr=hr_ir, loss=loss,
                                 loss_log=loss_log, epoch=epoch, step=i, run_dir=run_dir,
                                 config=config)
            loss = loss / accum

        loss.backward()

        if (i + 1) % accum == 0:
            if (i + 1) % (accum * 50) == 0:
                if not gradient_monitor.check_gradients(model, iteration=i, optimizer=optimizer):
                    gradient_monitor.fix_nan_gradients(model, optimizer)
            # NaN/Inf gradients are zeroed so they cannot reach the parameters
            for p in model.parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    p.grad = torch.nan_to_num(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config["max_grad_norm"])
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if ema is not None:
                ema.update(model)
            if isinstance(scheduler, CosineAnnealingWarmRestarts):
                # stepped with the fractional epoch within the stage
                scheduler.step((local_epoch - 1) + (i + 1) / max(len(train_loader), 1))
            else:
                scheduler.step()

        for k in running:
            if k in loss_log:
                running[k] += float(loss_log[k])
        if "fma_mode" in loss_log:
            fma_mode = loss_log["fma_mode"]
        batch_count += 1

        if i % 20 == 0:
            pbar.set_postfix({
                "Tot": f"{loss_log.get('total', 0):.4f}",
                "Charb": f"{loss_log.get('charb', loss_log.get('l1', 0)):.4f}",
                "LocM": f"{loss_log.get('local_mean', 0):.4f}",
                "EdgeG": f"{loss_log.get('edge_aware_grad', 0):.4f}",
                "RGB": f"{loss_log.get('rgb_guided', 0):.4f}",
            })
        if i % 1000 == 0 and i > 0:
            memory_manager.check_and_cleanup(current_iter=epoch * len(train_loader) + i,
                                             stage=stage, epoch=epoch)
        if config["empty_cache_freq"] > 0 and i > 0 and i % config["empty_cache_freq"] == 0:
            torch.cuda.empty_cache()

    avg = {k: v / max(1, batch_count) for k, v in running.items()}
    avg["fma_mode"] = fma_mode
    return avg
