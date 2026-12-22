# src/trainer/training_loop.py
# -*- coding: utf-8 -*-
"""
Three-stage FMA-SR training (see src/trainer/stages.py for the stage schedule).

  complete_fma_train(seed, scale, resume, config, loss_hook=None) -> best validation PSNR

Per epoch: stage bookkeeping -> train_one_epoch -> validate_epoch -> best-model tracking ->
logs -> resume state (last.pth). With resume=True the run continues from last.pth of the
same run directory and produces the same results as an uninterrupted run.

loss_hook (optional) is called inside every training step after the FMA objective is formed:
    loss = loss_hook(model=..., pred=..., rgb=..., hr=..., loss=..., loss_log=..., epoch=...,
                     step=..., run_dir=..., config=...)
and may add a term to the loss. Its attribute run_name_suffix is appended to the run name.
"""

import collections
import copy
import json
import math
import os
import time

import torch
from torch.optim import AdamW

from src.dataset.build_loaders import create_loaders
from src.fma.build_model import create_stable_model
from src.trainer.best_models import BestModelTracker
from src.trainer.checkpoint import (load_resume_state, restore_rng_state, save_final_checkpoint,
                                    save_resume_state)
from src.trainer.ema import EMAWrapper
from src.trainer.gradient_monitor import GradientMonitor
from src.trainer.logger import (log_detailed_loss, log_jsonl, log_rho_beta, log_training_metrics,
                                setup_logging, trim_logs_after)
from src.trainer.memory_manager import SmartMemoryManager
from src.trainer.reporting import print_epoch_summary, report_model_complexity
from src.trainer.stages import (STAGE_NUMBER, StageManager, build_stage_scheduler, enter_stage,
                                stage_fourier_config, stage_loss_weights)
from src.trainer.train_epoch import train_one_epoch
from src.trainer.validation import evaluate_test, quick_sanity_check, validate_epoch
from src.utils.env import setup_environment

# config entries that may differ between the original run and a resumed one
_RESUME_FREE_KEYS = ("device", "data_root", "log_dir")


def _config_fingerprint(config: dict) -> str:
    c = {k: v for k, v in config.items() if k not in _RESUME_FREE_KEYS}
    return json.dumps(c, sort_keys=True, default=str)


def _loader_generator_states(loaders):
    return [None if l.generator is None else l.generator.get_state() for l in loaders]


def _restore_loader_generators(loaders, states):
    for loader, state in zip(loaders, states):
        if (loader.generator is None) != (state is None):
            raise RuntimeError("data-loader generator layout differs from the checkpoint")
        if state is not None:
            loader.generator.set_state(state)


def _register_gradient_clamps(model):
    """Element-wise gradient clamps on the output layers (tail: +-1, IR upsampler: +-0.5)."""
    for name, param in model.named_parameters():
        if "tail" in name and ("weight" in name or "bias" in name):
            param.register_hook(lambda g: g.clamp_(-1.0, 1.0))
    for name, param in model.named_parameters():
        if "ir_up" in name and ("weight" in name or "bias" in name):
            param.register_hook(lambda g: g.clamp_(-0.5, 0.5))


def complete_fma_train(seed: int, scale: int, resume: bool, config: dict, loss_hook=None) -> float:
    print(f"\nStarting full FMA-SR training | Seed: {seed}, Scale: {scale}, Resume: {resume}")
    print("=" * 80)

    config = copy.deepcopy(config)
    config["epochs"] = sum(config[s]["epochs"] for s in ("stage1", "stage2", "stage3"))
    config["seed"] = seed
    config["scale"] = scale
    device = config["device"]

    setup_environment(config, seed)

    run_name = f"fma_complete_seed{seed}_scale{scale}"
    if loss_hook is not None:
        run_name += loss_hook.run_name_suffix
    run_dir = os.path.join(config["log_dir"], run_name)
    os.makedirs(run_dir, exist_ok=True)
    csv_path, loss_csv_path = setup_logging(run_dir, run_name)
    jsonl_path = os.path.join(run_dir, f"{run_name}_train_log.jsonl")
    rho_beta_csv = os.path.join(run_dir, "rho_beta.csv")

    for split in ("train", "val"):
        path = os.path.join(config["data_root"], split)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{split} split path does not exist: {path}")

    # ===================== data, model, optimiser =====================
    print("Initializing data loaders...")
    train_loader, val_loader, test_loader = create_loaders(config, seed, scale)
    loaders = (train_loader, val_loader, test_loader)

    print("Initializing the FMA-SR model...")
    model = create_stable_model(scale, config["model"]).to(device)
    use_ema = config["use_ema"]
    ema = EMAWrapper(model, decay=config["ema_decay"]) if use_ema else None
    print(f"[EMA] {'enabled, decay=' + str(config['ema_decay']) if use_ema else 'disabled'}")

    report_model_complexity(model, config["model"], scale, device)
    model = model.to(device).to(memory_format=torch.channels_last)
    _register_gradient_clamps(model)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable / "
          f"{sum(p.numel() for p in model.parameters()):,} total")

    optimizer = AdamW(model.parameters(), lr=config["stage1"]["lr"], betas=(0.85, 0.98), eps=1e-8,
                      weight_decay=config["weight_decay"], foreach=True)
    print(f"Initialized AdamW | lr={config['stage1']['lr']:.2e}, betas={optimizer.defaults['betas']}, "
          f"wd={optimizer.defaults['weight_decay']:.1e}")
    steps_per_epoch = math.ceil(len(train_loader) / config["accumulation_steps"])
    scheduler = build_stage_scheduler(optimizer, config["stage1"], steps_per_epoch)

    gradient_monitor = GradientMonitor(verbose=True)
    memory_manager = SmartMemoryManager(device="cuda", enable_gc=True, threshold_gb=22.0,
                                        cleanup_interval=500)
    stage_manager = StageManager(config)
    tracker = BestModelTracker()
    start_epoch = 1

    # ===================== resume =====================
    if resume:
        state = load_resume_state(run_dir)
        if state["config"] != _config_fingerprint(config):
            raise RuntimeError("--resume: the configuration differs from the one of the interrupted run")
        model.load_state_dict(state["model_state_dict"], strict=True)
        stage_manager.load_state_dict(state["stage_manager"])
        stage = stage_manager.current_stage
        if stage == "stage3":
            for p in model.parameters():
                p.requires_grad = True
        if stage != "stage1":
            scheduler = build_stage_scheduler(optimizer, config[stage], steps_per_epoch)
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        if use_ema:
            ema.load_state_dict(state["ema_state_dict"])
        tracker.load_state_dict(state["best_models"])
        gradient_monitor.load_state_dict(state["gradient_monitor"])
        _restore_loader_generators(loaders, state["loader_generators"])
        restore_rng_state(state["rng_state"])
        start_epoch = state["epoch"] + 1
        trim_logs_after(state["epoch"], (csv_path, loss_csv_path, rho_beta_csv), jsonl_path)
        print(f"Resumed after epoch {state['epoch']} in {stage} (stage started at epoch "
              f"{stage_manager.stage_start_epoch})")

    if resume:
        # the post-processing bypass buffers are part of the restored state_dict
        model.current_stage = STAGE_NUMBER[stage_manager.current_stage]
    else:
        model.set_training_stage(1)

    start_time = time.time()
    print(f"\nStarting full training | {run_name}")
    print(f"Config: LR={config['stage1']['lr']}, BS={config['batch_size']}, "
          f"accum={config['accumulation_steps']}")
    print(f"Total epochs: {config['epochs']}, start: {start_epoch}")
    print("=" * 80)

    # ===================== epochs =====================
    for epoch in range(start_epoch, config["epochs"] + 1):
        train_loader.dataset.epoch_ref[0] = epoch
        epoch_start_time = time.time()

        old_stage = stage_manager.current_stage
        stage, stage_cfg, stage_changed = stage_manager.get_stage_config(epoch)
        if stage_changed:
            model.set_training_stage(STAGE_NUMBER[stage])
            # Continue from the best-PSNR weights of the previous stage, with fresh optimiser
            # moments. The loaded state_dict also contains the bypass_ratio buffers of the
            # post-processing modules, so the bypass set just above is overwritten by the
            # stage-1 value (0.5), which therefore holds for the whole run. All models in the
            # paper were trained this way; it is kept unchanged.
            prev_best = os.path.join(run_dir, f"best_{stage_cfg['from_prev_best']}.pth")
            print(f"[Switch] Loading previous-stage best weights: {prev_best}")
            model.load_state_dict(torch.load(prev_best, map_location=device, weights_only=True),
                                  strict=False)
            optimizer.state = collections.defaultdict(dict)
            enter_stage(model, optimizer, old_stage, stage, stage_cfg)
            scheduler = build_stage_scheduler(optimizer, stage_cfg, steps_per_epoch)
            quick_sanity_check(model, val_loader, device)

        local_epoch = stage_manager.local_epoch(epoch)
        avg_losses = train_one_epoch(
            model=model, train_loader=train_loader, optimizer=optimizer, scheduler=scheduler,
            ema=ema, gradient_monitor=gradient_monitor, memory_manager=memory_manager,
            config=config, epoch=epoch, stage=stage, local_epoch=local_epoch,
            loss_weights=stage_loss_weights(stage, stage_cfg, local_epoch),
            fourier_config=stage_fourier_config(config["fourier_config"], stage),
            loss_hook=loss_hook, run_dir=run_dir)
        print(f"[{stage}] Charb={avg_losses['charb']:.5f}, LocalMean={avg_losses['local_mean']:.5f}, "
              + (f"FreqLow={avg_losses['freq_low']:.5f}" if stage == "stage1"
                 else f"RGB_Guided={avg_losses['rgb_guided']:.5f}"))

        val_metrics, val_metrics_ema = validate_epoch(
            model=model, val_loader=val_loader, ema=ema, config=config, run_dir=run_dir,
            epoch=epoch, stage=stage, stage_start_epoch=stage_manager.stage_start_epoch)

        memory_alloc = torch.cuda.memory_allocated() / 1024 ** 3 if torch.cuda.is_available() else 0.0
        memory_reserved = torch.cuda.memory_reserved() / 1024 ** 3 if torch.cuda.is_available() else 0.0
        current_lr = optimizer.param_groups[0]["lr"]
        if epoch % 5 == 0 or epoch == 1:
            print(f"[Debug] epoch={epoch}, PSNR={float(val_metrics.get('psnr', 0.0)):.2f}, "
                  f"model_params_sum={sum(p.data.abs().sum().item() for p in model.parameters()):.6f}")

        tracker.update(epoch, stage, val_metrics, val_metrics_ema, model, ema,
                       optimizer, scheduler, run_dir)

        epoch_time_min = (time.time() - epoch_start_time) / 60.0
        log_training_metrics(csv_path, epoch, stage, current_lr, avg_losses, val_metrics,
                             tracker.global_best_psnr, epoch_time_min, memory_alloc,
                             memory_reserved, model=model)
        log_detailed_loss(loss_csv_path, epoch, stage, avg_losses)
        log_jsonl(jsonl_path, epoch, stage, current_lr, avg_losses, val_metrics, config)
        log_rho_beta(rho_beta_csv, epoch, model)
        print_epoch_summary(model=model, epoch=epoch, total_epochs=config["epochs"], stage=stage,
                            avg_losses=avg_losses, val_metrics=val_metrics, tracker=tracker,
                            lr=current_lr, epoch_time_min=epoch_time_min,
                            memory_alloc=memory_alloc, memory_reserved=memory_reserved)
        memory_manager.check_and_cleanup(current_iter=epoch * len(train_loader), stage=stage,
                                         epoch=epoch)

        # resume state: everything an uninterrupted run carries into the next epoch
        save_resume_state(run_dir, {
            "epoch": epoch,
            "config": _config_fingerprint(config),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "ema_state_dict": ema.state_dict() if use_ema else None,
            "stage_manager": stage_manager.state_dict(),
            "best_models": tracker.state_dict(),
            "gradient_monitor": gradient_monitor.state_dict(),
            "loader_generators": _loader_generator_states(loaders),
        })

    # ===================== final test =====================
    print("\nFinal test...")
    test_metrics = evaluate_test(model, test_loader, config, run_dir)
    save_final_checkpoint(run_dir, config["epochs"], model, optimizer, scheduler,
                          tracker.global_best_psnr, stage_manager.current_stage, ema)

    print(f"\n{'=' * 80}\nTraining complete!\n{'=' * 80}")
    print(f"Total time: {(time.time() - start_time) / 3600.0:.1f} hours")
    print(f"Best validation PSNR: {tracker.global_best_psnr:.2f} dB")
    print(f"Final test PSNR: {test_metrics.get('psnr', 0):.2f} dB")
    print(f"\n[Temp] Final temperature-consistency metrics:")
    print(f"   Mean Error:    {test_metrics.get('mean_error', 0):.6f}")
    print(f"   Energy Error:  {test_metrics.get('energy_error', 0):.4f}%")
    print(f"   Local MAE 16:  {test_metrics.get('local_mae_16', 0):.6f}")
    print(f"\nOutput directory: {run_dir}\n{'=' * 80}")
    return tracker.global_best_psnr
