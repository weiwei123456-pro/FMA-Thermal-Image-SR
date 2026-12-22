# src/trainer/best_models.py
# -*- coding: utf-8 -*-
"""
Per-stage best-model tracking. After every validation the tracker checks each criterion and
writes the weights of a new best to <run_dir>/best_<criterion>_<stage>.pth:

  psnr         higher is better  (also updates best.pth when it is the best PSNR of the run)
  temp_mean    validation mean error, lower is better
  temp_energy  validation energy error, lower is better
  lap          Laplacian variance of the output, higher is better
  composite    PSNR + 0.001 * LapVar - 500 * MeanErr - 10 * EnergyErr, higher is better
  lpips        lower is better
  ema_lpips    LPIPS of the EMA weights (only with use_ema), lower is better

best_psnr_stage1.pth and best_psnr_stage2.pth are the weights loaded at the stage switches.
"""
import os

import torch

from src.trainer.checkpoint import save_best_checkpoint

W_MEAN_ERR, W_ENERGY_ERR, W_LAP_VAR = 500, 10, 0.001

_INF = float("inf")


def _per_stage(value):
    return {"stage1": value, "stage2": value, "stage3": value}


class BestModelTracker:
    def __init__(self):
        self.best = {
            "psnr": _per_stage(0.0),
            "temp_mean": _per_stage(_INF),
            "temp_energy": _per_stage(_INF),
            "composite": _per_stage(-_INF),
            "lap": _per_stage(0.0),
            "lpips": _per_stage(_INF),
            "ema_lpips": _per_stage(_INF),
        }
        self.best_epoch = {k: _per_stage(0) for k in self.best}
        self.global_best_psnr = 0.0

    def update(self, epoch, stage, val_metrics, val_metrics_ema, model, ema,
               optimizer, scheduler, run_dir) -> None:
        psnr = float(val_metrics.get("psnr", 0.0))
        mean_err = float(val_metrics.get("mean_error", _INF))
        energy_err = float(val_metrics.get("energy_error", _INF))
        lap_var = float(val_metrics.get("laplacian_var", 0.0))
        composite = psnr + lap_var * W_LAP_VAR - mean_err * W_MEAN_ERR - energy_err * W_ENERGY_ERR
        lpips = float(val_metrics.get("lpips", _INF))
        ema_lpips = float(val_metrics_ema.get("lpips", _INF)) if val_metrics_ema else _INF

        saved_any = False

        def improved(name, value, higher_is_better):
            cur = self.best[name][stage]
            return value > cur if higher_is_better else value < cur

        def record(name, value, state_dict, msg):
            self.best[name][stage] = value
            self.best_epoch[name][stage] = epoch
            torch.save(state_dict, os.path.join(run_dir, f"best_{name}_{stage}.pth"))
            print(msg)

        if improved("psnr", psnr, True):
            record("psnr", psnr, model.state_dict(),
                   f"[Best PSNR] New {stage} best model! PSNR={psnr:.2f} dB @ Epoch {epoch}")
            saved_any = True
            if psnr > self.global_best_psnr:
                self.global_best_psnr = psnr
                save_best_checkpoint(run_dir, epoch, model, optimizer, scheduler,
                                     self.global_best_psnr, stage, ema)
        if improved("temp_mean", mean_err, False):
            record("temp_mean", mean_err, model.state_dict(),
                   f"[Best temp (ME)] New {stage} best model! MeanErr={mean_err:.6f} @ Epoch {epoch}")
            saved_any = True
        if improved("temp_energy", energy_err, False):
            record("temp_energy", energy_err, model.state_dict(),
                   f"[Best temp (EE)] New {stage} best model! EnergyErr={energy_err:.4f}% @ Epoch {epoch}")
            saved_any = True
        if improved("lap", lap_var, True):
            record("lap", lap_var, model.state_dict(),
                   f"[Best texture] New {stage} best model! LapVar={lap_var:.2f} @ Epoch {epoch}")
            saved_any = True
        if improved("composite", composite, True):
            record("composite", composite, model.state_dict(),
                   f"[Best composite] New {stage} best model! Score={composite:.2f} @ Epoch {epoch}")
            saved_any = True
        if improved("lpips", lpips, False):
            record("lpips", lpips, model.state_dict(),
                   f"[Best perceptual] New {stage} best LPIPS! LPIPS={lpips:.4f} @ Epoch {epoch}")
            saved_any = True
        if improved("ema_lpips", ema_lpips, False):
            record("ema_lpips", ema_lpips, ema.state_dict(),
                   f"[Best EMA perceptual] New {stage} EMA-LPIPS! EMA-LPIPS={ema_lpips:.4f} @ Epoch {epoch}")
            saved_any = True
        if not saved_any:
            print(f"[Info] Epoch {epoch}: no new best model.")

    def summary(self, stage) -> str:
        b = self.best
        return (f"Bests - PSNR:{b['psnr'][stage]:.2f} | ME:{b['temp_mean'][stage]:.6f} | "
                f"EE:{b['temp_energy'][stage]:.4f}% | Comp:{b['composite'][stage]:.2f}")

    def state_dict(self) -> dict:
        return {"best": self.best, "best_epoch": self.best_epoch,
                "global_best_psnr": self.global_best_psnr}

    def load_state_dict(self, state: dict) -> None:
        self.best = state["best"]
        self.best_epoch = state["best_epoch"]
        self.global_best_psnr = state["global_best_psnr"]
