# src/trainer/checkpoint.py
# -*- coding: utf-8 -*-
"""
Checkpoint files written into the run directory:

  last.pth                  resume state, rewritten at the end of every epoch: model, optimiser,
                            scheduler, EMA, stage, best-model trackers, gradient-monitor counters,
                            all random-number-generator states and the data-loader generators.
                            --resume continues from it exactly as an uninterrupted run would.
  best.pth                  model / optimiser / scheduler of the best validation PSNR so far
  best_<metric>_<stage>.pth weights only, best value of <metric> within <stage>
  checkpoint_epoch_NNNN.pth final state after the last epoch

All files are written atomically (temporary file + rename).
"""
import os
import random
from datetime import datetime

import numpy as np
import torch

RESUME_NAME = "last.pth"
BEST_NAME = "best.pth"
RESUME_FORMAT = "fma-resume-v1"


def atomic_save(obj, path: str) -> None:
    tmp_path = path + ".tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def capture_rng_state() -> dict:
    rng = {"python": random.getstate(),
           "numpy": np.random.get_state(),
           "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        rng["torch_cuda"] = torch.cuda.get_rng_state_all()
    return rng


def restore_rng_state(rng: dict) -> None:
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if torch.cuda.is_available():
        if "torch_cuda" not in rng:
            raise RuntimeError("checkpoint was written without CUDA RNG state; resume on the same device type")
        torch.cuda.set_rng_state_all(rng["torch_cuda"])


def _model_record(epoch, model, optimizer, scheduler, best_psnr, stage, ema) -> dict:
    return {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_psnr": float(best_psnr),
        "stage": stage,
        "ema_state_dict": ema.state_dict() if ema is not None else None,
        "timestamp": datetime.now().isoformat(),
    }


def save_best_checkpoint(run_dir, epoch, model, optimizer, scheduler, best_psnr, stage, ema) -> str:
    path = os.path.join(run_dir, BEST_NAME)
    atomic_save(_model_record(epoch, model, optimizer, scheduler, best_psnr, stage, ema), path)
    print(f"[Save] Best model saved: {path}")
    return path


def save_final_checkpoint(run_dir, epoch, model, optimizer, scheduler, best_psnr, stage, ema) -> str:
    path = os.path.join(run_dir, f"checkpoint_epoch_{epoch:04d}.pth")
    atomic_save(_model_record(epoch, model, optimizer, scheduler, best_psnr, stage, ema), path)
    print(f"[Save] Checkpoint saved: {path}")
    return path


def save_resume_state(run_dir: str, state: dict) -> str:
    """state: dict built by the training loop; must contain 'epoch' and 'model_state_dict'."""
    state = dict(state, format=RESUME_FORMAT, rng_state=capture_rng_state(),
                 timestamp=datetime.now().isoformat())
    path = os.path.join(run_dir, RESUME_NAME)
    atomic_save(state, path)
    return path


def load_resume_state(run_dir: str) -> dict:
    """Reads last.pth. Raises if it is missing or was not written by this training loop."""
    path = os.path.join(run_dir, RESUME_NAME)
    if not os.path.exists(path):
        raise FileNotFoundError(f"--resume: no {RESUME_NAME} in {run_dir}")
    # weights_only=False: the state contains numpy / python RNG states (a locally written file)
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("format") != RESUME_FORMAT:
        raise RuntimeError(f"{path} is not a resume state of this version (format={state.get('format')})")
    print(f"[Load] Resume state: {path} (epoch {state['epoch']}, {state['stage_manager']['current_stage']})")
    return state
