# src/trainer/stages.py
# -*- coding: utf-8 -*-
"""
Three-stage schedule: which stage an epoch belongs to, and everything that depends on it.

Every per-stage setting is computed from (stage, epoch within the stage) by the pure functions
below, so a run resumed from a checkpoint sees exactly the values of an uninterrupted run.

  stage1 -> stage2 -> stage3 switch at the epoch boundaries given by config[stage]["epochs"].
  At a switch the training loop loads the best-PSNR weights of the previous stage
  (config[stage]["from_prev_best"]), clears the optimiser moments, sets the learning rate of
  the new stage and builds its scheduler.
"""

from torch.optim.lr_scheduler import CosineAnnealingLR, CosineAnnealingWarmRestarts

STAGES = ("stage1", "stage2", "stage3")
STAGE_NUMBER = {"stage1": 1, "stage2": 2, "stage3": 3}

# loss terms ramped up over the first three epochs of stage 2
_STAGE2_WARMUP_TERMS = ("fmag", "fphase", "freq_high", "freq_phase", "rgb_guided")
_STAGE2_WARMUP_EPOCHS = 3


class StageManager:
    """Tracks the current stage and the first epoch of that stage."""

    def __init__(self, config: dict):
        self.config = config
        self.current_stage = "stage1"
        self.stage_start_epoch = 1
        self.stage_transitions = []

    def get_stage_config(self, epoch: int):
        """Returns (stage name, stage config, stage_changed) for this epoch."""
        s1_end = self.config["stage1"]["epochs"]
        s2_end = s1_end + self.config["stage2"]["epochs"]
        old_stage = self.current_stage
        new_stage = old_stage
        if old_stage == "stage1" and epoch > s1_end:
            new_stage = "stage2"
        elif old_stage == "stage2" and epoch > s2_end:
            new_stage = "stage3"
        stage_changed = new_stage != old_stage
        if stage_changed:
            self.current_stage = new_stage
            self.stage_start_epoch = epoch
            self.stage_transitions.append({"from": old_stage, "to": new_stage, "epoch": epoch})
            print("\n" + "=" * 60)
            print(f"[Stage switch] {old_stage} -> {new_stage} @ epoch {epoch}")
            print("=" * 60 + "\n")
        return self.current_stage, self.config[self.current_stage], stage_changed

    def local_epoch(self, epoch: int) -> int:
        """1-based epoch index within the current stage."""
        return epoch - self.stage_start_epoch + 1

    def state_dict(self) -> dict:
        return {"current_stage": self.current_stage,
                "stage_start_epoch": self.stage_start_epoch,
                "stage_transitions": list(self.stage_transitions)}

    def load_state_dict(self, state: dict) -> None:
        self.current_stage = state["current_stage"]
        self.stage_start_epoch = state["stage_start_epoch"]
        self.stage_transitions = list(state["stage_transitions"])


def stage_loss_weights(stage: str, stage_cfg: dict, local_epoch: int) -> dict:
    """
    Loss weights used in a given epoch.

    In stage 2 the terms in _STAGE2_WARMUP_TERMS are multiplied, epoch after epoch, by
    min(k / 3, 1) for k = 1 .. local_epoch. The multiplications compound, so from the third
    epoch on these terms stay at (1/3) * (2/3) = 2/9 of their configured value. All models in
    the paper were trained with this schedule; it is kept unchanged.
    """
    weights = stage_cfg["loss_weights"]
    if stage != "stage2":
        return weights
    weights = dict(weights)
    for k in range(1, local_epoch + 1):
        factor = min(k / float(_STAGE2_WARMUP_EPOCHS), 1.0)
        for term in _STAGE2_WARMUP_TERMS:
            if term in weights:
                weights[term] = weights[term] * factor
    return weights


def stage_fourier_config(base: dict, stage: str) -> dict:
    """Fourier-loss settings of a stage: high band, cutoff 0.15 (stages 1-2) or 0.20 (stage 3)."""
    cfg = dict(base)
    cfg["cutoff"] = 0.20 if stage == "stage3" else 0.15
    cfg["band"] = "high"
    return cfg


def stage_uses_mixup(stage: str, local_epoch: int) -> bool:
    """Mixup is applied to 30% of the batches, except in the first three epochs of stage 2."""
    return not (stage == "stage2" and local_epoch <= 3)


def build_stage_scheduler(optimizer, stage_cfg: dict, steps_per_epoch: int):
    """
    "cosine":              CosineAnnealingLR over the stage, stepped every optimisation step
    "cosine_warm_restart": CosineAnnealingWarmRestarts(T_0, T_mult) in epochs, stepped with the
                           fractional epoch within the stage
    """
    stype = stage_cfg["scheduler"]
    min_lr = stage_cfg["min_lr"]
    if stype == "cosine":
        t_max = steps_per_epoch * stage_cfg["epochs"]
        print(f"[Scheduler] CosineAnnealingLR (T_max={t_max} steps, eta_min={min_lr:.2e})")
        return CosineAnnealingLR(optimizer, T_max=t_max, eta_min=min_lr)
    if stype == "cosine_warm_restart":
        print(f"[Scheduler] CosineAnnealingWarmRestarts (T_0={stage_cfg['T_0']} epochs, "
              f"T_mult={stage_cfg['T_mult']}, eta_min={min_lr:.2e})")
        return CosineAnnealingWarmRestarts(optimizer, T_0=stage_cfg["T_0"],
                                           T_mult=stage_cfg["T_mult"], eta_min=min_lr)
    raise ValueError(f"unknown scheduler '{stype}' (use 'cosine' or 'cosine_warm_restart')")


def enter_stage(model, optimizer, old_stage: str, new_stage: str, stage_cfg: dict) -> None:
    """
    Learning-rate and parameter setup at a stage switch. Optimiser moments are cleared by the
    caller when it loads the previous stage's best weights.
      stage1 -> stage2: lr and initial_lr set to the stage-2 lr
      stage2 -> stage3: every parameter made trainable, lr and initial_lr set to the stage-3 lr
    """
    print("\n" + "=" * 70)
    print(f"Performing stage switch: {old_stage} -> {new_stage}")
    print("=" * 70)
    new_lr = stage_cfg["lr"]
    if (old_stage, new_stage) == ("stage2", "stage3"):
        for p in model.parameters():
            p.requires_grad = True
        print(f"   All parameters trainable: {sum(p.numel() for p in model.parameters())/1e6:.3f} M")
    elif (old_stage, new_stage) != ("stage1", "stage2"):
        raise ValueError(f"unexpected stage switch {old_stage} -> {new_stage}")
    old_lr = optimizer.param_groups[0]["lr"]
    for pg in optimizer.param_groups:
        pg["lr"] = new_lr
        pg["initial_lr"] = new_lr    # the new scheduler takes its base lr from initial_lr
    print(f"   LR: {old_lr:.2e} -> {new_lr:.2e}  (initial_lr synced)")
    print("=" * 70 + "\n")
