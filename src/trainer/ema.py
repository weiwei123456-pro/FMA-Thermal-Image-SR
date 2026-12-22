# src/trainer/ema.py
# -*- coding: utf-8 -*-
"""Exponential moving average of the model weights (enabled with config["use_ema"])."""

import torch


class EMAWrapper:
    """
    Usage:
        ema = EMAWrapper(model, decay=0.999)
        optimizer.step(); ema.update(model)          # every optimisation step
        ema.apply_to(model); evaluate(...); ema.restore(model)   # validation with EMA weights
    """

    def __init__(self, model, decay: float):
        self.decay = decay
        # detach + clone so later gradients cannot touch the shadow
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self._backup = None

    @torch.no_grad()
    def update(self, model):
        """Call after every optimizer.step()."""
        d = self.decay
        for k, v in model.state_dict().items():
            if k not in self.shadow:       # buffers added after construction (thop counters)
                continue
            if v.dtype in (torch.float32, torch.float16, torch.bfloat16, torch.float64):
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v.detach())   # integer buffers are copied

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, state_dict):
        missing = set(self.shadow) - set(state_dict)
        if missing:
            raise KeyError(f"EMA state is missing {len(missing)} entries, e.g. {sorted(missing)[:3]}")
        for k in self.shadow:
            self.shadow[k].copy_(state_dict[k])

    def apply_to(self, model):
        """Load the EMA weights into the model, keeping a copy of the training weights."""
        self._backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        # strict=False: the model carries the thop counter buffers, the shadow does not
        model.load_state_dict(self.shadow, strict=False)

    def restore(self, model):
        """Put the training weights back (call after validation)."""
        if self._backup is None:
            raise RuntimeError("EMAWrapper.restore called without apply_to")
        model.load_state_dict(self._backup, strict=False)
        self._backup = None
