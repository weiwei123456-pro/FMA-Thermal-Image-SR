# src/trainer/gradient_monitor.py
# -*- coding: utf-8 -*-

import torch
import time
from typing import Dict, Any


class GradientMonitor:
    """
    Gradient monitor. The training loop calls check_gradients every 50 optimisation steps and
    the check itself runs on every 50th call, i.e. every 2,500 steps. On a gradient explosion
    (norm > 3000) the learning rate is halved and the gradients are cleared.
    """

    _STATE_KEYS = ("nan_detected", "nan_count", "total_checks", "explosion_count", "check_counter")

    def __init__(self, verbose: bool):
        self.verbose = verbose
        self.nan_detected = False
        self.nan_count = 0
        self.total_checks = 0
        self.explosion_count = 0
        self.check_counter = 0

    def check_gradients(self, model, iteration=0, optimizer=None) -> bool:
        """Optimized gradient check - runs only every 50 calls"""
        self.total_checks += 1
        self.check_counter += 1

        # Check every 50 calls
        if self.check_counter % 50 != 0:
            return True

        explosion_params = []
        nan_params, inf_params, large_params = [], [], []
        has_issue = False

        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.grad is not None:
                    grad = param.grad
                    norm = torch.norm(grad).item()

                    if norm > 3000:
                        explosion_params.append((name, norm))
                        has_issue = True
                    elif torch.isnan(grad).any():
                        nan_params.append(name)
                        has_issue = True
                    elif torch.isinf(grad).any():
                        inf_params.append(name)
                        has_issue = True
                    elif torch.max(torch.abs(grad)) > 1000:
                        large_params.append(name)
                        has_issue = True

        if explosion_params:
            print(f"[ALERT] Gradient explosion! Parameters: {[n for n, _ in explosion_params[:3]]}")
            self._emergency_gradient_rescue(model, optimizer)
            return False

        if has_issue and self.verbose:
            if nan_params:
                print(f"[WARN] NaN gradients: {nan_params[:2]}")
            if inf_params:
                print(f"[WARN] Inf gradients: {inf_params[:2]}")
            if large_params:
                print(f"[WARN] Large gradients: {large_params[:2]}")

        return not has_issue

    def _emergency_gradient_rescue(self, model, optimizer):
        """Emergency gradient rescue"""
        print("[ALERT] Performing emergency gradient rescue...")

        # Lower the learning rate
        for param_group in optimizer.param_groups:
            old_lr = param_group['lr']
            new_lr = max(old_lr * 0.5, 1e-6)
            param_group['lr'] = new_lr
            print(f"   LR: {old_lr:.2e} -> {new_lr:.2e}")

        # Reset gradients
        fixed_count = 0
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.grad is not None:
                    norm = torch.norm(param.grad).item()
                    if norm > 1000:
                        if "tail" in name:
                            param.grad = torch.clamp(param.grad, -1.0, 1.0)
                        else:
                            param.grad = torch.clamp(param.grad, -10.0, 10.0)
                        fixed_count += 1

        optimizer.zero_grad(set_to_none=True)

        self.explosion_count += 1
        print(f"   Fixed {fixed_count} parameters (explosion count: {self.explosion_count})")

        # Frequent explosions -> cooldown
        if self.explosion_count > 50:
            print("   Frequent explosions -> cooling down 5 seconds")
            time.sleep(5)

    def fix_nan_gradients(self, model, optimizer):
        """Repair NaN/Inf gradients"""
        print("[Fix] Repairing abnormal gradients...")
        fixed_count = 0
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.grad is not None:
                    grad = param.grad
                    if torch.isnan(grad).any() or torch.isinf(grad).any():
                        param.grad = torch.nan_to_num(grad, nan=0.0, posinf=1.0, neginf=-1.0)
                        fixed_count += 1
                    elif torch.max(torch.abs(grad)) > 1000:
                        param.grad = torch.clamp(grad, -10.0, 10.0)
                        fixed_count += 1

        print(f"   Fixed {fixed_count} gradients")
        self.nan_detected = False
        return fixed_count > 0

    def get_stats(self) -> Dict[str, Any]:
        """Get monitoring statistics"""
        return {
            "total_checks": self.total_checks,
            "nan_detected_count": self.nan_count,
            "nan_detected_ratio": self.nan_count / max(1, self.total_checks)
        }

    def state_dict(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in self._STATE_KEYS}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        for k in self._STATE_KEYS:
            setattr(self, k, state[k])
