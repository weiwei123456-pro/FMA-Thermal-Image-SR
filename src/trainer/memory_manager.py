# -*- coding: utf-8 -*-
import torch, gc

class SmartMemoryManager:
    """
    GPU memory manager used by the training loop:
    - accepts current_iter / stage / epoch arguments
    - also accepts a plain step argument
    - does nothing when no GPU is available
    """

    def __init__(self, device='cuda', enable_gc=True,
                 threshold_gb=40.0, cleanup_interval=500, verbose=False):
        self.device = device
        self.enable_gc = enable_gc
        self.verbose = verbose
        self.threshold = threshold_gb
        self.cleanup_interval = cleanup_interval

    def check_and_cleanup(self, current_iter=None, stage=None, epoch=None, step=None):
        """
        Two call forms:
        - training loop: check_and_cleanup(current_iter=..., stage=..., epoch=...)
        - legacy:        check_and_cleanup(step)
        """

        # ======================
        # 1. Parse inputs
        # ======================
        if current_iter is not None:
            step_idx = current_iter
        elif step is not None:
            step_idx = step
        else:
            step_idx = 0  # no trigger by default

        if not torch.cuda.is_available():
            return

        # ======================
        # 2. Cleanup-frequency control
        # ======================
        if step_idx % self.cleanup_interval != 0:
            return

        alloc = torch.cuda.memory_allocated() / 1024**3

        # ======================
        # 3. Threshold check
        # ======================
        if alloc < self.threshold:
            return

        # ======================
        # 4. Perform cleanup
        # ======================
        if self.verbose:
            info = f"[SmartMemoryManager] step={step_idx}"
            if stage is not None: info += f", stage={stage}"
            if epoch is not None: info += f", epoch={epoch}"
            print(f"{info} | VRAM {alloc:.2f}GB exceeds threshold {self.threshold}GB -> cleaning")

        if self.enable_gc:
            gc.collect()

        torch.cuda.empty_cache()
