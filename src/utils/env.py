# src/utils/env.py
# ----------------------------------------------------------
# Unified training-environment initialization (reproducibility, performance, CUDA config, TF32, CUDNN, random seeds)
# ----------------------------------------------------------

import os
import torch
import random
import numpy as np


# ============================================================
# 1. Fully reproducible randomness configuration
# ============================================================

def set_global_seed(seed: int):
    """Seed all randomness sources, ensuring full reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Guarantee reproducibility -- deterministic=True, benchmark=False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False  # must not be on together with deterministic

    print(f"[ENV] Global seed set to {seed}")


# ============================================================
# 2. CUDA backend configuration (TF32, BF16, CUDNN, lazy loading)
# ============================================================

def set_cuda_backend(config):
    """Configure the CUDA backend: TF32 off, cuDNN benchmark off (deterministic kernels)"""
    if config["device"] != "cuda":
        return

    # TF32 support (faster convolutions, numerically stable)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # CUDNN fast mode (safe)
    torch.backends.cudnn.benchmark = False

    # Lazy loading speeds up startup
    os.environ["CUDA_MODULE_LOADING"] = "LAZY"

    # Silences some old cudnn warnings
    os.environ["TORCH_CUDNN_V8_API_ENABLED"] = "1"

    # float32 matmul speedup (safer on H100)
    torch.set_float32_matmul_precision('high')

    current_tf32_status = torch.backends.cuda.matmul.allow_tf32
    print(f"[ENV] CUDA backend configured | TF32={current_tf32_status}, AMP(bf16 autocast)={config['amp']}")

# ============================================================
# 3. Main unified entry point
# ============================================================

def setup_environment(config, seed: int):
    """Initialize the full training environment -- handles randomness + CUDA backend only, no compiler patches"""

    print("[ENV] Initializing the training environment...")
    set_global_seed(seed)
    set_cuda_backend(config)
    print(f"[ENV] Done | seed={seed}, device={config['device']}, amp={config['amp']}")
