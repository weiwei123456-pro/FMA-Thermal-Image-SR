# configs/fma_refined.py
"""
FMA-Refined (proposed method; variant M4 / L5 in the paper).

Two stacked FMA blocks with amplitude and phase gates, followed by the two
post-processing modules (high-frequency modulation and texture-aware edge refinement).
Trained for 150 epochs in three stages (60 / 60 / 30) at seed 88888 and scale x4.

All other configurations in this folder are derived from this one and change only the
settings listed in their docstrings.
"""
import torch


_S1 = {
    "l1": 0.18, "ssim": 0.06,
    "local_mean": 0.00, "global_mean": 0.00, "temp_range": 0.00,
    "edge_freq": 1.0, "grad": 0.10,
    "freq_high": 0.003, "laplacian": 0.03, "freq_low": 0.001,
    "rgb_guided": 0.00, "fma_diversity": 0.05,
    "edge_aware_grad": 0.0, "new_phase_consistency": 0.0,
}
_S2 = {
    "l1": 0.20, "ssim": 0.12,
    "local_mean": 0.00, "global_mean": 0.00, "temp_range": 0.00,
    "edge_freq": 1.0,
    "grad": 0.10,
    "freq_high": 0.020,
    "laplacian": 0.03,
    "freq_low": 0.001,
    "edge_aware_grad": 0.008,
    "rgb_guided": 0.00,
    "fma_diversity": 0.05,
    "new_phase_consistency": 0.0,
}
_S3 = {
    "l1": 0.18, "ssim": 0.18,
    "local_mean": 0.00, "global_mean": 0.00, "temp_range": 0.00,
    "edge_freq": 1.0,
    "grad": 0.02,
    "freq_high": 0.015,
    "laplacian": 0.02,
    "freq_low": 0.001,
    "rgb_guided": 0.00,
    "edge_aware_grad": 0.005,
    "fma_diversity": 0.03,
    "new_phase_consistency": 0.0,
}

CONFIG = {
    "stage1": {
        "name": "fma_refined_s1",
        "epochs": 60, "lr": 4e-4,
        "scheduler": "cosine", "min_lr": 1e-6,
        "loss_weights": _S1,
    },
    "stage2": {
        "name": "fma_refined_s2",
        "epochs": 60, "lr": 4e-4,
        "scheduler": "cosine_warm_restart", "T_0": 30, "T_mult": 1, "min_lr": 5e-7,
        "loss_weights": _S2,
        "from_prev_best": "psnr_stage1",
    },
    "stage3": {
        "name": "fma_refined_s3",
        "epochs": 30, "lr": 1e-4,
        "scheduler": "cosine_warm_restart", "T_0": 15, "T_mult": 1, "min_lr": 1e-7,
        "loss_weights": _S3,
        "from_prev_best": "psnr_stage2",
    },
    "fourier_config": {"cutoff": 0.15, "temperature": 2.0, "band": "high", "r_threshold": 110},
    # dataset root with train/ val/ test/ sub-folders, each containing RGB/ and HRIR/
    "data_root": "data/KAIST",
    # checkpoints and logs are written to <log_dir>/fma_complete_seed<seed>_scale<scale>/
    "log_dir": "checkpoints/fma_refined",
    "batch_size": 8, "val_batch_size": 1, "test_batch_size": 1, "accumulation_steps": 1,
    "use_patch": True, "patch_size": 256,
    "weight_decay": 1e-5, "max_grad_norm": 0.5,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "num_workers": 0, "pin_memory": True,
    "amp": False,                       # bf16 autocast
    "augmentation_level": "REALISTIC", "val_augmentation_level": "REALISTIC",
    "empty_cache_freq": 200,            # torch.cuda.empty_cache() every N steps (0 = never)
    "model": {
        "feat_ch": 96,
        "num_rrdb_guidance": 1,
        "num_fma_stages": 2,
        "beta_m": 5.0, "rho_m": 0.05,
        "beta_p": 5.0, "rho_p": 0.05,
        "learnable_threshold": True,
        "learnable_beta": True,
        "use_hf_enhancement": True,
        "use_edge_refinement": True,
        "init_hf_alpha": 0.15,
        "max_hf_alpha": 2.0,
        "max_edge_residual": 0.12,
        "max_max_edge_residual": 0.15,
        "activation": "silu",
        "use_detail_enhancement": False,
        "texture_kernel_size": 7,
        "init_texture_weight": 0.3,
        "learnable_texture_weight": True,
        "use_phase_gate": True,
        "use_amplitude_gate": True,
        "debug": False,
    },
    "fma_energy_reg": {
        "enabled": True, "target_energy": 0.30,
        "weight_stage1": 0.10, "weight_stage2": 0.06, "weight_stage3": 0.02,
    },
    "use_ema": False,                   # True also requires "ema_decay"
}
