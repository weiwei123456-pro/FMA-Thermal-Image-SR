# -*- coding: utf-8 -*-
"""
Training logs (CSV / JSONL), including intensity-consistency metrics.
"""

import os
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Dict


# ==================== Log-file creation ====================
def setup_logging(log_dir: str, exp_name: str):
    """
    Create a training log file with a fixed format and write the header.
    """
    os.makedirs(log_dir, exist_ok=True)

    main_log_path = os.path.join(log_dir, f"{exp_name}_train_log.csv")
    detailed_loss_path = os.path.join(log_dir, f"{exp_name}_detailed_loss.csv")

    if not os.path.exists(main_log_path):
        with open(main_log_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch", "stage", "lr",
                # Training losses (basic)
                "train_loss", "train_l1", "train_charb", "train_ssim",
                # Training losses (temperature consistency)
                "train_local_mean", "train_global_mean", "train_temp_range",
                # Training losses (texture)
                "train_grad", "train_laplacian",
                "train_edge_aware_grad", "train_new_phase_consistency",  # new

                # Training losses (frequency domain)
                "train_freq_low", "train_freq_high", "train_freq_phase",
                "train_fmag", "train_fphase",
                # Training losses (RGB guidance)
                "train_rgb_guided",
                # Training losses (misc)
                "train_mid", "train_consistency", "train_gate_reg",
                "train_high_freq_weight", "train_perceptual",
                # FMA frequency diversification
                "train_fma_diversity",
                "fma_cutoff_0", "fma_cutoff_1", "fma_cutoff_2", "fma_cutoff_gap",
                # FMA gate parameters (blocks 0/1)
                "fma0_rho_m", "fma0_rho_p", "fma0_beta_m", "fma0_beta_p", "fma0_energy",
                "fma1_rho_m", "fma1_rho_p", "fma1_beta_m", "fma1_beta_p", "fma1_energy",
                # Post-processing module parameters (HF Enhance + Edge Refine)
                "hf_enhance_cutoff", "hf_enhance_alpha", "hf_enhance_bypass",
                "edge_refine_bypass", "edge_refine_texture_w", "edge_refine_max_residual",
                # Validation metrics (basic)
                "val_psnr", "val_ssim", "val_ms_ssim", "val_lpips",
                "val_gmsd", "val_psnr_hf", "val_psnr_lf",
                "val_phase", "val_fourier",
                # Validation metrics (temperature consistency)
                "val_mean_error", "val_energy_error",
                "val_local_mae_8", "val_local_mae_16", "val_local_mae_32",
                "val_range_error", "val_max_error",
                # Validation metrics (gradient preservation)
                "val_grad_mae", "val_grad_direction",
                # Validation metrics (hotspot detection)
                "val_hotspot_iou", "val_hotspot_f1", "val_distribution_sim",
                "val_laplacian_var",  # new: texture sharpness (Laplacian variance)
                # measurement metrics
                "tim_mae", "tim_rmse", "tim_rel", "tim_snr", "tim_corr",
                # Metadata
                "best_psnr", "epoch_time_min",
                "memory_alloc_gb", "memory_reserved_gb",
            ])
            f.flush()
            os.fsync(f.fileno())

    print(f"Log file created: {main_log_path}")
    return main_log_path, detailed_loss_path


# ==================== Main training log ====================
def log_training_metrics(csv_path: Path, epoch: int, stage: str, lr: float,
                         train_metrics: Dict, val_metrics: Dict, best_psnr: float,
                         epoch_time: float, memory_alloc: float, memory_reserved: float,
                         model=None):
    # Extract FMA internals and post-processing parameters from the model (interpretability analysis)
    # Defaults to all zeros for backward compatibility (writes fine even when model=None)
    fma_params = {
        'fma0_rho_m': 0.0, 'fma0_rho_p': 0.0,
        'fma0_beta_m': 0.0, 'fma0_beta_p': 0.0, 'fma0_energy': 0.0,
        'fma1_rho_m': 0.0, 'fma1_rho_p': 0.0,
        'fma1_beta_m': 0.0, 'fma1_beta_p': 0.0, 'fma1_energy': 0.0,
        'hf_enhance_cutoff': 0.0, 'hf_enhance_alpha': 0.0, 'hf_enhance_bypass': 0.0,
        'edge_refine_bypass': 0.0, 'edge_refine_texture_w': 0.0, 'edge_refine_max_residual': 0.0,
    }
    if model is not None and hasattr(model, 'get_fma_stats'):
        stats = model.get_fma_stats() or []
        fma_idx = 0  # FMA block counter
        for s in stats:
            mtype = s.get('type', 'fma')
            if mtype == 'fma' and fma_idx < 2:
                p = f'fma{fma_idx}_'
                fma_params[p + 'rho_m']  = float(s.get('rho_m', s.get('rho', 0.0)))
                fma_params[p + 'rho_p']  = float(s.get('rho_p', 0.0))
                fma_params[p + 'beta_m'] = float(s.get('beta_m', s.get('beta', 0.0)))
                fma_params[p + 'beta_p'] = float(s.get('beta_p', 0.0))
                fma_params[p + 'energy'] = float(s.get('energy', 0.0))
                fma_idx += 1
            elif mtype == 'hf_enhance':
                fma_params['hf_enhance_cutoff'] = float(s.get('cutoff', 0.0))
                fma_params['hf_enhance_alpha']  = float(s.get('alpha', 0.0))
                fma_params['hf_enhance_bypass'] = float(s.get('bypass', 0.0))
            elif mtype == 'edge_refine':
                fma_params['edge_refine_bypass']       = float(s.get('bypass', 0.0))
                fma_params['edge_refine_texture_w']    = float(s.get('texture_weight', 0.0))
                fma_params['edge_refine_max_residual'] = float(s.get('max_residual', 0.0))

    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)

        writer.writerow([
            epoch, stage, f"{lr:.2e}",

            # ==== Training losses (basic) ====
            train_metrics.get('total', 0),
            train_metrics.get('l1', train_metrics.get('charb', 0)),
            train_metrics.get('charb', train_metrics.get('l1', 0)),
            train_metrics.get('ssim', 0),

            # ==== Training losses (temperature consistency) ====
            train_metrics.get('local_mean', 0),
            train_metrics.get('global_mean', 0),
            train_metrics.get('temp_range', 0),

            # ==== Training losses (texture) ====
            train_metrics.get('grad', 0),
            train_metrics.get('laplacian', 0),
            train_metrics.get('edge_aware_grad', 0),  # new
            train_metrics.get('new_phase_consistency', 0),  # new
            # ==== Training losses (frequency domain) ====
            train_metrics.get('freq_low', 0),
            train_metrics.get('freq_high', 0),
            train_metrics.get('freq_phase', 0),
            train_metrics.get('fmag', 0),
            train_metrics.get('fphase', 0),

            # ==== Training losses (RGB guidance) ====
            train_metrics.get('rgb_guided', 0),

            # ==== Training losses (misc) ====
            train_metrics.get('mid', 0),
            train_metrics.get('consistency', 0),
            train_metrics.get('gate_reg', 0),
            train_metrics.get('high_freq_weight', 0),
            train_metrics.get('perceptual', 0),

            # ==== FMA frequency diversification ====
            train_metrics.get('fma_diversity', 0),
            train_metrics.get('fma_cutoff_0', 0),
            train_metrics.get('fma_cutoff_1', 0),
            train_metrics.get('fma_cutoff_2', 0),
            train_metrics.get('fma_cutoff_gap', 0),

            # ==== FMA gate parameters (blocks 0/1) ====
            fma_params['fma0_rho_m'], fma_params['fma0_rho_p'],
            fma_params['fma0_beta_m'], fma_params['fma0_beta_p'],
            fma_params['fma0_energy'],
            fma_params['fma1_rho_m'], fma_params['fma1_rho_p'],
            fma_params['fma1_beta_m'], fma_params['fma1_beta_p'],
            fma_params['fma1_energy'],

            # ==== Post-processing module parameters ====
            fma_params['hf_enhance_cutoff'],
            fma_params['hf_enhance_alpha'],
            fma_params['hf_enhance_bypass'],
            fma_params['edge_refine_bypass'],
            fma_params['edge_refine_texture_w'],
            fma_params['edge_refine_max_residual'],

            # ==== Validation metrics (basic) ====
            val_metrics.get('psnr', 0),
            val_metrics.get('ssim', 0),
            val_metrics.get('ms-ssim', 0),
            val_metrics.get('lpips', 0),
            val_metrics.get('gmsd', val_metrics.get('gms', 0)),
            val_metrics.get('psnr_hf', 0),
            val_metrics.get('psnr_lf', 0),
            val_metrics.get('phase', 0),
            val_metrics.get('fourier', 0),

            # ==== Validation metrics (temperature consistency) ====
            val_metrics.get('mean_error', 0),
            val_metrics.get('energy_error', 0),
            val_metrics.get('local_mae_8', 0),
            val_metrics.get('local_mae_16', 0),
            val_metrics.get('local_mae_32', 0),
            val_metrics.get('range_error', 0),
            val_metrics.get('max_error', 0),

            # ==== Validation metrics (gradient preservation) ====
            val_metrics.get('grad_mae', 0),
            val_metrics.get('grad_direction', 0),

            # ==== Validation metrics (hotspot detection) ====
            val_metrics.get('hotspot_iou', 0),
            val_metrics.get('hotspot_f1', 0),
            val_metrics.get('distribution_sim', 0),
            val_metrics.get('laplacian_var', 0),  # new: texture sharpness

            # ==== measurement metrics ====
            val_metrics.get("tim_mae", val_metrics.get("mae", 0)),
            val_metrics.get("tim_rmse", val_metrics.get("rmse", 0)),
            val_metrics.get("tim_rel", 0),
            val_metrics.get("tim_snr", 0),
            val_metrics.get("tim_corr", 0),

            # ==== Metadata ====
            best_psnr, f"{epoch_time:.2f}",
            f"{memory_alloc:.2f}", f"{memory_reserved:.2f}",
        ])

        f.flush()
        os.fsync(f.fileno())

    # Print summary (including temperature metrics)
    mean_err = val_metrics.get('mean_error', 0)
    energy_err = val_metrics.get('energy_error', 0)
    print(f"[Log] epoch={epoch}, stage={stage}, "
          f"psnr={val_metrics.get('psnr', 0):.2f}, "
          f"mean_err={mean_err:.6f}, energy_err={energy_err:.4f}%")


def log_rho_beta(rho_beta_path, epoch, model):
    """
    Log rho_m / rho_p / beta_m / beta_p / cutoff / energy of every FMA block.
    One group of columns per FMA block, suffixed with the block index (_0, _1, _2, ...).
    """
    if not hasattr(model, "get_fma_stats"):
        return

    stats = model.get_fma_stats()

    if not stats or len(stats) == 0:
        return

    # Keep FMA blocks only (filter out hf_enhance / edge_refine etc.)
    fma_stats = [s for s in stats if s.get('type', 'fma') == 'fma']
    if not fma_stats:
        return

    file_exists = os.path.exists(rho_beta_path)

    with open(rho_beta_path, "a", newline='', encoding="utf-8") as f:
        writer = csv.writer(f)

        # Dynamically build the header: 6 columns per block
        if not file_exists:
            header = ["epoch"]
            for i in range(len(fma_stats)):
                header.extend([
                    f"rho_m_{i}", f"rho_p_{i}",
                    f"beta_m_{i}", f"beta_p_{i}",
                    f"cutoff_{i}", f"energy_{i}",
                ])
            writer.writerow(header)

        # Write the data row: 6 values per block
        row = [epoch]
        for s in fma_stats:
            row.append(float(s.get("rho_m", s.get("rho", 0.0))))
            row.append(float(s.get("rho_p", 0.0)))
            row.append(float(s.get("beta_m", s.get("beta", 0.0))))
            row.append(float(s.get("beta_p", 0.0)))
            row.append(float(s.get("cutoff_hf", s.get("cutoff", 0.0))))
            row.append(float(s.get("energy", 0.0)))

        writer.writerow(row)


def log_detailed_loss(loss_csv_path: Path, epoch: int, stage: str, loss_breakdown: Dict):
    """
    Log the loss decomposition (all loss terms).
    """
    file_exists = os.path.exists(loss_csv_path)
    with open(loss_csv_path, "a", newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        if not file_exists:
            # --- Extend the header to include all loss terms ---
            writer.writerow([
                "epoch", "stage",
                # Basic reconstruction
                "l1", "charb", "ssim",
                # Temperature consistency
                "local_mean", "global_mean", "temp_range",
                # Research-grade deblurring (new)
                "edge_freq", "grad", "freq_high", "freq_phase",
                # New loss terms
                "edge_aware_grad", "new_phase_consistency",
                # Supplementary texture
                "laplacian",
                # Frequency-domain terms
                "freq_low", "fmag", "fphase",
                # RGB guidance
                "rgb_guided",
                # Misc
                "mid", "consistency", "gate_reg",
                "perceptual",
                "fma1", "fma2",
                "total", "high_freq_weight"
            ])
        # --- Extend the data row to match the new header ---
        writer.writerow([
            epoch, stage,
            # Basic reconstruction
            loss_breakdown.get('l1', loss_breakdown.get('charb', 0.0)),
            loss_breakdown.get('charb', loss_breakdown.get('l1', 0.0)),
            loss_breakdown.get('ssim', 0.0),
            # Temperature consistency
            loss_breakdown.get('local_mean', 0.0),
            loss_breakdown.get('global_mean', 0.0),
            loss_breakdown.get('temp_range', 0.0),
            # Research-grade deblurring (new)
            loss_breakdown.get('edge_freq', 0.0),
            loss_breakdown.get('grad', 0.0),
            loss_breakdown.get('freq_high', 0.0),
            loss_breakdown.get('freq_phase', 0.0),
            # New loss terms
            loss_breakdown.get('edge_aware_grad', 0.0),
            loss_breakdown.get('new_phase_consistency', 0.0),
            # Supplementary texture
            loss_breakdown.get('laplacian', 0.0),
            # Frequency-domain terms
            loss_breakdown.get('freq_low', 0.0),
            loss_breakdown.get('fmag', 0.0),
            loss_breakdown.get('fphase', 0.0),
            # RGB guidance
            loss_breakdown.get('rgb_guided', 0.0),
            # Misc
            loss_breakdown.get('mid', 0.0),
            loss_breakdown.get('consistency', 0.0),
            loss_breakdown.get('gate_reg', 0.0),
            loss_breakdown.get('perceptual', 0.0),
            loss_breakdown.get("fma1", 0.0),
            loss_breakdown.get("fma2", 0.0),
            loss_breakdown.get('total', 0.0),
            loss_breakdown.get('high_freq_weight', 0.0),
        ])


# ==================== JSONL log ====================
def log_jsonl(jsonl_path: Path, epoch: int, stage: str, lr: float,
              train_metrics: Dict, val_metrics: Dict, config: Dict):
    """
    Write the JSONL training log.
    """
    entry = {
        'timestamp': datetime.now().isoformat(),
        'epoch': epoch,
        'stage': stage,
        'learning_rate': lr,
        'train_metrics': train_metrics,
        'val_metrics': val_metrics,
        # Temperature-consistency metrics extracted separately
        'thermal_consistency': {
            'mean_error': val_metrics.get('mean_error', 0),
            'energy_error': val_metrics.get('energy_error', 0),
            'local_mae_16': val_metrics.get('local_mae_16', 0),
            'range_error': val_metrics.get('range_error', 0),
        },
        'config': {
            'seed': config['seed'],
            'scale': config['scale'],
            'stage': stage
        }
    }

    with open(jsonl_path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(entry, ensure_ascii=False) + '\n')


# ==================== Resume: drop rows written after the checkpoint ====================
def trim_logs_after(epoch: int, csv_paths, jsonl_path) -> None:
    """
    Remove log rows of epochs > `epoch` (written by an interrupted run after its last
    checkpoint), so that a resumed run continues the logs without duplicates.
    CSV files must have the epoch in their first column.
    """
    for path in csv_paths:
        if not os.path.exists(path):
            continue
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        kept = rows[:1] + [r for r in rows[1:] if int(r[0]) <= epoch]
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(kept)
    if os.path.exists(jsonl_path):
        with open(jsonl_path, encoding="utf-8") as f:
            lines = [l for l in f if l.strip()]
        kept = [l for l in lines if json.loads(l)["epoch"] <= epoch]
        with open(jsonl_path, "w", encoding="utf-8") as f:
            f.writelines(kept)
