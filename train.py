#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train FMA-SR with one of the configurations in configs/.

  python train.py --config configs.fma_refined --seed 88888 --scale 4
  python train.py --config configs.fma_refined --seed 88888 --scale 4 --resume

--resume continues an interrupted run from <log_dir>/fma_complete_seed<seed>_scale<scale>/last.pth
(written at the end of every epoch) and gives the same result as an uninterrupted run.
"""

import argparse
import importlib

from src.trainer.training_loop import complete_fma_train


def main():
    parser = argparse.ArgumentParser(description="FMA-SR training")
    parser.add_argument("--config", type=str, required=True,
                        help="config module, e.g. configs.fma_refined")
    parser.add_argument("--seed", type=int, nargs="+", required=True)
    parser.add_argument("--scale", type=int, nargs="+", required=True)
    parser.add_argument("--resume", action="store_true",
                        help="continue interrupted runs from their last.pth")
    args = parser.parse_args()

    config = importlib.import_module(args.config).CONFIG

    print("=" * 80)
    print(f"Config: {args.config} | seeds: {args.seed} | scales: {args.scale} | resume: {args.resume}")
    print("=" * 80)

    tasks = [(scale, seed) for scale in args.scale for seed in args.seed]
    for n, (scale, seed) in enumerate(tasks, start=1):
        print(f"\nTask {n}/{len(tasks)}: Scale={scale}, Seed={seed}")
        print("=" * 80)
        best_psnr = complete_fma_train(seed=seed, scale=scale, resume=args.resume, config=config)
        print(f"Best validation PSNR: {best_psnr:.2f} dB")

    print("\nAll tasks complete!")


if __name__ == "__main__":
    main()
