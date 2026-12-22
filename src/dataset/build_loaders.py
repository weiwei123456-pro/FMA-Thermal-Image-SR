# src/dataset/build_loaders.py
# -*- coding: utf-8 -*-
"""
DataLoader factory.

- Passes use_patch and patch_size to the dataset
- Reads the validation augmentation level from the config
- Supports all configuration options
"""

import os
from src.dataset.fma_dataset import make_loader
import torch
import numpy as np
import random

def _seed_worker(worker_id):
    """
    Give every DataLoader worker process its own random seed.
    Called once in each worker process.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
# ==================================================

def create_loaders(config, seed, scale):
    """
    Create the training, validation and test data loaders.

    Args:
        config: configuration dict; all of these entries are required:
            - data_root, batch_size, val_batch_size, test_batch_size
            - use_patch, patch_size (training crops; validation and test use full images)
            - augmentation_level (training), val_augmentation_level (validation and test)
            - num_workers, pin_memory
        seed: random seed
        scale: super-resolution factor

    Returns:
        train_loader, val_loader, test_loader
    """

    # ========== Read parameters from config ==========

    # Data augmentation
    train_aug_level = config["augmentation_level"]
    val_aug_level = config["val_augmentation_level"]

    # Patch training
    use_patch = config["use_patch"]
    patch_size = config["patch_size"]

    # Other parameters
    num_workers = config["num_workers"]
    pin_memory = config["pin_memory"]

    # Degradation parameters, only read with augmentation_level "CUSTOM"
    custom_aug_config = config.get("custom_aug_config")

    # ========== Print configuration ==========
    print(f"  [build_loaders] config:")
    print(f"    use_patch: {use_patch}")
    print(f"    patch_size: {patch_size}")
    print(f"    train_aug: {train_aug_level}")
    print(f"    val_aug: {val_aug_level}")  # show validation augmentation

    # ========== Build the training loader ==========
    g_train = torch.Generator()
    g_train.manual_seed(seed)  # uses the experiment seed passed in
    train_loader = make_loader(
        root_split=os.path.join(config["data_root"], "train"),
        batch_size=config["batch_size"],
        split="train",
        scale=scale,
        # Patch-training parameters
        use_patch=use_patch,
        patch_size=patch_size,
        # Data augmentation
        augmentation_level=train_aug_level,
        custom_aug_config=custom_aug_config,
        # Other parameters
        global_seed=seed,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=True,
        # --- Two lines added below ---
        worker_init_fn=_seed_worker,
        generator=g_train,
    )

    # ========== Build the validation loader ==========
    g_val = torch.Generator()
    g_val.manual_seed(seed + 12345)  # distinct seed for validation (not required, just clearer)
    val_loader = make_loader(
        root_split=os.path.join(config["data_root"], "val"),
        batch_size=config["val_batch_size"],
        split="val",
        scale=scale,
        # Validation does not use patches (full-image validation)
        use_patch=False,
        # Validation augmentation level read from config!
        augmentation_level=val_aug_level,
        # Other parameters
        global_seed=seed,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=False,
        # --- Two lines added below ---
        worker_init_fn=_seed_worker,
        generator=g_val,
    )

    # ========== Build the test loader ==========
    g_test = torch.Generator()
    g_test.manual_seed(seed + 54321)  # distinct seed for testing
    test_loader = make_loader(
        root_split=os.path.join(config["data_root"], "test"),
        batch_size=config["test_batch_size"],
        split="test",
        scale=scale,
        # Test does not use patches (full-image testing)
        use_patch=False,
        # Test augmentation level matches validation
        augmentation_level=val_aug_level,
        # Other parameters
        global_seed=seed,
        num_workers=num_workers,
        pin_memory=pin_memory,
        shuffle=False,
        # --- Two lines added below ---
        worker_init_fn=_seed_worker,
        generator=g_test,
    )

    return train_loader, val_loader, test_loader