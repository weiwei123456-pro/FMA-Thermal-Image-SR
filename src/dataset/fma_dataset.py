# src/dataset/fma_dataset.py
# -*- coding: utf-8 -*-
"""
FMA dataset with realistic degradation (LR generated on the fly).
=================================================================

1. No pre-computed LR images are used
2. Degradation pipeline: HR thermal -> Gaussian blur -> area downsampling -> Gaussian noise
3. Training split: randomised blur and noise
4. Validation/test splits: fixed blur and noise (reproducible)
5. Patch training supported (only HR is cropped; LR is derived from the crop)
6. The RGB guide is not degraded
"""

import os
import math
import random
import numpy as np
from glob import glob
from typing import Optional, List, Dict, Any

from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ============================================================
#                    Preset augmentation configs (controls degradation strength only)
# ============================================================

AUGMENTATION_PRESETS = {
    "NONE": {
        "enable_noise": False,
        "enable_psf": False,
        "noise_range": (0, 0),
        "psf_radius": 0,
    },

    # Recommended: realistic-degradation preset
    "REALISTIC_LIGHT": {
        "enable_noise": True,
        "enable_psf": True,
        "noise_range": (0.015, 0.025),
        "psf_radius": 1.0,
    },
    "REALISTIC_MEDIUM": {
        "enable_noise": True,
        "enable_psf": True,
        "noise_range": (0.025, 0.035),
        "psf_radius": 1.2,
    },
    "REALISTIC": {
        "enable_noise": True,
        "enable_psf": True,
        "noise_range": (0.035, 0.045),
        "psf_radius": 1.5,
    },
    "REALISTIC_HEAVY": {
        "enable_noise": True,
        "enable_psf": True,
        "noise_range": (0.045, 0.055),
        "psf_radius": 2.0,
    },
}


# ============================================================
#                    Basic I/O helpers
# ============================================================

def _imread_rgb(path: str) -> torch.Tensor:
    """Read an RGB image, return a normalized [3, H, W] tensor"""
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32)
    return torch.from_numpy(arr).permute(2, 0, 1).div_(255.0).contiguous()


def _imread_gray(path: str) -> torch.Tensor:
    """Read a grayscale image, return a normalized [1, H, W] tensor"""
    img = Image.open(path).convert("L")
    arr = np.asarray(img, dtype=np.float32)
    return torch.from_numpy(arr).unsqueeze(0).div_(255.0).contiguous()

def _gaussian_noise(x: torch.Tensor, sigma: float, seed: int) -> torch.Tensor:
    """Add Gaussian noise"""
    if sigma <= 0:
        return x
    torch.manual_seed(seed)
    noise = torch.randn_like(x) * sigma
    return torch.clamp(x + noise, 0.0, 1.0)


def _gaussian_blur_tensor(x: torch.Tensor, radius: float) -> torch.Tensor:
    """
    Gaussian blur implemented in PyTorch (avoids the unintuitive PIL radius).
    radius: standard deviation (sigma) of the Gaussian kernel
    """
    if radius <= 0:
        return x

    device = x.device
    x = x.cpu()

    # Build the 1D Gaussian kernel
    kernel_size = int(2 * math.ceil(3 * radius) + 1)
    ax = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
    gauss = torch.exp(-0.5 * (ax / radius) ** 2)
    gauss = gauss / gauss.sum()

    # Convert to 2D separable convolution kernels
    kernel_1d = gauss.unsqueeze(0).unsqueeze(0)  # [1, 1, K]

    # Vertical convolution
    pad_v = kernel_size // 2
    x_pad = F.pad(x, (0, 0, pad_v, pad_v), mode='reflect')
    x_vert = F.conv2d(x_pad, kernel_1d.unsqueeze(-1), groups=1)

    # Horizontal convolution
    pad_h = kernel_size // 2
    x_pad = F.pad(x_vert, (pad_h, pad_h, 0, 0), mode='reflect')
    kernel_2d = kernel_1d.unsqueeze(-1).transpose(-1, -2)
    x_blur = F.conv2d(x_pad, kernel_2d, groups=1)

    return x_blur.to(device)


# ============================================================
#                    FMADataset main class
# ============================================================

class FMADataset(Dataset):
    """
    FMA-SR dataset (realistic degradation, LR generated on the fly).

    Expected directory layout:
        root/
          |-- RGB/       # optional RGB guidance images
          `-- HRIR/      # high-resolution thermal images

    No LRIR{scale}/ folder is needed.
    """

    def __init__(
            self,
            root_split: str,
            split: str,
            *,
            use_patch: bool,
            scale: int = 4,
            patch_size: int = 128,
            augmentation_level: str = "NONE",
            custom_aug_config: Optional[Dict[str, Any]] = None,
            epoch_ref: Optional[List[int]] = None,
            global_seed: int = 2025,
    ):
        self.root = root_split
        self.split = split
        self.scale = int(scale)
        self.patch_size = patch_size
        self.lr_patch_size = patch_size // scale
        self.epoch_ref = epoch_ref if epoch_ref else [1]
        self.global_seed = int(global_seed)

        self.use_patch = use_patch

        # Resolve the augmentation config
        self.augmentation_level = augmentation_level.upper()
        if self.augmentation_level == "CUSTOM" and custom_aug_config:
            self.aug_config = custom_aug_config
        elif self.augmentation_level in AUGMENTATION_PRESETS:
            self.aug_config = AUGMENTATION_PRESETS[self.augmentation_level]
        else:
            raise ValueError(f"unknown augmentation level '{augmentation_level}'")

        # Scan files (only RGB and HRIR are loaded)
        rgb_dir = os.path.join(root_split, "RGB")
        hr_dir = os.path.join(root_split, "HRIR")

        rgb_list = sorted(glob(os.path.join(rgb_dir, "*.png"))) + \
                   sorted(glob(os.path.join(rgb_dir, "*.jpg")))

        hr_list = glob(os.path.join(hr_dir, "*.png")) + glob(os.path.join(hr_dir, "*.jpg"))

        # Every RGB image needs an HRIR image of the same file name and vice versa
        rgb_names = {os.path.basename(p) for p in rgb_list}
        hr_names = {os.path.basename(p) for p in hr_list}
        if not rgb_names or rgb_names != hr_names:
            only_rgb, only_hr = sorted(rgb_names - hr_names), sorted(hr_names - rgb_names)
            raise RuntimeError(
                f"RGB and HRIR images in '{root_split}' do not form complete pairs: "
                f"{len(rgb_names)} RGB, {len(hr_names)} HRIR, {len(rgb_names & hr_names)} matched. "
                f"RGB without HRIR: {only_rgb[:3]}; HRIR without RGB: {only_hr[:3]}. "
                f"Expected <data_root>/<split>/RGB and <data_root>/<split>/HRIR with identical "
                f"file names (.png or .jpg).")
        triplets = [(rp, os.path.join(hr_dir, os.path.basename(rp))) for rp in rgb_list]

        self.triplets = triplets
        patch_info = f"patch={self.patch_size}" if self.use_patch else "full_image"
        print(f"[FMADataset] {split}: {len(triplets)} samples, {patch_info}, "
              f"aug={self.augmentation_level}")

    def __len__(self):
        return len(self.triplets)

    def _generate_lr_from_hr(self, hrir: torch.Tensor, idx: int, is_train: bool) -> torch.Tensor:
        """Generate LRIR dynamically from HRIR: Blur -> Downsample -> Noise"""
        cfg = self.aug_config
        seed = self.global_seed + idx
        rng = random.Random(seed)

        # 1. Blur
        psf_radius = cfg["psf_radius"]
        if psf_radius > 0:
            if is_train:
                # Training: random within the range
                radius = rng.uniform(psf_radius * 0.7, psf_radius * 1.3)
            else:
                # Validation/test: fixed value
                radius = psf_radius
            hr_blur = _gaussian_blur_tensor(hrir, radius)
        else:
            hr_blur = hrir

        # 2. Downsampling (area mode, physically reasonable)
        lr = F.interpolate(
            hr_blur.unsqueeze(0),
            scale_factor=1.0 / self.scale,
            mode='area'
        ).squeeze(0)

        # 3. Noise
        if cfg["enable_noise"]:
            noise_min, noise_max = cfg["noise_range"]
            if noise_max > 0:
                if is_train:
                    sigma = rng.uniform(noise_min, noise_max)
                else:
                    sigma = (noise_min + noise_max) / 2
                lr = _gaussian_noise(lr, sigma, seed + 9999)

        return lr

    def __getitem__(self, idx):
        rgb_path, hrir_path = self.triplets[idx]

        # Read images
        hr_rgb = _imread_rgb(rgb_path)
        hrir = _imread_gray(hrir_path)

        seed = self.global_seed + idx
        rng = random.Random(seed)

        # ========== Patch cropping (HR only) ==========
        if self.use_patch:
            _, H, W = hrir.shape
            if H < self.patch_size or W < self.patch_size:
                # Upsample until large enough
                scale_factor = max(self.patch_size / H, self.patch_size / W) * 1.1
                new_H, new_W = int(H * scale_factor), int(W * scale_factor)
                hr_rgb = F.interpolate(hr_rgb.unsqueeze(0), size=(new_H, new_W), mode='bilinear',
                                       align_corners=False).squeeze(0)
                hrir = F.interpolate(hrir.unsqueeze(0), size=(new_H, new_W), mode='bilinear',
                                     align_corners=False).squeeze(0)
                _, H, W = hrir.shape

            x = rng.randint(0, W - self.patch_size)
            y = rng.randint(0, H - self.patch_size)
            hr_rgb = hr_rgb[:, y:y + self.patch_size, x:x + self.patch_size]
            hrir = hrir[:, y:y + self.patch_size, x:x + self.patch_size]

        # ========== Generate the LR thermal input (core step) ==========
        lrir = self._generate_lr_from_hr(hrir, idx, is_train=(self.split == "train"))


        return hr_rgb.contiguous(), lrir.contiguous(), hrir.contiguous()


# ============================================================
#                    DataLoader factory (compatibility preserved)
# ============================================================

def make_loader(
        root_split: str,
        batch_size: int,
        *,
        split: str,
        use_patch: bool,
        shuffle: bool,
        scale: int = 4,
        patch_size: int = 128,
        augmentation_level: str = "NONE",
        custom_aug_config: Optional[Dict] = None,
        epoch_ref: Optional[List[int]] = None,
        global_seed: int = 2025,
        num_workers: int = 0,
        pin_memory: bool = False,
        pin_memory_device: str = "",
        worker_init_fn=None,
        generator=None,
        persistent_workers: bool = False,
        prefetch_factor: int = 2,
) -> DataLoader:
    ds = FMADataset(
        root_split=root_split,
        split=split,
        scale=scale,
        use_patch=use_patch,
        patch_size=patch_size,
        augmentation_level=augmentation_level,
        custom_aug_config=custom_aug_config,
        epoch_ref=epoch_ref,
        global_seed=global_seed if split == "train" else 2025,
    )

    kwargs = {
        "dataset": ds,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": num_workers,
        "pin_memory": pin_memory,
        "drop_last": (split == "train"),
        "persistent_workers": persistent_workers and num_workers > 0,
    }

    if pin_memory and pin_memory_device:
        kwargs["pin_memory_device"] = pin_memory_device

    if num_workers > 0:
        if generator is None:
            generator = torch.Generator()
            generator.manual_seed(global_seed + (777 if split == "train" else 0))
        kwargs["generator"] = generator
        kwargs["prefetch_factor"] = prefetch_factor

    if worker_init_fn:
        kwargs["worker_init_fn"] = worker_init_fn

    return DataLoader(**kwargs)


# ============================================================
#                    Test
# ============================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("FMADataset - realistic-degradation dynamic LR generation test")
    print("=" * 60)

    # Example: build a training loader
    loader = make_loader(
        root_split="data/KAIST/train",
        batch_size=2,
        split="train",
        scale=4,
        use_patch=True,
        shuffle=True,
        patch_size=128,
        augmentation_level="REALISTIC",
        num_workers=0,
    )

    for i, (rgb, lr, hr) in enumerate(loader):
        print(f"Batch {i}: RGB={rgb.shape}, LR={lr.shape}, HR={hr.shape}")
        if i >= 2:
            break

    print("\n[OK] Test complete! Make sure the LRIR4/ folder has been deleted.")