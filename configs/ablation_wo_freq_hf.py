# configs/ablation_wo_freq_hf.py
"""Loss ablation (variant L7): FMA-Refined without the high-frequency loss."""
from configs._derive import derive

_NO_HF = {"freq_high": 0.0}

CONFIG = derive("ablation_wo_freq_hf",
                loss_weights={"stage1": _NO_HF, "stage2": _NO_HF, "stage3": _NO_HF})
