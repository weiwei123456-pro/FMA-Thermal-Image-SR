# configs/ablation_wo_div.py
"""Loss ablation (variant L6): FMA-Refined without the FMA block-diversity loss."""
from configs._derive import derive

_NO_DIV = {"fma_diversity": 0.0}

CONFIG = derive("ablation_wo_div",
                loss_weights={"stage1": _NO_DIV, "stage2": _NO_DIV, "stage3": _NO_DIV})
