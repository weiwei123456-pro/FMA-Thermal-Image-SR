# configs/sf_refined.py
"""
Spatial-fusion baseline with post-processing (variant M2).

As sf_core.py, but the post-processing modules are kept.
"""
from configs._derive import derive

_NO_DIV = {"fma_diversity": 0.0}

CONFIG = derive("sf_refined",
                model={"num_fma_stages": 0},
                loss_weights={"stage1": _NO_DIV, "stage2": _NO_DIV, "stage3": _NO_DIV},
                extra={"fma_energy_reg": {"enabled": False}})
