# configs/sf_core.py
"""
Spatial-fusion baseline without post-processing (variant M1).

The FMA blocks are replaced by spatial fusion (num_fma_stages=0), so the FMA
block-diversity loss and the FMA energy regulariser are disabled.
"""
from configs._derive import derive

_NO_DIV = {"fma_diversity": 0.0}

CONFIG = derive("sf_core",
                model={"num_fma_stages": 0,
                       "use_hf_enhancement": False, "use_edge_refinement": False},
                loss_weights={"stage1": _NO_DIV, "stage2": _NO_DIV, "stage3": _NO_DIV},
                extra={"fma_energy_reg": {"enabled": False}})
