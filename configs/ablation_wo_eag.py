# configs/ablation_wo_eag.py
"""Loss ablation (variant L4): FMA-Refined without the edge-aware gradient loss."""
from configs._derive import derive

CONFIG = derive("ablation_wo_eag",
                loss_weights={"stage2": {"edge_aware_grad": 0.0},
                              "stage3": {"edge_aware_grad": 0.0}})
