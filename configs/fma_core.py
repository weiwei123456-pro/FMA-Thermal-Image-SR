# configs/fma_core.py
"""FMA-Core (variant M3): FMA-Refined without the two post-processing modules."""
from configs._derive import derive

CONFIG = derive("fma_core",
                model={"use_hf_enhancement": False, "use_edge_refinement": False})
