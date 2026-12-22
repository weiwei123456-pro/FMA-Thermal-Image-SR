# configs/ablation_no_hf_gates.py
"""Gate ablation ("No HF gates"): FMA-Refined with both high-frequency gates disabled."""
from configs._derive import derive

CONFIG = derive("ablation_no_hf_gates",
                model={"use_phase_gate": False, "use_amplitude_gate": False})
