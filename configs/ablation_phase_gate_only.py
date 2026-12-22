# configs/ablation_phase_gate_only.py
"""Gate ablation: FMA-Refined with the amplitude gate disabled (phase gate only)."""
from configs._derive import derive

CONFIG = derive("ablation_phase_gate_only",
                model={"use_amplitude_gate": False})
