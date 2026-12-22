# configs/ablation_amp_gate_only.py
"""Gate ablation: FMA-Refined with the phase gate disabled (amplitude gate only)."""
from configs._derive import derive

CONFIG = derive("ablation_amp_gate_only",
                model={"use_phase_gate": False, "use_amplitude_gate": True})
