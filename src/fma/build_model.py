"""
build_model.py - builds the model variant described by the config.
Fusion variants used in the ablations:
- num_fma_stages=0: spatial fusion (spatial baseline)
- num_fma_stages=1: single FMA block
- num_fma_stages=2: two stacked FMA blocks (full method)
"""

import torch.nn as nn
from src.fma.model import OptimizedFMA_SR


MODEL_KEYS = (
    "feat_ch",
    "num_rrdb_guidance",
    "num_fma_stages",
    "beta_m",
    "rho_m",
    "beta_p",
    "rho_p",
    "learnable_threshold",
    "learnable_beta",
    "use_hf_enhancement",
    "use_edge_refinement",
    "init_hf_alpha",
    "max_hf_alpha",
    "max_edge_residual",
    "max_max_edge_residual",
    "activation",
    "use_detail_enhancement",
    "texture_kernel_size",
    "init_texture_weight",
    "learnable_texture_weight",
    "use_phase_gate",
    "use_amplitude_gate",
    "debug",
)


def create_stable_model(scale: int, config: dict) -> nn.Module:
    """
    Create an FMA-SR model.

    Args:
        scale: upsampling factor (2, 4, 8)
        config: CONFIG["model"]; must contain exactly the entries of MODEL_KEYS

    Returns:
        OptimizedFMA_SR instance
    """
    # Every architecture entry must be given in the config (no defaults).
    missing = [k for k in MODEL_KEYS if k not in config]
    if missing:
        raise KeyError(f"config['model'] is missing: {missing}")
    unknown = [k for k in config if k not in MODEL_KEYS]
    if unknown:
        raise KeyError(f"config['model'] has unknown entries: {unknown}")
    feat_ch = config["feat_ch"]
    num_rrdb_guidance = config["num_rrdb_guidance"]
    num_fma_stages = config["num_fma_stages"]
    beta_m = config["beta_m"]
    rho_m = config["rho_m"]
    beta_p = config["beta_p"]
    rho_p = config["rho_p"]
    learnable_threshold = config["learnable_threshold"]
    learnable_beta = config["learnable_beta"]
    use_hf_enhancement = config["use_hf_enhancement"]
    use_edge_refinement = config["use_edge_refinement"]
    init_hf_alpha = config["init_hf_alpha"]
    max_hf_alpha = config["max_hf_alpha"]
    max_edge_residual = config["max_edge_residual"]
    max_max_edge_residual = config["max_max_edge_residual"]
    activation = config["activation"]
    use_detail_enhancement = config["use_detail_enhancement"]
    texture_kernel_size = config["texture_kernel_size"]
    init_texture_weight = config["init_texture_weight"]
    learnable_texture_weight = config["learnable_texture_weight"]
    use_phase_gate = config["use_phase_gate"]
    use_amplitude_gate = config["use_amplitude_gate"]
    debug = config["debug"]

    # ===== Create the model (only supported parameters passed) =====
    model = OptimizedFMA_SR(
        scale=scale,
        feat_ch=feat_ch,
        num_rrdb_guidance=num_rrdb_guidance,
        num_fma_stages=num_fma_stages,
        beta_m=beta_m,
        rho_m=rho_m,
        beta_p=beta_p,
        rho_p=rho_p,
        learnable_threshold=learnable_threshold,
        learnable_beta=learnable_beta,
        debug=debug,
        activation=activation,
        use_hf_enhancement=use_hf_enhancement,
        use_edge_refinement=use_edge_refinement,
        init_hf_alpha=init_hf_alpha,
        max_hf_alpha=max_hf_alpha,
        max_edge_residual=max_edge_residual,
        max_max_edge_residual=max_max_edge_residual, 
        use_detail_enhancement=use_detail_enhancement,
        texture_kernel_size=texture_kernel_size,
        init_texture_weight=init_texture_weight,
        learnable_texture_weight=learnable_texture_weight,
        use_phase_gate=use_phase_gate,
        use_amplitude_gate=use_amplitude_gate,   # amplitude-gate ablation flag
    )

    # ===== Model-structure report =====
    print("\n" + "=" * 60)
    print("                 Model Build Report")
    print("=" * 60)
    print(f"Config source      : {__file__}")
    print(f"Scale              : {scale}x")
    print("-" * 60)

    # Fusion mode
    if num_fma_stages == 0:
        fusion_mode = "Spatial (Baseline)"
    elif num_fma_stages == 1:
        fusion_mode = "FMA-1 (Single)"
    else:
        fusion_mode = "FMA-2 (Double, Full)"
    print(f"Fusion Mode        : {fusion_mode}")
    print(f"FMA stages         : {num_fma_stages}")

    # Check the modules actually created
    num_fma = len(model.fma_blocks) if hasattr(model, 'fma_blocks') else 0
    num_spatial = len(model.spatial_blocks) if hasattr(model, 'spatial_blocks') else 0

    print(f"FMA blocks         : {num_fma}")
    print(f"Spatial blocks     : {num_spatial}")
    print("-" * 60)
    print(f"RRDB (guidance)    : {len(model.guidance_backbone)} blocks")
    print(f"Feature channels   : {feat_ch}")
    print(f"Learnable rho/beta      : {learnable_threshold}, {learnable_beta}")
    print(f"HF Enhancement     : {use_hf_enhancement}  (max_alpha={max_hf_alpha}, learnable)")
    print(f"Edge Refinement    : {use_edge_refinement}  (init_residual={max_edge_residual} -> learnable up to {max_max_edge_residual})")
    print(f"Phase Gate         : {use_phase_gate}  {'(full FMA)' if use_phase_gate else 'ablation: disabled, amplitude-only SE attention'}")
    print(f"Amplitude Gate     : {use_amplitude_gate}  {'(full FMA)' if use_amplitude_gate else 'ablation: disabled, HF gate fixed to 1'}")
    print(f"Detail Enhancement : {use_detail_enhancement}")
    print(f"Texture kernel     : {texture_kernel_size}, init_weight={init_texture_weight}")
    print("-" * 60)

    # Parameter statistics
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Per-module statistics
    if num_fma > 0:
        fma_params = sum(p.numel() for p in model.fma_blocks.parameters())
        print(f"FMA params         : {fma_params / 1e3:.1f} K")
    if num_spatial > 0:
        spatial_params = sum(p.numel() for p in model.spatial_blocks.parameters())
        print(f"Spatial params     : {spatial_params / 1e3:.1f} K")

    print("-" * 60)
    print(f"Total params       : {total_params / 1e6:.3f} M")
    print(f"Trainable params   : {trainable_params / 1e6:.3f} M")
    print("=" * 60 + "\n")

    return model