# configs/_derive.py
"""Helper used by the variant configs: copy FMA-Refined and apply a few changes."""
import copy

from configs.fma_refined import CONFIG as _FMA_REFINED


def derive(name, model=None, loss_weights=None, extra=None):
    """
    name:         variant name (stage names and log_dir)
    model:        dict of CONFIG["model"] entries to override
    loss_weights: {stage: {term: weight}} overrides of the stage loss weights
    extra:        dict of top-level CONFIG entries to override
    """
    c = copy.deepcopy(_FMA_REFINED)
    for i, stage in enumerate(("stage1", "stage2", "stage3"), start=1):
        c[stage]["name"] = f"{name}_s{i}"
    c["log_dir"] = f"checkpoints/{name}"
    if model:
        _check_keys(model, c["model"], "model")
        c["model"].update(model)
    if loss_weights:
        for stage, weights in loss_weights.items():
            _check_keys(weights, c[stage]["loss_weights"], f"{stage} loss_weights")
            c[stage]["loss_weights"].update(weights)
    if extra:
        _check_keys(extra, c, "top-level")
        c.update(copy.deepcopy(extra))
    return c


def _check_keys(overrides, base, where):
    unknown = [k for k in overrides if k not in base]
    if unknown:
        raise KeyError(f"derive(): {where} overrides unknown entries {unknown}")
