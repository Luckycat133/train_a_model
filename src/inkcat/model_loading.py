"""Shared active-model materialization and validated weight installation.

No Torch import here. Numerical callers supply their runtime and factory.
"""
from __future__ import annotations

from .checkpoints import validate_model_state
from .weight_artifacts import validate_weight_tensors


def build_runtime_model(factory, spec, device, *, checkpoint_layout=False):
    """Use native FP32 runtime layout; preserve injected/legacy factory API."""
    native = getattr(factory, "_for_runtime", None)
    if callable(native):
        return native(spec, device, checkpoint_layout=checkpoint_layout)
    return factory(spec).to(device)


def can_skip_resume_initialization(artifact, optimizer) -> bool:
    """All CPU initialization RNG draws must be replaced by saved RNG state.

    Keep the old constructor for legacy RNG-less resume and the optional
    8-bit backend, whose constructor behavior is not part of this contract.
    """
    return (artifact is not None and "rng_state_dict" in artifact.payload
            and optimizer in ("adamw", "sgd", "adafactor"))


def install_validated_weights(artifact, model, torch_module) -> None:
    """Copy the already FP32-validated weight artifact, never adopt its storage."""
    current = model.state_dict()
    validate_model_state(artifact.state, current)
    # Native runtimes have explicit FP32 storage. If an alternate factory
    # actually chooses a different dtype, recheck representability at that
    # destination rather than silently narrowing finite weights to infinity.
    tensor_type = getattr(torch_module, "Tensor", None)
    if isinstance(tensor_type, type) and any(
        isinstance(value, tensor_type) and value.dtype != torch_module.float32
        for value in current.values()
    ):
        validate_weight_tensors(artifact.state, torch_module, target_state=current)
    artifact.check()
    model.load_state_dict(artifact.state, strict=True)
    artifact.check()
