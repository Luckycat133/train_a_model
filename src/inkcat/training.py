"""Training plans and checkpoint manifests (pure stdlib)."""
from __future__ import annotations

from pathlib import Path

from .checkpoints import validate_step
from .weight_artifacts import ArtifactSnapshot

from .config import (
    HardwareProfile,
    HARDWARE_PRESETS,
    ModelSpec,
    MODEL_PRESETS,
    SUPPORTED_OPTIMIZERS,
    estimate_training_memory_gb,
    optimizer_state_basis,
    resolve_training_precision,
    uses_inkcat_torch_storage,
)

TRAINING_STAGES: tuple[str, ...] = (
    "pretrain",
    "vision_align",
    "sft",
    "rl_reasoning",
    "agent_sft",
)


def build_training_plan(
    model_name: str,
    hardware_name: str,
    *,
    stage: str = "pretrain",
    seq_len: int | None = None,
    micro_batch_size: int = 2,
    grad_accum_steps: int = 8,
    precision: str | None = None,
    optimizer: str = "adamw",
    lora_rank: int = 0,
    chunked_ce: bool = True,
    gradient_checkpointing: bool = True,
) -> dict:
    """Build a deterministic training plan dict.

    Returns ``schema_version="inkcat-training-plan-v2"`` with
    ``quality_passed=False`` plus memory estimates, backend, effective batch
    tokens, and parameter estimate.

    Default sequence length is 1024 for the current Torch text runner and
    4096 for future hardware/model projections, capped by the model context.
    Packed pretraining uses ``seq_len+1`` model input positions. Precision is
    compute precision (T4 FP16 autocast, CPU FP32), not parameter storage.
    """
    if model_name not in MODEL_PRESETS:
        raise KeyError(f"unknown model preset: {model_name!r}")
    if hardware_name not in HARDWARE_PRESETS:
        raise KeyError(f"unknown hardware preset: {hardware_name!r}")
    if stage not in TRAINING_STAGES:
        raise ValueError(f"unknown stage: {stage!r}")
    if optimizer not in SUPPORTED_OPTIMIZERS:
        raise ValueError(f"unsupported optimizer: {optimizer!r}")
    spec: ModelSpec = MODEL_PRESETS[model_name]
    hardware: HardwareProfile = HARDWARE_PRESETS[hardware_name]
    inkcat_torch = uses_inkcat_torch_storage(spec, hardware, lora_rank)
    precision = resolve_training_precision(precision, hardware, inkcat_torch=inkcat_torch)
    if type(grad_accum_steps) is not int or grad_accum_steps <= 0:
        raise ValueError("grad_accum_steps must be a positive integer")
    packed_extra = int(inkcat_torch and stage == "pretrain")
    if seq_len is None:
        seq_len = min(1024 if inkcat_torch else 4096, spec.max_position_embeddings - packed_extra)
    if type(seq_len) is not int or seq_len < (1 if packed_extra else 2):
        raise ValueError("seq_len must provide at least one predictable target")
    input_seq_len = seq_len + packed_extra
    if input_seq_len > spec.max_position_embeddings:
        raise ValueError(f"model input length {input_seq_len} exceeds context limit {spec.max_position_embeddings}")
    prediction_seq_len = input_seq_len - 1 if inkcat_torch else seq_len

    memory = estimate_training_memory_gb(
        spec,
        hardware,
        batch_size=micro_batch_size,
        seq_len=input_seq_len,
        prediction_seq_len=prediction_seq_len,
        precision=precision,
        optimizer=optimizer,
        lora_rank=lora_rank,
        gradient_checkpointing=gradient_checkpointing,
        chunked_ce=chunked_ce,
    )

    return {
        "schema_version": "inkcat-training-plan-v2",
        "quality_passed": False,
        "model_name": model_name,
        "hardware_name": hardware_name,
        "stage": stage,
        "seq_len": seq_len,
        "model_input_seq_len": input_seq_len,
        "micro_batch_size": micro_batch_size,
        "grad_accum_steps": grad_accum_steps,
        "effective_batch_tokens": micro_batch_size * grad_accum_steps * seq_len,
        "effective_batch_token_basis": "packed_target_positions" if packed_extra else "input_positions_upper_bound",
        "precision": precision,
        "parameter_storage_precision": "fp32" if inkcat_torch else precision,
        "optimizer": optimizer,
        "optimizer_state_basis": optimizer_state_basis(spec, hardware, optimizer, lora_rank),
        "chunked_ce": chunked_ce,
        "lora_rank": lora_rank,
        "gradient_checkpointing": gradient_checkpointing,
        "parameter_estimate": estimate_parameter_count_for(spec),
        "recommended_backend": hardware.recommended_backend,
        "memory_estimate_gb": memory,
        "memory_units": "GiB",
        "memory_estimate_basis": "inkcat_torch_fp32_parameters" if inkcat_torch else "hypothetical_precision_storage",
        "memory_estimate_measured": False,
        "memory_estimate_excludes": ["transient_workspaces", "allocator_runtime_overhead", "autocast_weight_cache", "sdpa_math_fallback"],
        "execution_supported": inkcat_torch and stage in ("pretrain", "sft"),
        "fits_hardware": memory["fits_hardware"],
        "headroom_gb": memory["headroom_gb"],
    }


def estimate_parameter_count_for(spec: ModelSpec) -> int:
    from .config import estimate_parameter_count

    return estimate_parameter_count(spec)


def build_checkpoint_manifest(
    checkpoint_path: Path,
    *,
    model_name: str,
    step: int,
    stage: str,
    backend: str,
) -> dict:
    """Stream a stable file digest; model/stage/backend are caller declarations."""
    checkpoint_path = Path(checkpoint_path)
    snapshot = ArtifactSnapshot(checkpoint_path, reject_symlink=True)
    if stage not in TRAINING_STAGES:
        raise ValueError(f"unknown stage: {stage!r}")
    validate_step(step, checkpoint_path)
    if any(not isinstance(value, str) or not value.strip() for value in (model_name, backend)):
        raise ValueError("model_name and backend must be nonblank strings")
    digest = snapshot.sha256()
    return {
        "schema_version": "inkcat-checkpoint-manifest-v2",
        "model_name": model_name,
        "step": step,
        "stage": stage,
        "backend": backend,
        "path": str(checkpoint_path),
        "sha256": digest,
        "bytes": snapshot.info.st_size,
        "metadata_basis": "caller_declared",
        "quality_passed": False,
    }
