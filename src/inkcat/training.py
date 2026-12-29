"""Training plans and checkpoint manifests (pure stdlib)."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .config import (
    HardwareProfile,
    HARDWARE_PRESETS,
    ModelSpec,
    MODEL_PRESETS,
    estimate_training_memory_gb,
)

TRAINING_STAGES: tuple[str, ...] = (
    "pretrain",
    "vision_align",
    "sft",
    "rl_reasoning",
    "agent_sft",
)

# Supported optimizers for full-param training; "adafactor" is the
# bitsandbytes-free path that keeps ~1 byte of state per parameter.
SUPPORTED_OPTIMIZERS: tuple[str, ...] = ("adamw", "adamw8bit", "adafactor", "sgd")


def _resolve_precision(precision: str | None, hardware: HardwareProfile) -> str:
    """Resolve the effective precision: T4 (no bf16) always falls back to fp16."""
    if precision is not None:
        return precision
    return "bf16" if hardware.supports_bf16 else "fp16"


def build_training_plan(
    model_name: str,
    hardware_name: str,
    *,
    stage: str = "pretrain",
    seq_len: int = 4096,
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

    When ``precision`` is not given it defaults to ``"bf16"`` on bf16-capable
    hardware and ``"fp16"`` elsewhere (so Tesla T4 never gets invalid bf16).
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
    precision = _resolve_precision(precision, hardware)

    memory = estimate_training_memory_gb(
        spec,
        hardware,
        batch_size=micro_batch_size,
        seq_len=seq_len,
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
        "micro_batch_size": micro_batch_size,
        "grad_accum_steps": grad_accum_steps,
        "effective_batch_tokens": micro_batch_size * grad_accum_steps * seq_len,
        "precision": precision,
        "optimizer": optimizer,
        "chunked_ce": chunked_ce,
        "lora_rank": lora_rank,
        "gradient_checkpointing": gradient_checkpointing,
        "parameter_estimate": estimate_parameter_count_for(spec),
        "recommended_backend": hardware.recommended_backend,
        "memory_estimate_gb": memory,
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
    """Build a checkpoint manifest with symlink guard and SHA-256."""
    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.is_symlink():
        raise ValueError(f"refusing to manifest symlink: {checkpoint_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")
    if stage not in TRAINING_STAGES:
        raise ValueError(f"unknown stage: {stage!r}")
    if not isinstance(step, int) or isinstance(step, bool) or step < 0:
        raise ValueError("step must be a non-negative integer")

    digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    return {
        "schema_version": "inkcat-checkpoint-manifest-v2",
        "model_name": model_name,
        "step": step,
        "stage": stage,
        "backend": backend,
        "path": str(checkpoint_path),
        "sha256": digest,
    }
