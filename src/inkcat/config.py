"""Hardware profiles, model specifications, and parameter/memory estimation.

Pure standard library. Zero external runtime dependencies.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass(frozen=True)
class HardwareProfile:
    """Description of a training hardware target."""

    name: str
    display_name: str
    unified_memory_gb: float
    recommended_backend: str
    usable_memory_fraction: float
    supports_bf16: bool
    supports_mps: bool


HARDWARE_PRESETS: Dict[str, HardwareProfile] = {
    "m5p-64g": HardwareProfile(
        name="m5p-64g",
        display_name="Mac mini M5 Pro 64 GB",
        unified_memory_gb=64.0,
        recommended_backend="mlx",
        usable_memory_fraction=0.75,
        supports_bf16=True,
        supports_mps=True,
    ),
    "m2u-192g": HardwareProfile(
        name="m2u-192g",
        display_name="Mac Studio M2 Ultra 192 GB",
        unified_memory_gb=192.0,
        recommended_backend="mlx",
        usable_memory_fraction=0.80,
        supports_bf16=True,
        supports_mps=True,
    ),
    "colab-t4-16g": HardwareProfile(
        name="colab-t4-16g",
        display_name="Colab Tesla T4 16 GB",
        unified_memory_gb=16.0,
        recommended_backend="torch-cuda",
        usable_memory_fraction=0.85,
        supports_bf16=False,
        supports_mps=False,
    ),
    "cpu-dev": HardwareProfile(
        name="cpu-dev",
        display_name="Local CPU Dev",
        unified_memory_gb=16.0,
        recommended_backend="torch-cpu",
        usable_memory_fraction=0.50,
        supports_bf16=False,
        supports_mps=False,
    ),
}


@dataclass(frozen=True)
class ModelSpec:
    """Transformer model specification (RoPE + GQA + SwiGLU + RMSNorm).

    Optional vision encoder flag.  ``languages`` lists supported ISO codes.
    """

    name: str
    vocab_size: int
    hidden_size: int
    num_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    intermediate_size: int
    max_position_embeddings: int
    tie_word_embeddings: bool
    vision_enabled: bool
    languages: Tuple[str, ...] = field(default_factory=lambda: ("zh", "en"))


MODEL_PRESETS: Dict[str, ModelSpec] = {
    "inkcat-0.2-nano": ModelSpec(
        name="inkcat-0.2-nano",
        vocab_size=32000,
        hidden_size=768,
        num_layers=16,
        num_attention_heads=12,
        num_key_value_heads=4,
        intermediate_size=2100,
        max_position_embeddings=4096,
        tie_word_embeddings=False,
        vision_enabled=False,
        languages=("zh", "en"),
    ),  # ~150M parameters
    "inkcat-0.2-mini": ModelSpec(
        name="inkcat-0.2-mini",
        vocab_size=32000,
        hidden_size=1536,
        num_layers=24,
        num_attention_heads=24,
        num_key_value_heads=8,
        intermediate_size=4032,
        max_position_embeddings=8192,
        tie_word_embeddings=False,
        vision_enabled=False,
        languages=("zh", "en"),
    ),  # ~695M parameters, M5P 64G sweet spot
    "inkcat-0.2-base": ModelSpec(
        name="inkcat-0.2-base",
        vocab_size=32000,
        hidden_size=2048,
        num_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        intermediate_size=5760,
        max_position_embeddings=8192,
        tie_word_embeddings=False,
        vision_enabled=True,
        languages=("zh", "en"),
    ),  # ~1.6B parameters, M5P LoRA / M2U full-param
    "inkcat-0.2-pro": ModelSpec(
        name="inkcat-0.2-pro",
        vocab_size=32000,
        hidden_size=3072,
        num_layers=36,
        num_attention_heads=32,
        num_key_value_heads=16,
        intermediate_size=8192,
        max_position_embeddings=131072,
        tie_word_embeddings=False,
        vision_enabled=True,
        languages=("zh", "en", "ja", "ko", "fr", "es"),
    ),  # ~3.9B parameters, M2U 192G flagship
}


def estimate_parameter_count(spec: ModelSpec) -> int:
    """Estimate total trainable parameter count for a :class:`ModelSpec`.

    Counts token embeddings, per-layer attention (QKV + output), two RMSNorms,
    SwiGLU MLP (gate/up/down), the LM head unless tied, and an approximate
    vision encoder when ``vision_enabled`` is set.
    """
    if not isinstance(spec, ModelSpec):
        raise TypeError("spec must be a ModelSpec instance")

    total = spec.vocab_size * spec.hidden_size
    kv_dim = spec.hidden_size * spec.num_key_value_heads // spec.num_attention_heads
    for _ in range(spec.num_layers):
        total += spec.hidden_size * (spec.hidden_size + 2 * kv_dim)  # QKV projections
        total += spec.hidden_size * spec.hidden_size                  # attention output
        total += 2 * spec.hidden_size                                 # 2 x RMSNorm
        total += 3 * spec.hidden_size * spec.intermediate_size        # SwiGLU MLP
    if not spec.tie_word_embeddings:
        total += spec.vocab_size * spec.hidden_size  # LM head
    if spec.vision_enabled:
        total += spec.hidden_size * spec.hidden_size * 4  # vision encoder (approx.)
    return int(total)


_PRECISION_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4, "int8": 1}
_OPTIMIZER_STATE_BYTES = {"adamw": 8, "sgd": 4, "adafactor": 4}
_BYTES_PER_GB = 1024 ** 3


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return value


def estimate_training_memory_gb(
    spec: ModelSpec,
    hardware: HardwareProfile | str,
    *,
    batch_size: int = 2,
    seq_len: int = 4096,
    precision: str = "bf16",
    optimizer: str = "adamw",
    lora_rank: int = 0,
    gradient_checkpointing: bool = True,
) -> dict:
    """Estimate per-device training memory in GB.

    Strictly rejects booleans where integers are expected, non-positive or
    non-finite numbers, and unknown precision/optimizer names.
    """
    if not isinstance(spec, ModelSpec):
        raise TypeError("spec must be a ModelSpec instance")
    if isinstance(hardware, str):
        if hardware not in HARDWARE_PRESETS:
            raise KeyError(f"unknown hardware preset: {hardware!r}")
        hardware = HARDWARE_PRESETS[hardware]
    if not isinstance(hardware, HardwareProfile):
        raise TypeError("hardware must be a HardwareProfile or preset name")

    _validate_positive_int(batch_size, "batch_size")
    _validate_positive_int(seq_len, "seq_len")
    if isinstance(lora_rank, bool) or not isinstance(lora_rank, int):
        raise TypeError("lora_rank must be an integer")
    if lora_rank < 0:
        raise ValueError("lora_rank must be >= 0")
    if precision not in _PRECISION_BYTES:
        raise ValueError(f"unsupported precision: {precision!r}")
    if optimizer not in _OPTIMIZER_STATE_BYTES:
        raise ValueError(f"unsupported optimizer: {optimizer!r}")
    if not isinstance(gradient_checkpointing, bool):
        raise TypeError("gradient_checkpointing must be a bool")
    for label, value in (
        ("unified_memory_gb", hardware.unified_memory_gb),
        ("usable_memory_fraction", hardware.usable_memory_fraction),
    ):
        if not math.isfinite(value):
            raise ValueError(f"hardware.{label} must be finite, got {value}")

    param_bytes = _PRECISION_BYTES[precision]
    total_params = estimate_parameter_count(spec)

    def to_gb(bytes_value: int) -> float:
        return bytes_value / _BYTES_PER_GB

    weights_gb = to_gb(total_params * param_bytes)

    if lora_rank > 0:
        # LoRA adapters on the four attention projections per layer.
        trainable_params = spec.num_layers * 8 * spec.hidden_size * lora_rank
    else:
        trainable_params = total_params

    grads_gb = to_gb(trainable_params * param_bytes)
    optimizer_gb = to_gb(trainable_params * _OPTIMIZER_STATE_BYTES[optimizer])

    activation_bytes = (
        batch_size * seq_len * spec.hidden_size * spec.num_layers * param_bytes * 4
    )
    if gradient_checkpointing:
        activation_bytes = int(activation_bytes * 0.5)
    activations_gb = to_gb(activation_bytes)

    total_gb = weights_gb + grads_gb + optimizer_gb + activations_gb
    usable_budget_gb = hardware.unified_memory_gb * hardware.usable_memory_fraction
    fits_hardware = total_gb <= usable_budget_gb
    headroom_gb = usable_budget_gb - total_gb

    return {
        "weights_gb": weights_gb,
        "grads_gb": grads_gb,
        "optimizer_gb": optimizer_gb,
        "activations_gb": activations_gb,
        "total_gb": total_gb,
        "usable_budget_gb": usable_budget_gb,
        "fits_hardware": bool(fits_hardware),
        "headroom_gb": headroom_gb,
    }
