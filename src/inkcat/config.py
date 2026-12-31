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
    All dimensions are multiples of 64/128/256 for Turing ``sm_75`` Tensor
    Core alignment.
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
    "inkcat-0.2-t4-500m": ModelSpec(
        name="inkcat-0.2-t4-500m",
        vocab_size=16576,
        hidden_size=1536,
        num_layers=20,
        num_attention_heads=24,
        num_key_value_heads=4,
        intermediate_size=4096,
        max_position_embeddings=2048,
        tie_word_embeddings=True,
        vision_enabled=False,
        languages=("zh-classical", "zh"),
    ),  # ~513M parameters — active Colab T4 full-param primary
    "inkcat-0.2-t4-1b": ModelSpec(
        name="inkcat-0.2-t4-1b",
        vocab_size=16576,
        hidden_size=2048,
        num_layers=24,
        num_attention_heads=32,
        num_key_value_heads=4,
        intermediate_size=5504,
        max_position_embeddings=2048,
        tie_word_embeddings=True,
        vision_enabled=False,
        languages=("zh-classical", "zh"),
    ),  # ~1.07B parameters — Colab T4 max full-param with adafactor/adamw8bit
    "inkcat-0.2-3b": ModelSpec(
        name="inkcat-0.2-3b",
        vocab_size=65536,
        hidden_size=3072,
        num_layers=28,
        num_attention_heads=24,
        num_key_value_heads=4,
        intermediate_size=8192,
        max_position_embeddings=8192,
        tie_word_embeddings=True,
        vision_enabled=True,
        languages=("zh-classical", "zh", "en", "ja"),
    ),  # ~3.05B parameters — future M5P 64G LoRA / M2U 192G full-param
    "inkcat-0.2-7b": ModelSpec(
        name="inkcat-0.2-7b",
        vocab_size=65536,
        hidden_size=4096,
        num_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        intermediate_size=11008,
        max_position_embeddings=16384,
        tie_word_embeddings=False,
        vision_enabled=True,
        languages=("zh-classical", "zh", "en", "ja"),
    ),  # ~7.25B parameters — future M2U 192G flagship
}


def decoder_parameter_shapes(spec: ModelSpec) -> dict[str, tuple[int, ...]]:
    """Named, unique tensor layout of the current text decoder, without allocating a model."""
    for name in ("vocab_size", "hidden_size", "num_layers", "num_attention_heads",
                 "num_key_value_heads", "intermediate_size", "max_position_embeddings"):
        _validate_positive_int(getattr(spec, name), name)
    h, i = spec.hidden_size, spec.intermediate_size
    if h % spec.num_attention_heads or spec.num_attention_heads % spec.num_key_value_heads:
        raise ValueError("model attention dimensions/head counts are not divisible")
    if (h // spec.num_attention_heads) % 2:
        raise ValueError("model head dimension must be even for RoPE")
    kv_dim = h * spec.num_key_value_heads // spec.num_attention_heads
    shapes = {"embed_tokens.weight": (spec.vocab_size, h)}
    for index in range(spec.num_layers):
        prefix = f"layers.{index}."
        shapes.update({
            prefix + "input_layernorm.weight": (h,),
            prefix + "self_attn.w_qkv.weight": (h + 2 * kv_dim, h),
            prefix + "self_attn.o_proj.weight": (h, h),
            prefix + "post_attention_layernorm.weight": (h,),
            prefix + "mlp.w_gate_up.weight": (2 * i, h),
            prefix + "mlp.w_down.weight": (h, i),
        })
    shapes["norm.weight"] = (h,)
    if not spec.tie_word_embeddings:
        shapes["lm_head.weight"] = (spec.vocab_size, h)
    return shapes


def _decoder_parameter_shapes(spec: ModelSpec):
    return decoder_parameter_shapes(spec).values()


def model_spec_payload(spec: ModelSpec) -> dict:
    """Portable model identity (including non-shape context/head semantics)."""
    return {
        "name": spec.name, "vocab_size": spec.vocab_size, "hidden_size": spec.hidden_size,
        "num_layers": spec.num_layers, "num_attention_heads": spec.num_attention_heads,
        "num_key_value_heads": spec.num_key_value_heads, "intermediate_size": spec.intermediate_size,
        "max_position_embeddings": spec.max_position_embeddings, "tie_word_embeddings": spec.tie_word_embeddings,
        "vision_enabled": spec.vision_enabled, "languages": list(spec.languages),
    }


BUILTIN_MODEL_PRESETS = frozenset(MODEL_PRESETS)


def estimate_parameter_count(spec: ModelSpec) -> int:
    """Exact current text decoder count; future vision encoder is approximate."""
    if not isinstance(spec, ModelSpec):
        raise TypeError("spec must be a ModelSpec instance")
    total = sum(math.prod(shape) for shape in _decoder_parameter_shapes(spec))
    if spec.vision_enabled:
        total += spec.hidden_size * spec.hidden_size * 4  # future vision encoder (approx.)
    return total


_PRECISION_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4, "int8": 1}
SUPPORTED_OPTIMIZERS = ("adamw", "adamw8bit", "adafactor", "sgd")
# Generic planning assumptions for unimplemented/future precision storage.
# They are deliberately separate from the real Inkcat Torch optimizer states.
_OPTIMIZER_STATE_BYTES = {"adamw": 8, "adamw8bit": 2, "adafactor": 1, "sgd": 4}
# Hypothetical optimizers with a separate FP32 master copy under fp16/bf16.
_FP16_MASTER_OPTIMIZERS = {"adamw", "adamw8bit", "adafactor"}
_BYTES_PER_GB = 1024 ** 3
# Sequence-chunked CE uses one rematerialized logits chunk at a time:
# the theoretical single-buffer ratio at seq_len=1024 is 4x, not 8x.
_CHUNKED_CE_CHUNK_SEQ_LEN = 256


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return value


def uses_inkcat_torch_storage(spec: ModelSpec, hardware: HardwareProfile, lora_rank: int = 0) -> bool:
    return (hardware.recommended_backend in ("torch-cuda", "torch-cpu")
            and lora_rank == 0 and not spec.vision_enabled)


def resolve_training_precision(precision: str | None, hardware: HardwareProfile, *, inkcat_torch: bool) -> str:
    """Resolve compute precision, distinct from actual parameter storage."""
    if precision is None:
        if hardware.recommended_backend == "torch-cpu":
            precision = "fp32"
        else:
            precision = "bf16" if hardware.supports_bf16 else "fp16"
    if precision not in _PRECISION_BYTES:
        raise ValueError(f"unsupported precision: {precision!r}")
    if precision == "bf16" and not hardware.supports_bf16:
        raise ValueError(f"bf16 is not supported by {hardware.name}")
    if inkcat_torch:
        allowed = ("fp32", "fp16") if hardware.recommended_backend == "torch-cuda" else ("fp32",)
        if precision not in allowed:
            raise ValueError(f"{precision} is not supported by the current Inkcat {hardware.recommended_backend} trainer")
    return precision


def optimizer_state_basis(spec: ModelSpec, hardware: HardwareProfile, optimizer: str, lora_rank: int) -> str:
    if not uses_inkcat_torch_storage(spec, hardware, lora_rank):
        return "hypothetical_bytes_per_parameter"
    if optimizer == "adamw8bit":
        return ("adafactor_fallback_cpu" if hardware.recommended_backend == "torch-cpu"
                else "conservative_fp32_adamw_reserve_unverified_8bit")
    return {"adamw": "fp32_adamw_moments_and_steps", "adafactor": "fp32_factored_moments",
            "sgd": "sgd_without_momentum"}[optimizer]


def estimate_training_memory_gb(
    spec: ModelSpec,
    hardware: HardwareProfile | str,
    *,
    batch_size: int = 2,
    seq_len: int = 4096,
    precision: str | None = None,
    optimizer: str = "adamw",
    lora_rank: int = 0,
    gradient_checkpointing: bool = True,
    chunked_ce: bool = True,
    prediction_seq_len: int | None = None,
) -> dict:
    """Estimate training tensor sizes in GiB (legacy result keys use ``_gb``).

    The current text-only full-parameter Torch runner stores weights and grads
    in FP32 even under FP16 autocast; there is no separate master copy. AdamW
    has two FP32 moments and a scalar step per tensor, Adafactor has FP32 row/
    column moments for matrices and full moments otherwise, and SGD has no
    momentum. CUDA adamw8bit is optional and unmeasured, so reserve FP32 AdamW
    state rather than promise a quantization ratio; CPU uses Adafactor fallback.
    Future MLX/vision/LoRA shape plans retain explicitly hypothetical storage
    assumptions, not implemented training guarantees.

    The activation term is a heuristic; chunked CE budgets one FP32 logits
    buffer. ``seq_len`` describes input positions; ``prediction_seq_len`` may
    specify shifted targets separately (default: the full input size as a
    conservative shape bound). This low-level shape estimator does not check
    context limits; ``build_training_plan`` checks runnable windows. The total
    excludes transient workspaces, allocator/runtime overhead, autocast weight
    caches and SDPA fallback memory: it is not measured peak CUDA allocation.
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
    if prediction_seq_len is None:
        prediction_seq_len = seq_len
    _validate_positive_int(prediction_seq_len, "prediction_seq_len")
    if prediction_seq_len > seq_len:
        raise ValueError("prediction_seq_len cannot exceed input seq_len")
    if isinstance(lora_rank, bool) or not isinstance(lora_rank, int):
        raise TypeError("lora_rank must be an integer")
    if lora_rank < 0:
        raise ValueError("lora_rank must be >= 0")
    if optimizer not in SUPPORTED_OPTIMIZERS:
        raise ValueError(f"unsupported optimizer: {optimizer!r}")
    if not isinstance(gradient_checkpointing, bool):
        raise TypeError("gradient_checkpointing must be a bool")
    if not isinstance(chunked_ce, bool):
        raise TypeError("chunked_ce must be a bool")
    for label, value in (("unified_memory_gb", hardware.unified_memory_gb),
                         ("usable_memory_fraction", hardware.usable_memory_fraction)):
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"hardware.{label} must be finite and positive, got {value}")
    if hardware.usable_memory_fraction > 1:
        raise ValueError("hardware.usable_memory_fraction must not exceed 1")

    inkcat_torch = uses_inkcat_torch_storage(spec, hardware, lora_rank)
    precision = resolve_training_precision(precision, hardware, inkcat_torch=inkcat_torch)
    compute_bytes = _PRECISION_BYTES[precision]
    param_bytes = 4 if inkcat_torch else compute_bytes
    total_params = estimate_parameter_count(spec)

    def to_gb(bytes_value: int) -> float:
        return bytes_value / _BYTES_PER_GB

    weights_gb = to_gb(total_params * param_bytes)
    if lora_rank > 0:
        # Future LoRA adapters on four attention projections per layer.
        trainable_params = spec.num_layers * 8 * spec.hidden_size * lora_rank
    else:
        trainable_params = total_params
    grads_gb = to_gb(trainable_params * param_bytes)

    if inkcat_torch:
        shapes = tuple(_decoder_parameter_shapes(spec))
        basis = optimizer_state_basis(spec, hardware, optimizer, lora_rank)
        if basis in ("fp32_factored_moments", "adafactor_fallback_cpu"):
            optimizer_bytes = 4 * sum(sum(shape) if len(shape) == 2 else math.prod(shape) for shape in shapes)
        elif basis == "sgd_without_momentum":
            optimizer_bytes = 0
        else:
            optimizer_bytes = trainable_params * 8 + len(shapes) * 4
    else:
        optimizer_bytes_per_param = _OPTIMIZER_STATE_BYTES[optimizer]
        if optimizer in _FP16_MASTER_OPTIMIZERS and precision in ("fp16", "bf16"):
            optimizer_bytes_per_param += 4
        optimizer_bytes = trainable_params * optimizer_bytes_per_param
    optimizer_gb = to_gb(optimizer_bytes)

    activation_bytes = batch_size * seq_len * spec.hidden_size * spec.num_layers * compute_bytes * 4
    if gradient_checkpointing:
        activation_bytes //= 2
    activations_gb = to_gb(activation_bytes)
    ce_seq_len = min(prediction_seq_len, _CHUNKED_CE_CHUNK_SEQ_LEN) if chunked_ce else prediction_seq_len
    logits_gb = to_gb(batch_size * ce_seq_len * spec.vocab_size * 4)
    total_gb = weights_gb + grads_gb + optimizer_gb + activations_gb + logits_gb
    usable_budget_gb = hardware.unified_memory_gb * hardware.usable_memory_fraction
    return {
        "weights_gb": weights_gb,
        "grads_gb": grads_gb,
        "optimizer_gb": optimizer_gb,
        "activations_gb": activations_gb,
        "logits_gb": logits_gb,
        "total_gb": total_gb,
        "usable_budget_gb": usable_budget_gb,
        "fits_hardware": total_gb <= usable_budget_gb,
        "headroom_gb": usable_budget_gb - total_gb,
    }
