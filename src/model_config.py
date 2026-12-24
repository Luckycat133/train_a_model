"""Decoupled model architecture configuration and training runtime presets."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import math
from typing import Any, Dict, Mapping, Optional

from src.config._defaults import (
    DEFAULT_D_MODEL,
    DEFAULT_DIM_FEEDFORWARD,
    DEFAULT_DROPOUT,
    DEFAULT_MAX_LEN,
    DEFAULT_NHEAD,
    DEFAULT_NUM_LAYERS,
    DEFAULT_VOCAB_SIZE,
    MLA_LATENT_DIM,
    MLA_NUM_LATENT_HEADS,
    MODEL_SAVE_DIR,
    NUM_KV_HEADS,
    SWA_WINDOW_SIZE,
    USE_MLA,
    USE_SLIDING_WINDOW,
    USE_WEIGHT_TYING,
)

_MLA_CONFIG_KEYS = {"use_mla", "mla_latent_dim", "mla_num_latent_heads"}


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def _require_strict_int(name: str, value: Any, *, minimum: int = 1) -> None:
    if not _is_strict_int(value) or value < minimum:
        bound = "a positive integer" if minimum == 1 else f"an integer >= {minimum}"
        raise ValueError(f"{name} must be {bound}")


def _require_strict_bool(name: str, value: Any) -> None:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")


@dataclass
class ModelArchitectureConfig:
    """Pure structural specification for ``SimpleTransformer`` (independent of training presets)."""

    vocab_size: int = DEFAULT_VOCAB_SIZE
    d_model: int = DEFAULT_D_MODEL
    nhead: int = DEFAULT_NHEAD
    num_layers: int = DEFAULT_NUM_LAYERS
    dim_feedforward: int = DEFAULT_DIM_FEEDFORWARD
    dropout: float = DEFAULT_DROPOUT
    max_len: int = DEFAULT_MAX_LEN
    mode: str = "modern"
    num_kv_heads: Optional[int] = NUM_KV_HEADS
    use_moe: bool = False
    num_experts: int = 8
    top_k: int = 2
    rope_scaling: Optional[Dict[str, Any]] = None
    use_weight_tying: bool = USE_WEIGHT_TYING
    use_sliding_window: bool = USE_SLIDING_WINDOW
    window_size: int = SWA_WINDOW_SIZE
    use_mla: bool = USE_MLA
    mla_latent_dim: int = MLA_LATENT_DIM
    mla_num_latent_heads: int = MLA_NUM_LATENT_HEADS

    def validate(self) -> None:
        """Validate architecture invariants explicitly (safe under ``python -O``)."""
        for bool_field in ("use_moe", "use_weight_tying", "use_sliding_window", "use_mla"):
            _require_strict_bool(bool_field, getattr(self, bool_field))

        core_ints = (self.vocab_size, self.d_model, self.nhead, self.num_layers, self.dim_feedforward, self.max_len)
        if not all(_is_strict_int(v) for v in core_ints) or min(core_ints) < 1:
            raise ValueError("Model dimensions, layer count, vocab_size, and max_len must be positive integers")

        if isinstance(self.dropout, bool) or not isinstance(self.dropout, (int, float)):
            raise ValueError("dropout must be a finite probability in [0, 1)")
        if not math.isfinite(self.dropout) or not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be a finite probability in [0, 1)")

        if self.use_mla and self.mode != "modern":
            raise ValueError("MLA requires modern mode")
        if self.mode not in ("legacy", "modern"):
            raise ValueError(f"Unknown mode: {self.mode}. Use 'legacy' or 'modern'.")
        if self.d_model < self.nhead or self.d_model % self.nhead != 0:
            raise ValueError("d_model must be divisible by num_heads")

        if self.mode == "modern":
            if self.use_mla:
                if self.use_sliding_window:
                    raise ValueError("Sliding-window attention is not supported with MLA")
                if not (_is_strict_int(self.mla_latent_dim) and _is_strict_int(self.mla_num_latent_heads)):
                    raise ValueError("MLA latent_dim and num_latent_heads must be positive integers")
                if (
                    self.mla_num_latent_heads < 1
                    or self.mla_latent_dim < self.mla_num_latent_heads
                    or self.mla_latent_dim % self.mla_num_latent_heads
                    or self.nhead % self.mla_num_latent_heads
                ):
                    raise ValueError("MLA latent_dim and num_heads must divide evenly into latent groups")
            else:
                if self.num_kv_heads is not None:
                    if not _is_strict_int(self.num_kv_heads) or self.num_kv_heads < 1:
                        raise ValueError("num_kv_heads must be positive when specified")
                kv_heads = self.nhead if self.num_kv_heads is None else self.num_kv_heads
                if kv_heads > self.nhead or self.nhead % kv_heads != 0:
                    raise ValueError("num_heads must be divisible by num_kv_heads and >= num_kv_heads")
            if self.use_sliding_window:
                if not _is_strict_int(self.window_size) or self.window_size < 1:
                    raise ValueError("window_size must be positive when sliding-window attention is enabled")
            if self.use_moe:
                if not (_is_strict_int(self.num_experts) and _is_strict_int(self.top_k)):
                    raise ValueError("MoE num_experts and top_k must be integers")
                if self.num_experts < 1 or self.top_k < 1 or self.top_k > self.num_experts:
                    raise ValueError("MoE requires 1 <= top_k <= num_experts")

    def mla_metadata(self) -> Optional[Dict[str, Any]]:
        """Return serializable MLA checkpoint metadata when MLA is active."""
        if not self.use_mla:
            return None
        return {
            "use_mla": True,
            "mla_latent_dim": self.mla_latent_dim,
            "mla_num_latent_heads": self.mla_num_latent_heads,
        }

    @staticmethod
    def parse_mla_checkpoint_config(
        mla: Any,
        *,
        current_use_mla: bool = False,
        current_latent_dim: int = MLA_LATENT_DIM,
        current_num_latent_heads: int = MLA_NUM_LATENT_HEADS,
    ) -> Optional[Dict[str, Any]]:
        """Validate and reconcile serialized ``mla_config`` from a checkpoint."""
        if mla is None:
            return None
        if not (
            isinstance(mla, dict)
            and set(mla) == _MLA_CONFIG_KEYS
            and mla["use_mla"] is True
            and all(_is_strict_int(mla[k]) and mla[k] > 0 for k in ("mla_latent_dim", "mla_num_latent_heads"))
        ):
            raise ValueError("Invalid checkpoint MLA configuration")
        if current_use_mla and (current_latent_dim, current_num_latent_heads) != (
            mla["mla_latent_dim"],
            mla["mla_num_latent_heads"],
        ):
            raise ValueError("Checkpoint MLA configuration does not match supplied configuration")
        return dict(mla)

    def to_model_kwargs(self) -> Dict[str, Any]:
        """Export keyword arguments accepted by ``SimpleTransformer.__init__``."""
        return asdict(self)

    def to_block_kwargs(self) -> Dict[str, Any]:
        """Export keyword arguments accepted by ``ModernTransformerBlock.__init__``."""
        return {
            "d_model": self.d_model,
            "num_heads": self.nhead,
            "num_kv_heads": self.num_kv_heads,
            "dim_feedforward": self.dim_feedforward,
            "dropout": self.dropout,
            "use_moe": self.use_moe,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "max_seq_len": self.max_len,
            "rope_scaling": self.rope_scaling,
            "use_sliding_window": self.use_sliding_window,
            "window_size": self.window_size,
            "use_mla": self.use_mla,
            "mla_latent_dim": self.mla_latent_dim,
            "mla_num_latent_heads": self.mla_num_latent_heads,
        }

    @classmethod
    def from_source(cls, source: Any, **overrides: Any) -> "ModelArchitectureConfig":
        """Extract architecture fields from a config object or mapping, ignoring training knobs."""
        field_names = set(cls.__dataclass_fields__)
        if isinstance(source, Mapping):
            raw = dict(source)
        else:
            raw = {k: getattr(source, k) for k in field_names | {"swa_window_size"} if hasattr(source, k)}
        if "window_size" not in raw and "swa_window_size" in raw:
            raw["window_size"] = raw["swa_window_size"]
        extracted = {k: raw[k] for k in field_names if k in raw}
        extracted.update({k: v for k, v in overrides.items() if v is not None or k == "num_kv_heads"})
        return cls(**extracted)


@dataclass(frozen=True)
class TrainingPreset:
    """Deterministic training-loop preset paired with a ``ModelArchitectureConfig``."""

    architecture: ModelArchitectureConfig = field(default_factory=ModelArchitectureConfig)
    train_file: str = "examples/quick_train.jsonl"
    default_train_file_sentinel: str = "dataset/train_data_train.jsonl"
    model_save_dir: str = "quick_runs"
    context_length: int = 32
    batch_size: int = 1
    epochs: int = 1
    accumulation_steps: int = 1
    checkpoint_every: int = 1
    num_workers: int = 0
    seed: int = 42
    use_amp: bool = False
    use_checkpoint: bool = False
    use_compile: bool = False
    auto_resume: bool = False
    night_mode: bool = False

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate both paired architecture invariants and runtime loop parameters."""
        if not isinstance(self.architecture, ModelArchitectureConfig):
            raise ValueError("architecture must be a ModelArchitectureConfig instance")
        self.architecture.validate()
        for positive_field in ("context_length", "batch_size", "epochs", "accumulation_steps", "checkpoint_every"):
            _require_strict_int(positive_field, getattr(self, positive_field), minimum=1)
        _require_strict_int("num_workers", self.num_workers, minimum=0)
        if not _is_strict_int(self.seed):
            raise ValueError("seed must be an integer")
        for flag_field in ("use_amp", "use_checkpoint", "use_compile", "auto_resume", "night_mode"):
            _require_strict_bool(flag_field, getattr(self, flag_field))

    def apply_to_namespace(self, args: argparse.Namespace, *, default_save_dir: str = MODEL_SAVE_DIR) -> None:
        """Apply both architecture dimensions and runtime presets onto parsed CLI args."""
        if getattr(args, "train_file", None) == self.default_train_file_sentinel:
            args.train_file = self.train_file
        if getattr(args, "model_save_dir", None) == default_save_dir:
            args.model_save_dir = self.model_save_dir

        args.context_length = self.context_length
        args.d_model = self.architecture.d_model
        args.nhead = self.architecture.nhead
        args.num_layers = self.architecture.num_layers
        args.dim_feedforward = self.architecture.dim_feedforward
        args.window_size = self.architecture.window_size
        for optional_arch_attr in (
            "use_mla",
            "mla_latent_dim",
            "mla_num_latent_heads",
            "use_sliding_window",
            "num_kv_heads",
            "use_moe",
            "num_experts",
            "top_k",
            "mode",
            "dropout",
            "max_len",
        ):
            if hasattr(args, optional_arch_attr):
                setattr(args, optional_arch_attr, getattr(self.architecture, optional_arch_attr))

        args.num_workers = self.num_workers
        if getattr(args, "seed", None) is None:
            args.seed = self.seed
        args.batch_size = self.batch_size
        args.epochs = self.epochs
        args.accumulation_steps = self.accumulation_steps
        args.checkpoint_every = self.checkpoint_every
        args.use_amp = self.use_amp
        args.use_checkpoint = self.use_checkpoint
        args.use_compile = self.use_compile
        args.auto_resume = self.auto_resume
        args.night_mode = self.night_mode


QUICK_SMOKE_ARCHITECTURE = ModelArchitectureConfig(
    d_model=32, nhead=4, num_layers=1, dim_feedforward=64, window_size=32
)
QUICK_SMOKE_PRESET = TrainingPreset(architecture=QUICK_SMOKE_ARCHITECTURE)

__all__ = ["ModelArchitectureConfig", "TrainingPreset", "QUICK_SMOKE_ARCHITECTURE", "QUICK_SMOKE_PRESET"]
