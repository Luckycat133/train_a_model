"""Configuration validation utilities for Lingmao Moyun training system.

This module provides validation functions for configuration files and parameters,
supporting multiple training modes: pretraining, SFT, and RL.
"""

import copy
import logging
import os
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple
import yaml

try:
    from src.model_config import ModelArchitectureConfig
except ImportError:
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))
    from src.model_config import ModelArchitectureConfig

try:
    from pydantic import ValidationError
    HAS_PYDANTIC = True
except ImportError:
    HAS_PYDANTIC = False

    class ValidationError(Exception):
        """Fallback validation error when pydantic is not installed."""

        def __init__(self, errors: Optional[List[Dict[str, Any]]] = None, message: str = "Validation failed"):
            super().__init__(message)
            self._errors = errors or [{"loc": (), "msg": message}]

        def errors(self) -> List[Dict[str, Any]]:
            return self._errors


def _make_fallback_schema_class(
    name: str,
    defaults: Dict[str, Any],
    subschemas: Optional[Dict[str, type]] = None,
):
    """Create an isolated fallback config class when pydantic is unavailable."""
    nested_types = dict(subschemas or {})

    class _FallbackConfig:
        def __init__(self, **kwargs: Any):
            kwargs = dict(kwargs)
            kwargs.pop("strict", None)
            for key, default_val in defaults.items():
                if key in kwargs:
                    raw_val = kwargs.pop(key)
                    target_cls = nested_types.get(key)
                    if target_cls is not None and isinstance(raw_val, dict):
                        setattr(self, key, target_cls(**raw_val))
                    elif target_cls is not None and raw_val is not None and not isinstance(raw_val, target_cls):
                        raise TypeError(f"{key}: expected mapping or {target_cls.__name__}")
                    else:
                        setattr(self, key, copy.deepcopy(raw_val))
                elif callable(default_val):
                    setattr(self, key, default_val())
                else:
                    setattr(self, key, copy.deepcopy(default_val))
            for extra_key, extra_val in kwargs.items():
                setattr(self, extra_key, copy.deepcopy(extra_val))

        def to_trainer_kwargs(self) -> Dict[str, Any]:
            training = getattr(self, "training", None)
            dataset = getattr(self, "dataset", None)
            tokenizer = getattr(self, "tokenizer", None)
            paths = getattr(self, "paths", None)
            night_mode = getattr(self, "night_mode", None)
            model = getattr(self, "model", None)
            if training is None or model is None:
                return {}
            kwargs: Dict[str, Any] = {
                "context_length": training.context_length,
                "batch_size": training.batch_size,
                "learning_rate": training.learning_rate,
                "epochs": training.epochs,
                "accumulation_steps": training.accumulation_steps,
                "max_grad_norm": training.max_grad_norm,
                "weight_decay": training.weight_decay,
                "checkpoint_every": training.checkpoint_every,
                "use_amp": training.use_amp,
                "use_compile": training.use_compile,
                "use_gradient_checkpointing": training.use_gradient_checkpointing,
                "gradient_checkpointing_ratio": training.gradient_checkpointing_ratio,
                "log_stats_interval": training.log_stats_interval,
                "train_file": getattr(dataset, "train_file", None),
                "test_file": getattr(dataset, "test_file", None),
                "tokenizer_path": getattr(tokenizer, "path", "tokenizer.json"),
                "model_save_dir": getattr(paths, "model_save_dir", "model_weights"),
                "night_mode": getattr(night_mode, "enabled", False),
            }
            if model.num_kv_heads is not None:
                kwargs["num_kv_heads"] = model.num_kv_heads
            if model.use_sliding_window:
                kwargs["use_sliding_window"] = True
                kwargs["window_size"] = model.swa_window_size
            if model.use_mla:
                kwargs["use_mla"] = True
                kwargs["mla_latent_dim"] = model.mla_latent_dim
                kwargs["mla_num_latent_heads"] = model.mla_num_latent_heads
            if model.use_moe:
                kwargs["use_moe"] = True
                kwargs["num_experts"] = model.num_experts
                kwargs["top_k"] = model.top_k
            return kwargs

        def to_model_kwargs(self) -> Dict[str, Any]:
            model = getattr(self, "model", None)
            if model is None:
                return {}
            return ModelArchitectureConfig.from_source(model).to_model_kwargs()

    _FallbackConfig.__name__ = name
    _FallbackConfig.__qualname__ = name
    return _FallbackConfig


try:
    from src.config._defaults import (
        DEFAULT_ACCUMULATION_STEPS as _DEFAULT_ACCUMULATION_STEPS,
        DEFAULT_BATCH_SIZE as _DEFAULT_BATCH_SIZE,
        DEFAULT_CHECKPOINT_EVERY as _DEFAULT_CHECKPOINT_EVERY,
        DEFAULT_CONTEXT_LENGTH as _DEFAULT_CONTEXT_LENGTH,
        DEFAULT_D_MODEL as _DEFAULT_D_MODEL,
        DEFAULT_DIM_FEEDFORWARD as _DEFAULT_DIM_FEEDFORWARD,
        DEFAULT_DROPOUT as _DEFAULT_DROPOUT,
        DEFAULT_EPOCHS as _DEFAULT_EPOCHS,
        DEFAULT_LEARNING_RATE as _DEFAULT_LEARNING_RATE,
        DEFAULT_MAX_CHUNKS as _DEFAULT_MAX_CHUNKS,
        DEFAULT_MAX_GRAD_NORM as _DEFAULT_MAX_GRAD_NORM,
        DEFAULT_MAX_LEN as _DEFAULT_MAX_LEN,
        DEFAULT_NHEAD as _DEFAULT_NHEAD,
        DEFAULT_NUM_LAYERS as _DEFAULT_NUM_LAYERS,
        DEFAULT_STRIDE as _DEFAULT_STRIDE,
        DEFAULT_VOCAB_SIZE as _DEFAULT_VOCAB_SIZE,
        DEFAULT_WEIGHT_DECAY as _DEFAULT_WEIGHT_DECAY,
        GRADIENT_CHECKPOINTING_CHUNKS as _GRADIENT_CHECKPOINTING_CHUNKS,
        GRADIENT_CHECKPOINTING_RATIO as _GRADIENT_CHECKPOINTING_RATIO,
        HEAD_DIM as _HEAD_DIM,
        LABEL_SMOOTHING as _LABEL_SMOOTHING,
        MEMMAP_THRESHOLD as _MEMMAP_THRESHOLD,
        MIN_LR_RATIO as _MIN_LR_RATIO,
        MLA_LATENT_DIM as _MLA_LATENT_DIM,
        MLA_NUM_LATENT_HEADS as _MLA_NUM_LATENT_HEADS,
        NUM_KV_HEADS as _NUM_KV_HEADS,
        SAMPLE_ARRAY_INIT_SIZE as _SAMPLE_ARRAY_INIT_SIZE,
        SWA_WINDOW_SIZE as _SWA_WINDOW_SIZE,
        TOTAL_TRAINING_STEPS as _TOTAL_TRAINING_STEPS,
        USE_CHECKPOINT as _USE_CHECKPOINT,
        USE_COMPILE as _USE_COMPILE,
        USE_MLA as _USE_MLA,
        USE_SLIDING_WINDOW as _USE_SLIDING_WINDOW,
        USE_WEIGHT_TYING as _USE_WEIGHT_TYING,
        VERSION as _DEFAULT_VERSION,
        WARMUP_STEPS as _WARMUP_STEPS,
        BATCH_LOAD_SIZE as _BATCH_LOAD_SIZE,
    )
except Exception:
    _DEFAULT_VERSION = "0.1.0"
    _DEFAULT_D_MODEL = 768
    _DEFAULT_NHEAD = 12
    _DEFAULT_NUM_LAYERS = 12
    _DEFAULT_DIM_FEEDFORWARD = 3072
    _DEFAULT_DROPOUT = 0.1
    _DEFAULT_MAX_LEN = 1024
    _DEFAULT_VOCAB_SIZE = 30000
    _NUM_KV_HEADS = None
    _HEAD_DIM = 64
    _USE_WEIGHT_TYING = True
    _USE_SLIDING_WINDOW = False
    _SWA_WINDOW_SIZE = 512
    _USE_MLA = False
    _MLA_LATENT_DIM = 128
    _MLA_NUM_LATENT_HEADS = 4
    _DEFAULT_CONTEXT_LENGTH = 512
    _DEFAULT_BATCH_SIZE = 8
    _DEFAULT_LEARNING_RATE = 5e-5
    _DEFAULT_EPOCHS = 10
    _DEFAULT_ACCUMULATION_STEPS = 4
    _DEFAULT_MAX_GRAD_NORM = 1.0
    _DEFAULT_WEIGHT_DECAY = 0.01
    _DEFAULT_CHECKPOINT_EVERY = 1
    _WARMUP_STEPS = 1000
    _TOTAL_TRAINING_STEPS = 10000
    _MIN_LR_RATIO = 0.1
    _LABEL_SMOOTHING = 0.1
    _USE_COMPILE = False
    _USE_CHECKPOINT = False
    _GRADIENT_CHECKPOINTING_CHUNKS = 1
    _GRADIENT_CHECKPOINTING_RATIO = 1.0
    _DEFAULT_STRIDE = 256
    _DEFAULT_MAX_CHUNKS = None
    _MEMMAP_THRESHOLD = 10000000
    _BATCH_LOAD_SIZE = 100
    _SAMPLE_ARRAY_INIT_SIZE = 1000

try:
    from src.config.schema import (
        DatasetConfig,
        ExperimentConfig,
        ModelConfig,
        PretrainConfig,
        RLExperimentConfig,
        SFTConfig,
        TrainingConfig,
    )
except ImportError:
    try:
        sys.path.insert(0, str(Path(__file__).parent.parent.parent))
        from src.config.schema import (
            DatasetConfig,
            ExperimentConfig,
            ModelConfig,
            PretrainConfig,
            RLExperimentConfig,
            SFTConfig,
            TrainingConfig,
        )
    except ImportError:
        ModelConfig = _make_fallback_schema_class(
            "ModelConfig",
            {
                "d_model": _DEFAULT_D_MODEL,
                "nhead": _DEFAULT_NHEAD,
                "num_layers": _DEFAULT_NUM_LAYERS,
                "dim_feedforward": _DEFAULT_DIM_FEEDFORWARD,
                "dropout": _DEFAULT_DROPOUT,
                "max_len": _DEFAULT_MAX_LEN,
                "vocab_size": _DEFAULT_VOCAB_SIZE,
                "num_kv_heads": _NUM_KV_HEADS,
                "head_dim": _HEAD_DIM,
                "use_weight_tying": _USE_WEIGHT_TYING,
                "use_sliding_window": _USE_SLIDING_WINDOW,
                "swa_window_size": _SWA_WINDOW_SIZE,
                "use_mla": _USE_MLA,
                "mla_latent_dim": _MLA_LATENT_DIM,
                "mla_num_latent_heads": _MLA_NUM_LATENT_HEADS,
                "use_moe": False,
                "num_experts": 8,
                "top_k": 2,
                "mode": "modern",
            },
        )
        TrainingConfig = _make_fallback_schema_class(
            "TrainingConfig",
            {
                "context_length": _DEFAULT_CONTEXT_LENGTH,
                "batch_size": _DEFAULT_BATCH_SIZE,
                "learning_rate": _DEFAULT_LEARNING_RATE,
                "epochs": _DEFAULT_EPOCHS,
                "accumulation_steps": _DEFAULT_ACCUMULATION_STEPS,
                "max_grad_norm": _DEFAULT_MAX_GRAD_NORM,
                "weight_decay": _DEFAULT_WEIGHT_DECAY,
                "checkpoint_every": _DEFAULT_CHECKPOINT_EVERY,
                "warmup_steps": _WARMUP_STEPS,
                "total_training_steps": _TOTAL_TRAINING_STEPS,
                "min_lr_ratio": _MIN_LR_RATIO,
                "label_smoothing": _LABEL_SMOOTHING,
                "use_amp": True,
                "use_compile": _USE_COMPILE,
                "use_gradient_checkpointing": _USE_CHECKPOINT,
                "gradient_checkpointing_chunks": _GRADIENT_CHECKPOINTING_CHUNKS,
                "gradient_checkpointing_ratio": _GRADIENT_CHECKPOINTING_RATIO,
                "log_stats_interval": 100,
            },
        )
        DatasetConfig = _make_fallback_schema_class(
            "DatasetConfig",
            {
                "stride": _DEFAULT_STRIDE,
                "max_chunks": _DEFAULT_MAX_CHUNKS,
                "memmap_threshold": _MEMMAP_THRESHOLD,
                "batch_load_size": _BATCH_LOAD_SIZE,
                "sample_array_init_size": _SAMPLE_ARRAY_INIT_SIZE,
                "train_file": None,
                "test_file": None,
                "val_file": None,
                "data_format": "text",
            },
        )
        _FallbackTokenizerConfig = _make_fallback_schema_class(
            "TokenizerConfig",
            {"path": "tokenizer.json", "vocab_size": 16000},
        )
        _FallbackPathsConfig = _make_fallback_schema_class(
            "PathsConfig",
            {"model_save_dir": "model_weights", "log_dir": "logs"},
        )
        _FallbackNightModeConfig = _make_fallback_schema_class(
            "NightModeConfig",
            {"enabled": False},
        )
        _FallbackRLConfig = _make_fallback_schema_class(
            "RLConfig",
            {"reward_scale": 1.0, "kl_coef": 0.1, "gamma": 0.99, "lam": 0.95},
        )
        _SUBSCHEMAS: Dict[str, type] = {
            "model": ModelConfig,
            "training": TrainingConfig,
            "dataset": DatasetConfig,
            "tokenizer": _FallbackTokenizerConfig,
            "paths": _FallbackPathsConfig,
            "night_mode": _FallbackNightModeConfig,
            "rl": _FallbackRLConfig,
        }
        _BASE_DEFAULTS: Dict[str, Callable[[], Any] | Any] = {
            "version": _DEFAULT_VERSION,
            "experiment_name": None,
            "seed": 42,
            "tags": list,
            "model": ModelConfig,
            "training": TrainingConfig,
            "dataset": DatasetConfig,
            "tokenizer": _FallbackTokenizerConfig,
            "paths": _FallbackPathsConfig,
            "night_mode": _FallbackNightModeConfig,
            "rl": None,
        }
        ExperimentConfig = _make_fallback_schema_class("ExperimentConfig", _BASE_DEFAULTS, _SUBSCHEMAS)
        PretrainConfig = ExperimentConfig
        SFTConfig = _make_fallback_schema_class(
            "SFTConfig",
            {
                **_BASE_DEFAULTS,
                "model": lambda: ModelConfig(d_model=512, nhead=8, num_layers=6, dropout=0.05),
                "training": lambda: TrainingConfig(
                    context_length=256,
                    batch_size=16,
                    learning_rate=2e-5,
                    epochs=3,
                    accumulation_steps=2,
                    warmup_steps=100,
                    total_training_steps=1000,
                    label_smoothing=0.05,
                ),
            },
            _SUBSCHEMAS,
        )
        RLExperimentConfig = _make_fallback_schema_class(
            "RLExperimentConfig",
            {**_BASE_DEFAULTS, "rl": _FallbackRLConfig},
            _SUBSCHEMAS,
        )

logger = logging.getLogger("LingmaoMoyun.Validator")


class ConfigValidationError(Exception):
    """Configuration validation error."""


def _validate_fallback_dict(config_dict: Dict[str, Any]) -> List[str]:
    """Perform schema-level type checks when pydantic is unavailable."""
    errors: List[str] = []
    int_checks = {
        "model": ("d_model", "nhead", "num_layers", "dim_feedforward", "max_len", "vocab_size"),
        "training": ("context_length", "batch_size", "epochs", "accumulation_steps", "checkpoint_every"),
    }
    for section_name, field_names in int_checks.items():
        section = config_dict.get(section_name)
        if section is None:
            continue
        if not isinstance(section, dict):
            errors.append(f"{section_name}: must be a mapping")
            continue
        for fname in field_names:
            if fname in section:
                val = section[fname]
                if type(val) is not int or val < 1:
                    errors.append(f"{section_name}.{fname}: must be a positive integer")
    model_sec = config_dict.get("model")
    if isinstance(model_sec, dict) and model_sec.get("num_kv_heads") is not None:
        kv = model_sec["num_kv_heads"]
        nh = model_sec.get("nhead", 12)
        if type(kv) is not int or kv < 1:
            errors.append("model.num_kv_heads: must be a positive integer")
        elif type(nh) is int and (kv > nh or nh % kv != 0):
            errors.append(f"model.num_kv_heads: ({kv}) must divide nhead ({nh}) and not exceed it")
    return errors


class ConfigValidator:
    """Validator for configuration files and parameters."""

    def __init__(self, strict: bool = True):
        """Initialize validator.

        Args:
            strict: Whether to use strict validation mode.
        """
        self.strict = strict

    def validate_file(self, config_path: str) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Validate a configuration file.

        Args:
            config_path: Path to the YAML configuration file.

        Returns:
            Tuple of (is_valid, config_dict or None).
        """
        if not os.path.exists(config_path):
            logger.error(f"Configuration file not found: {config_path}")
            return False, None

        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config_dict = yaml.safe_load(f)

            if config_dict is None:
                logger.error("Configuration file is empty")
                return False, None

            return True, config_dict

        except yaml.YAMLError as e:
            logger.error(f"YAML parsing error: {e}")
            return False, None
        except Exception as e:
            logger.error(f"Error reading configuration file: {e}")
            return False, None

    def validate_with_schema(
        self,
        config_dict: Dict[str, Any],
        config_class: type = ExperimentConfig,
    ) -> Tuple[bool, Optional[ExperimentConfig], List[str]]:
        """Validate configuration dictionary with Pydantic schema (or fallback)."""
        errors: List[str] = []
        if not isinstance(config_dict, dict):
            return False, None, ["config_dict must be a mapping"]

        if not HAS_PYDANTIC:
            errors.extend(_validate_fallback_dict(config_dict))
            if errors:
                return False, None, errors
            try:
                config = config_class(**config_dict)
                return True, config, errors
            except Exception as e:
                errors.append(str(e))
                return False, None, errors

        try:
            config = config_class(**config_dict)
            return True, config, errors
        except ValidationError as e:
            for error in e.errors():
                field = ".".join(str(loc) for loc in error["loc"])
                msg = error["msg"]
                errors.append(f"{field}: {msg}")
                logger.error(f"Validation error in {field}: {msg}")

            if self.strict:
                return False, None, errors
            try:
                config = config_class(**config_dict, strict=False)
                return True, config, errors
            except Exception:
                return False, None, errors

        except Exception as e:
            errors.append(f"Unexpected error: {str(e)}")
            logger.error(f"Unexpected validation error: {e}")
            return False, None, errors

    def validate_experiment_type(
        self,
        config_dict: Dict[str, Any],
    ) -> Tuple[str, Optional[ExperimentConfig]]:
        """Detect and validate experiment type from configuration."""
        exp_type = config_dict.get("experiment_type", "pretrain").lower()

        type_mapping = {
            "pretrain": PretrainConfig,
            "pre-train": PretrainConfig,
            "sft": SFTConfig,
            "rl": RLExperimentConfig,
            "reinforcement": RLExperimentConfig,
        }

        config_class = type_mapping.get(exp_type, PretrainConfig)

        is_valid, config, errors = self.validate_with_schema(config_dict, config_class)

        if not is_valid:
            logger.warning(f"Configuration validation has errors: {errors}")
            if not self.strict:
                logger.warning("Proceeding in non-strict mode")
            else:
                return exp_type, None

        return exp_type, config

    def validate_model_params(self, model_config: ModelConfig) -> List[str]:
        """Validate model parameters compatibility via canonical ModelArchitectureConfig."""
        warnings: List[str] = []

        try:
            arch = ModelArchitectureConfig.from_source(model_config)
            arch.validate()
        except ValueError as exc:
            warnings.append(str(exc))

        if model_config.num_kv_heads is not None:
            if model_config.num_kv_heads > model_config.nhead:
                warnings.append(
                    f"num_kv_heads ({model_config.num_kv_heads}) should not exceed "
                    f"nhead ({model_config.nhead}). Setting num_kv_heads to nhead."
                )
            elif model_config.num_kv_heads < model_config.nhead:
                logger.info(f"Using GQA with {model_config.num_kv_heads} KV heads")

        if model_config.use_moe:
            if model_config.num_experts < 2:
                warnings.append("MoE requires at least 2 experts")
            if model_config.top_k >= model_config.num_experts:
                warnings.append(
                    f"top_k ({model_config.top_k}) should be less than "
                    f"num_experts ({model_config.num_experts})"
                )

        if getattr(model_config, "head_dim", None):
            if model_config.d_model % model_config.head_dim != 0:
                warnings.append(
                    f"d_model ({model_config.d_model}) should be divisible by "
                    f"head_dim ({model_config.head_dim})"
                )

        return warnings

    def validate_training_params(
        self,
        training_config: TrainingConfig,
        model_config: ModelConfig,
    ) -> List[str]:
        """Validate training parameters."""
        warnings: List[str] = []

        if training_config.context_length > model_config.max_len:
            warnings.append(
                f"context_length ({training_config.context_length}) exceeds "
                f"model.max_len ({model_config.max_len})"
            )

        if training_config.batch_size * training_config.accumulation_steps < 8:
            warnings.append(
                "Small effective batch size (batch_size * accumulation_steps). "
                "Consider increasing for stable training."
            )

        if training_config.warmup_steps > training_config.total_training_steps * 0.2:
            warnings.append(
                f"warmup_steps ({training_config.warmup_steps}) is more than 20% of "
                f"total_training_steps ({training_config.total_training_steps})"
            )

        if training_config.min_lr_ratio < 0.05:
            warnings.append(
                f"Very low min_lr_ratio ({training_config.min_lr_ratio}). "
                "This may cause training instability."
            )

        return warnings

    def validate_dataset_paths(
        self,
        dataset_config: DatasetConfig,
    ) -> List[str]:
        """Validate dataset paths and accessibility."""
        warnings: List[str] = []

        if dataset_config.train_file and not os.path.exists(dataset_config.train_file):
            warnings.append(f"Training file not found: {dataset_config.train_file}")

        if dataset_config.test_file and not os.path.exists(dataset_config.test_file):
            warnings.append(f"Test file not found: {dataset_config.test_file}")

        if dataset_config.val_file and not os.path.exists(dataset_config.val_file):
            warnings.append(f"Validation file not found: {dataset_config.val_file}")

        if not dataset_config.train_file:
            warnings.append("No training file specified")

        return warnings

    def validate_system_resources(
        self,
        training_config: TrainingConfig,
        model_config: ModelConfig,
        gpu_available: bool = False,
    ) -> List[str]:
        """Validate system resource requirements."""
        warnings: List[str] = []

        estimated_memory = self._estimate_model_memory(model_config)

        if gpu_available:
            try:
                import torch
                if torch.cuda.is_available():
                    gpu_memory = torch.cuda.get_device_properties(0).total_memory
                    if estimated_memory > gpu_memory * 0.9:
                        warnings.append(
                            f"Model size (~{estimated_memory / 1e9:.1f} GB) is very large "
                            "for available GPU memory. Consider enabling gradient checkpointing "
                            "or reducing model size."
                        )
            except ImportError:
                pass
        else:
            if estimated_memory > 10 * 1024**3:
                warnings.append(
                    f"Estimated model size (~{estimated_memory / 1e9:.1f} GB) may cause "
                    "CPU training to be very slow. Consider using a smaller model or "
                    "reducing batch size."
                )

        return warnings

    def _estimate_model_memory(self, model_config: ModelConfig) -> int:
        """Estimate model memory requirements in bytes."""
        params = (
            model_config.vocab_size * model_config.d_model
            + model_config.d_model * model_config.d_model * 4 * model_config.num_layers
            + model_config.d_model * model_config.vocab_size
        )

        if model_config.use_moe:
            params *= (1 + (model_config.num_experts - 1) * 0.1)

        bytes_per_param = 2
        return int(params * bytes_per_param * 4)

    def validate_complete(
        self,
        config_dict: Dict[str, Any],
        experiment_type: Optional[str] = None,
    ) -> Tuple[bool, Optional[ExperimentConfig], Dict[str, List[str]]]:
        """Perform complete configuration validation."""
        warnings: Dict[str, List[str]] = {
            "model": [],
            "training": [],
            "dataset": [],
            "system": [],
            "general": [],
        }

        if experiment_type is None:
            _, config = self.validate_experiment_type(config_dict)
        else:
            type_mapping = {
                "pretrain": PretrainConfig,
                "sft": SFTConfig,
                "rl": RLExperimentConfig,
            }
            config_class = type_mapping.get(experiment_type.lower(), PretrainConfig)
            is_valid, config, errors = self.validate_with_schema(config_dict, config_class)

            if not is_valid:
                warnings["general"].extend(errors)
                return False, None, warnings

        if config is None:
            return False, None, warnings

        warnings["model"].extend(self.validate_model_params(config.model))
        warnings["training"].extend(
            self.validate_training_params(config.training, config.model)
        )
        warnings["dataset"].extend(self.validate_dataset_paths(config.dataset))
        warnings["system"].extend(
            self.validate_system_resources(
                config.training,
                config.model,
                gpu_available=True,
            )
        )

        has_warnings = any(w for w in warnings.values())

        return not has_warnings, config, warnings


def load_and_validate_config(
    config_path: str,
    experiment_type: Optional[str] = None,
    strict: bool = True,
) -> Tuple[bool, Optional[ExperimentConfig], Dict[str, List[str]]]:
    """Load and validate a configuration file."""
    validator = ConfigValidator(strict=strict)

    is_valid, config_dict = validator.validate_file(config_path)

    if not is_valid or config_dict is None:
        return False, None, {"general": [f"Failed to load config file: {config_path}"]}

    return validator.validate_complete(config_dict, experiment_type)


def create_config_template(
    output_path: str,
    experiment_type: str = "pretrain",
) -> bool:
    """Create a configuration template file."""
    templates = {
        "pretrain": {
            "experiment_type": "pretrain",
            "experiment_name": "pretrain_baseline",
            "seed": 42,
            "model": {
                "d_model": 768,
                "nhead": 12,
                "num_layers": 12,
                "dim_feedforward": 3072,
                "dropout": 0.1,
                "max_len": 1024,
                "vocab_size": 50000,
                "mode": "modern",
            },
            "training": {
                "context_length": 512,
                "batch_size": 8,
                "learning_rate": 5e-5,
                "epochs": 10,
                "accumulation_steps": 4,
                "max_grad_norm": 1.0,
                "weight_decay": 0.01,
                "warmup_steps": 1000,
                "total_training_steps": 10000,
            },
            "dataset": {
                "stride": 256,
                "train_file": "dataset/train.txt",
                "test_file": "dataset/test.txt",
            },
            "tokenizer": {
                "path": "tokenizer.json",
                "vocab_size": 16000,
            },
            "paths": {
                "model_save_dir": "model_weights",
                "log_dir": "logs",
            },
        },
        "sft": {
            "experiment_type": "sft",
            "experiment_name": "sft_baseline",
            "seed": 42,
            "model": {
                "d_model": 512,
                "nhead": 8,
                "num_layers": 6,
                "dim_feedforward": 2048,
                "dropout": 0.05,
                "max_len": 512,
                "vocab_size": 50000,
                "mode": "modern",
            },
            "training": {
                "context_length": 256,
                "batch_size": 16,
                "learning_rate": 2e-5,
                "epochs": 3,
                "accumulation_steps": 2,
                "max_grad_norm": 1.0,
                "weight_decay": 0.01,
                "warmup_steps": 100,
                "total_training_steps": 1000,
                "label_smoothing": 0.05,
            },
            "dataset": {
                "stride": 256,
                "train_file": "dataset/sft_train.jsonl",
                "val_file": "dataset/sft_val.jsonl",
            },
            "tokenizer": {
                "path": "tokenizer.json",
                "vocab_size": 16000,
            },
            "paths": {
                "model_save_dir": "model_weights/sft",
                "log_dir": "logs/sft",
            },
        },
        "rl": {
            "experiment_type": "rl",
            "experiment_name": "rl_baseline",
            "seed": 42,
            "model": {
                "d_model": 512,
                "nhead": 8,
                "num_layers": 6,
                "dim_feedforward": 2048,
                "dropout": 0.0,
                "max_len": 512,
                "vocab_size": 50000,
                "mode": "modern",
            },
            "training": {
                "context_length": 256,
                "batch_size": 4,
                "learning_rate": 1e-5,
                "epochs": 10,
                "accumulation_steps": 8,
                "max_grad_norm": 1.0,
                "weight_decay": 0.01,
            },
            "dataset": {
                "train_file": "dataset/rl_train.jsonl",
            },
            "rl": {
                "reward_scale": 1.0,
                "kl_coef": 0.1,
                "gamma": 0.99,
                "lam": 0.95,
                "clip_range": 0.2,
                "entropy_coef": 0.01,
                "ppo_epochs": 4,
                "mini_batch_size": 4,
            },
            "tokenizer": {
                "path": "tokenizer.json",
                "vocab_size": 16000,
            },
            "paths": {
                "model_save_dir": "model_weights/rl",
                "log_dir": "logs/rl",
            },
        },
    }

    template = templates.get(experiment_type.lower())

    if template is None:
        logger.error(f"Unknown experiment type: {experiment_type}")
        return False

    try:
        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            yaml.dump(template, f, default_flow_style=False, allow_unicode=True)

        logger.info(f"Template saved to {output_path}")
        return True

    except Exception as e:
        logger.error(f"Failed to save template: {e}")
        return False


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Configuration validation utility")
    parser.add_argument("config", nargs="?", help="Configuration file to validate")
    parser.add_argument("--type", "-t", choices=["pretrain", "sft", "rl"], help="Experiment type")
    parser.add_argument(
        "--create-template", "-c", choices=["pretrain", "sft", "rl"], help="Create configuration template"
    )
    parser.add_argument("--output", "-o", default="config_template.yaml", help="Output path for template")
    parser.add_argument("--strict", action="store_true", default=True, help="Use strict validation mode")

    cli_args = parser.parse_args()

    if cli_args.create_template:
        success = create_config_template(cli_args.output, cli_args.create_template)
        sys.exit(0 if success else 1)

    if cli_args.config:
        valid, cfg, warn_map = load_and_validate_config(
            cli_args.config, cli_args.type, cli_args.strict
        )

        print(f"\nValidation result: {'PASSED' if valid else 'FAILED'}")

        if warn_map:
            print("\nWarnings:")
            for category, msgs in warn_map.items():
                if msgs:
                    print(f"  [{category.upper()}]")
                    for msg in msgs:
                        print(f"    - {msg}")

        if valid and cfg:
            print(f"\nExperiment type: {cfg.experiment_name}")
            print(f"Model: {cfg.model.d_model}d, {cfg.model.num_layers}L, {cfg.model.nhead}head")
            print(f"Training: {cfg.training.batch_size} batch, {cfg.training.epochs} epochs")

        sys.exit(0 if valid else 1)

    parser.print_help()
