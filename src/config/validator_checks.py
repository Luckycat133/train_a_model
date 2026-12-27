"""Configuration validation checks and validator class."""

import logging
from src.config.schema import DatasetConfig, ExperimentConfig, ModelConfig, PretrainConfig, RLExperimentConfig, SFTConfig, TrainingConfig

import os

from pathlib import Path

import sys

from typing import Any, Dict, List, Optional, Tuple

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

