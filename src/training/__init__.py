"""Modular training framework for Lingmao Moyun.

This module provides a unified training system supporting multiple training paradigms:

- **Pretraining**: Causal language modeling (CLM) for foundation model training
- **SFT**: Supervised fine-tuning on instruction-response pairs
- **RL**: Reinforcement learning alignment (DPO/GRPO)

All trainers inherit from the BaseTrainer interface and share common functionality
including checkpoint management, mixed precision training, gradient accumulation,
early stopping, and signal handling.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.training.base_trainer import BaseTrainer, CheckpointManager, TrainingConfig, TrainingStats
    from src.training.pretrain import CausalLanguageModelTrainer, CausalLMTrainingConfig, create_pretrain_trainer
    from src.training.rl_trainer import (
        DPOTrainer,
        GRPOTrainer,
        PreferenceDataset,
        RLConfig,
        RLTrainer,
        create_rl_trainer,
    )
    from src.training.sft_trainer import InstructionResponseDataset, SFTConfig, SFTTrainer, create_sft_trainer

from ..config import VERSION as __version__

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BaseTrainer": ("src.training.base_trainer", "BaseTrainer"),
    "TrainingConfig": ("src.training.base_trainer", "TrainingConfig"),
    "TrainingStats": ("src.training.base_trainer", "TrainingStats"),
    "CheckpointManager": ("src.training.base_trainer", "CheckpointManager"),
    "CausalLanguageModelTrainer": ("src.training.pretrain", "CausalLanguageModelTrainer"),
    "CausalLMTrainingConfig": ("src.training.pretrain", "CausalLMTrainingConfig"),
    "create_pretrain_trainer": ("src.training.pretrain", "create_pretrain_trainer"),
    "SFTTrainer": ("src.training.sft_trainer", "SFTTrainer"),
    "SFTConfig": ("src.training.sft_trainer", "SFTConfig"),
    "InstructionResponseDataset": ("src.training.sft_trainer", "InstructionResponseDataset"),
    "create_sft_trainer": ("src.training.sft_trainer", "create_sft_trainer"),
    "RLTrainer": ("src.training.rl_trainer", "RLTrainer"),
    "DPOTrainer": ("src.training.rl_trainer", "DPOTrainer"),
    "GRPOTrainer": ("src.training.rl_trainer", "GRPOTrainer"),
    "RLConfig": ("src.training.rl_trainer", "RLConfig"),
    "PreferenceDataset": ("src.training.rl_trainer", "PreferenceDataset"),
    "create_rl_trainer": ("src.training.rl_trainer", "create_rl_trainer"),
}

__all__ = [
    "BaseTrainer",
    "TrainingConfig",
    "TrainingStats",
    "CheckpointManager",
    "CausalLanguageModelTrainer",
    "CausalLMTrainingConfig",
    "create_pretrain_trainer",
    "SFTTrainer",
    "SFTConfig",
    "InstructionResponseDataset",
    "create_sft_trainer",
    "RLTrainer",
    "DPOTrainer",
    "GRPOTrainer",
    "RLConfig",
    "PreferenceDataset",
    "create_rl_trainer",
    "__version__",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted([*globals(), *__all__])
