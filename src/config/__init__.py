"""Configuration system for Lingmao Moyun training.

This module provides configuration schemas and validation utilities
for different training modes: pretraining, SFT, and reinforcement learning.
"""

import os
import sys
from pathlib import Path

if __name__ == __package__ and __name__ in sys.modules:
    from ._defaults import *
else:
    # This initializer can also be loaded directly by filename.
    from runpy import run_path as _run_path

    _defaults = _run_path(str(Path(__file__).resolve().with_name("_defaults.py")))
    globals().update({name: _defaults[name] for name in _defaults["__all__"]})

LOG_DIR = os.environ.get("LOG_DIR", LOG_DIR)
LOG_SUBDIR = os.environ.get("LOG_SUBDIR", LOG_SUBDIR)
USE_GRADIENT_CHECKPOINTING = False
GRADIENT_CHECKPOINTING_RATIO = 1.0

try:
    from src.model_config import (
        ModelArchitectureConfig,
        QUICK_SMOKE_ARCHITECTURE,
        QUICK_SMOKE_PRESET,
        TrainingPreset,
    )
except ImportError:
    ModelArchitectureConfig = TrainingPreset = None
    QUICK_SMOKE_ARCHITECTURE = QUICK_SMOKE_PRESET = None

try:
    from src.config.schema import (
        ExperimentConfig,
        PretrainConfig,
        SFTConfig,
        RLExperimentConfig,
        ModelConfig,
        TrainingConfig,
        DatasetConfig,
        MemoryConfig,
        NightModeConfig,
        TokenizerConfig,
        PathsConfig,
        RLConfig,
    )
except ImportError:
    ExperimentConfig = PretrainConfig = SFTConfig = RLExperimentConfig = None
    ModelConfig = TrainingConfig = DatasetConfig = MemoryConfig = None
    NightModeConfig = TokenizerConfig = PathsConfig = RLConfig = None

try:
    from src.config.validator import (
        ConfigValidator,
        ConfigValidationError,
        load_and_validate_config,
        create_config_template,
    )
except ImportError:
    ConfigValidator = ConfigValidationError = None
    load_and_validate_config = create_config_template = None

__all__ = [
    "ModelArchitectureConfig",
    "TrainingPreset",
    "QUICK_SMOKE_ARCHITECTURE",
    "QUICK_SMOKE_PRESET",
    "ExperimentConfig",
    "PretrainConfig",
    "SFTConfig",
    "RLExperimentConfig",
    "ModelConfig",
    "TrainingConfig",
    "DatasetConfig",
    "MemoryConfig",
    "NightModeConfig",
    "TokenizerConfig",
    "PathsConfig",
    "RLConfig",
    "ConfigValidator",
    "ConfigValidationError",
    "load_and_validate_config",
    "create_config_template",
    "LOG_DIR",
    "LOG_SUBDIR",
    "LOG_FORMAT_CONSOLE",
    "LOG_FORMAT_FILE",
    "VERSION",
    "DEFAULT_D_MODEL",
    "DEFAULT_NHEAD",
    "DEFAULT_NUM_LAYERS",
    "DEFAULT_DIM_FEEDFORWARD",
    "DEFAULT_DROPOUT",
    "DEFAULT_MAX_LEN",
    "DEFAULT_VOCAB_SIZE",
    "DEFAULT_CONTEXT_LENGTH",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_LEARNING_RATE",
    "DEFAULT_EPOCHS",
    "DEFAULT_ACCUMULATION_STEPS",
    "DEFAULT_MAX_GRAD_NORM",
    "DEFAULT_WEIGHT_DECAY",
    "DEFAULT_CHECKPOINT_EVERY",
    "DEFAULT_STRIDE",
    "DEFAULT_MAX_CHUNKS",
    "MEMMAP_THRESHOLD",
    "BATCH_LOAD_SIZE",
    "SAMPLE_ARRAY_INIT_SIZE",
    "MAX_CACHE_SIZE",
    "MEMORY_MAP_SUFFIX",
    "NIGHT_MODE_START_HOUR",
    "NIGHT_MODE_END_HOUR",
    "NIGHT_MODE_BATCH_DIVISOR",
    "NIGHT_MODE_GPU_MEMORY_FRAC",
    "DEFAULT_GPU_MEMORY_FRAC",
    "WARMUP_STEPS",
    "TOTAL_TRAINING_STEPS",
    "MIN_LR_RATIO",
    "WARMUP_RATIO",
    "USE_FUSED_ADAMW",
    "USE_GRADIENT_CHECKPOINTING",
    "GRADIENT_CHECKPOINTING_CHUNKS",
    "GRADIENT_CHECKPOINTING_RATIO",
    "CPU_OFFLOAD",
    "LABEL_SMOOTHING",
    "USE_FLASH_ATTENTION",
    "NUM_KV_HEADS",
    "HEAD_DIM",
    "USE_CHECKPOINT",
    "USE_COMPILE",
    "USE_WEIGHT_TYING",
    "USE_SLIDING_WINDOW",
    "SWA_WINDOW_SIZE",
    "USE_MLA",
    "MLA_LATENT_DIM",
    "MLA_NUM_LATENT_HEADS",
    "USE_BPE_TOKENIZER",
    "BPE_VOCAB_SIZE",
    "BPE_MODEL_TYPE",
    "CHAR_COVERAGE",
    "BYTE_FALLBACK",
    "EXCLUDED_DIRS",
    "EXCLUDED_EXTENSIONS",
    "PROTECTED_PATTERNS",
    "FORCE_EXIT_DELAY_SECONDS",
    "TOKENIZER_CACHE_MAXSIZE",
    "SPECIAL_TOKENS",
    "DEFAULT_NIGHT_MODE_CORES_DIVISOR",
    "CHECKPOINT_NAME_PREFIX",
    "BEST_MODEL_NAME",
    "FINAL_MODEL_NAME_PREFIX",
    "DEFAULT_TOKENIZER_PATH",
    "MODEL_SAVE_DIR",
    "SECONDS_PER_MINUTE",
    "SECONDS_PER_HOUR",
    "KB",
    "MB",
    "GB",
]
