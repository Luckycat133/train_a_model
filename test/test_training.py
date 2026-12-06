"""Tests for the modular training framework.

Tests cover:
- BaseTrainer interface
- TrainingConfig dataclass
- CheckpointManager
- Dataset classes
- Trainer factory functions
"""

import dataclasses
import inspect
from pathlib import Path

import pytest


TRAINING_SOURCE = Path(__file__).resolve().parents[1] / "src" / "training"


@pytest.fixture(autouse=True)
def isolated_working_directory(tmp_path, monkeypatch):
    """Source-contract checks must not depend on the checkout or working directory."""
    monkeypatch.chdir(tmp_path)


class TestModuleStructure:
    """Test that module files exist and can be imported."""

    def test_module_files_exist(self):
        """Test that all module files exist."""
        assert (TRAINING_SOURCE / "__init__.py").exists()
        assert (TRAINING_SOURCE / "base_trainer.py").exists()
        assert (TRAINING_SOURCE / "pretrain.py").exists()
        assert (TRAINING_SOURCE / "sft_trainer.py").exists()
        assert (TRAINING_SOURCE / "rl_trainer.py").exists()

    def test_training_init_imports(self):
        """Test that training __init__.py can be read."""
        init_path = (TRAINING_SOURCE / "__init__.py")
        content = init_path.read_text()
        assert "__version__" in content
        assert "BaseTrainer" in content
        assert "CausalLanguageModelTrainer" in content
        assert "SFTTrainer" in content
        assert "DPOTrainer" in content
        assert "GRPOTrainer" in content

    def test_base_trainer_has_required_classes(self):
        """Test that base_trainer.py keeps BaseTrainer as an abstract class."""
        content = (TRAINING_SOURCE / "base_trainer.py").read_text()
        assert "class BaseTrainer" in content
        assert "abstractmethod" in content

    def test_extracted_config_and_checkpoint_classes_are_public(self):
        """Test TrainingConfig/TrainingStats/CheckpointManager were extracted to checkpoint_manager and remain importable public classes with real fields and methods."""
        from src.training.base_trainer import BaseTrainer
        from src.training.checkpoint_manager import CheckpointManager, TrainingConfig, TrainingStats

        assert inspect.isclass(BaseTrainer) and inspect.isabstract(BaseTrainer)
        for cls in (TrainingConfig, TrainingStats, CheckpointManager):
            assert inspect.isclass(cls)

        assert dataclasses.is_dataclass(TrainingConfig)
        assert dataclasses.is_dataclass(TrainingStats)
        field_names = {field.name for field in dataclasses.fields(TrainingConfig)}
        required_fields = [
            "context_length",
            "batch_size",
            "learning_rate",
            "epochs",
            "accumulation_steps",
            "max_grad_norm",
            "checkpoint_every",
            "model_save_dir",
            "use_amp",
        ]
        for attr in required_fields:
            assert attr in field_names, f"Missing field: {attr}"
        assert callable(TrainingConfig.from_dict)
        config_from_dict = TrainingConfig.from_dict({"batch_size": 4, "epochs": 3, "use_amp": False})
        assert config_from_dict.batch_size == 4
        assert config_from_dict.epochs == 3
        assert config_from_dict.use_amp is False

        for method in ("save", "load", "find_latest"):
            method_attr = getattr(CheckpointManager, method)
            assert inspect.isfunction(method_attr) and callable(method_attr), f"Missing method: {method}"

    def test_pretrain_has_causal_lm_trainer(self):
        """Test that pretrain.py has CausalLanguageModelTrainer."""
        content = (TRAINING_SOURCE / "pretrain.py").read_text()
        assert "class CausalLanguageModelTrainer" in content
        assert "class CausalLMTrainingConfig" in content
        assert "def create_pretrain_trainer" in content

    def test_sft_trainer_has_required_classes(self):
        """Test that sft_trainer.py has required classes."""
        content = (TRAINING_SOURCE / "sft_trainer.py").read_text()
        assert "class SFTTrainer" in content
        assert "class SFTConfig" in content
        assert "class InstructionResponseDataset" in content
        assert "def create_sft_trainer" in content

    def test_rl_trainer_has_required_classes(self):
        """Test that rl_trainer.py has required classes."""
        content = (TRAINING_SOURCE / "rl_trainer.py").read_text()
        assert "class RLConfig" in content
        assert "class DPOTrainer" in content
        assert "class GRPOTrainer" in content
        assert "class PreferenceDataset" in content
        assert "def create_rl_trainer" in content


class TestBaseTrainerInterface:
    """Test BaseTrainer interface requirements."""

    def test_base_trainer_abstract_methods(self):
        """Test that BaseTrainer has required abstract methods."""
        content = (TRAINING_SOURCE / "base_trainer.py").read_text()
        assert "@abstractmethod" in content
        assert "def compute_loss" in content
        assert "def build_model" in content

    def test_base_trainer_has_common_methods(self):
        """Test that BaseTrainer has common training methods."""
        content = (TRAINING_SOURCE / "base_trainer.py").read_text()
        common_methods = [
            "def fit",
            "def training_step",
            "def eval_step",
            "def build_optimizer",
            "def build_scheduler",
            "_prepare_batch",
            "_evaluate",
        ]
        for method in common_methods:
            assert method in content, f"Missing method: {method}"

    def test_checkpoint_manager_methods(self):
        """Test CheckpointManager has required save/load/find_latest methods on the extracted class."""
        from src.training.checkpoint_manager import CheckpointManager

        for method in ("save", "load", "find_latest"):
            assert hasattr(CheckpointManager, method), f"Missing method: {method}"
            assert callable(getattr(CheckpointManager, method)), f"Method not callable: {method}"


class TestTrainingConfig:
    """Test TrainingConfig dataclass."""

    def test_config_has_training_attributes(self):
        """Test TrainingConfig has required training attributes as real dataclass fields."""
        from src.training.checkpoint_manager import TrainingConfig

        assert dataclasses.is_dataclass(TrainingConfig)
        field_names = {field.name for field in dataclasses.fields(TrainingConfig)}
        required_attrs = [
            "context_length",
            "batch_size",
            "learning_rate",
            "epochs",
            "accumulation_steps",
            "max_grad_norm",
            "checkpoint_every",
            "model_save_dir",
            "use_amp",
        ]
        for attr in required_attrs:
            assert attr in field_names, f"Missing attribute: {attr}"

    def test_config_from_dict_method(self):
        """Test TrainingConfig.from_dict is a working classmethod on the real class."""
        from src.training.checkpoint_manager import TrainingConfig

        assert callable(TrainingConfig.from_dict)
        config_from_dict = TrainingConfig.from_dict({"learning_rate": 1e-3, "use_amp": False})
        assert config_from_dict.learning_rate == 1e-3
        assert config_from_dict.use_amp is False


class TestCausalLanguageModelTrainer:
    """Test CausalLanguageModelTrainer implementation."""

    def test_causal_lm_trainer_methods(self):
        """Test CausalLM trainer has required methods."""
        content = (TRAINING_SOURCE / "pretrain.py").read_text()
        required_methods = [
            "def build_model",
            "def compute_loss",
            "def create_dataloaders",
        ]
        for method in required_methods:
            assert method in content, f"Missing method: {method}"

    def test_causal_lm_uses_simple_transformer(self):
        """Test CausalLM trainer uses SimpleTransformer."""
        content = (TRAINING_SOURCE / "pretrain.py").read_text()
        assert "SimpleTransformer" in content

    def test_causal_lm_supports_label_smoothing(self):
        """Test CausalLM supports label smoothing."""
        content = (TRAINING_SOURCE / "pretrain.py").read_text()
        assert "label_smoothing" in content


class TestSFTTrainer:
    """Test SFTTrainer implementation."""

    def test_sft_trainer_methods(self):
        """Test SFT trainer has required methods."""
        content = (TRAINING_SOURCE / "sft_trainer.py").read_text()
        required_methods = [
            "def build_model",
            "def compute_loss",
            "def create_dataloaders",
        ]
        for method in required_methods:
            assert method in content, f"Missing method: {method}"

    def test_instruction_dataset_class(self):
        """Test InstructionResponseDataset class exists."""
        content = (TRAINING_SOURCE / "sft_trainer.py").read_text()
        assert "class InstructionResponseDataset" in content

    def test_sft_supports_response_loss_only(self):
        """Test SFT supports response-only loss."""
        content = (TRAINING_SOURCE / "sft_trainer.py").read_text()
        assert "response_loss_only" in content


class TestRLTrainer:
    """Test RL trainer implementation."""

    def test_dpo_trainer_methods(self):
        """Test DPO trainer has required methods."""
        content = (TRAINING_SOURCE / "rl_trainer.py").read_text()
        required_methods = [
            "def build_model",
            "def compute_loss",
            "def compute_log_probs",
        ]
        for method in required_methods:
            assert method in content, f"Missing method: {method}"

    def test_grpo_trainer_methods(self):
        """Test GRPO trainer has required methods."""
        content = (TRAINING_SOURCE / "rl_trainer.py").read_text()
        required_methods = [
            "def _sample_responses",
            "def compute_advantages",
        ]
        for method in required_methods:
            assert method in content, f"Missing method: {method}"

    def test_preference_dataset_class(self):
        """Test PreferenceDataset class exists."""
        content = (TRAINING_SOURCE / "rl_trainer.py").read_text()
        assert "class PreferenceDataset" in content

    def test_dpo_loss_implementation(self):
        """Test DPO loss is implemented."""
        content = (TRAINING_SOURCE / "rl_trainer.py").read_text()
        assert "def compute_loss" in content
        assert "logsigmoid" in content or "log_sigmoid" in content.lower()

    def test_grpo_advantage_computation(self):
        """Test GRPO advantage computation."""
        content = (TRAINING_SOURCE / "rl_trainer.py").read_text()
        assert "def compute_advantages" in content


class TestFactoryFunctions:
    """Test factory functions."""

    def test_create_pretrain_trainer_exists(self):
        """Test create_pretrain_trainer function exists."""
        content = (TRAINING_SOURCE / "pretrain.py").read_text()
        assert "def create_pretrain_trainer" in content

    def test_create_sft_trainer_exists(self):
        """Test create_sft_trainer function exists."""
        content = (TRAINING_SOURCE / "sft_trainer.py").read_text()
        assert "def create_sft_trainer" in content

    def test_create_rl_trainer_exists(self):
        """Test create_rl_trainer function exists."""
        content = (TRAINING_SOURCE / "rl_trainer.py").read_text()
        assert "def create_rl_trainer" in content


class TestSignalHandling:
    """Test signal handling in BaseTrainer."""

    def test_signal_handlers_defined(self):
        """Test signal handlers are defined."""
        content = (TRAINING_SOURCE / "base_trainer.py").read_text()
        assert "signal.SIGINT" in content or "SIGINT" in content
        assert "signal.SIGTERM" in content or "SIGTERM" in content
        assert "TERMINATE_TRAINING" in content
        assert "SAVE_CHECKPOINT_SIGNAL" in content


class TestMixedPrecision:
    """Test mixed precision training support."""

    def test_amp_support_in_base_trainer(self):
        """Test AMP is supported in BaseTrainer."""
        content = (TRAINING_SOURCE / "base_trainer.py").read_text()
        assert "autocast" in content
        assert "GradScaler" in content or "scaler" in content

    def test_bf16_fp16_dtype(self):
        """Test BF16/FP16 dtype support."""
        content = (TRAINING_SOURCE / "base_trainer.py").read_text()
        assert "bf16" in content.lower() or "bfloat16" in content.lower()
        assert "fp16" in content.lower() or "float16" in content.lower()


class TestGradientAccumulation:
    """Test gradient accumulation support."""

    def test_accumulation_steps_config(self):
        """Test accumulation_steps is configured."""
        content = (TRAINING_SOURCE / "base_trainer.py").read_text()
        assert "accumulation_steps" in content

    def test_accumulation_logic(self):
        """Test gradient accumulation logic exists."""
        content = (TRAINING_SOURCE / "base_trainer.py").read_text()
        assert "backward" in content


class TestEarlyStopping:
    """Test early stopping support."""

    def test_early_stopping_config(self):
        """Test early stopping is configured."""
        content = (TRAINING_SOURCE / "base_trainer.py").read_text()
        assert "early_stopping" in content.lower()
        assert "patience" in content


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
