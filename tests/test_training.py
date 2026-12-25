"""Behavioral and package-level contract tests for ``src.training``.

Decoupled from internal submodule filenames so splitting or reorganizing helper
modules inside ``src/training/`` (such as extracting ``checkpoint_manager.py``
or ``runtime.py``) never breaks public package contracts. Runs both in full
PyTorch training jobs and lightweight AST-only CI environments.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib.util
import inspect
from pathlib import Path
from typing import Dict, Set

import pytest

TRAINING_SOURCE = Path(__file__).resolve().parents[1] / "src" / "training"
HAS_TORCH = importlib.util.find_spec("torch") is not None


@pytest.fixture(autouse=True)
def isolated_working_directory(tmp_path, monkeypatch):
    """Contract checks must not depend on the checkout or current working directory."""
    monkeypatch.chdir(tmp_path)


def _index_package_ast() -> Dict[str, object]:
    """Build a package-wide AST index across ``src/training/*.py`` independent of file splits."""
    classes: Dict[str, Set[str]] = {}
    class_attrs: Dict[str, Set[str]] = {}
    abstract_methods: Dict[str, Set[str]] = {}
    functions: Set[str] = set()
    all_names: Set[str] = set()
    combined_tokens: Set[str] = set()

    for py_file in sorted(TRAINING_SOURCE.glob("*.py")):
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                combined_tokens.add(node.id)
            elif isinstance(node, ast.Attribute):
                combined_tokens.add(node.attr)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                combined_tokens.add(node.value)

        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions.add(stmt.name)
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        all_names.add(target.id)
            elif isinstance(stmt, ast.ClassDef):
                methods = classes.setdefault(stmt.name, set())
                attrs = class_attrs.setdefault(stmt.name, set())
                abs_set = abstract_methods.setdefault(stmt.name, set())
                for item in stmt.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        methods.add(item.name)
                        for dec in item.decorator_list:
                            dec_name = dec.id if isinstance(dec, ast.Name) else getattr(dec, "attr", "")
                            if dec_name == "abstractmethod":
                                abs_set.add(item.name)
                    elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                        attrs.add(item.target.id)
                    elif isinstance(item, ast.Assign):
                        for t in item.targets:
                            if isinstance(t, ast.Name):
                                attrs.add(t.id)

    return {
        "classes": classes,
        "class_attrs": class_attrs,
        "abstract_methods": abstract_methods,
        "functions": functions,
        "names": all_names,
        "tokens": combined_tokens,
    }


PACKAGE_INDEX = _index_package_ast()


class TestModuleStructure:
    """Verify public ``src.training`` package exports and core types."""

    def test_module_files_exist(self):
        assert (TRAINING_SOURCE / "__init__.py").is_file()
        assert len(list(TRAINING_SOURCE.glob("*.py"))) >= 5

    def test_training_init_imports(self):
        init_source = (TRAINING_SOURCE / "__init__.py").read_text(encoding="utf-8")
        init_tree = ast.parse(init_source)
        exported: Set[str] = set()
        for node in ast.walk(init_tree):
            if isinstance(node, ast.Name):
                exported.add(node.id)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                exported.add(node.value)
        for symbol in (
            "__version__",
            "BaseTrainer",
            "CausalLanguageModelTrainer",
            "SFTTrainer",
            "DPOTrainer",
            "GRPOTrainer",
        ):
            assert symbol in exported

        if HAS_TORCH:
            import src.training as training_pkg

            for symbol in (
                "__version__",
                "BaseTrainer",
                "TrainingConfig",
                "TrainingStats",
                "CheckpointManager",
                "CausalLanguageModelTrainer",
                "SFTTrainer",
                "DPOTrainer",
                "GRPOTrainer",
            ):
                assert hasattr(training_pkg, symbol)

    def test_base_trainer_has_required_classes(self):
        classes = PACKAGE_INDEX["classes"]
        assert isinstance(classes, dict)
        for cls_name in ("TrainingConfig", "TrainingStats", "CheckpointManager", "BaseTrainer"):
            assert cls_name in classes

    def test_pretrain_has_causal_lm_trainer(self):
        classes = PACKAGE_INDEX["classes"]
        functions = PACKAGE_INDEX["functions"]
        assert isinstance(classes, dict) and isinstance(functions, set)
        assert "CausalLanguageModelTrainer" in classes
        assert "CausalLMTrainingConfig" in classes
        assert "create_pretrain_trainer" in functions

    def test_sft_trainer_has_required_classes(self):
        classes = PACKAGE_INDEX["classes"]
        functions = PACKAGE_INDEX["functions"]
        assert isinstance(classes, dict) and isinstance(functions, set)
        assert "SFTTrainer" in classes
        assert "SFTConfig" in classes
        assert "InstructionResponseDataset" in classes
        assert "create_sft_trainer" in functions

    def test_rl_trainer_has_required_classes(self):
        classes = PACKAGE_INDEX["classes"]
        functions = PACKAGE_INDEX["functions"]
        assert isinstance(classes, dict) and isinstance(functions, set)
        assert "RLConfig" in classes
        assert "DPOTrainer" in classes
        assert "GRPOTrainer" in classes
        assert "PreferenceDataset" in classes
        assert "create_rl_trainer" in functions


class TestBaseTrainerInterface:
    """Verify ``BaseTrainer`` abstract and concrete lifecycle contracts."""

    def test_base_trainer_abstract_methods(self):
        abs_methods = PACKAGE_INDEX["abstract_methods"]
        assert isinstance(abs_methods, dict)
        assert {"compute_loss", "build_model"}.issubset(abs_methods["BaseTrainer"])
        if HAS_TORCH:
            from src.training import BaseTrainer

            assert inspect.isabstract(BaseTrainer)
            assert {"compute_loss", "build_model"}.issubset(BaseTrainer.__abstractmethods__)

    def test_base_trainer_has_common_methods(self):
        classes = PACKAGE_INDEX["classes"]
        assert isinstance(classes, dict)
        expected = {
            "fit",
            "training_step",
            "eval_step",
            "build_optimizer",
            "build_scheduler",
            "_prepare_batch",
            "_evaluate",
        }
        assert expected.issubset(classes["BaseTrainer"])

    def test_checkpoint_manager_methods(self):
        classes = PACKAGE_INDEX["classes"]
        assert isinstance(classes, dict)
        assert {"save", "load", "find_latest"}.issubset(classes["CheckpointManager"])


class TestTrainingConfig:
    """Verify ``TrainingConfig`` schema and nested dict deserialization."""

    def test_config_has_training_attributes(self):
        attrs = PACKAGE_INDEX["class_attrs"]
        assert isinstance(attrs, dict)
        required_attrs = {
            "context_length",
            "batch_size",
            "learning_rate",
            "epochs",
            "accumulation_steps",
            "max_grad_norm",
            "checkpoint_every",
            "model_save_dir",
            "use_amp",
        }
        assert required_attrs.issubset(attrs["TrainingConfig"])
        if HAS_TORCH:
            from src.training import TrainingConfig

            field_names = {f.name for f in dataclasses.fields(TrainingConfig)}
            assert required_attrs.issubset(field_names)

    def test_config_from_dict_method(self):
        classes = PACKAGE_INDEX["classes"]
        assert isinstance(classes, dict)
        assert "from_dict" in classes["TrainingConfig"]
        if HAS_TORCH:
            from src.training import TrainingConfig

            cfg = TrainingConfig.from_dict({"training": {"batch_size": 4, "epochs": 2}})
            assert cfg.batch_size == 4
            assert cfg.epochs == 2


class TestCausalLanguageModelTrainer:
    """Verify ``CausalLanguageModelTrainer`` contract."""

    def test_causal_lm_trainer_methods(self):
        classes = PACKAGE_INDEX["classes"]
        assert isinstance(classes, dict)
        assert {"build_model", "compute_loss", "create_dataloaders"}.issubset(
            classes["CausalLanguageModelTrainer"]
        )

    def test_causal_lm_uses_simple_transformer(self):
        tokens = PACKAGE_INDEX["tokens"]
        assert isinstance(tokens, set)
        assert "SimpleTransformer" in tokens

    def test_causal_lm_supports_label_smoothing(self):
        attrs = PACKAGE_INDEX["class_attrs"]
        tokens = PACKAGE_INDEX["tokens"]
        assert isinstance(attrs, dict) and isinstance(tokens, set)
        assert "label_smoothing" in attrs.get("CausalLMTrainingConfig", set()) | tokens


class TestSFTTrainer:
    """Verify ``SFTTrainer`` contract."""

    def test_sft_trainer_methods(self):
        classes = PACKAGE_INDEX["classes"]
        assert isinstance(classes, dict)
        assert {"build_model", "compute_loss", "create_dataloaders"}.issubset(classes["SFTTrainer"])

    def test_instruction_dataset_class(self):
        classes = PACKAGE_INDEX["classes"]
        assert isinstance(classes, dict)
        assert "InstructionResponseDataset" in classes

    def test_sft_supports_response_loss_only(self):
        attrs = PACKAGE_INDEX["class_attrs"]
        tokens = PACKAGE_INDEX["tokens"]
        assert isinstance(attrs, dict) and isinstance(tokens, set)
        assert "response_loss_only" in attrs.get("SFTConfig", set()) | tokens


class TestRLTrainer:
    """Verify ``DPOTrainer`` and ``GRPOTrainer`` contracts."""

    def test_dpo_trainer_methods(self):
        classes = PACKAGE_INDEX["classes"]
        assert isinstance(classes, dict)
        assert {"build_model", "compute_loss", "compute_log_probs"}.issubset(classes["DPOTrainer"])

    def test_grpo_trainer_methods(self):
        classes = PACKAGE_INDEX["classes"]
        assert isinstance(classes, dict)
        assert {"_sample_responses", "compute_advantages"}.issubset(classes["GRPOTrainer"])

    def test_preference_dataset_class(self):
        classes = PACKAGE_INDEX["classes"]
        assert isinstance(classes, dict)
        assert "PreferenceDataset" in classes

    def test_dpo_loss_implementation(self):
        tokens = PACKAGE_INDEX["tokens"]
        assert isinstance(tokens, set)
        assert "logsigmoid" in tokens

    def test_grpo_advantage_computation(self):
        classes = PACKAGE_INDEX["classes"]
        assert isinstance(classes, dict)
        assert "compute_advantages" in classes["GRPOTrainer"]


class TestFactoryFunctions:
    """Verify trainer factory callables."""

    def test_create_pretrain_trainer_exists(self):
        functions = PACKAGE_INDEX["functions"]
        assert isinstance(functions, set) and "create_pretrain_trainer" in functions

    def test_create_sft_trainer_exists(self):
        functions = PACKAGE_INDEX["functions"]
        assert isinstance(functions, set) and "create_sft_trainer" in functions

    def test_create_rl_trainer_exists(self):
        functions = PACKAGE_INDEX["functions"]
        assert isinstance(functions, set) and "create_rl_trainer" in functions


class TestSignalHandling:
    """Verify graceful signal flags across ``src.training``."""

    def test_signal_handlers_defined(self):
        tokens = PACKAGE_INDEX["tokens"]
        assert isinstance(tokens, set)
        for sig_token in ("SIGINT", "SIGTERM", "TERMINATE_TRAINING", "SAVE_CHECKPOINT_SIGNAL"):
            assert sig_token in tokens


class TestMixedPrecision:
    """Verify AMP and BF16/FP16 precision plumbing across ``src.training``."""

    def test_amp_support_in_base_trainer(self):
        tokens = PACKAGE_INDEX["tokens"]
        assert isinstance(tokens, set)
        assert "autocast" in tokens
        assert "GradScaler" in tokens or "scaler" in tokens

    def test_bf16_fp16_dtype(self):
        tokens = {t.lower() for t in PACKAGE_INDEX["tokens"]}  # type: ignore[union-attr]
        assert "bf16" in tokens or "bfloat16" in tokens
        assert "fp16" in tokens or "float16" in tokens


class TestGradientAccumulation:
    """Verify gradient accumulation configuration and step support."""

    def test_accumulation_steps_config(self):
        attrs = PACKAGE_INDEX["class_attrs"]
        assert isinstance(attrs, dict)
        assert "accumulation_steps" in attrs["TrainingConfig"]

    def test_accumulation_logic(self):
        tokens = PACKAGE_INDEX["tokens"]
        assert isinstance(tokens, set)
        assert "backward" in tokens


class TestEarlyStopping:
    """Verify early stopping configuration fields."""

    def test_early_stopping_config(self):
        attrs = PACKAGE_INDEX["class_attrs"]
        assert isinstance(attrs, dict)
        cfg_attrs = attrs["TrainingConfig"]
        assert any("early_stopping" in a.lower() for a in cfg_attrs)
        assert any("patience" in a.lower() for a in cfg_attrs)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
