import argparse
import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest

from src.model_config import ModelArchitectureConfig, TrainingPreset
from src.run import _apply_quick_preset


def test_help_is_available_without_training_dependencies():
    result = subprocess.run(
        [sys.executable, "-m", "src.run", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "--quick" in result.stdout
    assert "--train" in result.stdout
    assert "--save_dir" in result.stdout


def test_quick_preset_is_small_and_deterministic():
    args = argparse.Namespace(
        quick=True,
        train_file="dataset/train_data_train.jsonl",
        model_save_dir="model_weights",
        context_length=512,
        d_model=768,
        nhead=12,
        num_layers=12,
        dim_feedforward=3072,
        batch_size=8,
        seed=None,
        num_workers=4,
        epochs=10,
        accumulation_steps=4,
        checkpoint_every=1,
        use_amp=True,
        use_checkpoint=True,
        use_compile=True,
        auto_resume=True,
        night_mode=True,
        window_size=512,
    )

    _apply_quick_preset(args)

    assert args.train_file == "examples/quick_train.jsonl"
    assert args.model_save_dir == "quick_runs"
    assert (args.d_model, args.num_layers, args.epochs) == (32, 1, 1)
    assert args.use_amp is False
    assert args.seed == 42
    assert args.num_workers == 0
    assert args.auto_resume is False


def test_config_validator_and_legacy_parity():
    import src.config as pkg_config
    from src.config.validator import ConfigValidator

    validator = ConfigValidator(strict=True)
    ok, cfg, errors = validator.validate_with_schema({"experiment_name": "unit_test"})
    assert ok is True
    assert cfg is not None
    assert errors == []

    non_strict = ConfigValidator(strict=False)
    ok_bad, _, bad_errors = non_strict.validate_with_schema({"model": {"d_model": "invalid"}})
    assert ok_bad is False
    assert len(bad_errors) > 0

    legacy_path = Path(__file__).resolve().parent.parent / "src" / "config.py"
    spec = importlib.util.spec_from_file_location("legacy_config_parity", legacy_path)
    assert spec is not None and spec.loader is not None
    legacy_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy_mod)

    for name in pkg_config.__all__:
        if name in {"USE_GRADIENT_CHECKPOINTING"}:
            assert hasattr(legacy_mod, name)
            continue
        if hasattr(legacy_mod, name):
            assert getattr(legacy_mod, name) == getattr(pkg_config, name)
    assert legacy_mod.USE_GRADIENT_CHECKPOINTING is True
    assert legacy_mod.COMPILE_MODE == "reduce-overhead"
    assert legacy_mod.COMPILE_DYNAMIC is True
    assert pkg_config.USE_GRADIENT_CHECKPOINTING is False
    assert getattr(pkg_config, "COMPILE_MODE", None) is None
    assert getattr(pkg_config, "COMPILE_DYNAMIC", False) is False


def test_architecture_and_preset_reject_boolean_int_coercion_and_propagate_mla():
    with pytest.raises(ValueError, match="positive integers"):
        ModelArchitectureConfig(d_model=True, nhead=1).validate()  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="use_mla must be a boolean"):
        ModelArchitectureConfig(use_mla="false").validate()  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="batch_size must be a positive integer"):
        TrainingPreset(batch_size=0)

    with pytest.raises(ValueError, match="batch_size must be a positive integer"):
        TrainingPreset(batch_size=True)  # type: ignore[arg-type]

    mla_arch = ModelArchitectureConfig(
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        use_mla=True,
        mla_latent_dim=32,
        mla_num_latent_heads=2,
        use_sliding_window=False,
    )
    preset = TrainingPreset(architecture=mla_arch, context_length=64, batch_size=2)
    ns = argparse.Namespace(
        train_file="dataset/train_data_train.jsonl",
        model_save_dir="model_weights",
        use_mla=False,
        mla_latent_dim=128,
        mla_num_latent_heads=4,
        use_sliding_window=True,
        seed=None,
    )
    preset.apply_to_namespace(ns)
    assert ns.use_mla is True
    assert ns.mla_latent_dim == 32
    assert ns.mla_num_latent_heads == 2
    assert ns.use_sliding_window is False


def test_validator_complete_coerces_nested_mappings_and_preserves_mla_kwargs(tmp_path):
    from src.config.validator import ConfigValidator, ExperimentConfig

    train_path = tmp_path / "train.jsonl"
    train_path.write_text('{"text": "hello"}\n', encoding="utf-8")

    validator = ConfigValidator(strict=True)
    is_valid, cfg, warnings = validator.validate_complete(
        {
            "experiment_name": "mla_check",
            "model": {
                "d_model": 256,
                "nhead": 8,
                "num_layers": 4,
                "dim_feedforward": 1024,
                "max_len": 2048,
                "use_mla": True,
                "mla_latent_dim": 64,
                "mla_num_latent_heads": 4,
                "use_sliding_window": False,
            },
            "training": {
                "context_length": 128,
                "batch_size": 8,
                "accumulation_steps": 2,
                "warmup_steps": 100,
                "total_training_steps": 1000,
            },
            "dataset": {
                "train_file": str(train_path),
            },
        }
    )
    assert cfg is not None
    assert warnings["model"] == []
    assert warnings["training"] == []
    assert warnings["dataset"] == []
    assert warnings["general"] == []
    assert is_valid is (not bool(warnings["system"]))

    model_kwargs = cfg.to_model_kwargs()
    assert model_kwargs["max_len"] == 2048
    assert model_kwargs["use_mla"] is True
    assert model_kwargs["mla_latent_dim"] == 64
    assert model_kwargs["mla_num_latent_heads"] == 4

    trainer_kwargs = cfg.to_trainer_kwargs()
    assert trainer_kwargs["use_mla"] is True
    assert trainer_kwargs["mla_latent_dim"] == 64
    assert trainer_kwargs["mla_num_latent_heads"] == 4

    # MLA + sliding-window must report architectural incompatibility
    ok_conflict, _, conflict_warnings = validator.validate_complete(
        {
            "model": {
                "d_model": 256,
                "nhead": 8,
                "use_mla": True,
                "use_sliding_window": True,
            },
            "dataset": {"train_file": str(train_path)},
        }
    )
    assert ok_conflict is False
    assert any("Sliding-window attention is not supported with MLA" in w for w in conflict_warnings["model"])

    # Mutable defaults across ExperimentConfig instances must stay isolated
    c1 = ExperimentConfig()
    c2 = ExperimentConfig()
    c1.tags.append("isolated")
    assert c2.tags == []


def test_clean_before_run_skips_custom_save_dir_logs():
    import shutil
    from src import run as run_mod

    repo_root = Path(run_mod.__file__).resolve().parent.parent
    custom_save = repo_root / "tmp_custom_run_dir"
    custom_logs = custom_save / "logs"
    custom_logs.mkdir(parents=True, exist_ok=True)
    marker = custom_logs / "keep.log"
    marker.write_text("keep", encoding="utf-8")
    try:
        run_mod._clean_before_run(str(custom_save), clean_plots=False)
        assert custom_logs.exists() and custom_logs.is_dir()
        assert not marker.exists()
    finally:
        shutil.rmtree(custom_save, ignore_errors=True)
