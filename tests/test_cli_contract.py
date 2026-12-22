import argparse
from pathlib import Path
import subprocess
import sys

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
    import importlib.util
    from pathlib import Path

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
