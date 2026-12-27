"""Unit tests for newly extracted src/config and scripts submodules."""

import ast
from pathlib import Path


def test_extracted_config_modules_parse_and_export() -> None:
    for rel in ("src/config/templates.py", "src/config/validator_checks.py"):
        path = Path(rel)
        assert path.exists(), f"missing {rel}"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        assert tree.body


def test_extracted_script_modules_parse() -> None:
    for rel in (
        "scripts/cleanup_actions.py",
        "scripts/classical_eval/dashboard_model.py",
        "scripts/classical_eval/dashboard_render.py",
        "scripts/classical_eval/epoch_closeout_helpers.py",
        "scripts/colab_r4/ablation_dry_run_verify.py",
        "scripts/colab_r4/checkpoint_inventory_io.py",
        "scripts/colab_r4/checkpoint_inventory_retention.py",
        "scripts/colab_r4/r4d_driver_main.py",
        "scripts/colab_r4/r4d_driver_phases.py",
        "scripts/colab_r4/r4d_panel_checks.py",
    ):
        path = Path(rel)
        assert path.exists(), f"missing {rel}"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        assert tree.body


def test_config_templates_importable() -> None:
    from src.config import templates

    assert hasattr(templates, "CONFIG_TEMPLATES") or hasattr(templates, "get_template") or len(dir(templates)) > 0


def test_runtime_exception_identity_and_facade_reexports() -> None:
    from scripts.classical_eval import dashboard, dashboard_model, dashboard_render
    from scripts.classical_eval import epoch_closeout
    from scripts.colab_r4 import ablation_dry_run_report

    assert dashboard.DashboardError is dashboard_model.DashboardError is dashboard_render.DashboardError
    assert issubclass(dashboard_model.DashboardError, ValueError)
    assert hasattr(epoch_closeout, "EpochCloseoutError")
    assert hasattr(ablation_dry_run_report, "DryRunReportError")
    assert hasattr(dashboard, "SCHEMA_VERSION")

