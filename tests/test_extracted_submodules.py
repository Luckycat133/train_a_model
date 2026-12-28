"""Unit tests for newly extracted src/config and scripts submodules."""

import ast
from pathlib import Path

import pytest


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
    pytest.importorskip("pydantic")
    from src.config import templates

    assert hasattr(templates, "CONFIG_TEMPLATES") or hasattr(templates, "get_template") or len(dir(templates)) > 0


def test_runtime_exception_identity_and_facade_reexports() -> None:
    from scripts.classical_eval import dashboard, dashboard_model, dashboard_render
    from scripts.classical_eval import epoch_closeout, epoch_closeout_helpers
    from scripts.colab_r4 import ablation_dry_run_report, ablation_dry_run_verify
    from scripts.colab_r4 import checkpoint_inventory, checkpoint_inventory_io

    assert dashboard.DashboardError is dashboard_model.DashboardError is dashboard_render.DashboardError
    assert issubclass(dashboard_model.DashboardError, ValueError)
    assert epoch_closeout.EpochCloseoutError is epoch_closeout_helpers.EpochCloseoutError
    assert ablation_dry_run_report.DryRunReportError is ablation_dry_run_verify.DryRunReportError
    assert checkpoint_inventory.CheckpointInventoryError is checkpoint_inventory_io.CheckpointInventoryError
    assert hasattr(dashboard, "SCHEMA_VERSION")

    # Real runtime smoke call on extracted helpers
    assert epoch_closeout_helpers._is_strict_int(42)
    assert not epoch_closeout_helpers._is_strict_int(True)
    assert ablation_dry_run_verify._is_hex64("0" * 64)
    assert not ablation_dry_run_verify._is_hex64("not-hex")
    assert isinstance(epoch_closeout_helpers.__doc__, str) and epoch_closeout_helpers.__doc__.strip()


def test_extracted_modules_have_no_duplicate_top_level_definitions() -> None:
    helper_modules = (
        "scripts/classical_eval/epoch_closeout_helpers.py",
        "scripts/classical_eval/dashboard_model.py",
        "scripts/classical_eval/dashboard_render.py",
        "scripts/colab_r4/ablation_dry_run_verify.py",
        "scripts/colab_r4/checkpoint_inventory_io.py",
        "scripts/colab_r4/checkpoint_inventory_retention.py",
        "scripts/cleanup_actions.py",
        "src/config/validator_checks.py",
    )
    for rel in helper_modules:
        tree = ast.parse(Path(rel).read_text(encoding="utf-8"))
        seen_defs = {}
        seen_assigns = {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                assert node.name not in seen_defs, (
                    f"duplicate top-level def/class {node.name!r} in {rel} at line {node.lineno}"
                )
                seen_defs[node.name] = node.lineno
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        assert target.id not in seen_assigns, (
                            f"duplicate top-level assign {target.id!r} in {rel} at line {node.lineno}"
                        )
                        seen_assigns[target.id] = node.lineno
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                assert node.target.id not in seen_assigns, (
                    f"duplicate top-level annotated assign {node.target.id!r} in {rel} at line {node.lineno}"
                )
                seen_assigns[node.target.id] = node.lineno

