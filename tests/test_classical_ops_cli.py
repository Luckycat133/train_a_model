"""Unit and CLI tests for the unified pure-stdlib lingmao CLI and pyproject.toml."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

try:
    import tomllib  # type: ignore[import-not-found]
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[import-not-found]

from scripts import classical_ops

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_json(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _sample_milestone(step: int, run_id: str = "run-1", old_ppl: float = 20.0, new_ppl: float = 24.0) -> dict:
    return {
        "step": step,
        "run_id": run_id,
        "checkpoint_sha256": "a" * 64,
        "splits": {
            "old": {"nll": 3.0, "ppl": old_ppl, "targets": 1000},
            "new": {"nll": 3.2, "ppl": new_ppl, "targets": 1000},
        },
    }


def _sample_receipt(updates: int, sha_suffix: str = "0") -> dict:
    return {
        "updates": updates,
        "attempts": updates,
        "complete": True,
        "sha256": ("b" * 63) + sha_suffix,
        "bytes": 1024,
        "run_id": "run-inv",
        "fingerprint": "fp-inv",
    }


def test_pyproject_toml_metadata_and_entrypoints() -> None:
    raw = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    data = tomllib.loads(raw)

    assert data["build-system"]["build-backend"] == "setuptools.build_meta"
    assert any(req.startswith("setuptools>=61") for req in data["build-system"]["requires"])

    project = data["project"]
    assert project["name"] == "lingmao-moyun"
    assert project["version"] == "0.10.37"
    assert project["requires-python"] == ">=3.9"
    assert project["dependencies"] == []
    assert project["scripts"]["lingmao"] == "scripts.classical_ops:main"

    packages_include = data["tool"]["setuptools"]["packages"]["find"]["include"]
    assert "scripts*" in packages_include
    assert "src*" in packages_include


def test_doctor_text_output(capsys: pytest.CaptureFixture[str]) -> None:
    rc = classical_ops.main(["doctor"])
    captured = capsys.readouterr()
    assert rc == 0
    assert "lingmao doctor v0.10.37" in captured.out
    assert "ops/eval stdlib tools: 21/21 available" in captured.out


def test_doctor_json_output(capsys: pytest.CaptureFixture[str]) -> None:
    rc = classical_ops.main(["doctor", "--json"])
    captured = capsys.readouterr()
    assert rc == 0
    payload = json.loads(captured.out)
    assert payload["schema_version"] == "lingmao-doctor-v1"
    assert payload["ok"] is True
    assert payload["quality_passed"] is False
    assert payload["ops_eval_tools_available"] == 21
    assert isinstance(payload["torch_available"], bool)
    assert payload["elapsed_ms"] >= 0.0


def test_demo_text_and_no_color_strips_ansi(capsys: pytest.CaptureFixture[str]) -> None:
    rc = classical_ops.main(["demo", "--no-color"])
    captured = capsys.readouterr()
    assert rc == 0
    assert "\x1b[" not in captured.out
    assert "quality_passed: false" in captured.out
    assert "Total elapsed:" in captured.out


def test_demo_force_color_contains_ansi(capsys: pytest.CaptureFixture[str]) -> None:
    rc = classical_ops.main(["demo", "--force-color"])
    captured = capsys.readouterr()
    assert rc == 0
    assert "\x1b[" in captured.out
    assert "quality_passed: false" in classical_ops.strip_ansi(captured.out)


def test_demo_json_and_artifact_generation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_dir = tmp_path / "demo_out"
    rc = classical_ops.main(["demo", "--out-dir", str(out_dir), "--json"])
    captured = capsys.readouterr()
    assert rc == 0
    payload = json.loads(captured.out)
    assert payload["ok"] is True
    assert payload["quality_passed"] is False
    assert payload["cross_runtime_reference"] is True
    assert payload["beats_parent_both"] is True
    assert payload["retention_dry_run"] is True
    assert payload["total_elapsed_ms"] >= 0.0
    assert len(payload["stages"]) == 6
    assert payload["stages"][-1]["stage"] == "sample_inspector"

    for key in (
        "stage_trajectory",
        "milestone_comparison",
        "checkpoint_inventory",
        "retention_plan",
        "sample_comparison",
    ):
        artifact_path = Path(payload["artifacts"][key])
        assert artifact_path.exists()
        data = json.loads(artifact_path.read_text(encoding="utf-8"))
        assert data["quality_passed"] is False

    report_path = Path(payload["sample_report_path"])
    assert report_path == Path(payload["artifacts"]["sample_report_html"])
    assert report_path.is_file()
    report_html = report_path.read_text(encoding="utf-8")
    assert len(report_html) > 0
    assert "http://" not in report_html and "https://" not in report_html
    assert "<mark" in report_html
    assert "quality_passed: false" in report_html

    quota_path = Path(payload["artifacts"]["quota_summary"])
    assert quota_path.exists()
    quota_data = json.loads(quota_path.read_text(encoding="utf-8"))
    assert quota_data["valid"] is True


def test_unknown_command_returns_exit_code_2(capsys: pytest.CaptureFixture[str]) -> None:
    rc = classical_ops.main(["does-not-exist"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "unknown command" in captured.err


def test_empty_argv_and_version_flags(capsys: pytest.CaptureFixture[str]) -> None:
    assert classical_ops.main([]) == 2
    assert classical_ops.main(["--version"]) == 0
    assert "0.10.37" in capsys.readouterr().out


def test_passthrough_trajectory(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    m1 = _write_json(tmp_path / "m1.json", _sample_milestone(100, old_ppl=22.0, new_ppl=26.0))
    m2 = _write_json(tmp_path / "m2.json", _sample_milestone(200, old_ppl=19.0, new_ppl=22.0))
    rc = classical_ops.main(["trajectory", "--compare-trajectory", "--milestones", str(m1), str(m2)])
    captured = capsys.readouterr()
    assert rc == 0
    report = json.loads(captured.out)
    assert report["quality_passed"] is False
    assert report["steps"] == [100, 200]


def test_passthrough_compare(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    m1 = _write_json(tmp_path / "m1.json", _sample_milestone(100, old_ppl=18.0, new_ppl=20.0))
    parent = _write_json(tmp_path / "parent.json", _sample_milestone(100, run_id="p", old_ppl=22.0, new_ppl=25.0))
    rc = classical_ops.main(["compare", "--milestones", str(m1), "--parent", str(parent)])
    captured = capsys.readouterr()
    assert rc == 0
    report = json.loads(captured.out)
    assert report["deltas"][0]["vs_parent"]["beats_parent_both"] is True


def test_passthrough_quota_validate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ledger = tmp_path / "quota.jsonl"
    event = {
        "at": "2026-12-01T00:00:00+00:00",
        "kind": "t4_granted",
        "source": "test",
        "evidence": "T4 allocated",
        "explicit_limit": False,
    }
    ledger.write_text(json.dumps(event) + "\n", encoding="utf-8")
    rc = classical_ops.main(["quota", "validate", "--ledger", str(ledger)])
    captured = capsys.readouterr()
    assert rc == 0
    payload = json.loads(captured.out)
    assert payload["valid"] is True


def test_passthrough_inventory_plan_retention(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    receipts = _write_json(tmp_path / "receipts.json", [_sample_receipt(0, "0"), _sample_receipt(100, "1")])
    rc = classical_ops.main(["inventory", "plan-retention", str(receipts)])
    captured = capsys.readouterr()
    assert rc == 0
    plan = json.loads(captured.out)
    assert plan["dry_run"] is True
    assert plan["destructive_action_taken"] is False


def test_passthrough_validate_leak_scan(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    clean_file = tmp_path / "clean.txt"
    clean_file.write_text("synthetic public-safe note\n", encoding="utf-8")
    rc = classical_ops.main(["validate", "leak-scan", str(clean_file)])
    captured = capsys.readouterr()
    assert rc == 0
    report = json.loads(captured.out)
    assert report["ok"] is True


def test_passthrough_dashboard_fallback_returns_2(capsys: pytest.CaptureFixture[str]) -> None:
    with mock.patch.object(classical_ops, "_load_passthrough_main", return_value=None):
        rc = classical_ops.main(["dashboard", "--help"])
    captured = capsys.readouterr()
    assert rc == 2
    assert "not available" in captured.err


def test_synthetic_fixtures_contain_no_private_markers() -> None:
    fixtures_text = json.dumps(classical_ops._build_synthetic_fixtures())
    for forbidden in ("/Users/", "@", "AIza", "ghp_", "sk-"):
        assert forbidden not in fixtures_text


def test_passthrough_quota_summarize(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ledger = tmp_path / "quota.jsonl"
    event = {
        "at": "2026-12-01T00:00:00+00:00",
        "kind": "t4_granted",
        "source": "test",
        "evidence": "T4 allocated",
        "explicit_limit": False,
    }
    ledger.write_text(json.dumps(event) + "\n", encoding="utf-8")
    rc = classical_ops.main(["quota", "summarize", "--ledger", str(ledger)])
    captured = capsys.readouterr()
    assert rc == 0
    payload = json.loads(captured.out)
    assert payload["event_count"] == 1


def test_passthrough_inventory_audit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    receipts = _write_json(tmp_path / "receipts.json", [_sample_receipt(0, "0"), _sample_receipt(100, "1")])
    rc = classical_ops.main(["inventory", "audit", str(receipts)])
    captured = capsys.readouterr()
    assert rc == 0
    report = json.loads(captured.out)
    assert report["quality_passed"] is False


def test_demo_stage_timings_and_steps() -> None:
    payload = json.loads(classical_ops.run_demo(as_json=True)[1])
    assert payload["stages"][1]["detail"].startswith("steps=200->13056")


def test_strip_ansi_helper() -> None:
    colored = classical_ops._style("hello", "32", color=True)
    assert "\x1b[" in colored
    assert classical_ops.strip_ansi(colored) == "hello"



def test_list_text_and_json_categories(capsys: pytest.CaptureFixture[str]) -> None:
    rc = classical_ops.main(["list"])
    captured = capsys.readouterr()
    assert rc == 0
    assert "[builtin]" in captured.out
    assert "[eval]" in captured.out
    assert "[ops]" in captured.out

    rc = classical_ops.main(["list", "--category", "eval", "--json"])
    captured = capsys.readouterr()
    assert rc == 0
    payload = json.loads(captured.out)
    assert payload["schema_version"] == "lingmao-command-list-v1"
    assert payload["quality_passed"] is False
    assert payload["category"] == "eval"
    assert payload["total_commands"] == 11
    assert all(cmd["category"] == "eval" for cmd in payload["commands"])


def test_doctor_checks_all_passthrough_modules_and_preserves_keys(capsys: pytest.CaptureFixture[str]) -> None:
    rc = classical_ops.main(["doctor", "--json"])
    captured = capsys.readouterr()
    assert rc == 0
    payload = json.loads(captured.out)
    expected_keys = {
        "schema_version",
        "cli_version",
        "ok",
        "quality_passed",
        "python_version",
        "python_gte_39",
        "ops_eval_tools_available",
        "ops_eval_tools_total",
        "torch_available",
        "modules",
        "elapsed_ms",
    }
    assert expected_keys.issubset(payload.keys())
    assert payload["ops_eval_tools_total"] == 21
    assert payload["ops_eval_tools_available"] == 21
    assert payload["ok"] is True
    for target in classical_ops.PASSTHROUGH_TARGETS.values():
        mod_name = target.split(":", 1)[0]
        assert mod_name in payload["modules"]


def test_demo_json_summary_schema(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_dir = tmp_path / "demo_summary"
    rc = classical_ops.main(["demo", "--out-dir", str(out_dir), "--no-color", "--json"])
    captured = capsys.readouterr()
    assert rc == 0
    payload = json.loads(captured.out)
    assert payload["schema_version"] == "lingmao-demo-summary-v1"
    assert payload["out_dir"] == str(out_dir)
    assert payload["dashboard_path"] == str(out_dir / "dashboard.html")
    assert Path(payload["dashboard_path"]).is_file()
    assert payload["elapsed_ms"] >= 0.0


@pytest.mark.parametrize(
    "cmd",
    [
        "trajectory",
        "compare",
        "dashboard",
        "closeout",
        "samples",
        "cadence",
        "panels",
        "panel-regression",
        "ablation-bridge",
        "protocol",
        "quota",
        "inventory",
        "validate",
        "readiness",
        "migration",
        "ablation-plan",
        "ablation-run",
        "ablation-orchestrate",
        "ablation-dry-run",
        "ablation-archive",
        "curate",
    ],
)
def test_passthrough_help_exits_zero(cmd: str, capsys: pytest.CaptureFixture[str]) -> None:
    rc = classical_ops.main([cmd, "--help"])
    capsys.readouterr()
    assert rc == 0


@pytest.mark.parametrize(
    ("exit_val", "expected_rc"),
    [
        (None, 0),
        (0, 0),
        (2, 2),
        (True, 1),
        ("fatal message", 1),
    ],
)
def test_passthrough_system_exit_normalization(
    monkeypatch: pytest.MonkeyPatch, exit_val: object, expected_rc: int
) -> None:
    def _raise_exit(_argv: object) -> int:
        raise SystemExit(exit_val)

    monkeypatch.setattr(classical_ops, "_load_passthrough_main", lambda _target: _raise_exit)
    assert classical_ops.main(["quota"]) == expected_rc
