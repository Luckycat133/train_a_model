"""Unit tests for scripts/classical_eval/milestone_comparator.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.classical_eval import milestone_comparator as mc  # noqa: E402

HEX64_A = "a" * 64
HEX64_B = "b" * 64
HEX64_C = "c" * 64


def _receipt(
    step: int,
    *,
    run_id: str = "run-1",
    old_nll: float = 2.0,
    old_ppl: float = 7.389,
    new_nll: float = 2.5,
    new_ppl: float = 12.182,
    old_sha: str = HEX64_A,
    new_sha: str = HEX64_B,
    runtime: dict | None = None,
) -> dict:
    payload: dict = {
        "step": step,
        "run_id": run_id,
        "checkpoint_sha256": HEX64_C,
        "splits": {
            "old": {"nll": old_nll, "ppl": old_ppl, "targets": 1000, "sha256": old_sha},
            "new": {"nll": new_nll, "ppl": new_ppl, "targets": 1000, "sha256": new_sha},
        },
    }
    if runtime is not None:
        payload["runtime"] = runtime
    return payload


def test_schema_version_quality_passed_and_deterministic_sha256() -> None:
    m1 = _receipt(1000, old_ppl=10.0, new_ppl=12.0)
    m2 = _receipt(2000, old_ppl=9.5, new_ppl=11.4)
    r1 = mc.compare_milestones([m1, m2])
    r2 = mc.compare_milestones([m1, m2])

    assert r1["schema_version"] == "classical-milestone-comparison-v1"
    assert r1["quality_passed"] is False
    assert mc._is_hex64(r1["comparison_sha256"])
    assert r1["comparison_sha256"] == r2["comparison_sha256"]


def test_chronological_sorting_and_duplicate_step_rejection() -> None:
    m_late = _receipt(3000, run_id="r3", old_ppl=8.0, new_ppl=10.0)
    m_early = _receipt(1000, run_id="r1", old_ppl=10.0, new_ppl=12.0)
    m_mid = _receipt(2000, run_id="r2", old_ppl=9.0, new_ppl=11.0)

    report = mc.compare_milestones([m_late, m_early, m_mid])
    assert report["steps"] == [1000, 2000, 3000]
    assert report["run_ids"] == ["r1", "r2", "r3"]

    dup = _receipt(2000, run_id="r2-dup", old_ppl=9.1, new_ppl=11.1)
    with pytest.raises(mc.MilestoneComparatorError) as exc_info:
        mc.compare_milestones([m_early, m_mid, dup])
    assert exc_info.value.code == "duplicate-step"


def test_load_receipt_and_file_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(mc.MilestoneComparatorError) as exc_info:
        mc.load_receipt("not-a-dict")
    assert exc_info.value.code == "invalid-receipt"

    with pytest.raises(mc.MilestoneComparatorError) as exc_info:
        mc.load_receipt(_receipt(1000, run_id=""), label="bad")
    assert exc_info.value.code == "invalid-run-id"

    bad_step = _receipt(1000)
    bad_step["step"] = True
    with pytest.raises(mc.MilestoneComparatorError) as exc_info:
        mc.load_receipt(bad_step)
    assert exc_info.value.code == "invalid-step"

    bad_sha = _receipt(1000)
    bad_sha["checkpoint_sha256"] = "not-hex"
    with pytest.raises(mc.MilestoneComparatorError) as exc_info:
        mc.load_receipt(bad_sha)
    assert exc_info.value.code == "invalid-checkpoint-sha"

    bad_json_file = tmp_path / "bad.json"
    bad_json_file.write_text("{not valid json", encoding="utf-8")
    with pytest.raises(mc.MilestoneComparatorError) as exc_info:
        mc.load_receipt_file(bad_json_file)
    assert exc_info.value.code == "invalid-json"


def test_same_runtime_vs_cross_runtime_drift() -> None:
    rt_a = {"cudnn_version": "9.1", "torch_version": "2.5.0", "cuda_runtime": "12.4", "device_name": "H100"}
    rt_b = {"cudnn_version": "9.2", "torch_version": "2.5.0", "cuda_runtime": "12.4", "device_name": "H100"}
    parent = _receipt(500, old_ppl=11.0, new_ppl=13.0, runtime=rt_a)
    m1 = _receipt(1000, old_ppl=10.5, new_ppl=12.5, runtime=rt_a)

    same_report = mc.compare_milestones([m1], parent=parent)
    assert same_report["cross_runtime_reference"] is False
    assert same_report["runtime_differences"] == []
    assert same_report["advisory_note"] is None

    m2 = _receipt(2000, old_ppl=10.0, new_ppl=12.0, runtime=rt_b)
    drift_report = mc.compare_milestones([m1, m2], parent=parent)
    assert drift_report["cross_runtime_reference"] is True
    assert len(drift_report["runtime_differences"]) == 1
    assert drift_report["runtime_differences"][0]["step"] == 2000
    assert drift_report["advisory_note"] is not None
    assert "Cross-runtime reference detected" in drift_report["advisory_note"]


def test_vs_first_and_vs_parent_deltas_and_beats_flags() -> None:
    parent = _receipt(500, old_nll=2.4, old_ppl=11.0, new_nll=2.6, new_ppl=13.4)
    m1 = _receipt(1000, old_nll=2.3, old_ppl=10.0, new_nll=2.5, new_ppl=12.0)
    m2 = _receipt(2000, old_nll=2.2, old_ppl=9.0, new_nll=2.7, new_ppl=14.0)

    report = mc.compare_milestones([m1, m2], parent=parent)
    d1 = report["deltas"][0]
    d2 = report["deltas"][1]

    assert d1["vs_first"]["old_ppl_delta"] == pytest.approx(0.0)
    assert d2["vs_first"]["old_ppl_delta"] == pytest.approx(-1.0)
    assert d2["vs_first"]["old_ppl_pct"] == pytest.approx(-10.0)
    assert d2["vs_first"]["new_ppl_pct"] == pytest.approx((14.0 - 12.0) / 12.0 * 100.0)
    assert d2["vs_first"]["old_nll_delta"] == pytest.approx(-0.1)
    assert d2["vs_first"]["new_nll_delta"] == pytest.approx(0.2)

    assert d1["vs_parent"]["beats_parent_old"] is True
    assert d1["vs_parent"]["beats_parent_new"] is True
    assert d1["vs_parent"]["beats_parent_both"] is True
    assert d1["vs_parent"]["old_ppl_delta"] == pytest.approx(-1.0)
    assert d1["vs_parent"]["new_nll_delta"] == pytest.approx(-0.1)

    assert d2["vs_parent"]["beats_parent_old"] is True
    assert d2["vs_parent"]["beats_parent_new"] is False
    assert d2["vs_parent"]["beats_parent_both"] is False


def test_best_old_and_new_ppl_selection_and_tie_breaking() -> None:
    m1 = _receipt(1000, run_id="r1", old_ppl=9.0, new_ppl=10.0)
    m2 = _receipt(2000, run_id="r2", old_ppl=9.0, new_ppl=10.0)
    m3 = _receipt(3000, run_id="r3", old_ppl=9.5, new_ppl=9.8)

    report = mc.compare_milestones([m3, m2, m1])
    assert report["best_old_ppl"]["step"] == 1000
    assert report["best_new_ppl"]["step"] == 3000


def test_slopes_per_1k_steps_overall_and_last_interval() -> None:
    m1 = _receipt(1000, old_ppl=10.0, new_ppl=20.0)
    m2 = _receipt(2000, old_ppl=9.0, new_ppl=19.0)
    m3 = _receipt(3000, old_ppl=11.0, new_ppl=17.0)

    report = mc.compare_milestones([m1, m2, m3])
    overall = report["slopes_per_1k_steps"]["overall"]
    last = report["slopes_per_1k_steps"]["last_interval"]

    assert overall["old_ppl_per_1k_steps"] == pytest.approx(0.5)
    assert overall["new_ppl_per_1k_steps"] == pytest.approx(-1.5)
    assert last["old_ppl_per_1k_steps"] == pytest.approx(2.0)
    assert last["new_ppl_per_1k_steps"] == pytest.approx(-2.0)


def test_domain_divergence_alert_default_and_custom_threshold() -> None:
    m1 = _receipt(1000, old_ppl=10.0, new_ppl=10.0)
    m2 = _receipt(2000, old_ppl=10.0, new_ppl=10.1)  # +1.0% divergence

    default_report = mc.compare_milestones([m1, m2])
    assert default_report["alert_detected"] is True
    assert any(a["code"] == "domain-divergence" for a in default_report["alerts"])

    custom_report = mc.compare_milestones([m1, m2], divergence_threshold_pct=2.0)
    assert not any(a["code"] == "domain-divergence" for a in custom_report["alerts"])


def test_split_sha_mismatch_alerts() -> None:
    parent = _receipt(500, old_sha=HEX64_A, new_sha=HEX64_B)
    m1 = _receipt(1000, old_sha=HEX64_A, new_sha=HEX64_B)
    m2 = _receipt(2000, old_sha=HEX64_C, new_sha=HEX64_B)

    report = mc.compare_milestones([m1, m2], parent=parent)
    scopes = {(a["code"], a["scope"], a["step"]) for a in report["alerts"]}
    assert ("split-sha-mismatch", "parent", 2000) in scopes
    assert ("split-sha-mismatch", "first-milestone", 2000) in scopes


def test_render_comparison_markdown() -> None:
    parent = _receipt(500, old_ppl=11.0, new_ppl=13.0)
    m1 = _receipt(1000, run_id="r1", old_ppl=10.0, new_ppl=12.0)
    report = mc.compare_milestones([m1], parent=parent)
    md = mc.render_comparison_markdown(report)

    assert "# Milestone Comparison Report" in md
    assert "classical-milestone-comparison-v1" in md
    assert "| 1000 | r1 |" in md


def test_cli_exit_codes_and_exclusive_write_refusal(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    m_dir = tmp_path / "milestones"
    m_dir.mkdir()
    m1_path = m_dir / "01.json"
    m2_path = m_dir / "02.json"
    parent_path = tmp_path / "parent.json"

    m1_path.write_text(json.dumps(_receipt(1000, old_ppl=10.0, new_ppl=10.0)), encoding="utf-8")
    m2_path.write_text(json.dumps(_receipt(2000, old_ppl=10.0, new_ppl=10.0)), encoding="utf-8")
    parent_path.write_text(json.dumps(_receipt(500, old_ppl=11.0, new_ppl=11.0)), encoding="utf-8")

    out_json = tmp_path / "report.json"
    out_md = tmp_path / "report.md"

    rc = mc.main([
        "--milestones-dir",
        str(m_dir),
        "--parent",
        str(parent_path),
        "--output",
        str(out_json),
        "--markdown",
        str(out_md),
        "--fail-on-alert",
    ])
    assert rc == 0
    assert out_json.exists()
    assert out_md.exists()
    capsys.readouterr()

    # Exclusive write refusal when output already exists
    rc_refuse = mc.main([
        "--milestones",
        str(m1_path),
        str(m2_path),
        "--output",
        str(out_json),
    ])
    assert rc_refuse == 2
    err = capsys.readouterr().err
    assert "output-exists" in err

    # Exit 1 when --fail-on-alert triggers
    m2_div = tmp_path / "02_div.json"
    m2_div.write_text(json.dumps(_receipt(2000, old_ppl=10.0, new_ppl=15.0)), encoding="utf-8")
    rc_alert = mc.main([
        "--milestones",
        str(m1_path),
        str(m2_div),
        "--fail-on-alert",
    ])
    assert rc_alert == 1


def test_panel_snapshot_parsing_and_mean_rep8_validation() -> None:
    snap_receipt = _receipt(1000)
    snap_receipt["panel_snapshot"] = {
        "format": mc.PANEL_SNAPSHOT_FORMAT,
        "rep4": {"mean": 0.75},
        "mean_rep8": 0.8,
        "cue_counts": {"a": 1, "b": 2},
    }
    norm = mc.load_receipt(snap_receipt)
    assert norm["panel"] == {
        "mean_rep4": 0.75,
        "mean_rep8": 0.8,
        "flagged_count": 3,
        "source": mc.PANEL_SNAPSHOT_FORMAT,
    }

    for bad_val in (float("inf"), float("-inf"), float("nan"), True, False):
        bad_panel = _receipt(1000)
        bad_panel["panel"] = {"mean_rep4": 0.5, "mean_rep8": bad_val}
        with pytest.raises(mc.MilestoneComparatorError) as exc_info:
            mc.load_receipt(bad_panel)
        assert exc_info.value.code == "invalid-panel"


def test_insufficient_milestones_empty_input() -> None:
    with pytest.raises(mc.MilestoneComparatorError) as exc_info:
        mc.compare_milestones([])
    assert exc_info.value.code == "insufficient-milestones"


def test_invalid_threshold_negative_and_non_finite() -> None:
    m1 = _receipt(1000)
    for bad_threshold in (-0.1, float("nan"), float("inf"), True):
        with pytest.raises(mc.MilestoneComparatorError) as exc_info:
            mc.compare_milestones([m1], divergence_threshold_pct=bad_threshold)
        assert exc_info.value.code == "invalid-threshold"


def test_render_comparison_markdown_invalid_report() -> None:
    with pytest.raises(mc.MilestoneComparatorError) as exc_info:
        mc.render_comparison_markdown({"schema_version": "wrong"})
    assert exc_info.value.code == "invalid-report"

    with pytest.raises(mc.MilestoneComparatorError) as exc_info:
        mc.render_comparison_markdown({"schema_version": mc.SCHEMA_VERSION, "deltas": []})
    assert exc_info.value.code == "invalid-report"


def test_cli_markdown_exclusive_write_refusal(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    m1_path = tmp_path / "m1.json"
    m1_path.write_text(json.dumps(_receipt(1000)), encoding="utf-8")
    md_target = tmp_path / "existing.md"
    md_target.write_text("already here", encoding="utf-8")

    rc = mc.main(["--milestones", str(m1_path), "--markdown", str(md_target)])
    assert rc == 2
    assert "output-exists" in capsys.readouterr().err


def test_single_milestone_step_span_zero_slopes() -> None:
    m1 = _receipt(1000, old_ppl=10.0, new_ppl=12.0)
    report = mc.compare_milestones([m1])
    assert report["slopes_per_1k_steps"] == {
        "overall": {"old_ppl_per_1k_steps": 0.0, "new_ppl_per_1k_steps": 0.0},
        "last_interval": {"old_ppl_per_1k_steps": 0.0, "new_ppl_per_1k_steps": 0.0},
    }


def test_duplicate_milestone_step_rejection() -> None:
    m1 = _receipt(1000, run_id="r1")
    m2 = _receipt(1000, run_id="r2")
    with pytest.raises(mc.MilestoneComparatorError) as exc_info:
        mc.compare_milestones([m1, m2])
    assert exc_info.value.code == "duplicate-step"


def test_cli_milestones_dir_missing_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    missing_dir = tmp_path / "does_not_exist"
    rc = mc.main(["--milestones-dir", str(missing_dir)])
    assert rc == 2
    assert "invalid-dir" in capsys.readouterr().err


def test_runtime_policy_integer_cudnn_cross_runtime_drift() -> None:
    parent = _receipt(500, old_ppl=11.0, new_ppl=13.0)
    parent["runtime_policy"] = {
        "cudnn_version": 92900,
        "cuda_runtime": "13.0",
        "device_name": "Tesla T4",
    }
    target = _receipt(1000, old_ppl=10.5, new_ppl=12.5)
    target["runtime_policy"] = {
        "cudnn_version": 92400,
        "cuda_runtime": "13.0",
        "device_name": "Tesla T4",
    }

    report = mc.compare_milestones([target], parent=parent)
    assert report["cross_runtime_reference"] is True
    assert report["runtime_differences"] == [
        {
            "step": 1000,
            "run_id": "run-1",
            "differences": [
                {"field": "cudnn_version", "parent": "92900", "target": "92400"},
            ],
        }
    ]
    assert report["advisory_note"] is not None


def test_runtime_policy_bool_cudnn_rejected() -> None:
    receipt = _receipt(1000)
    receipt["runtime_policy"] = {"cudnn_version": True}
    with pytest.raises(mc.MilestoneComparatorError) as exc_info:
        mc.load_receipt(receipt)
    assert exc_info.value.code == "invalid-runtime"

