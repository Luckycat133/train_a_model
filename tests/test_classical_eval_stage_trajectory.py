"""Unit and CLI tests for scripts.classical_eval.stage_trajectory."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

from scripts.classical_eval.stage_trajectory import (
    PANEL_SNAPSHOT_FORMAT,
    TRAJECTORY_FORMAT,
    StageTrajectoryError,
    compare_stage_trajectory,
    main,
    normalize_milestone,
    render_trajectory_markdown,
    verify_stage_trajectory,
)

_SHA_A = "a" * 64
_SHA_B = "b" * 64


def _milestone(
    step: int,
    run_id: str,
    *,
    old_ppl: float = 10.0,
    new_ppl: float = 20.0,
    old_nll: float = 2.3,
    new_nll: float = 3.0,
    old_targets: int = 1000,
    new_targets: int = 500,
    checkpoint_sha256: str | None = None,
    panel: Dict[str, Any] | None = None,
    panel_snapshot: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    obj: Dict[str, Any] = {
        "step": step,
        "run_id": run_id,
        "splits": {
            "old": {"nll": old_nll, "ppl": old_ppl, "targets": old_targets},
            "new": {"nll": new_nll, "ppl": new_ppl, "targets": new_targets},
        },
    }
    if checkpoint_sha256 is not None:
        obj["checkpoint_sha256"] = checkpoint_sha256
    if panel is not None:
        obj["panel"] = panel
    if panel_snapshot is not None:
        obj["panel_snapshot"] = panel_snapshot
    return obj


def test_multi_milestone_happy_path_and_digest() -> None:
    m1 = _milestone(100, "run-s1", old_ppl=12.0, new_ppl=24.0, checkpoint_sha256=_SHA_A, panel={"mean_rep4": 0.12, "flagged_count": 3})
    m2 = _milestone(200, "run-s2", old_ppl=11.0, new_ppl=22.0, checkpoint_sha256=_SHA_B, panel={"mean_rep4": 0.09, "flagged_count": 1})
    m3 = _milestone(300, "run-s3", old_ppl=10.5, new_ppl=21.0, panel={"mean_rep4": 0.08, "flagged_count": 1})

    report = compare_stage_trajectory([m1, m2, m3])
    assert report["format"] == TRAJECTORY_FORMAT
    assert report["quality_passed"] is False
    assert report["milestone_count"] == 3
    assert report["steps"] == [100, 200, 300]
    assert report["best_old_ppl_step"] == 300
    assert report["best_new_ppl_step"] == 300
    assert report["lowest_rep4_step"] == 300
    assert report["alerts"] == []
    assert report["regression_detected"] is False
    assert len(report["transitions"]) == 2
    assert report["transitions"][0]["old_ppl_delta"] == pytest.approx(-1.0)
    assert report["transitions"][0]["rep4_delta"] == pytest.approx(-0.03)
    assert report["transitions"][0]["flagged_delta"] == -2

    ok, errors = verify_stage_trajectory(report)
    assert ok is True
    assert errors == []


def test_panel_snapshot_payload_normalized() -> None:
    snap = {
        "format": PANEL_SNAPSHOT_FORMAT,
        "rep4": {"mean": 0.05},
        "cue_counts": {"loop": 1, "short_eos": 2},
    }
    m1 = _milestone(10, "r1", panel_snapshot=snap)
    m2 = _milestone(20, "r2", panel={"mean_rep4": 0.04, "flagged_count": 2})
    report = compare_stage_trajectory([m1, m2])
    assert report["milestones"][0]["panel"]["flagged_count"] == 3
    assert report["transitions"][0]["rep4_delta"] == pytest.approx(-0.01)


def test_rejects_non_monotonic_steps() -> None:
    m1 = _milestone(200, "r1")
    m2 = _milestone(200, "r2")
    with pytest.raises(StageTrajectoryError) as exc:
        compare_stage_trajectory([m1, m2])
    assert exc.value.code == "non-monotonic-step"


def test_rejects_invalid_checkpoint_sha() -> None:
    with pytest.raises(StageTrajectoryError) as exc:
        normalize_milestone(_milestone(10, "r1", checkpoint_sha256="NOTHEX"), 0)
    assert exc.value.code == "invalid-checkpoint-sha"


def test_rejects_non_positive_ppl_or_nll() -> None:
    with pytest.raises(StageTrajectoryError) as exc:
        compare_stage_trajectory([_milestone(10, "r1", old_ppl=0.0), _milestone(20, "r2")])
    assert exc.value.code == "invalid-ppl"

    with pytest.raises(StageTrajectoryError) as exc2:
        compare_stage_trajectory([_milestone(10, "r1", new_nll=-1.0), _milestone(20, "r2")])
    assert exc2.value.code == "invalid-nll"


def test_split_targets_changed_alert() -> None:
    m1 = _milestone(10, "r1", old_targets=1000, new_targets=500)
    m2 = _milestone(20, "r2", old_targets=1200, new_targets=500)
    report = compare_stage_trajectory([m1, m2])
    codes = [a["code"] for a in report["alerts"]]
    assert "split-targets-changed" in codes
    assert report["regression_detected"] is True


def test_old_ppl_regression_alert() -> None:
    m1 = _milestone(10, "r1", old_ppl=10.0)
    m2 = _milestone(20, "r2", old_ppl=10.2)
    report = compare_stage_trajectory([m1, m2])
    assert any(a["code"] == "old-ppl-regression" for a in report["alerts"])
    assert report["regression_detected"] is True


def test_new_ppl_regression_alert() -> None:
    m1 = _milestone(10, "r1", new_ppl=20.0)
    m2 = _milestone(20, "r2", new_ppl=20.5)
    report = compare_stage_trajectory([m1, m2])
    assert any(a["code"] == "new-ppl-regression" for a in report["alerts"])
    assert report["regression_detected"] is True


def test_rep4_regression_alert() -> None:
    m1 = _milestone(10, "r1", panel={"mean_rep4": 0.05})
    m2 = _milestone(20, "r2", panel={"mean_rep4": 0.08})
    report = compare_stage_trajectory([m1, m2])
    assert any(a["code"] == "rep4-regression" for a in report["alerts"])


def test_render_trajectory_markdown_deterministic() -> None:
    report = compare_stage_trajectory([
        _milestone(10, "r1", panel={"mean_rep4": 0.1}),
        _milestone(20, "r2", panel={"mean_rep4": 0.05}),
    ])
    md1 = render_trajectory_markdown(report)
    md2 = render_trajectory_markdown(report)
    assert md1 == md2
    assert "| 10 | r1 |" in md1
    assert "| 20 | r2 |" in md1


def test_verify_detects_tampered_digest_and_quality_flag() -> None:
    report = compare_stage_trajectory([_milestone(10, "r1"), _milestone(20, "r2")])
    tampered = dict(report)
    tampered["trajectory_sha256"] = "0" * 64
    ok, errors = verify_stage_trajectory(tampered)
    assert ok is False
    assert any("mismatch" in e for e in errors)

    flipped = dict(report)
    flipped["quality_passed"] = True
    ok2, errors2 = verify_stage_trajectory(flipped)
    assert ok2 is False
    assert any("quality_passed" in e for e in errors2)


def test_cli_exit_0_and_exclusive_outputs(tmp_path: Path) -> None:
    p1 = tmp_path / "m1.json"
    p2 = tmp_path / "m2.json"
    p1.write_text(json.dumps(_milestone(10, "r1", old_ppl=12.0, new_ppl=24.0)), encoding="utf-8")
    p2.write_text(json.dumps(_milestone(20, "r2", old_ppl=11.0, new_ppl=22.0)), encoding="utf-8")

    json_out = tmp_path / "report.json"
    md_out = tmp_path / "report.md"
    rc = main([
        "--compare-trajectory",
        "--milestones",
        str(p1),
        str(p2),
        "--json-out",
        str(json_out),
        "--md-out",
        str(md_out),
    ])
    assert rc == 0
    assert json_out.exists()
    assert md_out.exists()

    rc_dup = main([
        "--compare-trajectory",
        "--milestones",
        str(p1),
        str(p2),
        "--json-out",
        str(json_out),
    ])
    assert rc_dup == 2

    rc_ver = main(["--verify", str(json_out)])
    assert rc_ver == 0


def test_cli_exit_1_on_regression_and_failed_verify(tmp_path: Path) -> None:
    p1 = tmp_path / "m1.json"
    p2 = tmp_path / "m2.json"
    p1.write_text(json.dumps(_milestone(10, "r1", old_ppl=10.0)), encoding="utf-8")
    p2.write_text(json.dumps(_milestone(20, "r2", old_ppl=15.0)), encoding="utf-8")

    out = tmp_path / "reg.json"
    rc = main(["--compare-trajectory", "--milestones", str(p1), str(p2), "--json-out", str(out)])
    assert rc == 1

    tampered = json.loads(out.read_text(encoding="utf-8"))
    tampered["trajectory_sha256"] = "f" * 64
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(tampered), encoding="utf-8")
    rc_bad = main(["--verify", str(bad)])
    assert rc_bad == 1


def test_cli_exit_2_on_insufficient_milestones(tmp_path: Path) -> None:
    p1 = tmp_path / "m1.json"
    p1.write_text(json.dumps(_milestone(10, "r1")), encoding="utf-8")
    rc = main(["--compare-trajectory", "--milestones", str(p1)])
    assert rc == 2


def test_subprocess_invocation(tmp_path: Path) -> None:
    p1 = tmp_path / "m1.json"
    p2 = tmp_path / "m2.json"
    p1.write_text(json.dumps(_milestone(10, "r1")), encoding="utf-8")
    p2.write_text(json.dumps(_milestone(20, "r2")), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-m", "scripts.classical_eval.stage_trajectory", "--compare-trajectory", "--milestones", str(p1), str(p2)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    payload = json.loads(proc.stdout)
    assert payload["format"] == TRAJECTORY_FORMAT


def test_receipt_fallback_in_normalize_milestone() -> None:
    wrapped = {
        "receipt": {
            "updates": 500,
            "run_id": "colab-r4-s1",
            "sha256": _SHA_A,
            "complete": True,
        },
        "splits": {
            "old": {"nll": 2.1, "ppl": 8.2, "targets": 1000},
            "new": {"nll": 2.9, "ppl": 18.1, "targets": 500},
        },
    }
    norm = normalize_milestone(wrapped, 0)
    assert norm["step"] == 500
    assert norm["run_id"] == "colab-r4-s1"
    assert norm["checkpoint_sha256"] == _SHA_A


def test_cumulative_drift_alerts_on_three_milestones() -> None:
    # Each step increases old_ppl by +0.3% (<= 0.5% threshold), new_ppl by +0.6% (<= 1.0%),
    # and rep4 by +0.006 (<= 0.01). Over 3 milestones, cumulative drift exceeds thresholds.
    m1 = _milestone(100, "r1", old_ppl=100.0, new_ppl=100.0, panel={"mean_rep4": 0.050})
    m2 = _milestone(200, "r2", old_ppl=100.3, new_ppl=100.6, panel={"mean_rep4": 0.056})
    m3 = _milestone(300, "r3", old_ppl=100.6, new_ppl=101.2, panel={"mean_rep4": 0.062})
    report = compare_stage_trajectory([m1, m2, m3])
    codes = [a["code"] for a in report["alerts"]]
    assert "old-ppl-regression" not in codes
    assert "new-ppl-regression" not in codes
    assert "rep4-regression" not in codes
    assert "cumulative-old-ppl-regression" in codes
    assert "cumulative-new-ppl-regression" in codes
    assert "cumulative-rep4-regression" in codes
    assert report["regression_detected"] is True


def test_rejects_invalid_panel_snapshot_mean_rep8() -> None:
    snap = {
        "format": PANEL_SNAPSHOT_FORMAT,
        "rep4": {"mean": 0.05},
        "mean_rep8": -0.1,
    }
    with pytest.raises(StageTrajectoryError) as exc:
        normalize_milestone(_milestone(10, "r1", panel_snapshot=snap), 0)
    assert exc.value.code == "invalid-panel-snapshot"


def test_verify_rejects_inconsistent_milestone_count_and_regression_flag() -> None:
    report = compare_stage_trajectory([_milestone(10, "r1"), _milestone(20, "r2")])
    bad_count = dict(report)
    bad_count["milestone_count"] = 99
    ok, errors = verify_stage_trajectory(bad_count)
    assert ok is False
    assert any("milestone_count" in e for e in errors)

    bad_flag = dict(report)
    bad_flag["regression_detected"] = True
    ok2, errors2 = verify_stage_trajectory(bad_flag)
    assert ok2 is False
    assert any("regression_detected" in e for e in errors2)
