"""Unit and CLI tests for scripts.colab_r4.checkpoint_inventory."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.colab_r4.checkpoint_inventory import (
    INVENTORY_REPORT_FORMAT,
    RETENTION_PLAN_FORMAT,
    audit_checkpoint_inventory,
    main,
    plan_conservative_retention,
    verify_inventory_report,
)


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _make_receipt(
    updates: int,
    *,
    attempts: int | None = None,
    complete: bool = True,
    run_id: str = "run-synth-001",
    fingerprint: str = "fp-synth-001",
    sha256: str | None = None,
    bytes_size: int = 1000,
    file_id: str | None = None,
) -> dict:
    rec = {
        "updates": updates,
        "attempts": updates if attempts is None else attempts,
        "complete": complete,
        "run_id": run_id,
        "fingerprint": fingerprint,
        "sha256": _sha(f"ckpt-{updates}") if sha256 is None else sha256,
        "bytes": bytes_size,
    }
    if file_id is not None:
        rec["file_id"] = file_id
    return rec


def test_contiguous_happy_path_with_step_zero_seed() -> None:
    receipts = [
        _make_receipt(0, bytes_size=250),
        _make_receipt(100, bytes_size=1000),
        _make_receipt(200, bytes_size=1010),
        _make_receipt(300, bytes_size=990),
    ]
    report = audit_checkpoint_inventory(
        receipts,
        expected_step_cadence=100,
        expected_run_id="run-synth-001",
        expected_fingerprint="fp-synth-001",
    )
    assert report["format"] == INVENTORY_REPORT_FORMAT
    assert report["ok"] is True
    assert report["quality_passed"] is False
    assert report["complete_count"] == 4
    assert report["latest_complete_step"] == 300
    assert report["total_bytes"] == 3250
    assert report["errors"] == []
    assert verify_inventory_report(report)["ok"] is True


def test_step_gap_detection() -> None:
    receipts = [
        _make_receipt(0, bytes_size=200),
        _make_receipt(100, bytes_size=1000),
        _make_receipt(300, bytes_size=1000),
    ]
    report = audit_checkpoint_inventory(receipts, expected_step_cadence=100)
    assert report["ok"] is False
    gap_errors = [e for e in report["errors"] if e["code"] == "step-gap"]
    assert len(gap_errors) == 1
    assert gap_errors[0]["detail"]["missing_steps"] == [200]


def test_duplicate_step_identical_sha_warning_only() -> None:
    shared_sha = _sha("same-100")
    receipts = [
        _make_receipt(100, sha256=shared_sha, file_id="fid-a"),
        _make_receipt(100, sha256=shared_sha, file_id="fid-b"),
    ]
    report = audit_checkpoint_inventory(receipts, expected_step_cadence=100)
    assert report["ok"] is True
    assert report["duplicate_steps"]["identical_sha"] == [100]
    assert report["duplicate_steps"]["conflicting_sha"] == []
    assert any(w["code"] == "duplicate-step" for w in report["warnings"])


def test_duplicate_step_conflicting_sha_error() -> None:
    receipts = [
        _make_receipt(100, sha256=_sha("v1"), file_id="fid-a"),
        _make_receipt(100, sha256=_sha("v2"), file_id="fid-b"),
    ]
    report = audit_checkpoint_inventory(receipts, expected_step_cadence=100)
    assert report["ok"] is False
    assert report["duplicate_steps"]["conflicting_sha"] == [100]
    assert any(e["code"] == "duplicate-step" for e in report["errors"])


def test_incomplete_checkpoint_detected() -> None:
    receipts = [
        _make_receipt(100, complete=True),
        _make_receipt(200, complete=False),
    ]
    report = audit_checkpoint_inventory(receipts, expected_step_cadence=100)
    assert report["ok"] is False
    assert report["latest_complete_step"] == 100
    assert any(e["code"] == "incomplete-checkpoint" for e in report["errors"])


def test_invalid_sha256_detected() -> None:
    receipts = [_make_receipt(100, sha256="NOTHEX")]
    report = audit_checkpoint_inventory(receipts, expected_step_cadence=100)
    assert report["ok"] is False
    assert any(e["code"] == "invalid-sha256" for e in report["errors"])


def test_run_id_and_fingerprint_mismatch_detected() -> None:
    receipts = [
        _make_receipt(100, run_id="run-other", fingerprint="fp-other"),
    ]
    report = audit_checkpoint_inventory(
        receipts,
        expected_step_cadence=100,
        expected_run_id="run-expected",
        expected_fingerprint="fp-expected",
    )
    assert report["ok"] is False
    codes = {e["code"] for e in report["errors"]}
    assert "run-id-mismatch" in codes
    assert "fingerprint-mismatch" in codes


def test_size_outlier_detection() -> None:
    receipts = [
        _make_receipt(100, bytes_size=1000),
        _make_receipt(200, bytes_size=1005),
        _make_receipt(300, bytes_size=995),
        _make_receipt(400, bytes_size=2500),
    ]
    report = audit_checkpoint_inventory(
        receipts,
        expected_step_cadence=100,
        max_size_deviation_pct=15.0,
    )
    assert report["ok"] is False
    outliers = [e for e in report["errors"] if e["code"] == "size-outlier"]
    assert len(outliers) == 1
    assert outliers[0]["updates"] == 400


def test_retention_plan_protects_step_zero_milestones_latest_and_protected() -> None:
    receipts = [
        _make_receipt(0, bytes_size=200),
        _make_receipt(100, bytes_size=1000),
        _make_receipt(200, bytes_size=1000),
        _make_receipt(500, bytes_size=1000),
        _make_receipt(1000, bytes_size=1000),
        _make_receipt(1100, bytes_size=1000),
        _make_receipt(1200, bytes_size=1000),
        _make_receipt(1300, bytes_size=1000),
    ]
    plan = plan_conservative_retention(
        receipts,
        keep_latest=2,
        milestone_every=1000,
        protect_steps=[500],
    )
    assert plan["format"] == RETENTION_PLAN_FORMAT
    assert plan["dry_run"] is True
    assert plan["destructive_action_taken"] is False
    assert plan["quality_passed"] is False
    assert verify_inventory_report(plan)["ok"] is True

    kept_steps = {item["updates"] for item in plan["keep"]}
    prunable_steps = {item["updates"] for item in plan["prunable_candidates"]}
    assert {0, 500, 1000, 1200, 1300}.issubset(kept_steps)
    assert prunable_steps == {100, 200, 1100}
    assert plan["reclaimable_bytes"] == 3000


def test_retention_plan_routes_incomplete_and_duplicates_to_manual_review() -> None:
    shared_sha = _sha("dup-400")
    receipts = [
        _make_receipt(100, bytes_size=1000),
        _make_receipt(200, complete=False, bytes_size=500),
        _make_receipt(400, sha256=shared_sha, file_id="f1", bytes_size=1000),
        _make_receipt(400, sha256=shared_sha, file_id="f2", bytes_size=1000),
        _make_receipt(500, bytes_size=1000),
        _make_receipt(600, bytes_size=1000),
        _make_receipt(700, bytes_size=1000),
    ]
    plan = plan_conservative_retention(receipts, keep_latest=2, milestone_every=1000)
    review_steps = {item["updates"] for item in plan["manual_review"]}
    prunable_steps = {item["updates"] for item in plan["prunable_candidates"]}
    assert review_steps == {200, 400}
    assert 200 not in prunable_steps
    assert 400 not in prunable_steps


def test_verify_inventory_report_detects_tampering_and_quality_passed() -> None:
    report = audit_checkpoint_inventory([_make_receipt(100)], expected_step_cadence=100)
    tampered = dict(report)
    tampered["complete_count"] = 999
    ver = verify_inventory_report(tampered)
    assert ver["ok"] is False
    assert any(e["code"] == "digest-mismatch" for e in ver["errors"])

    passed = dict(report)
    passed["quality_passed"] = True
    ver2 = verify_inventory_report(passed)
    assert ver2["ok"] is False
    assert any(e["code"] == "policy-violation" for e in ver2["errors"])


def test_cli_audit_exit_codes_0_and_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    clean_path = tmp_path / "clean.json"
    clean_path.write_text(
        json.dumps([_make_receipt(0), _make_receipt(100)]),
        encoding="utf-8",
    )
    rc0 = main(["audit", str(clean_path), "--expected-step-cadence", "100"])
    assert rc0 == 0
    out0 = json.loads(capsys.readouterr().out)
    assert out0["ok"] is True

    gap_path = tmp_path / "gap.json"
    gap_path.write_text(
        json.dumps([_make_receipt(0), _make_receipt(100), _make_receipt(300)]),
        encoding="utf-8",
    )
    rc1 = main(["audit", str(gap_path), "--expected-step-cadence", "100"])
    assert rc1 == 1
    out1 = json.loads(capsys.readouterr().out)
    assert out1["ok"] is False


def test_cli_exclusive_out_refuses_overwrite_with_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = tmp_path / "receipts.json"
    src.write_text(json.dumps([_make_receipt(0), _make_receipt(100)]), encoding="utf-8")
    out_file = tmp_path / "report.json"

    rc_first = main(["audit", str(src), "--out", str(out_file)])
    assert rc_first == 0
    assert out_file.exists()

    rc_second = main(["audit", str(src), "--out", str(out_file)])
    assert rc_second == 2
    err = json.loads(capsys.readouterr().err)
    assert err["error"] == "output-exists"


def test_cli_verify_and_plan_retention_subcommands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = tmp_path / "receipts.json"
    src.write_text(
        json.dumps([_make_receipt(0), _make_receipt(100), _make_receipt(200)]),
        encoding="utf-8",
    )
    plan_out = tmp_path / "plan.json"
    rc_plan = main(["plan-retention", str(src), "--keep-latest", "1", "--out", str(plan_out)])
    assert rc_plan == 0
    plan = json.loads(plan_out.read_text(encoding="utf-8"))
    assert plan["dry_run"] is True

    rc_ver = main(["verify", str(plan_out)])
    assert rc_ver == 0
    ver = json.loads(capsys.readouterr().out)
    assert ver["ok"] is True


def test_cli_missing_file_returns_exit_2(tmp_path: Path) -> None:
    missing = tmp_path / "does-not-exist.json"
    rc = main(["audit", str(missing)])
    assert rc == 2


def test_subprocess_invocation_pure_stdlib() -> None:
    proc = subprocess.run(
        [sys.executable, "scripts/colab_r4/checkpoint_inventory.py", "verify", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "verify" in proc.stdout


def test_non_finite_max_size_deviation_pct_rejected() -> None:
    receipts = [_make_receipt(100)]
    for bad in (float("nan"), float("inf"), float("-inf"), -1.0, True):
        with pytest.raises(Exception):
            audit_checkpoint_inventory(receipts, max_size_deviation_pct=bad)


def test_strict_bool_rejected_on_updates_attempts_bytes() -> None:
    base = _make_receipt(100)
    for field in ("updates", "attempts", "bytes"):
        bad = dict(base)
        bad[field] = True
        report = audit_checkpoint_inventory([bad], expected_step_cadence=100)
        assert report["ok"] is False
        assert any(e["field"].endswith(f".{field}") for e in report["errors"])


def test_retention_plan_tampering_and_policy_flags_caught() -> None:
    plan = plan_conservative_retention(
        [_make_receipt(0), _make_receipt(100), _make_receipt(200)],
        keep_latest=1,
    )
    assert verify_inventory_report(plan)["ok"] is True

    tampered_digest = dict(plan)
    tampered_digest["reclaimable_bytes"] = 999999
    ver_digest = verify_inventory_report(tampered_digest)
    assert ver_digest["ok"] is False
    assert any(e["code"] == "digest-mismatch" for e in ver_digest["errors"])

    bad_flags = dict(plan)
    bad_flags["dry_run"] = False
    bad_flags["destructive_action_taken"] = True
    ver_flags = verify_inventory_report(bad_flags)
    assert ver_flags["ok"] is False
    assert any(e["field"] == "dry_run" for e in ver_flags["errors"])
    assert any(e["field"] == "destructive_action_taken" for e in ver_flags["errors"])

    bad_count = dict(plan)
    bad_count["keep_count"] = 99
    ver_count = verify_inventory_report(bad_count)
    assert ver_count["ok"] is False
    assert any(e["code"] == "count-mismatch" for e in ver_count["errors"])


def test_conflicting_sha_duplicate_and_malformed_updates_in_retention_plan() -> None:
    receipts = [
        _make_receipt(100, bytes_size=1000),
        _make_receipt(200, sha256=_sha("c1"), file_id="c1", bytes_size=1000),
        _make_receipt(200, sha256=_sha("c2"), file_id="c2", bytes_size=1000),
        _make_receipt(300, bytes_size=1000),
        {"updates": "bad", "attempts": 0, "complete": True, "run_id": "r", "fingerprint": "f", "sha256": _sha("x"), "bytes": 500},
    ]
    plan = plan_conservative_retention(receipts, keep_latest=1, milestone_every=1000)
    review_items = plan["manual_review"]
    assert any(i["updates"] == 200 and "duplicate-step-conflicting-sha" in i["reasons"] for i in review_items)
    assert any(i["updates"] is None and "invalid-updates" in i["reasons"] for i in review_items)
    # Step 300 is latest non-duplicate complete -> kept; step 100 is prunable -> 1000 bytes.
    assert {i["updates"] for i in plan["keep"]} == {300}
    assert {i["updates"] for i in plan["prunable_candidates"]} == {100}
    assert plan["reclaimable_bytes"] == 1000


def test_sha256_starting_with_one_no_leak_false_positive() -> None:
    sha_one = "1" + "a" * 63
    receipts = [_make_receipt(100, sha256=sha_one)]
    report = audit_checkpoint_inventory(receipts, expected_step_cadence=100)
    assert report["ok"] is True
    assert report["errors"] == []
