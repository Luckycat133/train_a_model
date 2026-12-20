"""Unit and CLI tests for scripts/colab_r4/migration_provenance.py."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.colab_r4.migration_provenance import (
    RECEIPT_FORMAT,
    REPORT_FORMAT,
    build_migration_receipt,
    main,
    verify_migration_provenance,
)

PARENT_SHA = "a" * 64
EXPECTED_OTHER_SHA = "b" * 64
PARENT_FP = "0123456789abcdef"
TARGET_FP = "fedcba9876543210"


def _make_valid_receipt(**overrides):
    kwargs = {
        "parent_run_id": "run-stage-a",
        "parent_updates": 1200,
        "parent_tokens": 2400000,
        "parent_sha256": PARENT_SHA,
        "parent_fingerprint": PARENT_FP,
        "parent_namespace": "synth://ns/stage-a",
        "parent_runtime_policy": {
            "cudnn_version": "8.9.7",
            "cuda_runtime": "12.2",
            "torch_version": "2.4.0",
            "device_name": "Tesla T4",
        },
        "target_run_id": "run-stage-b",
        "target_fingerprint": TARGET_FP,
        "target_namespace": "synth://ns/stage-b",
        "target_runtime_policy": {
            "cudnn_version": "9.1.0",
            "cuda_runtime": "12.4",
            "torch_version": "2.5.1",
            "device_name": "Tesla T4",
        },
        "reason": "cudnn runtime drift across stages",
    }
    kwargs.update(overrides)
    return build_migration_receipt(**kwargs)


def test_build_and_verify_valid_cudnn_drift_receipt():
    receipt = _make_valid_receipt()
    assert receipt["format"] == RECEIPT_FORMAT
    assert receipt["quality_passed"] is False
    assert len(receipt["receipt_sha256"]) == 64

    report = verify_migration_provenance(receipt, require_runtime_drift=True)
    assert report["format"] == REPORT_FORMAT
    assert report["ok"] is True
    assert report["quality_passed"] is False
    assert report["runtime_drift_detected"] is True
    assert "cudnn_version" in report["runtime_diff"]
    assert report["errors"] == []


def test_reject_reused_fingerprint():
    receipt = _make_valid_receipt(target_fingerprint=PARENT_FP)
    report = verify_migration_provenance(receipt)
    assert report["ok"] is False
    assert any(e["code"] == "fingerprint-reuse" for e in report["errors"])


def test_reject_same_run_id_collision():
    receipt = _make_valid_receipt(target_run_id="run-stage-a")
    report = verify_migration_provenance(receipt)
    assert report["ok"] is False
    assert any(e["code"] == "run-id-collision" for e in report["errors"])


def test_reject_same_namespace_collision():
    receipt = _make_valid_receipt(target_namespace="synth://ns/stage-a")
    report = verify_migration_provenance(receipt)
    assert report["ok"] is False
    assert any(e["code"] == "namespace-collision" for e in report["errors"])


def test_reject_optimizer_state_carried():
    receipt = _make_valid_receipt(optimizer_state_carried=True)
    report = verify_migration_provenance(receipt)
    assert report["ok"] is False
    assert any(e["code"] == "state-carryover-forbidden" for e in report["errors"])


def test_reject_scheduler_state_carried():
    receipt = _make_valid_receipt(scheduler_state_carried=True)
    report = verify_migration_provenance(receipt)
    assert report["ok"] is False
    assert any(e["code"] == "state-carryover-forbidden" for e in report["errors"])


def test_reject_data_stream_position_carried():
    receipt = _make_valid_receipt(data_stream_position_carried=True)
    report = verify_migration_provenance(receipt)
    assert report["ok"] is False
    assert any(e["code"] == "state-carryover-forbidden" for e in report["errors"])


def test_reject_incomplete_parent_checkpoint():
    receipt = _make_valid_receipt(parent_complete=False)
    report = verify_migration_provenance(receipt)
    assert report["ok"] is False
    assert any(e["code"] == "incomplete-parent" for e in report["errors"])


def test_reject_tampered_receipt_sha256():
    receipt = _make_valid_receipt()
    tampered = copy.deepcopy(receipt)
    tampered["target"]["reason"] = "mutated after signing"
    report = verify_migration_provenance(tampered)
    assert report["ok"] is False
    assert any(e["code"] == "digest-mismatch" for e in report["errors"])


def test_require_runtime_drift_pass_and_fail():
    same_policy = {
        "cudnn_version": "8.9.7",
        "cuda_runtime": "12.2",
        "torch_version": "2.4.0",
        "device_name": "Tesla T4",
    }
    receipt = _make_valid_receipt(
        parent_runtime_policy=same_policy,
        target_runtime_policy=same_policy,
    )
    ok_report = verify_migration_provenance(receipt, require_runtime_drift=False)
    assert ok_report["ok"] is True
    assert ok_report["runtime_drift_detected"] is False

    fail_report = verify_migration_provenance(receipt, require_runtime_drift=True)
    assert fail_report["ok"] is False
    assert any(e["code"] == "missing-runtime-drift" for e in fail_report["errors"])


def test_expected_parent_sha256_mismatch():
    receipt = _make_valid_receipt()
    report = verify_migration_provenance(receipt, expected_parent_sha256=EXPECTED_OTHER_SHA)
    assert report["ok"] is False
    assert any(e["code"] == "parent-sha-mismatch" for e in report["errors"])


def test_reject_synthetic_leak_email():
    receipt = _make_valid_receipt(reason="contact dev@example.org for review")
    report = verify_migration_provenance(receipt)
    assert report["ok"] is False
    assert any(e["code"] == "leak-email" for e in report["errors"])


def test_reject_invalid_migration_mode():
    receipt = _make_valid_receipt(migration_mode="full_resume")
    report = verify_migration_provenance(receipt)
    assert report["ok"] is False
    assert any(e["code"] == "invalid-migration-mode" for e in report["errors"])


def test_cli_build_and_verify_exit_codes(tmp_path: Path, capsys):
    out_path = tmp_path / "receipt.json"
    rc_build = main([
        "build-receipt",
        "--parent-run-id", "run-a",
        "--parent-updates", "500",
        "--parent-tokens", "100000",
        "--parent-sha256", PARENT_SHA,
        "--parent-fingerprint", PARENT_FP,
        "--parent-namespace", "synth://ns/a",
        "--parent-runtime-policy", json.dumps({"cudnn_version": "8.9.7"}),
        "--target-run-id", "run-b",
        "--target-fingerprint", TARGET_FP,
        "--target-namespace", "synth://ns/b",
        "--target-runtime-policy", json.dumps({"cudnn_version": "9.1.0"}),
        "--out", str(out_path),
    ])
    assert rc_build == 0
    assert out_path.is_file()

    capsys.readouterr()
    rc_ok = main(["verify-migration", str(out_path), "--require-runtime-drift"])
    assert rc_ok == 0

    # Tamper to trigger exit 1.
    data = json.loads(out_path.read_text(encoding="utf-8"))
    data["target"]["optimizer_state_carried"] = True
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(data), encoding="utf-8")
    capsys.readouterr()
    rc_viol = main(["verify-migration", str(bad_path)])
    assert rc_viol == 1

    # Missing file triggers exit 2.
    capsys.readouterr()
    rc_io = main(["verify-migration", str(tmp_path / "missing.json")])
    assert rc_io == 2
