"""Unit and CLI tests for scripts/colab_r4/receipt_validator.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
VALIDATOR_CLI = _REPO_ROOT / "scripts" / "colab_r4" / "receipt_validator.py"

HEX64_A = "a" * 64
HEX64_B = "b" * 64
HEX64_C = "c" * 64
HEX64_STARTS_ONE = "1" + ("a" * 63)


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(VALIDATOR_CLI), *args],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def test_validate_receipt_valid_and_cli(tmp_path: Path) -> None:
    receipt = {
        "format": "t4-stage-receipt-v1",
        "complete": True,
        "sha256": HEX64_STARTS_ONE,
        "updates": 100,
        "tokens": 10000,
        "steps": [{"step": 0}, {"step": 50}, {"step": 100}],
    }
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(receipt), encoding="utf-8")

    proc = _run_cli("validate-receipt", str(path))
    assert proc.returncode == 0
    report = json.loads(proc.stdout)
    assert report["format"] == "t4-receipt-validation-v1"
    assert report["ok"] is True
    assert report["errors"] == []


def test_validate_receipt_rejects_bundle_format(tmp_path: Path) -> None:
    bundle_as_receipt = {
        "format": "t4-ablation-bundle-v1",
        "spec_sha256": HEX64_A,
        "manifest_sha256": HEX64_B,
        "bundle_sha256": HEX64_C,
    }
    path = tmp_path / "bundle_receipt.json"
    path.write_text(json.dumps(bundle_as_receipt), encoding="utf-8")

    proc = _run_cli("validate-receipt", str(path))
    assert proc.returncode == 1
    report = json.loads(proc.stdout)
    assert any(e["code"] == "schema-mismatch" for e in report["errors"])


def test_validate_receipt_sibling_formats(tmp_path: Path) -> None:
    for fmt in ("t4-ablation-audit-v1", "t4-ablation-dry-run-report-v1", "t4-readiness-report-v1"):
        path = tmp_path / f"{fmt}.json"
        path.write_text(json.dumps({"format": fmt}), encoding="utf-8")
        proc = _run_cli("validate-receipt", str(path))
        assert proc.returncode == 0


def test_validate_receipt_failures(tmp_path: Path) -> None:
    bad = {
        "format": "unknown-v0",
        "sha256": "not-hex",
        "steps": [{"step": 20}, {"step": 10}],
    }
    path = tmp_path / "bad_receipt.json"
    path.write_text(json.dumps(bad), encoding="utf-8")

    proc = _run_cli("validate-receipt", str(path))
    assert proc.returncode == 1
    report = json.loads(proc.stdout)
    assert report["ok"] is False
    codes = {e["code"] for e in report["errors"]}
    assert "schema-mismatch" in codes
    assert "invalid-sha256" in codes
    assert "counter-regression" in codes


def test_validate_manifest_valid_and_invalid(tmp_path: Path) -> None:
    good = {
        "format": "t4-ablation-workspace-v1",
        "manifest_sha256": HEX64_A,
        "spec_sha256": HEX64_B,
        "files": {"ablation-spec.json": {"sha256": HEX64_C}},
    }
    good_path = tmp_path / "manifest.json"
    good_path.write_text(json.dumps(good), encoding="utf-8")
    assert _run_cli("validate-manifest", str(good_path)).returncode == 0

    bad = {"format": "t4-ablation-workspace-v1", "files": {"a.json": {"sha256": "1234"}}}
    bad_path = tmp_path / "bad_manifest.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    proc = _run_cli("validate-manifest", str(bad_path))
    assert proc.returncode == 1
    report = json.loads(proc.stdout)
    assert any(e["code"] == "invalid-sha256" for e in report["errors"])


def test_quota_ledger_boolean_explicit_limit_and_at_timestamps(tmp_path: Path) -> None:
    ledger = {
        "format": "t4-quota-ledger-v1",
        "counts": {"t4_granted": 1, "limit": 1},
        "closed_observation_intervals": [
            ["2026-12-20T00:00:00Z", "2026-12-20T01:00:00Z"],
            {
                "last_explicit_limit": "2026-12-20T01:00:00Z",
                "first_positive_evidence": "2026-12-20T02:00:00Z",
                "gap_minutes": 60,
            },
        ],
        "records": [
            {"at": "2026-12-20T00:00:00Z", "step": 10, "kind": "t4_granted", "explicit_limit": False},
            {"at": "2026-12-20T01:00:00Z", "step": 20, "kind": "limit", "explicit_limit": True},
        ],
    }
    path = tmp_path / "ledger.json"
    path.write_text(json.dumps(ledger), encoding="utf-8")
    proc = _run_cli("validate-quota-ledger", str(path))
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["ok"] is True


def test_quota_ledger_limit_consistency_errors(tmp_path: Path) -> None:
    ledger = {
        "format": "t4-quota-ledger-v1",
        "records": [
            {"timestamp": "2026-12-20T00:00:00Z", "kind": "limit", "explicit_limit": False},
            {"timestamp": "2026-12-20T01:00:00Z", "kind": "t4_granted", "explicit_limit": True},
        ],
    }
    path = tmp_path / "bad_limit_ledger.json"
    path.write_text(json.dumps(ledger), encoding="utf-8")
    proc = _run_cli("validate-quota-ledger", str(path))
    assert proc.returncode == 1
    codes = {e["code"] for e in json.loads(proc.stdout)["errors"]}
    assert "limit-consistency" in codes


def test_quota_ledger_counts_and_intervals_validation(tmp_path: Path) -> None:
    ledger = {
        "format": "t4-quota-ledger-v1",
        "counts": {"bad_bool": True, "bad_neg": -1},
        "closed_observation_intervals": [
            ["2026-12-20T02:00:00Z", "2026-12-20T01:00:00Z"],
            {
                "last_explicit_limit": "2026-12-20T03:00:00Z",
                "first_positive_evidence": "2026-12-20T01:00:00Z",
                "gap_minutes": -5,
            },
        ],
        "records": [
            {"at": "2026-12-20T02:00:00Z", "kind": "ok"},
            {"at": "2026-12-20T01:00:00Z", "kind": "ok"},
        ],
    }
    path = tmp_path / "bad_counts_ledger.json"
    path.write_text(json.dumps(ledger), encoding="utf-8")
    proc = _run_cli("validate-quota-ledger", str(path))
    assert proc.returncode == 1
    codes = {e["code"] for e in json.loads(proc.stdout)["errors"]}
    assert "invalid-type" in codes
    assert "invalid-interval" in codes
    assert "timestamp-regression" in codes


def test_quota_ledger_jsonl_and_malformed_lines(tmp_path: Path) -> None:
    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text("{not-json}\n", encoding="utf-8")
    proc = _run_cli("validate-quota-ledger", str(bad_jsonl))
    assert proc.returncode == 2


def test_quota_ledger_non_dict_json_records(tmp_path: Path) -> None:
    ledger = {"format": "t4-quota-ledger-v1", "records": ["not-a-dict"]}
    path = tmp_path / "non_dict_records.json"
    path.write_text(json.dumps(ledger), encoding="utf-8")
    proc = _run_cli("validate-quota-ledger", str(path))
    assert proc.returncode == 2


def test_validate_bundle_quality_passed_bool_vs_non_bool(tmp_path: Path) -> None:
    for qp in (False, True):
        bundle = {
            "format": "t4-ablation-bundle-v1",
            "spec_sha256": HEX64_A,
            "manifest_sha256": HEX64_B,
            "bundle_sha256": HEX64_C,
            "quality_passed": qp,
        }
        b_path = tmp_path / f"bundle_{qp}.json"
        b_path.write_text(json.dumps(bundle), encoding="utf-8")
        proc = _run_cli("validate-bundle", str(b_path))
        assert proc.returncode == 0
        assert json.loads(proc.stdout)["warnings"] == []

    bad_bundle = {
        "format": "t4-ablation-bundle-v1",
        "spec_sha256": HEX64_A,
        "manifest_sha256": HEX64_B,
        "bundle_sha256": HEX64_C,
        "quality_passed": "yes",
    }
    bad_path = tmp_path / "bundle_bad.json"
    bad_path.write_text(json.dumps(bad_bundle), encoding="utf-8")
    proc = _run_cli("validate-bundle", str(bad_path))
    assert proc.returncode == 1
    assert any(e["code"] == "invalid-type" for e in json.loads(proc.stdout)["errors"])


def test_leak_scan_sha256_starting_with_one_no_false_positive(tmp_path: Path) -> None:
    path = tmp_path / "sha_one.txt"
    path.write_text(f"digest={HEX64_STARTS_ONE}\n", encoding="utf-8")
    proc = _run_cli("leak-scan", str(path))
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["errors"] == []


def test_leak_scan_synthetic_fixtures(tmp_path: Path) -> None:
    synthetic_text = "\n".join(
        [
            "contact: redacted-user@example.invalid",
            "path: /Users/redacted_user/project",
            "drive: 1A2B3C4D5E6F7G8H9I0J1K2L3M4N5O6P",
            "token: ghp_0123456789abcdef0123456789abcdef0123",
        ]
    )
    leak_path = tmp_path / "leak.txt"
    leak_path.write_text(synthetic_text, encoding="utf-8")
    proc = _run_cli("leak-scan", str(leak_path))
    assert proc.returncode == 1
    codes = {e["code"] for e in json.loads(proc.stdout)["errors"]}
    assert {"leak-email", "leak-home-path", "leak-drive-id", "leak-credential"} <= codes


def test_cli_io_error_and_argparse_usage_exit_code_2(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.json"
    assert _run_cli("validate-receipt", str(missing)).returncode == 2
    assert _run_cli("unknown-subcommand").returncode == 2
