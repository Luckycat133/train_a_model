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
        "sha256": HEX64_A,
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


def test_validate_quota_ledger_json_and_jsonl(tmp_path: Path) -> None:
    ledger_json = {
        "format": "t4-quota-ledger-v1",
        "counts": {"limit": 1, "ok": 1},
        "closed_observation_intervals": [["2026-12-20T00:00:00Z", "2026-12-20T01:00:00Z"]],
        "records": [
            {"timestamp": "2026-12-20T00:00:00Z", "step": 10, "kind": "ok"},
            {"timestamp": "2026-12-20T01:00:00Z", "step": 20, "kind": "limit", "explicit_limit": 100},
        ],
    }
    path = tmp_path / "ledger.json"
    path.write_text(json.dumps(ledger_json), encoding="utf-8")
    proc = _run_cli("validate-quota-ledger", str(path))
    assert proc.returncode == 0
    assert json.loads(proc.stdout)["ok"] is True

    jsonl_path = tmp_path / "ledger.jsonl"
    jsonl_path.write_text(
        "\n".join(
            [
                json.dumps({"timestamp": "2026-12-20T00:00:00Z", "step": 10, "kind": "limit"}),
                json.dumps({"timestamp": "2026-12-20T00:00:00Z", "step": 5, "kind": "ok", "explicit_limit": 50}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    proc_bad = _run_cli("validate-quota-ledger", str(jsonl_path))
    assert proc_bad.returncode == 1
    codes = {e["code"] for e in json.loads(proc_bad.stdout)["errors"]}
    assert "limit-consistency" in codes
    assert "counter-regression" in codes


def test_validate_bundle_and_leak_scan_synthetic(tmp_path: Path) -> None:
    bundle = {
        "format": "t4-ablation-bundle-v1",
        "spec_sha256": HEX64_A,
        "manifest_sha256": HEX64_B,
        "bundle_sha256": HEX64_C,
        "quality_passed": False,
    }
    b_path = tmp_path / "bundle.json"
    b_path.write_text(json.dumps(bundle), encoding="utf-8")
    assert _run_cli("validate-bundle", str(b_path)).returncode == 0

    # Synthetic leak fixtures only (no real emails, Drive IDs, or personal paths).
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


def test_cli_io_error_exit_code_2(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.json"
    proc = _run_cli("validate-receipt", str(missing))
    assert proc.returncode == 2
