"""Tests for scripts.classical_eval.epoch_closeout."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import pytest

from scripts.classical_eval.epoch_closeout import (
    CLOSEOUT_SCHEMA_VERSION,
    VERIFY_SCHEMA_VERSION,
    EpochCloseoutError,
    build_closeout_bundle,
    main,
    verify_closeout_bundle,
)
from scripts.colab_r4.checkpoint_inventory import audit_checkpoint_inventory


def _make_receipt(
    step: int,
    run_id: str,
    old_ppl: float,
    new_ppl: float,
    *,
    runtime_policy: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    receipt: Dict[str, Any] = {
        "step": step,
        "run_id": run_id,
        "checkpoint_sha256": "a" * 64,
        "splits": {
            "old": {"nll": 1.0, "ppl": old_ppl, "targets": 1000},
            "new": {"nll": 1.2, "ppl": new_ppl, "targets": 800},
        },
    }
    if runtime_policy is not None:
        receipt["runtime_policy"] = runtime_policy
    return receipt


def _write_json(path: Path, payload: Any) -> Path:
    path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return path


def _write_quota_jsonl(path: Path) -> Path:
    events = [
        {
            "at": "2026-12-20T01:00:00+00:00",
            "kind": "limit",
            "source": "colab",
            "evidence": "usage limit reached",
            "explicit_limit": True,
        },
        {
            "at": "2026-12-20T02:00:00+00:00",
            "kind": "t4_granted",
            "source": "colab",
            "evidence": "Tesla T4 GPU granted",
            "explicit_limit": False,
        },
    ]
    lines = [json.dumps(e, sort_keys=True) for e in events]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _sample_ckpt_receipts() -> List[Dict[str, Any]]:
    return [
        {
            "updates": 13200,
            "attempts": 1,
            "complete": True,
            "sha256": "1" * 64,
            "bytes": 1024,
            "run_id": "epoch2-r1",
            "fingerprint": "fp-epoch2",
        },
        {
            "updates": 13356,
            "attempts": 1,
            "complete": True,
            "sha256": "2" * 64,
            "bytes": 1024,
            "run_id": "epoch2-r1",
            "fingerprint": "fp-epoch2",
        },
    ]


def test_full_end_to_end_build_and_verify(tmp_path: Path) -> None:
    m1 = _write_json(tmp_path / "m1.json", _make_receipt(13200, "r1", 20.0, 25.0))
    m2 = _write_json(tmp_path / "m2.json", _make_receipt(13356, "r2", 18.0, 22.0))
    parent = _write_json(tmp_path / "parent.json", _make_receipt(10000, "parent", 21.0, 24.0))
    quota = _write_quota_jsonl(tmp_path / "quota.jsonl")
    ckpt_file = _write_json(tmp_path / "ckpts.json", {"receipts": _sample_ckpt_receipts()})
    ablation = _write_json(tmp_path / "ablation.json", {"verdict": "promising", "rep4_reduction_pct": 12.5})
    out_dir = tmp_path / "bundle"

    rc = main(
        [
            "build",
            "--stage-name", "Epoch 2",
            "--target-epoch-step", "18312",
            "--milestones", str(m1), str(m2),
            "--parent", str(parent),
            "--quota-ledger", str(quota),
            "--checkpoint-inventory", str(ckpt_file),
            "--ablation", str(ablation),
            "--title", "Epoch 2 Closeout",
            "--out-dir", str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "closeout-report.json").exists()
    assert (out_dir / "closeout-summary.md").exists()
    assert (out_dir / "dashboard.html").exists()
    assert (out_dir / "SHA256SUMS").exists()

    report = json.loads((out_dir / "closeout-report.json").read_text(encoding="utf-8"))
    assert report["schema_version"] == CLOSEOUT_SCHEMA_VERSION
    assert report["quality_passed"] is False
    assert report["current_step"] == 13356
    assert report["target_epoch_step"] == 18312
    assert report["epoch_progress_pct"] == 72.94
    assert report["epoch_completed"] is False
    assert report["steps_remaining"] == 4956
    assert report["ready_for_epoch_closeout"] is False
    assert report["checkpoint_summary"]["complete_count"] == 2
    assert report["quota_summary"]["t4_grants"] == 1
    assert report["ablation_summary"]["verdict"] == "promising"

    ver = verify_closeout_bundle(out_dir)
    assert ver["schema_version"] == VERIFY_SCHEMA_VERSION
    assert ver["ok"] is True
    assert ver["quality_passed"] is False


def test_epoch_completed_math(tmp_path: Path) -> None:
    m1 = _write_json(tmp_path / "m1.json", _make_receipt(18000, "r1", 19.0, 23.0))
    m2 = _write_json(tmp_path / "m2.json", _make_receipt(18312, "r2", 17.1, 20.7))
    out_dir = tmp_path / "done"
    res = build_closeout_bundle(
        stage_name="Epoch 2",
        target_epoch_step=18312,
        milestone_paths=[str(m1), str(m2)],
        out_dir=out_dir,
        no_dashboard=True,
    )
    assert res["epoch_completed"] is True
    assert res["alerts"] == []
    assert res["ready_for_epoch_closeout"] is True
    report = json.loads((out_dir / "closeout-report.json").read_text(encoding="utf-8"))
    assert report["epoch_progress_pct"] == 100.0
    assert report["steps_remaining"] == 0


def test_epoch_progress_clamped_above_100(tmp_path: Path) -> None:
    m1 = _write_json(tmp_path / "m1.json", _make_receipt(19000, "r1", 19.0, 23.0))
    out_dir = tmp_path / "over"
    build_closeout_bundle(
        target_epoch_step=18312,
        milestone_paths=[str(m1)],
        out_dir=out_dir,
        no_dashboard=True,
    )
    report = json.loads((out_dir / "closeout-report.json").read_text(encoding="utf-8"))
    assert report["epoch_progress_pct"] == 100.0
    assert report["steps_remaining"] == 0
    assert report["epoch_completed"] is True


def test_cross_runtime_reference_integer_cudnn(tmp_path: Path) -> None:
    parent = _write_json(
        tmp_path / "parent.json",
        _make_receipt(10000, "parent", 22.0, 26.0, runtime_policy={"cudnn_version": 91800}),
    )
    m1 = _write_json(
        tmp_path / "m1.json",
        _make_receipt(12000, "m1", 19.0, 22.0, runtime_policy={"cudnn_version": 92400}),
    )
    out_dir = tmp_path / "xrt"
    build_closeout_bundle(
        milestone_paths=[str(m1)],
        parent_path=str(parent),
        out_dir=out_dir,
        no_dashboard=True,
    )
    report = json.loads((out_dir / "closeout-report.json").read_text(encoding="utf-8"))
    pc = report["milestones_summary"]["parent_comparison"]
    assert pc is not None
    assert pc["cross_runtime_reference"] is True
    assert pc["parent_surpassed_dual_domain"] is True


def test_verify_detects_one_byte_tamper(tmp_path: Path) -> None:
    m1 = _write_json(tmp_path / "m1.json", _make_receipt(1000, "r1", 20.0, 24.0))
    out_dir = tmp_path / "bundle"
    build_closeout_bundle(milestone_paths=[str(m1)], out_dir=out_dir, no_dashboard=True)
    summary_path = out_dir / "closeout-summary.md"
    data = bytearray(summary_path.read_bytes())
    data[-1] ^= 0xFF
    summary_path.write_bytes(bytes(data))
    ver = verify_closeout_bundle(out_dir)
    assert ver["ok"] is False
    assert "closeout-summary.md" in ver["mismatched_files"]


def test_verify_detects_missing_artifact(tmp_path: Path) -> None:
    m1 = _write_json(tmp_path / "m1.json", _make_receipt(1000, "r1", 20.0, 24.0))
    out_dir = tmp_path / "bundle"
    build_closeout_bundle(milestone_paths=[str(m1)], out_dir=out_dir, no_dashboard=True)
    (out_dir / "closeout-summary.md").unlink()
    ver = verify_closeout_bundle(out_dir)
    assert ver["ok"] is False
    assert "closeout-summary.md" in ver["missing_files"]


def test_verify_rejects_path_traversal_in_sha256sums(tmp_path: Path) -> None:
    out_dir = tmp_path / "bundle"
    out_dir.mkdir()
    (out_dir / "closeout-report.json").write_text(
        json.dumps({"schema_version": CLOSEOUT_SCHEMA_VERSION, "quality_passed": False}),
        encoding="utf-8",
    )
    evil_hash = "0" * 64
    (out_dir / "SHA256SUMS").write_text(f"{evil_hash}  ../outside.txt\n", encoding="utf-8")
    ver = verify_closeout_bundle(out_dir)
    assert ver["ok"] is False
    assert any("unsafe path" in err for err in ver["errors"])


def test_verify_rejects_malformed_report_json(tmp_path: Path) -> None:
    out_dir = tmp_path / "bundle"
    out_dir.mkdir()
    bad_bytes = b"{not valid json"
    digest = hashlib.sha256(bad_bytes).hexdigest()
    (out_dir / "closeout-report.json").write_bytes(bad_bytes)
    (out_dir / "SHA256SUMS").write_text(f"{digest}  closeout-report.json\n", encoding="utf-8")
    ver = verify_closeout_bundle(out_dir)
    assert ver["ok"] is False
    assert any("malformed closeout-report.json" in err for err in ver["errors"])


def test_verify_rejects_tampered_quality_passed_true(tmp_path: Path) -> None:
    out_dir = tmp_path / "bundle"
    out_dir.mkdir()
    payload = json.dumps({"schema_version": CLOSEOUT_SCHEMA_VERSION, "quality_passed": True}).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    (out_dir / "closeout-report.json").write_bytes(payload)
    (out_dir / "SHA256SUMS").write_text(f"{digest}  closeout-report.json\n", encoding="utf-8")
    ver = verify_closeout_bundle(out_dir)
    assert ver["ok"] is False
    assert any("quality_passed" in err for err in ver["errors"])


def test_verify_missing_sha256sums(tmp_path: Path) -> None:
    out_dir = tmp_path / "empty_bundle"
    out_dir.mkdir()
    ver = verify_closeout_bundle(out_dir)
    assert ver["ok"] is False
    assert "missing SHA256SUMS" in ver["errors"]


def test_strict_exit_code_incomplete_and_complete(tmp_path: Path) -> None:
    m1 = _write_json(tmp_path / "m1.json", _make_receipt(5000, "r1", 20.0, 24.0))
    out_inc = tmp_path / "inc"
    rc_inc = main(
        [
            "build",
            "--milestones", str(m1),
            "--target-epoch-step", "18312",
            "--out-dir", str(out_inc),
            "--no-dashboard",
            "--strict",
        ]
    )
    assert rc_inc == 2

    m2 = _write_json(tmp_path / "m2.json", _make_receipt(18312, "r2", 18.0, 21.0))
    out_ok = tmp_path / "ok"
    rc_ok = main(
        [
            "build",
            "--milestones", str(m2),
            "--target-epoch-step", "18312",
            "--out-dir", str(out_ok),
            "--no-dashboard",
            "--strict",
        ]
    )
    assert rc_ok == 0


def test_no_dashboard_skips_html_and_verifies(tmp_path: Path) -> None:
    m1 = _write_json(tmp_path / "m1.json", _make_receipt(1000, "r1", 20.0, 24.0))
    out_dir = tmp_path / "no_dash"
    res = build_closeout_bundle(milestone_paths=[str(m1)], out_dir=out_dir, no_dashboard=True)
    assert res["dashboard_generated"] is False
    assert not (out_dir / "dashboard.html").exists()
    sums_text = (out_dir / "SHA256SUMS").read_text(encoding="utf-8")
    assert "dashboard.html" not in sums_text
    assert verify_closeout_bundle(out_dir)["ok"] is True


def test_minimal_build_milestones_only(tmp_path: Path) -> None:
    m1 = _write_json(tmp_path / "m1.json", _make_receipt(1000, "r1", 20.0, 24.0))
    out_dir = tmp_path / "min"
    build_closeout_bundle(milestone_paths=[str(m1)], out_dir=out_dir, no_dashboard=True)
    report = json.loads((out_dir / "closeout-report.json").read_text(encoding="utf-8"))
    assert report["checkpoint_summary"] is None
    assert report["quota_summary"] is None
    assert report["ablation_summary"] is None
    assert report["epoch_progress_pct"] is None
    assert report["epoch_completed"] is None
    assert report["steps_remaining"] is None
    assert report["ready_for_epoch_closeout"] is True
    assert report["quality_passed"] is False


def test_directory_autodiscovery_for_milestones(tmp_path: Path) -> None:
    mdir = tmp_path / "milestones"
    mdir.mkdir()
    _write_json(mdir / "01_m.json", _make_receipt(1000, "r1", 22.0, 25.0))
    _write_json(mdir / "02_m.json", _make_receipt(2000, "r2", 20.0, 23.0))
    out_dir = tmp_path / "dir_bundle"
    build_closeout_bundle(milestone_paths=[str(mdir)], out_dir=out_dir, no_dashboard=True)
    report = json.loads((out_dir / "closeout-report.json").read_text(encoding="utf-8"))
    assert report["milestones_summary"]["count"] == 2
    assert report["current_step"] == 2000


def test_checkpoint_inventory_report_json_input(tmp_path: Path) -> None:
    inv = audit_checkpoint_inventory(_sample_ckpt_receipts())
    inv_path = tmp_path / "inv_report.json"
    _write_json(inv_path, inv)
    out_dir = tmp_path / "ckpt_bundle"
    build_closeout_bundle(
        checkpoint_inventory_path=str(inv_path),
        out_dir=out_dir,
        no_dashboard=True,
    )
    report = json.loads((out_dir / "closeout-report.json").read_text(encoding="utf-8"))
    assert report["checkpoint_summary"]["total_count"] == 2
    assert report["current_step"] == 13356
    assert "missing-milestones" in report["alerts"]
    assert report["ready_for_epoch_closeout"] is False


def test_checkpoint_directory_pt_scan(tmp_path: Path) -> None:
    cdir = tmp_path / "ckpts"
    cdir.mkdir()
    (cdir / "step_00100.pt").write_bytes(b"dummy")
    (cdir / "step_00500.pt").write_bytes(b"dummy")
    out_dir = tmp_path / "pt_bundle"
    build_closeout_bundle(checkpoint_inventory_path=str(cdir), out_dir=out_dir, no_dashboard=True)
    report = json.loads((out_dir / "closeout-report.json").read_text(encoding="utf-8"))
    assert report["checkpoint_summary"]["latest_complete_step"] == 500
    assert report["current_step"] == 500


def test_quota_summary_json_input(tmp_path: Path) -> None:
    qsummary = _write_json(
        tmp_path / "quota-summary.json",
        {
            "schema_version": "t4-quota-summary-v1",
            "event_count": 3,
            "counts": {"t4_granted": 2, "disconnected": 1},
            "open_negative_observations": ["2026-12-20T00:00:00+00:00"],
            "errors": [],
            "valid": True,
        },
    )
    out_dir = tmp_path / "q_bundle"
    build_closeout_bundle(quota_ledger_path=str(qsummary), out_dir=out_dir, no_dashboard=True)
    report = json.loads((out_dir / "closeout-report.json").read_text(encoding="utf-8"))
    assert report["quota_summary"]["t4_grants"] == 2
    assert report["quota_summary"]["open_negative_observations_count"] == 1
    assert "quota-open-negative-observations:1" in report["alerts"]


def test_sha256sums_format_is_sorted_and_excludes_self(tmp_path: Path) -> None:
    m1 = _write_json(tmp_path / "m1.json", _make_receipt(1000, "r1", 20.0, 24.0))
    out_dir = tmp_path / "sums"
    build_closeout_bundle(milestone_paths=[str(m1)], out_dir=out_dir)
    lines = (out_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    names: List[str] = []
    for line in lines:
        m = re.match(r"^([0-9a-f]{64})  (.+)$", line)
        assert m is not None
        names.append(m.group(2))
    assert names == sorted(names)
    assert "SHA256SUMS" not in names
    assert "closeout-report.json" in names
    assert "closeout-summary.md" in names
    assert "dashboard.html" in names


def test_verify_cli_json_output(tmp_path: Path, capsys: Any) -> None:
    m1 = _write_json(tmp_path / "m1.json", _make_receipt(1000, "r1", 20.0, 24.0))
    out_dir = tmp_path / "cli_bundle"
    assert main(["build", "--milestones", str(m1), "--out-dir", str(out_dir), "--no-dashboard", "--json"]) == 0
    capsys.readouterr()
    rc = main(["verify", "--bundle-dir", str(out_dir), "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["quality_passed"] is False

def test_trajectory_alerts_included_in_closeout(tmp_path: Path) -> None:
    m1 = _write_json(tmp_path / "m1.json", _make_receipt(1000, "r1", 20.0, 24.0))
    m2 = _write_json(tmp_path / "m2.json", _make_receipt(2000, "r2", 25.0, 30.0))
    out_dir = tmp_path / "traj_alert"
    build_closeout_bundle(milestone_paths=[str(m1), str(m2)], out_dir=out_dir, no_dashboard=True)
    report = json.loads((out_dir / "closeout-report.json").read_text(encoding="utf-8"))
    assert any(a.startswith("trajectory:") for a in report["alerts"])
    assert report["ready_for_epoch_closeout"] is False

def test_source_pure_stdlib_and_no_private_identifiers() -> None:
    src = Path("scripts/classical_eval/epoch_closeout.py").read_text(encoding="utf-8")
    assert "file_digest" not in src
    assert "itertools.pairwise" not in src
    assert "torch" not in src.lower()
    assert "/Users/" not in src
    assert "@gmail.com" not in src

def test_quality_passed_invariant_across_outputs(tmp_path: Path) -> None:
    m1 = _write_json(tmp_path / "m1.json", _make_receipt(18312, "r1", 16.0, 19.0))
    out_dir = tmp_path / "inv_qp"
    res = build_closeout_bundle(milestone_paths=[str(m1)], target_epoch_step=18312, out_dir=out_dir)
    assert res["quality_passed"] is False
    report = json.loads((out_dir / "closeout-report.json").read_text(encoding="utf-8"))
    assert report["quality_passed"] is False
    md = (out_dir / "closeout-summary.md").read_text(encoding="utf-8")
    assert "`quality_passed`: `false`" in md
    html_text = (out_dir / "dashboard.html").read_text(encoding="utf-8")
    assert "quality_passed: false" in html_text


def test_verify_rejects_untracked_extra_file(tmp_path: Path) -> None:
    m1 = _write_json(tmp_path / "m1.json", _make_receipt(1000, "r1", 20.0, 24.0))
    out_dir = tmp_path / "extra_bundle"
    build_closeout_bundle(milestone_paths=[str(m1)], out_dir=out_dir, no_dashboard=True)
    (out_dir / "planted.txt").write_text("rogue", encoding="utf-8")
    v = verify_closeout_bundle(out_dir)
    assert v["ok"] is False
    assert "planted.txt" in v["untracked_files"]


def test_verify_rejects_omitted_closeout_report_from_sha256sums(tmp_path: Path) -> None:
    m1 = _write_json(tmp_path / "m1.json", _make_receipt(1000, "r1", 20.0, 24.0))
    out_dir = tmp_path / "omitted_bundle"
    build_closeout_bundle(milestone_paths=[str(m1)], out_dir=out_dir, no_dashboard=True)
    sums = (out_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    kept = [line for line in sums if not line.endswith("  closeout-report.json")]
    (out_dir / "SHA256SUMS").write_text("\n".join(kept) + "\n", encoding="utf-8")
    v = verify_closeout_bundle(out_dir)
    assert v["ok"] is False
    assert any("closeout-report.json" in err for err in v["errors"])


def test_verify_rejects_symlink_in_bundle(tmp_path: Path) -> None:
    m1 = _write_json(tmp_path / "m1.json", _make_receipt(1000, "r1", 20.0, 24.0))
    out_dir = tmp_path / "sym_bundle"
    build_closeout_bundle(milestone_paths=[str(m1)], out_dir=out_dir, no_dashboard=True)
    outside = tmp_path / "secret.txt"
    outside.write_text("external", encoding="utf-8")
    (out_dir / "link.txt").symlink_to(outside)
    v = verify_closeout_bundle(out_dir)
    assert v["ok"] is False
    assert any("symlink" in err for err in v["errors"])


def test_rejects_non_finite_json_and_bool_quota_counts(tmp_path: Path) -> None:
    m1 = _write_json(tmp_path / "m1.json", _make_receipt(1000, "r1", 20.0, 24.0))
    bad_ablation = tmp_path / "bad_ablation.json"
    bad_ablation.write_text('{"delta": NaN}', encoding="utf-8")
    with pytest.raises(EpochCloseoutError, match="invalid-json"):
        build_closeout_bundle(
            milestone_paths=[str(m1)],
            ablation_path=str(bad_ablation),
            out_dir=tmp_path / "nan_out",
            no_dashboard=True,
        )

    quota_json = _write_json(
        tmp_path / "quota_bool.json",
        {
            "schema_version": "colab-quota-summary-v1",
            "event_count": True,
            "counts": {"t4_granted": True, "disconnected": 2, "limit": False},
            "errors": [],
            "open_negative_observations": [],
        },
    )
    out_dir = tmp_path / "bool_out"
    build_closeout_bundle(
        milestone_paths=[str(m1)],
        quota_ledger_path=str(quota_json),
        out_dir=out_dir,
        no_dashboard=True,
    )
    report = json.loads((out_dir / "closeout-report.json").read_text(encoding="utf-8"))
    assert report["quota_summary"]["t4_grants"] == 0
    assert report["quota_summary"]["disconnects"] == 2
    assert report["quota_summary"]["event_count"] == 2
    assert report["quota_summary"]["source"] == "quota_bool.json"


def test_checkpoint_pt_directory_step_regex_and_basename_privacy(tmp_path: Path) -> None:
    m1 = _write_json(tmp_path / "m1.json", _make_receipt(500, "r1", 20.0, 24.0))
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    (ckpt_dir / "epoch2_step_00500.pt").write_bytes(b"stub")
    (ckpt_dir / "epoch2_step_01200.pt").write_bytes(b"stub")
    out_dir = tmp_path / "pt_out"
    build_closeout_bundle(
        milestone_paths=[str(m1)],
        checkpoint_inventory_path=str(ckpt_dir),
        out_dir=out_dir,
        no_dashboard=True,
    )
    report = json.loads((out_dir / "closeout-report.json").read_text(encoding="utf-8"))
    assert report["checkpoint_summary"]["latest_complete_step"] == 1200
    assert report["checkpoint_summary"]["source"] == "ckpts"
    assert str(tmp_path) not in (out_dir / "closeout-report.json").read_text(encoding="utf-8")


def test_duplicate_milestone_steps_rejected(tmp_path: Path) -> None:
    m1 = _write_json(tmp_path / "m1.json", _make_receipt(1000, "r1", 20.0, 24.0))
    m2 = _write_json(tmp_path / "m2.json", _make_receipt(1000, "r2", 19.5, 23.5))
    out_dir = tmp_path / "dup_out"
    with pytest.raises(EpochCloseoutError, match="duplicate-step"):
        build_closeout_bundle(milestone_paths=[str(m1), str(m2)], out_dir=out_dir, no_dashboard=True)


def _sample_diagnose_payload(updates: int, text_a: str, text_b: str) -> Dict[str, Any]:
    return {
        "updates": updates,
        "stats": {
            "rows": [
                {"prompt": "子曰：", "continuation": text_a, "ended_eos": False},
                {"prompt": "孟子見梁惠王：", "continuation": text_b, "ended_eos": True},
            ]
        },
    }


def test_samples_inspect_mode_build_and_verify(tmp_path: Path) -> None:
    m1 = _write_json(tmp_path / "m1.json", _make_receipt(1000, "r1", 20.0, 24.0))
    sub = tmp_path / "nested_samples"
    sub.mkdir()
    samples_file = _write_json(
        sub / "r5-treatment-diagnose-200.json",
        _sample_diagnose_payload(
            200,
            "學而時習之，不亦說乎？學而時習之，不亦說乎？道可道，非常道。",
            "王何必曰利？亦有仁義而已矣。仁義不遠，行之即至。",
        ),
    )
    out_dir = tmp_path / "bundle_inspect"
    rc = main(
        [
            "build",
            "--milestones", str(m1),
            "--samples", str(samples_file),
            "--out-dir", str(out_dir),
            "--no-dashboard",
            "--json",
        ]
    )
    assert rc == 0
    assert (out_dir / "sample-report.html").exists()
    assert "sample-report.html" in (out_dir / "SHA256SUMS").read_text(encoding="utf-8")

    report = json.loads((out_dir / "closeout-report.json").read_text(encoding="utf-8"))
    ss = report["sample_summary"]
    assert ss["mode"] == "inspect"
    assert ss["source"] == "r5-treatment-diagnose-200.json"
    assert ss["updates"] == 200
    assert ss["sample_count"] == 2
    assert ss["quality_passed"] is False

    html_text = (out_dir / "sample-report.html").read_text(encoding="utf-8")
    assert "http://" not in html_text and "https://" not in html_text
    assert str(tmp_path) not in (out_dir / "closeout-report.json").read_text(encoding="utf-8")
    assert str(tmp_path) not in (out_dir / "closeout-summary.md").read_text(encoding="utf-8")
    assert str(tmp_path) not in html_text
    assert verify_closeout_bundle(out_dir)["ok"] is True


def test_samples_compare_mode_build_and_verify(tmp_path: Path) -> None:
    m1 = _write_json(tmp_path / "m1.json", _make_receipt(1000, "r1", 20.0, 24.0))
    base_file = _write_json(
        tmp_path / "base-samples.json",
        _sample_diagnose_payload(
            100,
            "子曰學而時習之子曰學而時習之子曰學而時習之。",
            "王曰何以利吾國王曰何以利吾國。",
        ),
    )
    treat_file = _write_json(
        tmp_path / "treat-samples.json",
        _sample_diagnose_payload(
            200,
            "君子務本，本立而道生，孝弟也者，其為仁之本與。",
            "仁義而已矣，何必曰利？上下交征利而國危矣。",
        ),
    )
    out_dir = tmp_path / "bundle_compare"
    res = build_closeout_bundle(
        milestone_paths=[str(m1)],
        samples_path=str(treat_file),
        baseline_samples_path=str(base_file),
        out_dir=out_dir,
        no_dashboard=True,
    )
    assert res["artifacts"]["sample_report"] == str(out_dir / "sample-report.html")
    report = json.loads((out_dir / "closeout-report.json").read_text(encoding="utf-8"))
    ss = report["sample_summary"]
    assert ss["mode"] == "compare"
    assert ss["baseline_source"] == "base-samples.json"
    assert ss["treatment_source"] == "treat-samples.json"
    assert ss["pair_count"] == 2
    assert ss["matched_count"] == 2
    assert "mean_rep4_rel_pct" in ss
    assert ss["quality_passed"] is False

    html_text = (out_dir / "sample-report.html").read_text(encoding="utf-8")
    assert "base-samples.json" not in html_text or "baseline" in html_text
    assert "quality_passed: false" in html_text
    summary_md = (out_dir / "closeout-summary.md").read_text(encoding="utf-8")
    assert "## Sample Quality Inspection" in summary_md
    assert "Mean rep4 delta" in summary_md
    assert verify_closeout_bundle(out_dir)["ok"] is True


def test_baseline_samples_without_samples_exits_2(tmp_path: Path) -> None:
    m1 = _write_json(tmp_path / "m1.json", _make_receipt(1000, "r1", 20.0, 24.0))
    base_file = _write_json(tmp_path / "base.json", _sample_diagnose_payload(100, "a", "b"))
    out_dir = tmp_path / "bundle_invalid_pair"
    rc = main(
        [
            "build",
            "--milestones", str(m1),
            "--baseline-samples", str(base_file),
            "--out-dir", str(out_dir),
            "--no-dashboard",
        ]
    )
    assert rc == 2


def test_no_sample_html_skips_html_and_keeps_summary(tmp_path: Path) -> None:
    m1 = _write_json(tmp_path / "m1.json", _make_receipt(1000, "r1", 20.0, 24.0))
    samples_file = _write_json(tmp_path / "samples.json", _sample_diagnose_payload(200, "道可道", "仁義"))
    out_dir = tmp_path / "bundle_no_html"
    res = build_closeout_bundle(
        milestone_paths=[str(m1)],
        samples_path=str(samples_file),
        no_sample_html=True,
        out_dir=out_dir,
        no_dashboard=True,
    )
    assert res["artifacts"]["sample_report"] is None
    assert not (out_dir / "sample-report.html").exists()
    report = json.loads((out_dir / "closeout-report.json").read_text(encoding="utf-8"))
    assert report["sample_summary"]["mode"] == "inspect"
    assert verify_closeout_bundle(out_dir)["ok"] is True


def test_samples_rejects_symlink_and_nan(tmp_path: Path) -> None:
    m1 = _write_json(tmp_path / "m1.json", _make_receipt(1000, "r1", 20.0, 24.0))
    real_file = _write_json(tmp_path / "real.json", _sample_diagnose_payload(10, "a", "b"))
    sym_file = tmp_path / "sym.json"
    sym_file.symlink_to(real_file)

    with pytest.raises(EpochCloseoutError, match="samples-failed"):
        build_closeout_bundle(
            milestone_paths=[str(m1)],
            samples_path=str(sym_file),
            out_dir=tmp_path / "sym_out",
            no_dashboard=True,
        )

    nan_file = tmp_path / "nan.json"
    nan_file.write_text('{"updates": NaN, "samples": []}', encoding="utf-8")
    with pytest.raises(EpochCloseoutError, match="samples-failed"):
        build_closeout_bundle(
            milestone_paths=[str(m1)],
            samples_path=str(nan_file),
            out_dir=tmp_path / "nan_out",
            no_dashboard=True,
        )


def test_verify_detects_one_byte_tamper_in_sample_report_html(tmp_path: Path) -> None:
    m1 = _write_json(tmp_path / "m1.json", _make_receipt(1000, "r1", 20.0, 24.0))
    samples_file = _write_json(tmp_path / "samples.json", _sample_diagnose_payload(200, "道可道", "仁義"))
    out_dir = tmp_path / "bundle_tamper_html"
    build_closeout_bundle(
        milestone_paths=[str(m1)],
        samples_path=str(samples_file),
        out_dir=out_dir,
        no_dashboard=True,
    )
    html_path = out_dir / "sample-report.html"
    buf = bytearray(html_path.read_bytes())
    buf[-1] ^= 0xFF
    html_path.write_bytes(bytes(buf))
    ver = verify_closeout_bundle(out_dir)
    assert ver["ok"] is False
    assert "sample-report.html" in ver["mismatched_files"]


def test_samples_omitted_summary_markdown_not_supplied(tmp_path: Path) -> None:
    m1 = _write_json(tmp_path / "m1.json", _make_receipt(1000, "r1", 20.0, 24.0))
    out_dir = tmp_path / "bundle_no_samples"
    build_closeout_bundle(milestone_paths=[str(m1)], out_dir=out_dir, no_dashboard=True)
    md = (out_dir / "closeout-summary.md").read_text(encoding="utf-8")
    assert "## Sample Quality Inspection\n\n- Not supplied." in md
    report = json.loads((out_dir / "closeout-report.json").read_text(encoding="utf-8"))
    assert report["sample_summary"] is None


def test_samples_non_finite_metric_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import scripts.classical_eval.epoch_closeout as ec

    m1 = _write_json(tmp_path / "m1.json", _make_receipt(1000, "r1", 20.0, 24.0))
    samples_file = _write_json(tmp_path / "samples.json", _sample_diagnose_payload(200, "道可道", "仁義"))

    monkeypatch.setattr(
        ec,
        "inspect_payload",
        lambda payload, source_name: {
            "schema_version": "classical-sample-inspection-v1",
            "quality_passed": False,
            "updates": 200,
            "source": "samples.json",
            "summary": {
                "sample_count": 1,
                "mean_rep4": float("nan"),
                "mean_rep8": 0.0,
                "mean_distinct_2": 0.0,
                "mean_distinct_4": 0.0,
                "mean_han_ratio": 0.0,
                "short_eos_count": 0,
                "flagged_count": 0,
            },
            "rows": [],
        },
    )
    with pytest.raises(EpochCloseoutError, match="samples-failed"):
        build_closeout_bundle(
            milestone_paths=[str(m1)],
            samples_path=str(samples_file),
            out_dir=tmp_path / "bundle_nan_metric",
            no_dashboard=True,
        )


def test_samples_compare_zero_baseline_rep4_preserves_none_rel_pct(tmp_path: Path) -> None:
    m1 = _write_json(tmp_path / "m1.json", _make_receipt(1000, "r1", 20.0, 24.0))
    base_file = _write_json(
        tmp_path / "base_zero.json",
        _sample_diagnose_payload(100, "學而時習之", "仁義不遠"),
    )
    treat_file = _write_json(
        tmp_path / "treat_zero.json",
        _sample_diagnose_payload(200, "道可道", "行之即至"),
    )
    out_dir = tmp_path / "bundle_zero_rel_pct"
    build_closeout_bundle(
        milestone_paths=[str(m1)],
        samples_path=str(treat_file),
        baseline_samples_path=str(base_file),
        out_dir=out_dir,
        no_dashboard=True,
    )
    report = json.loads((out_dir / "closeout-report.json").read_text(encoding="utf-8"))
    assert report["sample_summary"]["mode"] == "compare"
    assert report["sample_summary"]["mean_rep4_rel_pct"] == 0.0
    md = (out_dir / "closeout-summary.md").read_text(encoding="utf-8")
    assert "(`+0.00%`)" in md
    assert verify_closeout_bundle(out_dir)["ok"] is True


def test_rejects_symlinked_parent_and_ablation_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import scripts.classical_eval.epoch_closeout as ec

    m1 = _write_json(tmp_path / "m1.json", _make_receipt(1000, "r1", 20.0, 24.0))
    real_parent = _write_json(tmp_path / "parent.json", _make_receipt(500, "p", 21.0, 25.0))
    sym_parent = tmp_path / "sym_parent.json"
    sym_parent.symlink_to(real_parent)
    real_ablation = _write_json(tmp_path / "ablation.json", {"verdict": "ok"})
    sym_ablation = tmp_path / "sym_ablation.json"
    sym_ablation.symlink_to(real_ablation)

    with pytest.raises(EpochCloseoutError, match="unsafe-symlink"):
        ec.build_closeout_bundle(
            milestone_paths=[str(m1)],
            parent_path=str(sym_parent),
            out_dir=tmp_path / "sym_parent_out",
            no_dashboard=True,
        )

    with pytest.raises(EpochCloseoutError, match="unsafe-symlink"):
        ec.build_closeout_bundle(
            milestone_paths=[str(m1)],
            ablation_path=str(sym_ablation),
            out_dir=tmp_path / "sym_ablation_out",
            no_dashboard=True,
        )


def test_summary_markdown_target_step_progress_and_optional_sample_fields() -> None:
    from scripts.classical_eval.epoch_closeout import _render_summary_markdown

    report: Dict[str, Any] = {
        "title": "Stage Closeout",
        "schema_version": CLOSEOUT_SCHEMA_VERSION,
        "stage_name": "Stage 2",
        "quality_passed": False,
        "ready_for_epoch_closeout": False,
        "current_step": 13356,
        "target_epoch_step": 18312,
        "epoch_progress_pct": 72.94,
        "epoch_completed": False,
        "steps_remaining": 4956,
        "milestones_summary": {"count": 1, "latest_step": 13356},
        "checkpoint_summary": None,
        "quota_summary": None,
        "ablation_summary": None,
        "sample_summary": {
            "mode": "inspect",
            "source": "samples.json",
            "updates": 200,
            "sample_count": 2,
            "flagged_count": 0,
            "short_eos_count": 0,
            "mean_rep4": 0.1,
            "mean_rep8": 0.05,
            "mean_distinct_2": 0.8,
            "mean_distinct_4": 0.9,
            "mean_han_ratio": 0.95,
            "script_profile": "traditional",
            "eos_rate": 0.5,
        },
        "alerts": [],
    }
    md = _render_summary_markdown(report)
    assert "Target epoch step: `18312`" in md
    assert "Epoch progress: `72.94%`" in md
    assert "Steps remaining: `4956`" in md
    assert "Script profile: `traditional`" in md
    assert "EOS rate: `0.5000`" in md


def test_summary_markdown_formats_dict_profile_and_compare_mode_safely() -> None:
    from scripts.classical_eval.epoch_closeout import _render_summary_markdown

    inspect_report: Dict[str, Any] = {
        "title": "Stage Closeout",
        "schema_version": CLOSEOUT_SCHEMA_VERSION,
        "stage_name": "Stage 2",
        "quality_passed": False,
        "ready_for_epoch_closeout": False,
        "current_step": 100,
        "target_epoch_step": None,
        "epoch_progress_pct": None,
        "epoch_completed": None,
        "steps_remaining": None,
        "milestones_summary": {"count": 1, "latest_step": 100},
        "checkpoint_summary": None,
        "quota_summary": None,
        "ablation_summary": None,
        "sample_summary": {
            "mode": "inspect",
            "source": "samples.json",
            "updates": 100,
            "sample_count": 1,
            "flagged_count": 0,
            "short_eos_count": 0,
            "mean_rep4": 0.0,
            "mean_rep8": 0.0,
            "mean_distinct_2": 1.0,
            "mean_distinct_4": 1.0,
            "mean_han_ratio": 1.0,
            "script_profile": {
                "script_label": "traditional`inject\nline",
                "trad_ratio": 1.0,
                "han_ratio": 0.9,
            },
            "eos_rate": 0.75,
        },
        "alerts": [],
    }
    inspect_md = _render_summary_markdown(inspect_report)
    assert "Script profile: `traditionalinject line (trad=100.0%, han=90.0%)`" in inspect_md
    assert "EOS rate: `0.7500`" in inspect_md
    assert "'script_label'" not in inspect_md
    assert "inject\nline" not in inspect_md

    compare_report: Dict[str, Any] = {
        **inspect_report,
        "sample_summary": {
            "mode": "compare",
            "baseline_source": "base.json",
            "treatment_source": "treat.json",
            "pair_count": 1,
            "matched_count": 1,
            "mean_rep4_delta": -0.05,
            "mean_rep4_rel_pct": -10.0,
            "mean_rep8_delta": 0.0,
            "mean_distinct_4_delta": 0.0,
            "improved_rep4_prompts": 1,
            "regressed_rep4_prompts": 0,
            "warnings": [],
            "baseline_script_profile": {"script_label": "traditional", "trad_ratio": 1.0, "han_ratio": 0.8},
            "treatment_script_profile": {"script_label": "simplified`x\ny", "trad_ratio": 0.0, "han_ratio": 0.85},
            "baseline_eos_rate": 0.5,
            "treatment_eos_rate": 1.0,
        },
    }
    compare_md = _render_summary_markdown(compare_report)
    assert "Baseline script profile: `traditional (trad=100.0%, han=80.0%)`" in compare_md
    assert "Treatment script profile: `simplifiedx y (trad=0.0%, han=85.0%)`" in compare_md
    assert "EOS rate: `0.5000` -> `1.0000`" in compare_md
    assert "'script_label'" not in compare_md


def test_end_to_end_forwards_script_profile_and_eos_rate(tmp_path: Path) -> None:
    m1 = _write_json(tmp_path / "m1.json", _make_receipt(1000, "r1", 20.0, 24.0))
    inspect_samples = _write_json(
        tmp_path / "inspect.json",
        _sample_diagnose_payload(100, "學而時習之，書說萬國。", "仁義不遠，行之即至。"),
    )
    inspect_out = tmp_path / "bundle_inspect_ortho"
    build_closeout_bundle(
        milestone_paths=[str(m1)],
        samples_path=str(inspect_samples),
        out_dir=inspect_out,
        no_dashboard=True,
    )
    inspect_report = json.loads((inspect_out / "closeout-report.json").read_text(encoding="utf-8"))
    inspect_ss = inspect_report["sample_summary"]
    assert inspect_ss["script_profile"]["script_label"] == "traditional"
    assert inspect_ss["eos_rate"] == 0.5
    inspect_md = (inspect_out / "closeout-summary.md").read_text(encoding="utf-8")
    assert "Script profile: `traditional (trad=100.0%, han=" in inspect_md
    assert "EOS rate: `0.5000`" in inspect_md

    base_samples = _write_json(
        tmp_path / "base_ortho.json",
        _sample_diagnose_payload(100, "學而時習之，書說萬國。", "仁義不遠，行之即至。"),
    )
    treat_samples = _write_json(
        tmp_path / "treat_ortho.json",
        {
            "updates": 200,
            "stats": {
                "rows": [
                    {"prompt": "子曰：", "continuation": "学而时习之，书说万国。", "ended_eos": True},
                    {"prompt": "孟子見梁惠王：", "continuation": "仁义不远，行之即至。", "ended_eos": True},
                ]
            },
        },
    )
    compare_out = tmp_path / "bundle_compare_ortho"
    build_closeout_bundle(
        milestone_paths=[str(m1)],
        samples_path=str(treat_samples),
        baseline_samples_path=str(base_samples),
        out_dir=compare_out,
        no_dashboard=True,
    )
    compare_report = json.loads((compare_out / "closeout-report.json").read_text(encoding="utf-8"))
    compare_ss = compare_report["sample_summary"]
    assert compare_ss["baseline_script_profile"]["script_label"] == "traditional"
    assert compare_ss["treatment_script_profile"]["script_label"] == "simplified"
    assert compare_ss["baseline_eos_rate"] == 0.5
    assert compare_ss["treatment_eos_rate"] == 1.0
    compare_md = (compare_out / "closeout-summary.md").read_text(encoding="utf-8")
    assert "Baseline script profile: `traditional (trad=100.0%, han=" in compare_md
    assert "Treatment script profile: `simplified (trad=0.0%, han=" in compare_md
    assert "EOS rate: `0.5000` -> `1.0000`" in compare_md
