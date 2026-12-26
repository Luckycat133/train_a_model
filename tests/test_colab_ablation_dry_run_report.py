"""Offline unit tests for scripts/colab_r4/ablation_dry_run_report.py.

Pure standard library. No PyTorch, NumPy, GPU, or real Drive IDs/paths.
Only synthetic placeholder IDs, hashes, and temporary directories appear here.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.colab_r4.ablation_dry_run_report import (
    ARM_DIFF_KEYS,
    DRY_RUN_REPORT_FORMAT,
    DryRunReportError,
    build_ablation_dry_run_report,
    main,
    render_dry_run_markdown,
    verify_dry_run_report,
)
from scripts.colab_r4.ablation_orchestrator import plan_and_prepare_ablation
from scripts.colab_r4.ablation_plan import build_ablation_spec
from scripts.colab_r4.ablation_runner import prepare_ablation_workspace

REPO_ROOT = Path(__file__).resolve().parents[1]
DRY_RUN_PATH = REPO_ROOT / "scripts" / "colab_r4" / "ablation_dry_run_report.py"


def _canonical_sha256(payload: dict) -> str:
    raw = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _resign(report: dict) -> dict:
    body = {k: v for k, v in report.items() if k != "report_sha256"}
    return {**body, "report_sha256": _canonical_sha256(body)}


def _sample_checkpoint(**overrides) -> dict:
    ckpt = {
        "complete": True,
        "sha256": "a" * 64,
        "fingerprint": "b" * 64,
        "updates": 1000,
        "tokens": 2000000,
        "attempts": 1000,
        "bytes": 4096,
        "md5": "c" * 32,
        "file_id": "SYNTH_PARENT_FILE",
    }
    ckpt.update(overrides)
    return ckpt


def _sample_driver_status(**overrides) -> dict:
    status = {
        "state": "paused",
        "stale_running": False,
        "stale": False,
        "active_worker": None,
        "validation_guard_stop": False,
        "worker_exit": 0,
        "last_cloud_checkpoint": _sample_checkpoint(),
    }
    status.update(overrides)
    return status


def _sample_spec_kwargs(**overrides) -> dict:
    params = dict(
        file_id="SYNTH_PARENT_FILE",
        sha256="a" * 64,
        fingerprint="b" * 64,
        updates=1000,
        tokens=2000000,
        source_run_id="SYNTH_SOURCE_RUN",
        source_folder_id="SYNTH_SOURCE_FOLDER",
        control_run_id="SYNTH_CONTROL_RUN",
        control_folder_id="SYNTH_CONTROL_FOLDER",
        treatment_run_id="SYNTH_TREATMENT_RUN",
        treatment_folder_id="SYNTH_TREATMENT_FOLDER",
        budget_updates=200,
        han_local=True,
        unlikelihood_weight=0.1,
        epoch_window_shifts=[0, 128],
        allow_extra_window=True,
        data_identity="SYNTH_DATA_IDENTITY",
        eval_seed=8675309,
        eval_batches=8,
        eval_every=100,
    )
    params.update(overrides)
    return params


def _sample_base_plan(**overrides) -> dict:
    plan = {
        "format": "classical-continuation-plan-v1",
        "run_id": "SYNTH_BASE_RUN",
        "parent": {
            "sha256": "0" * 64,
            "fingerprint": "1" * 64,
            "tokenizer_sha256": "c" * 64,
            "model": {"vocab_size": 8192, "max_len": 1024, "mode": "modern"},
        },
        "data_identity": "SYNTH_DATA_IDENTITY",
        "epochs": 2,
        "context": 1024,
        "batch": 4,
        "accumulation": 2,
        "seed": 1729,
        "learning_rate": 3e-4,
        "warmup_updates": 50,
        "checkpoint_ratio": 0.5,
        "diagnosis": "synthetic ablation base stage plan",
        "admission_report_sha256": "d" * 64,
        "isolate_documents": True,
        "repetition_weight": 0.25,
        "repetition_scope": "han_local",
        "epoch_window_shifts": [4, 8],
        "allow_extra_window": True,
    }
    plan.update(overrides)
    return plan


def _make_workspace(tmp_path: Path, name: str = "ws", **spec_overrides) -> Path:
    ws = tmp_path / name
    prepare_ablation_workspace(
        build_ablation_spec(**_sample_spec_kwargs(**spec_overrides)),
        _sample_base_plan(),
        ws,
        script_path="scripts/continue_classical.py",
        packed_dir="/synth/packed",
        parent_checkpoint_path="/synth/parent.pt",
    )
    return ws


# ---------------------------------------------------------------------------
# 1. Ready vs not-ready dry-run report generation
# ---------------------------------------------------------------------------


def test_build_dry_run_report_ready_happy_path_and_arm_diffs(tmp_path: Path):
    ws = tmp_path / "ws_orch"
    bundle = plan_and_prepare_ablation(
        **_sample_spec_kwargs(),
        base_stage_plan=_sample_base_plan(),
        workspace_root=ws,
        packed_dir="/synth/packed",
        parent_checkpoint_path="/synth/parent.pt",
    )
    ckpt = _sample_checkpoint(updates=1000)
    driver = _sample_driver_status(last_cloud_checkpoint=ckpt)

    report = build_ablation_dry_run_report(
        ws,
        driver_status=driver,
        latest_checkpoint=ckpt,
        target_epoch_updates=1000,
        source_run_id="SYNTH_SOURCE_RUN",
        source_folder_id="SYNTH_SOURCE_FOLDER",
        bundle_receipt=bundle,
    )

    assert report["format"] == DRY_RUN_REPORT_FORMAT
    assert report["offline_dry_run"] is True
    assert report["ready"] is True
    assert report["quality_passed"] is False
    assert report["blocking_reasons"] == []
    assert report["unexpected_plan_diffs"] == []
    assert report["workspace"]["verified"] is True
    assert report["workspace"]["manifest_sha256"] == bundle["manifest_sha256"]
    assert report["workspace"]["spec_sha256"] == bundle["spec_sha256"]
    assert report["bundle_check"]["checked"] is True
    assert report["bundle_check"]["passed"] is True

    # Exact arm stage-plan diffs across all required keys
    diff = report["arm_plan_diff"]
    assert set(diff.keys()) == set(ARM_DIFF_KEYS)
    assert diff["repetition_weight"] == {
        "control": 0.0,
        "treatment": 0.1,
        "control_present": True,
        "treatment_present": True,
        "changed": True,
    }
    assert diff["repetition_scope"] == {
        "control": None,
        "treatment": "han_local",
        "control_present": False,
        "treatment_present": True,
        "changed": True,
    }
    assert diff["epoch_window_shifts"] == {
        "control": None,
        "treatment": [0, 128],
        "control_present": False,
        "treatment_present": True,
        "changed": True,
    }
    assert diff["allow_extra_window"] == {
        "control": None,
        "treatment": True,
        "control_present": False,
        "treatment_present": True,
        "changed": True,
    }
    assert diff["run_id"] == {
        "control": "SYNTH_CONTROL_RUN",
        "treatment": "SYNTH_TREATMENT_RUN",
        "control_present": True,
        "treatment_present": True,
        "changed": True,
    }

    # Commands extracted cleanly for both arms
    assert "--folder-id" in report["arm_commands"]["control"]
    assert "SYNTH_CONTROL_FOLDER" in report["arm_commands"]["control"]
    assert "SYNTH_TREATMENT_FOLDER" in report["arm_commands"]["treatment"]
    assert "SYNTH_SOURCE_FOLDER" not in report["arm_commands"]["control"]
    assert "SYNTH_SOURCE_FOLDER" not in report["arm_commands"]["treatment"]

    # Self-verifies cleanly and produces deterministic digest
    assert verify_dry_run_report(report) is report
    report_again = build_ablation_dry_run_report(
        ws,
        driver_status=driver,
        latest_checkpoint=ckpt,
        target_epoch_updates=1000,
        source_run_id="SYNTH_SOURCE_RUN",
        source_folder_id="SYNTH_SOURCE_FOLDER",
        bundle_receipt=bundle,
    )
    assert report_again["report_sha256"] == report["report_sha256"]


def test_build_dry_run_report_not_ready_below_epoch_target_or_active_driver(tmp_path: Path):
    ws = _make_workspace(tmp_path, updates=500)
    ckpt = _sample_checkpoint(updates=500)
    driver = _sample_driver_status(state="running", last_cloud_checkpoint=ckpt)

    report = build_ablation_dry_run_report(
        ws,
        driver_status=driver,
        latest_checkpoint=ckpt,
        target_epoch_updates=1000,
        source_run_id="SYNTH_SOURCE_RUN",
        source_folder_id="SYNTH_SOURCE_FOLDER",
    )

    assert report["ready"] is False
    assert report["quality_passed"] is False
    assert report["workspace"]["verified"] is True
    assert report["arm_plan_diff"] is not None
    assert report["arm_commands"] is not None
    assert any("epoch_readiness:" in r for r in report["blocking_reasons"])
    assert any("running" in r for r in report["blocking_reasons"])
    assert verify_dry_run_report(report) is report


def test_build_dry_run_report_not_ready_tampered_workspace_and_source_collision(tmp_path: Path):
    # Tampered workspace file
    ws = _make_workspace(tmp_path, name="tampered")
    ctrl_plan_path = ws / "control" / "stage-plan.json"
    ctrl_data = json.loads(ctrl_plan_path.read_text(encoding="utf-8"))
    ctrl_data["repetition_weight"] = 0.5
    ctrl_plan_path.write_text(json.dumps(ctrl_data), encoding="utf-8")

    ckpt = _sample_checkpoint(updates=1000)
    driver = _sample_driver_status(last_cloud_checkpoint=ckpt)

    tampered = build_ablation_dry_run_report(
        ws,
        driver_status=driver,
        latest_checkpoint=ckpt,
        target_epoch_updates=1000,
        source_run_id="SYNTH_SOURCE_RUN",
        source_folder_id="SYNTH_SOURCE_FOLDER",
    )
    assert tampered["ready"] is False
    assert tampered["quality_passed"] is False
    assert tampered["workspace"]["verified"] is False
    assert tampered["arm_plan_diff"] is None
    assert tampered["arm_commands"] is None
    assert any("ablation_preflight:" in r for r in tampered["blocking_reasons"])
    assert verify_dry_run_report(tampered) is tampered

    # Clean workspace but live source_run_id collides with control arm
    ws_clean = _make_workspace(tmp_path, name="collision")
    collided = build_ablation_dry_run_report(
        ws_clean,
        driver_status=driver,
        latest_checkpoint=ckpt,
        target_epoch_updates=1000,
        source_run_id="SYNTH_CONTROL_RUN",
        source_folder_id="SYNTH_SOURCE_FOLDER",
    )
    assert collided["ready"] is False
    assert collided["quality_passed"] is False
    assert any("collides with live source_run_id" in r for r in collided["blocking_reasons"])
    assert verify_dry_run_report(collided) is collided


def test_build_dry_run_report_rejects_bad_bundle_receipt(tmp_path: Path):
    ws = tmp_path / "ws_bundle"
    bundle = plan_and_prepare_ablation(
        **_sample_spec_kwargs(),
        base_stage_plan=_sample_base_plan(),
        workspace_root=ws,
        packed_dir="/synth/packed",
        parent_checkpoint_path="/synth/parent.pt",
    )
    bad_bundle = copy.deepcopy(bundle)
    bad_bundle["manifest_sha256"] = "f" * 64

    ckpt = _sample_checkpoint(updates=1000)
    driver = _sample_driver_status(last_cloud_checkpoint=ckpt)
    report = build_ablation_dry_run_report(
        ws,
        driver_status=driver,
        latest_checkpoint=ckpt,
        target_epoch_updates=1000,
        source_run_id="SYNTH_SOURCE_RUN",
        source_folder_id="SYNTH_SOURCE_FOLDER",
        bundle_receipt=bad_bundle,
    )
    assert report["ready"] is False
    assert report["bundle_check"]["passed"] is False
    assert any("bundle_receipt:" in r for r in report["blocking_reasons"])
    assert verify_dry_run_report(report) is report


def test_build_dry_run_report_catches_unexpected_stage_plan_divergence(tmp_path: Path):
    ws = _make_workspace(tmp_path, name="divergent_lr")
    treat_plan_path = ws / "treatment" / "stage-plan.json"
    treat_plan = json.loads(treat_plan_path.read_text(encoding="utf-8"))
    treat_plan["learning_rate"] = 9e-4
    treat_raw = (
        json.dumps(treat_plan, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")
    treat_plan_path.write_bytes(treat_raw)

    # Re-sign manifest.json so verify_ablation_workspace passes while stage plans diverge on learning_rate
    manifest_path = ws / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for entry in manifest["files"]:
        if entry["path"] == "treatment/stage-plan.json":
            entry["sha256"] = hashlib.sha256(treat_raw).hexdigest()
    manifest_body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    manifest["manifest_sha256"] = _canonical_sha256(manifest_body)
    manifest_path.write_text(json.dumps(manifest, sort_keys=True) + "\n", encoding="utf-8")

    ckpt = _sample_checkpoint(updates=1000)
    driver = _sample_driver_status(last_cloud_checkpoint=ckpt)
    report = build_ablation_dry_run_report(
        ws,
        driver_status=driver,
        latest_checkpoint=ckpt,
        target_epoch_updates=1000,
        source_run_id="SYNTH_SOURCE_RUN",
        source_folder_id="SYNTH_SOURCE_FOLDER",
    )
    assert report["ready"] is False
    assert report["unexpected_plan_diffs"] == ["learning_rate"]
    assert any("stage_plan_parity:" in r for r in report["blocking_reasons"])
    assert verify_dry_run_report(report) is report


# ---------------------------------------------------------------------------
# 2. verify_dry_run_report tamper & invariant rejection
# ---------------------------------------------------------------------------


def test_verify_dry_run_report_rejects_tampering_and_invariants(tmp_path: Path):
    ws = _make_workspace(tmp_path)
    ckpt = _sample_checkpoint(updates=1000)
    driver = _sample_driver_status(last_cloud_checkpoint=ckpt)
    valid = build_ablation_dry_run_report(
        ws,
        driver_status=driver,
        latest_checkpoint=ckpt,
        target_epoch_updates=1000,
        source_run_id="SYNTH_SOURCE_RUN",
        source_folder_id="SYNTH_SOURCE_FOLDER",
    )

    # 1. Tampered field without updating digest
    t1 = copy.deepcopy(valid)
    t1["ready"] = False
    t1["blocking_reasons"] = ["injected"]
    with pytest.raises(DryRunReportError) as exc1:
        verify_dry_run_report(t1)
    assert exc1.value.code == "digest-mismatch"

    # 2. Tampered digest directly
    t2 = copy.deepcopy(valid)
    t2["report_sha256"] = "0" * 64
    with pytest.raises(DryRunReportError) as exc2:
        verify_dry_run_report(t2)
    assert exc2.value.code == "digest-mismatch"

    # 3. Re-signed with quality_passed=True must still be rejected
    t3 = copy.deepcopy(valid)
    t3["quality_passed"] = True
    with pytest.raises(DryRunReportError) as exc3:
        verify_dry_run_report(_resign(t3))
    assert exc3.value.code == "quality-flag-violation"

    # 4. Re-signed with ready=True despite blocking reasons must be rejected
    t4 = copy.deepcopy(valid)
    t4["blocking_reasons"] = ["fake blocker"]
    with pytest.raises(DryRunReportError) as exc4:
        verify_dry_run_report(_resign(t4))
    assert exc4.value.code == "inconsistent-readiness"

    # 5. Re-signed with ready=False and empty blocking reasons must be rejected
    t5 = copy.deepcopy(valid)
    t5["ready"] = False
    with pytest.raises(DryRunReportError) as exc5:
        verify_dry_run_report(_resign(t5))
    assert exc5.value.code == "inconsistent-readiness"

    # 6. Wrong format
    t6 = copy.deepcopy(valid)
    t6["format"] = "wrong-format"
    with pytest.raises(DryRunReportError) as exc6:
        verify_dry_run_report(_resign(t6))
    assert exc6.value.code == "invalid-format"


# ---------------------------------------------------------------------------
# 3. Markdown rendering
# ---------------------------------------------------------------------------


def test_render_dry_run_markdown_deterministic_and_explicit_disclaimer(tmp_path: Path):
    ws = _make_workspace(tmp_path)
    ckpt = _sample_checkpoint(updates=1000)
    driver = _sample_driver_status(last_cloud_checkpoint=ckpt)
    report = build_ablation_dry_run_report(
        ws,
        driver_status=driver,
        latest_checkpoint=ckpt,
        target_epoch_updates=1000,
        source_run_id="SYNTH_SOURCE_RUN",
        source_folder_id="SYNTH_SOURCE_FOLDER",
    )

    md1 = render_dry_run_markdown(report)
    md2 = render_dry_run_markdown(report)
    assert md1 == md2
    assert "Offline Dry-Run Only" in md1
    assert "quality_passed = false" in md1 or "quality_passed=false" in md1
    assert "READY FOR T4 LAUNCH" in md1
    assert report["report_sha256"] in md1
    assert '`"han_local"`' in md1
    assert "SYNTH_CONTROL_RUN" in md1
    assert "SYNTH_TREATMENT_RUN" in md1
    assert "```bash" in md1

    # Tampered report refused by markdown renderer
    tampered = copy.deepcopy(report)
    tampered["report_sha256"] = "f" * 64
    with pytest.raises(DryRunReportError):
        render_dry_run_markdown(tampered)

    # Blocked report renders blocking reasons and unavailable sections when workspace missing
    blocked = build_ablation_dry_run_report(
        tmp_path / "missing_ws",
        driver_status=driver,
        latest_checkpoint=ckpt,
        target_epoch_updates=1000,
        source_run_id="SYNTH_SOURCE_RUN",
        source_folder_id="SYNTH_SOURCE_FOLDER",
    )
    md_blocked = render_dry_run_markdown(blocked)
    assert "BLOCKED (NOT READY)" in md_blocked
    assert "Unavailable: workspace did not pass integrity verification." in md_blocked


# ---------------------------------------------------------------------------
# 4. Standalone CLI (--generate, exclusive outputs, --verify-report, subprocess)
# ---------------------------------------------------------------------------


def test_cli_generate_exclusive_outputs_and_verify_main_and_subprocess(tmp_path: Path, capsys):
    ws = _make_workspace(tmp_path)
    ckpt = _sample_checkpoint(updates=1000)
    driver = _sample_driver_status(last_cloud_checkpoint=ckpt)
    driver_path = tmp_path / "driver.json"
    ckpt_path = tmp_path / "ckpt.json"
    driver_path.write_text(json.dumps(driver), encoding="utf-8")
    ckpt_path.write_text(json.dumps(ckpt), encoding="utf-8")

    json_out = tmp_path / "out" / "dry-run.json"
    md_out = tmp_path / "out" / "dry-run.md"

    # Ready in-process --generate with both --json-out and --md-out
    rc = main(
        [
            "--generate",
            "--workspace-root",
            str(ws),
            "--driver-status",
            str(driver_path),
            "--latest-checkpoint",
            str(ckpt_path),
            "--target-epoch-updates",
            "1000",
            "--source-run-id",
            "SYNTH_SOURCE_RUN",
            "--source-folder-id",
            "SYNTH_SOURCE_FOLDER",
            "--json-out",
            str(json_out),
            "--md-out",
            str(md_out),
        ]
    )
    assert rc == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    assert stdout_payload["format"] == DRY_RUN_REPORT_FORMAT
    assert stdout_payload["ready"] is True
    assert stdout_payload["quality_passed"] is False
    assert json_out.is_file()
    assert md_out.is_file()
    assert json.loads(json_out.read_text(encoding="utf-8")) == stdout_payload
    assert stdout_payload["report_sha256"] in md_out.read_text(encoding="utf-8")

    # Refuses overwrite on existing --json-out or --md-out (atomic pre-check)
    fresh_json = tmp_path / "out" / "fresh.json"
    with pytest.raises(DryRunReportError) as overwrite_ctx:
        main(
            [
                "--generate",
                "--workspace-root",
                str(ws),
                "--driver-status",
                str(driver_path),
                "--target-epoch-updates",
                "1000",
                "--source-run-id",
                "SYNTH_SOURCE_RUN",
                "--source-folder-id",
                "SYNTH_SOURCE_FOLDER",
                "--json-out",
                str(fresh_json),
                "--md-out",
                str(md_out),
            ]
        )
    assert overwrite_ctx.value.code == "file-exists"
    assert not fresh_json.exists()

    # Refuses writing into reserved workspace path
    with pytest.raises(DryRunReportError) as reserved_ctx:
        main(
            [
                "--generate",
                "--workspace-root",
                str(ws),
                "--driver-status",
                str(driver_path),
                "--target-epoch-updates",
                "1000",
                "--source-run-id",
                "SYNTH_SOURCE_RUN",
                "--source-folder-id",
                "SYNTH_SOURCE_FOLDER",
                "--json-out",
                str(ws / "manifest.json"),
            ]
        )
    assert reserved_ctx.value.code in {"file-exists", "reserved-path"}

    # Refuses identical --json-out and --md-out
    same_path = tmp_path / "out" / "same.out"
    with pytest.raises(DryRunReportError) as same_ctx:
        main(
            [
                "--generate",
                "--workspace-root",
                str(ws),
                "--driver-status",
                str(driver_path),
                "--target-epoch-updates",
                "1000",
                "--source-run-id",
                "SYNTH_SOURCE_RUN",
                "--source-folder-id",
                "SYNTH_SOURCE_FOLDER",
                "--json-out",
                str(same_path),
                "--md-out",
                str(same_path),
            ]
        )
    assert same_ctx.value.code == "path-collision"

    # Subprocess --verify-report on valid report -> exit 0
    proc_ver = subprocess.run(
        [sys.executable, str(DRY_RUN_PATH), "--verify-report", str(json_out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ver.returncode == 0
    ver_payload = json.loads(proc_ver.stdout)
    assert ver_payload["verified"] is True
    assert ver_payload["ready"] is True
    assert ver_payload["quality_passed"] is False
    assert ver_payload["report_sha256"] == stdout_payload["report_sha256"]

    # Subprocess --generate not ready (fallback to driver_status.last_cloud_checkpoint) -> exit 2
    not_ready_json = tmp_path / "out" / "blocked.json"
    not_ready_md = tmp_path / "out" / "blocked.md"
    proc_blocked = subprocess.run(
        [
            sys.executable,
            str(DRY_RUN_PATH),
            "--generate",
            "--workspace-root",
            str(ws),
            "--driver-status",
            str(driver_path),
            "--target-epoch-updates",
            "2000",
            "--source-run-id",
            "SYNTH_SOURCE_RUN",
            "--source-folder-id",
            "SYNTH_SOURCE_FOLDER",
            "--json-out",
            str(not_ready_json),
            "--md-out",
            str(not_ready_md),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_blocked.returncode == 2
    blocked_payload = json.loads(proc_blocked.stdout)
    assert blocked_payload["ready"] is False
    assert blocked_payload["quality_passed"] is False
    assert not_ready_json.is_file()
    assert not_ready_md.is_file()

    # Subprocess --verify-report on tampered report -> non-zero exit
    tampered_path = tmp_path / "out" / "tampered.json"
    tampered = copy.deepcopy(stdout_payload)
    tampered["quality_passed"] = True
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    proc_bad = subprocess.run(
        [sys.executable, str(DRY_RUN_PATH), "--verify-report", str(tampered_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode != 0


# ---------------------------------------------------------------------------
# 5. AST pure-stdlib import check
# ---------------------------------------------------------------------------


def test_ablation_dry_run_report_is_pure_stdlib():
    tree = ast.parse(DRY_RUN_PATH.read_text(encoding="utf-8"))
    forbidden = {"torch", "numpy", "mlx", "google", "googleapiclient", "requests"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden
