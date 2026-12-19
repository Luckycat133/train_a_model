"""Offline unit tests for scripts/colab_r4/readiness_check.py.

Pure standard library. No PyTorch, NumPy, GPU, or real Drive IDs/paths.
Only synthetic placeholder IDs, hashes, and temporary directories appear here.
"""

from __future__ import annotations

import ast
import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.colab_r4.ablation_plan import build_ablation_spec
from scripts.colab_r4.ablation_runner import prepare_ablation_workspace
from scripts.colab_r4.readiness_check import (
    READINESS_REPORT_FORMAT,
    check_ablation_preflight,
    check_epoch_boundary_readiness,
    main,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
READINESS_PATH = REPO_ROOT / "scripts" / "colab_r4" / "readiness_check.py"


def _sample_checkpoint(**overrides) -> dict:
    ckpt = {
        "complete": True,
        "sha256": "a" * 64,
        "fingerprint": "b" * 64,
        "updates": 1000,
        "tokens": 2000000,
        "attempts": 1000,
        "bytes": 1024,
        "md5": "c" * 32,
        "file_id": "SYNTH_CKPT_FILE",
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


def _sample_spec(**overrides) -> dict:
    params = dict(
        file_id="SYNTH_PARENT_FILE",
        sha256="a" * 64,
        fingerprint="b" * 64,
        updates=500,
        tokens=1000000,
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
    return build_ablation_spec(**params)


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
        _sample_spec(**spec_overrides),
        _sample_base_plan(),
        ws,
        script_path="scripts/continue_classical.py",
        packed_dir="/synth/packed",
        parent_checkpoint_path="/synth/parent.pt",
    )
    return ws


# ---------------------------------------------------------------------------
# 1. check_epoch_boundary_readiness
# ---------------------------------------------------------------------------


def test_epoch_boundary_exact_target_and_beyond():
    ckpt = _sample_checkpoint(updates=1000)
    driver = _sample_driver_status(last_cloud_checkpoint=ckpt)
    report = check_epoch_boundary_readiness(driver, ckpt, target_epoch_updates=1000)
    assert report["format"] == READINESS_REPORT_FORMAT
    assert report["mode"] == "epoch_boundary"
    assert report["ready"] is True
    assert report["remaining_updates"] == 0
    assert report["progress_ratio"] == 1.0
    assert report["blocking_reasons"] == []

    beyond = _sample_checkpoint(updates=1250, attempts=1250)
    driver_beyond = _sample_driver_status(last_cloud_checkpoint=beyond)
    report_beyond = check_epoch_boundary_readiness(
        driver_beyond, beyond, target_epoch_updates=1000
    )
    assert report_beyond["ready"] is True
    assert report_beyond["remaining_updates"] == 0
    assert report_beyond["progress_ratio"] == 1.0
    assert report_beyond["blocking_reasons"] == []


def test_epoch_boundary_below_target_and_min_updates():
    ckpt = _sample_checkpoint(updates=250)
    driver = _sample_driver_status(last_cloud_checkpoint=ckpt)
    report = check_epoch_boundary_readiness(driver, ckpt, target_epoch_updates=1000)
    assert report["ready"] is False
    assert report["remaining_updates"] == 750
    assert report["progress_ratio"] == pytest.approx(0.25)
    assert any("target_epoch_updates" in r or "< target_epoch_updates" in r for r in report["blocking_reasons"])

    low_ckpt = _sample_checkpoint(updates=5)
    low_driver = _sample_driver_status(last_cloud_checkpoint=low_ckpt)
    low_report = check_epoch_boundary_readiness(
        low_driver, low_ckpt, target_epoch_updates=10, min_complete_updates=20
    )
    assert low_report["ready"] is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target_epoch_updates": 0},
        {"target_epoch_updates": -5},
        {"target_epoch_updates": True},
        {"target_epoch_updates": 100, "min_complete_updates": 0},
        {"target_epoch_updates": 100, "min_complete_updates": -1},
        {"target_epoch_updates": 100, "min_complete_updates": False},
    ],
)
def test_epoch_boundary_invalid_thresholds_raise(kwargs):
    ckpt = _sample_checkpoint(updates=100)
    driver = _sample_driver_status(last_cloud_checkpoint=ckpt)
    with pytest.raises(ValueError):
        check_epoch_boundary_readiness(driver, ckpt, **kwargs)


@pytest.mark.parametrize(
    "ckpt_override",
    [
        {"complete": False},
        {"complete": "true"},
        "missing_complete",
    ],
)
def test_epoch_boundary_incomplete_checkpoint(ckpt_override):
    if ckpt_override == "missing_complete":
        ckpt = _sample_checkpoint()
        del ckpt["complete"]
    else:
        ckpt = _sample_checkpoint(**ckpt_override)
    driver = _sample_driver_status(last_cloud_checkpoint=ckpt)
    report = check_epoch_boundary_readiness(driver, ckpt, target_epoch_updates=1000)
    assert report["ready"] is False
    assert any("complete" in r for r in report["blocking_reasons"])


@pytest.mark.parametrize(
    "override",
    [
        {"sha256": "a" * 63},
        {"sha256": "A" * 64},
        {"fingerprint": "ZZZZ"},
        {"tokens": -1},
        {"updates": 10, "tokens": 0},
        {"updates": 10, "attempts": 9},
        {"bytes": 0},
        {"bytes": -10},
        {"md5": "C" * 32},
        {"md5": "c" * 16},
        {"file_id": "   "},
        {"updates": True},
    ],
)
def test_epoch_boundary_malformed_checkpoint_fields(override):
    ckpt = _sample_checkpoint(**override)
    driver = _sample_driver_status(last_cloud_checkpoint=ckpt)
    report = check_epoch_boundary_readiness(driver, ckpt, target_epoch_updates=100)
    assert report["ready"] is False
    assert len(report["blocking_reasons"]) >= 1


@pytest.mark.parametrize(
    "driver_override",
    [
        {"state": "running"},
        {"state": "stale_running"},
        {"state": "worker_failed"},
        {"state": "mystery_state"},
        {"state": ""},
        "missing_driver",
        {"stale_running": True},
        {"stale": True},
        {"active_worker": "arm-a"},
        {"validation_guard_stop": True},
        {"worker_exit": 1},
    ],
)
def test_epoch_boundary_driver_conflicts(driver_override):
    ckpt = _sample_checkpoint(updates=1000)
    if driver_override == "missing_driver":
        driver = None
    else:
        driver = _sample_driver_status(**driver_override)
    report = check_epoch_boundary_readiness(driver, ckpt, target_epoch_updates=1000)
    assert report["ready"] is False
    assert len(report["blocking_reasons"]) >= 1


def test_epoch_boundary_cloud_checkpoint_conflicts():
    latest = _sample_checkpoint(updates=1000, sha256="a" * 64, fingerprint="b" * 64, tokens=2000)

    # Higher updates in driver last_cloud_checkpoint
    driver_ahead = _sample_driver_status(
        last_cloud_checkpoint=_sample_checkpoint(updates=1001)
    )
    r_ahead = check_epoch_boundary_readiness(driver_ahead, latest, target_epoch_updates=1000)
    assert r_ahead["ready"] is False

    # Same updates, mismatched sha256
    driver_sha = _sample_driver_status(
        last_cloud_checkpoint=_sample_checkpoint(updates=1000, sha256="f" * 64)
    )
    assert check_epoch_boundary_readiness(driver_sha, latest, target_epoch_updates=1000)["ready"] is False

    # Same updates, mismatched fingerprint
    driver_fp = _sample_driver_status(
        last_cloud_checkpoint=_sample_checkpoint(updates=1000, fingerprint="e" * 64)
    )
    assert check_epoch_boundary_readiness(driver_fp, latest, target_epoch_updates=1000)["ready"] is False

    # Same updates, mismatched tokens
    driver_tok = _sample_driver_status(
        last_cloud_checkpoint=_sample_checkpoint(updates=1000, tokens=9999)
    )
    assert check_epoch_boundary_readiness(driver_tok, latest, target_epoch_updates=1000)["ready"] is False

    # Same updates, incomplete cloud checkpoint
    driver_inc = _sample_driver_status(
        last_cloud_checkpoint=_sample_checkpoint(updates=1000, complete=False)
    )
    assert check_epoch_boundary_readiness(driver_inc, latest, target_epoch_updates=1000)["ready"] is False


# ---------------------------------------------------------------------------
# 2. check_ablation_preflight
# ---------------------------------------------------------------------------


def test_ablation_preflight_happy_path(tmp_path: Path):
    ws = _make_workspace(tmp_path)
    parent = {
        "sha256": "a" * 64,
        "fingerprint": "b" * 64,
        "updates": 500,
        "tokens": 1000000,
        "file_id": "SYNTH_PARENT_FILE",
    }
    report = check_ablation_preflight(
        ws,
        source_run_id="SYNTH_SOURCE_RUN",
        source_folder_id="SYNTH_SOURCE_FOLDER",
        parent_checkpoint=parent,
    )
    assert report["format"] == READINESS_REPORT_FORMAT
    assert report["mode"] == "ablation_preflight"
    assert report["ready"] is True
    assert report["blocking_reasons"] == []
    assert isinstance(report["manifest_sha256"], str) and len(report["manifest_sha256"]) == 64
    assert isinstance(report["spec_sha256"], str) and len(report["spec_sha256"]) == 64


def test_ablation_preflight_missing_and_tampered_workspace(tmp_path: Path):
    parent = {"sha256": "a" * 64, "fingerprint": "b" * 64, "updates": 500, "tokens": 1000000}

    # Missing workspace
    missing = check_ablation_preflight(
        tmp_path / "does_not_exist",
        source_run_id="SYNTH_SOURCE_RUN",
        source_folder_id="SYNTH_SOURCE_FOLDER",
        parent_checkpoint=parent,
    )
    assert missing["ready"] is False
    assert any(c["name"] == "workspace_integrity" and not c["passed"] for c in missing["checks"])

    # Tampered workspace file
    ws = _make_workspace(tmp_path, name="tampered_ws")
    ctrl_plan = ws / "control" / "stage-plan.json"
    data = json.loads(ctrl_plan.read_text(encoding="utf-8"))
    data["repetition_weight"] = 0.99
    ctrl_plan.write_text(json.dumps(data), encoding="utf-8")

    tampered = check_ablation_preflight(
        ws,
        source_run_id="SYNTH_SOURCE_RUN",
        source_folder_id="SYNTH_SOURCE_FOLDER",
        parent_checkpoint=parent,
    )
    assert tampered["ready"] is False
    assert any(c["name"] == "workspace_integrity" and not c["passed"] for c in tampered["checks"])
    assert len(tampered["blocking_reasons"]) >= 1


def test_ablation_preflight_parent_mismatches_and_bool_int(tmp_path: Path):
    ws = _make_workspace(tmp_path)
    base_parent = {
        "sha256": "a" * 64,
        "fingerprint": "b" * 64,
        "updates": 500,
        "tokens": 1000000,
        "file_id": "SYNTH_PARENT_FILE",
    }
    mutations = [
        {"sha256": "f" * 64},
        {"fingerprint": "e" * 64},
        {"updates": 501},
        {"tokens": 999},
        {"file_id": "OTHER_FILE"},
        {"updates": True},
    ]
    for mut in mutations:
        bad_parent = copy.deepcopy(base_parent)
        bad_parent.update(mut)
        report = check_ablation_preflight(
            ws,
            source_run_id="SYNTH_SOURCE_RUN",
            source_folder_id="SYNTH_SOURCE_FOLDER",
            parent_checkpoint=bad_parent,
        )
        assert report["ready"] is False


def test_ablation_preflight_arm_collision_with_live_source_ids(tmp_path: Path):
    ws = _make_workspace(tmp_path)
    parent = {"sha256": "a" * 64, "fingerprint": "b" * 64, "updates": 500, "tokens": 1000000}

    # Even when caller passes a different live source_run_id than spec.parent,
    # colliding with control's run_id must fail arm_isolation.
    r_run = check_ablation_preflight(
        ws,
        source_run_id="SYNTH_CONTROL_RUN",
        source_folder_id="LIVE_OTHER_FOLDER",
        parent_checkpoint=parent,
    )
    assert r_run["ready"] is False
    assert any(c["name"] == "arm_isolation" and not c["passed"] for c in r_run["checks"])

    r_folder = check_ablation_preflight(
        ws,
        source_run_id="LIVE_OTHER_RUN",
        source_folder_id="SYNTH_TREATMENT_FOLDER",
        parent_checkpoint=parent,
    )
    assert r_folder["ready"] is False
    assert any(c["name"] == "arm_isolation" and not c["passed"] for c in r_folder["checks"])


def test_ablation_preflight_invalid_caller_inputs(tmp_path: Path):
    ws = _make_workspace(tmp_path)
    valid_parent = {"sha256": "a" * 64, "fingerprint": "b" * 64, "updates": 500, "tokens": 1000000}

    r_empty_run = check_ablation_preflight(
        ws,
        source_run_id="",
        source_folder_id="SYNTH_SOURCE_FOLDER",
        parent_checkpoint=valid_parent,
    )
    assert r_empty_run["ready"] is False
    assert any(c["name"] == "caller_inputs" and not c["passed"] for c in r_empty_run["checks"])

    incomplete_parent = copy.deepcopy(valid_parent)
    incomplete_parent["complete"] = False
    r_inc = check_ablation_preflight(
        ws,
        source_run_id="SYNTH_SOURCE_RUN",
        source_folder_id="SYNTH_SOURCE_FOLDER",
        parent_checkpoint=incomplete_parent,
    )
    assert r_inc["ready"] is False
    assert any(c["name"] == "caller_inputs" and not c["passed"] for c in r_inc["checks"])


# ---------------------------------------------------------------------------
# 3. CLI main(...) and subprocess
# ---------------------------------------------------------------------------


def test_cli_epoch_and_preflight_main_and_subprocess(tmp_path: Path, capsys):
    ckpt = _sample_checkpoint(updates=1000)
    driver = _sample_driver_status(last_cloud_checkpoint=ckpt)
    driver_path = tmp_path / "driver.json"
    ckpt_path = tmp_path / "ckpt.json"
    driver_path.write_text(json.dumps(driver), encoding="utf-8")
    ckpt_path.write_text(json.dumps(ckpt), encoding="utf-8")

    # --check-epoch with explicit --latest-checkpoint (ready -> 0)
    rc = main(
        [
            "--check-epoch",
            "--driver-status",
            str(driver_path),
            "--latest-checkpoint",
            str(ckpt_path),
            "--target-epoch-updates",
            "1000",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["format"] == READINESS_REPORT_FORMAT
    assert out["ready"] is True

    # --check-epoch fallback to driver_status.last_cloud_checkpoint (not ready -> 2)
    rc_fallback = main(
        [
            "--check-epoch",
            "--driver-status",
            str(driver_path),
            "--target-epoch-updates",
            "2000",
        ]
    )
    assert rc_fallback == 2
    out_fb = json.loads(capsys.readouterr().out)
    assert out_fb["format"] == READINESS_REPORT_FORMAT
    assert out_fb["ready"] is False

    # --check-ablation-preflight subprocess (ready -> 0)
    ws = _make_workspace(tmp_path)
    parent = {"sha256": "a" * 64, "fingerprint": "b" * 64, "updates": 500, "tokens": 1000000}
    parent_path = tmp_path / "parent.json"
    parent_path.write_text(json.dumps(parent), encoding="utf-8")

    proc_ok = subprocess.run(
        [
            sys.executable,
            str(READINESS_PATH),
            "--check-ablation-preflight",
            "--workspace-root",
            str(ws),
            "--source-run-id",
            "SYNTH_SOURCE_RUN",
            "--source-folder-id",
            "SYNTH_SOURCE_FOLDER",
            "--parent-checkpoint",
            str(parent_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0
    assert json.loads(proc_ok.stdout)["format"] == READINESS_REPORT_FORMAT

    # --check-ablation-preflight subprocess (mismatched parent -> 2)
    bad_parent = copy.deepcopy(parent)
    bad_parent["updates"] = 999
    parent_path.write_text(json.dumps(bad_parent), encoding="utf-8")
    proc_bad = subprocess.run(
        [
            sys.executable,
            str(READINESS_PATH),
            "--check-ablation-preflight",
            "--workspace-root",
            str(ws),
            "--source-run-id",
            "SYNTH_SOURCE_RUN",
            "--source-folder-id",
            "SYNTH_SOURCE_FOLDER",
            "--parent-checkpoint",
            str(parent_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode == 2
    assert json.loads(proc_bad.stdout)["ready"] is False

    # --check-epoch subprocess (ready -> 0, not ready -> 2)
    proc_ep_ok = subprocess.run(
        [
            sys.executable,
            str(READINESS_PATH),
            "--check-epoch",
            "--driver-status",
            str(driver_path),
            "--latest-checkpoint",
            str(ckpt_path),
            "--target-epoch-updates",
            "1000",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ep_ok.returncode == 0
    assert json.loads(proc_ep_ok.stdout)["ready"] is True

    proc_ep_wait = subprocess.run(
        [
            sys.executable,
            str(READINESS_PATH),
            "--check-epoch",
            "--driver-status",
            str(driver_path),
            "--target-epoch-updates",
            "2000",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ep_wait.returncode == 2
    ep_wait_payload = json.loads(proc_ep_wait.stdout)
    assert ep_wait_payload["ready"] is False
    assert ep_wait_payload["remaining_updates"] == 1000
    assert ep_wait_payload["progress_ratio"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 4. AST pure-stdlib import check
# ---------------------------------------------------------------------------


def test_readiness_check_is_pure_stdlib():
    tree = ast.parse(READINESS_PATH.read_text(encoding="utf-8"))
    forbidden = {"torch", "numpy", "mlx", "google", "googleapiclient", "requests"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden
