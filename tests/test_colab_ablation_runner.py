"""Offline unit tests for scripts/colab_r4/ablation_runner.py.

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
from scripts.colab_r4.ablation_runner import (
    AblationRunnerError,
    WORKSPACE_FORMAT,
    build_arm_command,
    main,
    materialize_arm_stage_plan,
    prepare_ablation_workspace,
    verify_ablation_workspace,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = REPO_ROOT / "scripts" / "colab_r4" / "ablation_runner.py"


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


def test_materialize_arms_aligns_with_continue_classical_and_does_not_mutate_base():
    spec = _sample_spec()
    base = _sample_base_plan()
    snapshot = copy.deepcopy(base)

    ctrl = materialize_arm_stage_plan(spec, "control", base)
    treat = materialize_arm_stage_plan(spec, "treatment", base)

    assert base == snapshot

    # Control isolates from all treatment knobs while preserving parent model/tokenizer
    assert ctrl["run_id"] == "SYNTH_CONTROL_RUN"
    assert ctrl["repetition_weight"] == 0.0
    assert "repetition_scope" not in ctrl
    assert "epoch_window_shifts" not in ctrl
    assert "allow_extra_window" not in ctrl
    assert "unlikelihood_weight" not in ctrl
    assert "han_local" not in ctrl
    assert ctrl["parent"]["sha256"] == "a" * 64
    assert ctrl["parent"]["fingerprint"] == "b" * 64
    assert ctrl["parent"]["model"] == {"vocab_size": 8192, "max_len": 1024, "mode": "modern"}
    assert ctrl["parent"]["tokenizer_sha256"] == "c" * 64
    assert ctrl["ablation_arm"] == "control"
    assert ctrl["ablation_spec_sha256"] == spec["spec_sha256"]
    assert ctrl["budget_updates"] == 200

    # Treatment sets continue_classical canonical keys
    assert treat["run_id"] == "SYNTH_TREATMENT_RUN"
    assert treat["repetition_weight"] == 0.1
    assert treat["repetition_scope"] == "han_local"
    assert treat["epoch_window_shifts"] == [0, 128]
    assert treat["allow_extra_window"] is True
    assert "unlikelihood_weight" not in treat
    assert "han_local" not in treat
    assert treat["parent"]["model"] == {"vocab_size": 8192, "max_len": 1024, "mode": "modern"}
    assert treat["ablation_arm"] == "treatment"


def test_materialize_treatment_omits_empty_window_shifts():
    spec = _sample_spec(epoch_window_shifts=[], allow_extra_window=False)
    treat = materialize_arm_stage_plan(spec, "treatment", _sample_base_plan())
    assert "epoch_window_shifts" not in treat
    assert "allow_extra_window" not in treat
    assert treat["repetition_weight"] == 0.1
    assert treat["repetition_scope"] == "han_local"


def test_materialize_rejects_window_shift_epoch_length_mismatch():
    spec = _sample_spec(epoch_window_shifts=[0, 128, 256], allow_extra_window=False)
    with pytest.raises(AblationRunnerError) as ctx:
        materialize_arm_stage_plan(spec, "treatment", _sample_base_plan(epochs=2))
    assert ctx.value.code == "invalid-windows"


def test_materialize_rejects_allow_extra_window_without_shifts():
    spec = _sample_spec(epoch_window_shifts=[], allow_extra_window=True)
    with pytest.raises(AblationRunnerError) as ctx:
        materialize_arm_stage_plan(spec, "treatment", _sample_base_plan())
    assert ctx.value.code == "invalid-windows"


def test_materialize_rejects_data_identity_mismatch():
    spec = _sample_spec()
    bad_plan = _sample_base_plan(data_identity="OTHER_DATA_IDENTITY")
    with pytest.raises(AblationRunnerError) as ctx:
        materialize_arm_stage_plan(spec, "control", bad_plan)
    assert ctx.value.code == "data-identity-mismatch"


def test_materialize_rejects_missing_parent_model():
    spec = _sample_spec()
    bad_plan = _sample_base_plan()
    del bad_plan["parent"]["model"]
    with pytest.raises(AblationRunnerError) as ctx:
        materialize_arm_stage_plan(spec, "control", bad_plan)
    assert ctx.value.code == "invalid-plan"


def test_build_arm_command_emits_real_continue_classical_flags():
    spec = _sample_spec(budget_updates=200, eval_every=100, eval_batches=8)
    cmd = build_arm_command(
        spec,
        "treatment",
        python_bin="/usr/bin/python3",
        script_path="scripts/continue_classical.py",
        packed_dir="/synth/packed",
        plan_path="/synth/ws/treatment/stage-plan.json",
        parent_checkpoint_path="/synth/parent.pt",
        out_dir="/synth/ws/treatment/out",
        journal_dir="/synth/ws/treatment/upload-journal",
        revision="deadbeef",
    )
    assert cmd[cmd.index("--folder-id") + 1] == "SYNTH_TREATMENT_FOLDER"
    assert "SYNTH_SOURCE_FOLDER" not in cmd
    assert cmd[cmd.index("--pilot-updates") + 1] == "200"
    assert "--full-stage" not in cmd
    assert cmd[cmd.index("--eval-every") + 1] == "100"
    assert cmd[cmd.index("--eval-batches") + 1] == "8"
    assert cmd[cmd.index("--revision") + 1] == "deadbeef"

    # Cross-check every emitted flag against continue_classical.py's actual parser
    from scripts.continue_classical import parser as continue_parser

    parsed = continue_parser().parse_args(cmd[2:])
    assert parsed.pilot_updates == 200
    assert parsed.full_stage is False
    assert parsed.folder_id == "SYNTH_TREATMENT_FOLDER"
    assert parsed.eval_every == 100
    assert parsed.eval_batches == 8
    assert parsed.revision == "deadbeef"


def test_build_arm_command_budget_above_pilot_cap_requires_explicit_full_stage():
    spec = _sample_spec(budget_updates=400)
    with pytest.raises(AblationRunnerError) as ctx:
        build_arm_command(
            spec,
            "control",
            python_bin="/usr/bin/python3",
            script_path="scripts/continue_classical.py",
            packed_dir="/synth/packed",
            plan_path="/synth/ws/control/stage-plan.json",
            parent_checkpoint_path="/synth/parent.pt",
            out_dir="/synth/ws/control/out",
            journal_dir="/synth/ws/control/upload-journal",
        )
    assert ctx.value.code == "budget-exceeds-pilot-limit"

    cmd = build_arm_command(
        spec,
        "control",
        python_bin="/usr/bin/python3",
        script_path="scripts/continue_classical.py",
        packed_dir="/synth/packed",
        plan_path="/synth/ws/control/stage-plan.json",
        parent_checkpoint_path="/synth/parent.pt",
        out_dir="/synth/ws/control/out",
        journal_dir="/synth/ws/control/upload-journal",
        allow_full_stage=True,
    )
    assert "--full-stage" in cmd
    assert "--pilot-updates" not in cmd


def test_build_arm_command_enforces_trainer_save_bounds():
    spec = _sample_spec()
    with pytest.raises(AblationRunnerError) as ctx:
        build_arm_command(
            spec,
            "control",
            python_bin="/usr/bin/python3",
            script_path="scripts/continue_classical.py",
            packed_dir="/synth/packed",
            plan_path="/synth/ws/control/stage-plan.json",
            parent_checkpoint_path="/synth/parent.pt",
            out_dir="/synth/ws/control/out",
            journal_dir="/synth/ws/control/upload-journal",
            save_every=251,
        )
    assert ctx.value.code == "invalid-arg"


def test_prepare_verify_overwrite_and_tamper_detection(tmp_path: Path):
    spec = _sample_spec()
    base = _sample_base_plan()
    ws = tmp_path / "ws"
    spec_path = tmp_path / "spec.json"
    base_path = tmp_path / "base.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    base_path.write_text(json.dumps(base), encoding="utf-8")

    rc = main(
        [
            "--prepare",
            "--spec",
            str(spec_path),
            "--base-plan",
            str(base_path),
            "--workspace-root",
            str(ws),
            "--packed-dir",
            "/synth/packed",
            "--parent-checkpoint-path",
            "/synth/parent.pt",
        ]
    )
    assert rc == 0
    manifest = verify_ablation_workspace(ws)
    assert manifest["format"] == WORKSPACE_FORMAT
    assert main(["--verify-workspace", str(ws)]) == 0

    # Refuses overwrite
    with pytest.raises(AblationRunnerError) as overwrite_ctx:
        prepare_ablation_workspace(
            spec,
            base,
            ws,
            script_path="scripts/continue_classical.py",
            packed_dir="/synth/packed",
            parent_checkpoint_path="/synth/parent.pt",
        )
    assert overwrite_ctx.value.code == "file-exists"

    # Detects file tampering
    ctrl_plan_path = ws / "control" / "stage-plan.json"
    tampered = json.loads(ctrl_plan_path.read_text(encoding="utf-8"))
    tampered["repetition_weight"] = 0.5
    ctrl_plan_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(AblationRunnerError) as tamper_ctx:
        verify_ablation_workspace(ws)
    assert tamper_ctx.value.code == "file-tampered"


def test_verify_detects_manifest_tampering_and_missing_file(tmp_path: Path):
    ws = tmp_path / "ws"
    prepare_ablation_workspace(
        _sample_spec(),
        _sample_base_plan(),
        ws,
        script_path="scripts/continue_classical.py",
        packed_dir="/synth/packed",
        parent_checkpoint_path="/synth/parent.pt",
    )

    # Missing file
    (ws / "commands.json").unlink()
    with pytest.raises(AblationRunnerError) as missing_ctx:
        verify_ablation_workspace(ws)
    assert missing_ctx.value.code == "missing-file"

    # Manifest digest tamper
    manifest_path = ws / "manifest.json"
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    m["spec_sha256"] = "f" * 64
    manifest_path.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(AblationRunnerError) as m_ctx:
        verify_ablation_workspace(ws)
    assert m_ctx.value.code == "manifest-tampered"


def test_cli_subprocess_prepare_and_verify(tmp_path: Path):
    ws = tmp_path / "cli_ws"
    spec_path = tmp_path / "spec.json"
    base_path = tmp_path / "base.json"
    spec_path.write_text(json.dumps(_sample_spec()), encoding="utf-8")
    base_path.write_text(json.dumps(_sample_base_plan()), encoding="utf-8")

    prep = subprocess.run(
        [
            sys.executable,
            str(RUNNER_PATH),
            "--prepare",
            "--spec",
            str(spec_path),
            "--base-plan",
            str(base_path),
            "--workspace-root",
            str(ws),
            "--packed-dir",
            "/synth/packed",
            "--parent-checkpoint-path",
            "/synth/parent.pt",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(prep.stdout)
    assert out["format"] == WORKSPACE_FORMAT

    ver = subprocess.run(
        [sys.executable, str(RUNNER_PATH), "--verify-workspace", str(ws)],
        capture_output=True,
        text=True,
        check=True,
    )
    ver_out = json.loads(ver.stdout)
    assert ver_out["verified"] is True
    assert ver_out["manifest_sha256"] == out["manifest_sha256"]


def test_ablation_runner_is_pure_stdlib():
    tree = ast.parse(RUNNER_PATH.read_text(encoding="utf-8"))
    forbidden = {"torch", "numpy", "mlx", "google", "googleapiclient", "requests"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden
