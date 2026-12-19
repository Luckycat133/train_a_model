"""Offline unit tests for scripts/colab_r4/ablation_orchestrator.py.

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
from typing import Any, Dict, Optional

import pytest

from scripts.colab_r4.ablation_orchestrator import (
    AUDIT_VERDICT_FORMAT,
    BUNDLE_FORMAT,
    AblationOrchestratorError,
    audit_ablation_outcome,
    main,
    plan_and_prepare_ablation,
)
from scripts.colab_r4.ablation_runner import WORKSPACE_FORMAT, verify_ablation_workspace

REPO_ROOT = Path(__file__).resolve().parents[1]
ORCHESTRATOR_PATH = REPO_ROOT / "scripts" / "colab_r4" / "ablation_orchestrator.py"

SHA_PARENT = "a" * 64
SHA_CTRL = "b" * 64
SHA_TREAT = "c" * 64
SHA_INPUT = "d" * 64
SHA_SPLIT_OLD = "e" * 64
SHA_SPLIT_NEW = "f" * 64
FP_PARENT = "1111222233334444"
FP_CTRL = "5555666677778888"
FP_TREAT = "9999aaaabbbbcccc"


def _canonical_sha256(payload: Dict[str, Any], *, omit_key: str) -> str:
    body = {k: v for k, v in payload.items() if k != omit_key}
    raw = json.dumps(
        body,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sample_spec_kwargs(**overrides: Any) -> Dict[str, Any]:
    params: Dict[str, Any] = {
        "file_id": "SYNTH_PARENT_FILE",
        "sha256": SHA_PARENT,
        "fingerprint": FP_PARENT,
        "updates": 500,
        "tokens": 1000000,
        "source_run_id": "SYNTH_SOURCE_RUN",
        "source_folder_id": "SYNTH_SOURCE_FOLDER",
        "control_run_id": "SYNTH_CONTROL_RUN",
        "control_folder_id": "SYNTH_CONTROL_FOLDER",
        "treatment_run_id": "SYNTH_TREATMENT_RUN",
        "treatment_folder_id": "SYNTH_TREATMENT_FOLDER",
        "budget_updates": 200,
        "han_local": True,
        "unlikelihood_weight": 0.1,
        "epoch_window_shifts": [0, 128],
        "allow_extra_window": True,
        "data_identity": "SYNTH_DATA_IDENTITY",
        "eval_seed": 8675309,
        "eval_batches": 8,
        "eval_every": 100,
    }
    params.update(overrides)
    return params


def _sample_base_plan(**overrides: Any) -> Dict[str, Any]:
    plan: Dict[str, Any] = {
        "format": "classical-continuation-plan-v1",
        "run_id": "SYNTH_BASE_RUN",
        "parent": {
            "sha256": "0" * 64,
            "fingerprint": "1" * 64,
            "tokenizer_sha256": "2" * 64,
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
        "admission_report_sha256": "3" * 64,
        "isolate_documents": True,
        "repetition_weight": 0.25,
        "repetition_scope": "han_local",
        "epoch_window_shifts": [4, 8],
        "allow_extra_window": True,
    }
    plan.update(overrides)
    return plan


def _make_receipt(
    sha: str,
    fp: str,
    updates: int,
    *,
    old_ppl: float = 20.0,
    new_ppl: float = 18.0,
    complete: bool = True,
    data_identity: Optional[str] = "SYNTH_DATA_IDENTITY",
    run_id: Optional[str] = None,
    old_split_sha: Optional[str] = SHA_SPLIT_OLD,
    new_split_sha: Optional[str] = SHA_SPLIT_NEW,
) -> Dict[str, Any]:
    inner: Dict[str, Any] = {
        "sha256": sha,
        "fingerprint": fp,
        "updates": updates,
        "complete": complete,
    }
    if run_id is not None:
        inner["run_id"] = run_id

    old_split: Dict[str, Any] = {"nll": 3.0, "ppl": old_ppl, "targets": 1000}
    new_split: Dict[str, Any] = {"nll": 2.9, "ppl": new_ppl, "targets": 500}
    if old_split_sha is not None:
        old_split["sha256"] = old_split_sha
    if new_split_sha is not None:
        new_split["sha256"] = new_split_sha

    payload: Dict[str, Any] = {
        "receipt": inner,
        "splits": {"old": old_split, "new": new_split},
        "quality_passed": False,
    }
    if data_identity is not None:
        payload["data_identity"] = data_identity
    return payload


def _make_report(
    sha: str,
    fp: str,
    updates: int,
    *,
    cloze_top1: float = 0.4,
    var_a: float = 0.5,
    var_b: float = 0.7,
    count_a: int = 10,
    count_b: int = 30,
    split: str = "dev",
    input_sha256: str = SHA_INPUT,
    loop_rate: float = 0.25,
    length_ge_120_rate: float = 0.75,
    no_han_rate: float = 0.0,
    data_identity: Optional[str] = "SYNTH_DATA_IDENTITY",
    run_id: Optional[str] = None,
    quality_passed: bool = False,
) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "format": "classical-eval-report-v1",
        "quality_passed": quality_passed,
        "split": split,
        "input_sha256": input_sha256,
        "checkpoint_sha256": sha,
        "fingerprint": fp,
        "updates": updates,
        "fill": {"items": 40, "works": 10, "joint": {"top1": cloze_top1}},
        "variant": {
            "reading_contrast": {"items": count_a, "joint": {"top1": var_a}},
            "context_dependent": {"items": count_b, "joint": {"top1": var_b}},
        },
        "continuation": {
            "prompts": 2,
            "seeds_per_prompt": 2,
            "loop_rate": loop_rate,
            "length_ge_120_rate": length_ge_120_rate,
            "no_han_rate": no_han_rate,
        },
    }
    if data_identity is not None:
        report["data_identity"] = data_identity
    if run_id is not None:
        report["run_id"] = run_id
    return report


def _make_predictions(sha: str, fp: str, updates: int, texts_by_item: Dict[str, Any]) -> Dict[str, Any]:
    items = []
    for item_id, seed_texts in texts_by_item.items():
        items.append(
            {
                "id": item_id,
                "samples": [
                    {"seed": seed, "continuation": text}
                    for seed, text in seed_texts
                ],
            }
        )
    return {
        "format": "classical-eval-output-v1",
        "checkpoint_sha256": sha,
        "fingerprint": fp,
        "updates": updates,
        "items": items,
    }


def _prepare_sample_workspace(ws: Path, **extra: Any) -> Dict[str, Any]:
    kwargs = _sample_spec_kwargs()
    return plan_and_prepare_ablation(
        **kwargs,
        base_stage_plan=_sample_base_plan(),
        workspace_root=ws,
        packed_dir="/synth/packed",
        parent_checkpoint_path="/synth/parent.pt",
        **extra,
    )


def test_end_to_end_prepare_verify_and_audit_outcome(tmp_path: Path):
    ws = tmp_path / "ws"
    bundle_out = tmp_path / "bundle.json"
    verdict_out = tmp_path / "verdict.json"
    base_plan = _sample_base_plan()
    base_snapshot = copy.deepcopy(base_plan)

    bundle = plan_and_prepare_ablation(
        **_sample_spec_kwargs(),
        base_stage_plan=base_plan,
        workspace_root=ws,
        packed_dir="/synth/packed",
        parent_checkpoint_path="/synth/parent.pt",
        bundle_receipt_path=bundle_out,
    )

    # Base plan is never mutated.
    assert base_plan == base_snapshot

    # Bundle receipt structure and digests.
    assert bundle["format"] == BUNDLE_FORMAT
    assert bundle["workspace_format"] == WORKSPACE_FORMAT
    assert bundle["verified"] is True
    assert bundle["quality_passed"] is False
    assert bundle["bundle_sha256"] == _canonical_sha256(bundle, omit_key="bundle_sha256")
    assert json.loads(bundle_out.read_text(encoding="utf-8")) == bundle

    manifest = verify_ablation_workspace(ws)
    assert manifest["manifest_sha256"] == bundle["manifest_sha256"]
    assert manifest["spec_sha256"] == bundle["spec_sha256"]

    # Synthetic promoting outcome (even if input reports claim quality_passed=True,
    # audit verdict MUST keep quality_passed=False).
    ctrl_report = _make_report(
        SHA_CTRL,
        FP_CTRL,
        200,
        cloze_top1=0.35,
        var_a=0.45,
        var_b=0.55,
        loop_rate=0.5,
        length_ge_120_rate=0.5,
        run_id="SYNTH_CONTROL_RUN",
        quality_passed=True,
    )
    treat_report = _make_report(
        SHA_TREAT,
        FP_TREAT,
        200,
        cloze_top1=0.50,
        var_a=0.60,
        var_b=0.70,
        loop_rate=0.0,
        length_ge_120_rate=1.0,
        run_id="SYNTH_TREATMENT_RUN",
        quality_passed=True,
    )
    ctrl_val = _make_receipt(
        SHA_CTRL, FP_CTRL, 200, old_ppl=20.0, new_ppl=20.0, run_id="SYNTH_CONTROL_RUN"
    )
    treat_val = _make_receipt(
        SHA_TREAT, FP_TREAT, 200, old_ppl=20.0, new_ppl=17.0, run_id="SYNTH_TREATMENT_RUN"
    )

    verdict1 = audit_ablation_outcome(
        ws,
        control_eval_report=ctrl_report,
        control_validation_receipt=ctrl_val,
        treatment_eval_report=treat_report,
        treatment_validation_receipt=treat_val,
        require_explicit_data_identity=True,
        output_verdict_path=verdict_out,
    )
    verdict2 = audit_ablation_outcome(
        ws,
        control_eval_report=ctrl_report,
        control_validation_receipt=ctrl_val,
        treatment_eval_report=treat_report,
        treatment_validation_receipt=treat_val,
        require_explicit_data_identity=True,
    )

    assert verdict1 == verdict2
    assert verdict1["format"] == AUDIT_VERDICT_FORMAT
    assert verdict1["quality_passed"] is False
    assert verdict1["spec_sha256"] == bundle["spec_sha256"]
    assert verdict1["workspace_manifest_sha256"] == bundle["manifest_sha256"]
    assert verdict1["verdict_sha256"] == _canonical_sha256(verdict1, omit_key="verdict_sha256")
    assert verdict1["gate"]["promote"] is True
    assert json.loads(verdict_out.read_text(encoding="utf-8")) == verdict1

    # Output overwrite guard on verdict path.
    with pytest.raises(AblationOrchestratorError) as exc_info:
        audit_ablation_outcome(
            ws,
            control_eval_report=ctrl_report,
            control_validation_receipt=ctrl_val,
            treatment_eval_report=treat_report,
            treatment_validation_receipt=treat_val,
            output_verdict_path=verdict_out,
        )
    assert exc_info.value.code == "output-exists"


def test_audit_with_paired_predictions_and_without_explicit_data_identity(tmp_path: Path):
    ws = tmp_path / "ws"
    _prepare_sample_workspace(ws)

    loop_text = "子曰學而時習之。子曰學而時習之。子曰學而時習之。"
    clean_text = (
        "天地玄黃，宇宙洪荒。日月盈昃，辰宿列張。寒來暑往，秋收冬藏。閏餘成歲，律呂調陽。"
        "雲騰致雨，露結為霜。金生麗水，玉出崑岡。劍號巨闕，珠稱夜光。果珍李柰，菜重芥薑。"
        "海鹹河淡，鱗潛羽翔。龍師火帝，鳥官人皇。始制文字，乃服衣裳。推位讓國，有虞陶唐。"
        "弔民伐罪，周發殷湯。坐朝問道，垂拱平章。愛育黎首，臣伏戎羌。遐邇一體，率賓歸王。"
    )

    ctrl_report = _make_report(SHA_CTRL, FP_CTRL, 200, cloze_top1=0.4, data_identity=None)
    treat_report = _make_report(SHA_TREAT, FP_TREAT, 200, cloze_top1=0.55, data_identity=None)
    ctrl_val = _make_receipt(
        SHA_CTRL, FP_CTRL, 200, old_ppl=20.0, new_ppl=20.0, data_identity=None
    )
    treat_val = _make_receipt(
        SHA_TREAT, FP_TREAT, 200, old_ppl=20.0, new_ppl=18.0, data_identity=None
    )
    ctrl_preds = _make_predictions(SHA_CTRL, FP_CTRL, 200, {"p1": [(1733, loop_text)]})
    treat_preds = _make_predictions(SHA_TREAT, FP_TREAT, 200, {"p1": [(1733, clean_text)]})

    verdict = audit_ablation_outcome(
        ws,
        control_eval_report=ctrl_report,
        control_validation_receipt=ctrl_val,
        treatment_eval_report=treat_report,
        treatment_validation_receipt=treat_val,
        control_predictions=ctrl_preds,
        treatment_predictions=treat_preds,
    )
    assert verdict["quality_passed"] is False
    assert verdict["gate"]["promote"] is True
    assert verdict["paired_continuations"]["flags"]["loop"]["resolved"] == 1

    # Requiring explicit data_identity rejects reports/receipts omitting it.
    with pytest.raises(AblationOrchestratorError) as req_exc:
        audit_ablation_outcome(
            ws,
            control_eval_report=ctrl_report,
            control_validation_receipt=ctrl_val,
            treatment_eval_report=treat_report,
            treatment_validation_receipt=treat_val,
            require_explicit_data_identity=True,
        )
    assert req_exc.value.code == "data-identity-mismatch"

    # Partial predictions rejected immediately.
    with pytest.raises(AblationOrchestratorError) as partial_exc:
        audit_ablation_outcome(
            ws,
            control_eval_report=ctrl_report,
            control_validation_receipt=ctrl_val,
            treatment_eval_report=treat_report,
            treatment_validation_receipt=treat_val,
            control_predictions=ctrl_preds,
        )
    assert partial_exc.value.code == "paired-predictions-required"


def test_prepare_refuses_overwrite_and_reserved_paths(tmp_path: Path):
    ws = tmp_path / "ws"
    _prepare_sample_workspace(ws)

    # Refuses reusing existing workspace.
    with pytest.raises(AblationOrchestratorError) as reuse_exc:
        _prepare_sample_workspace(ws)
    assert reuse_exc.value.code == "file-exists"

    # Refuses existing bundle_receipt_path BEFORE creating workspace.
    fresh_ws = tmp_path / "fresh_ws"
    existing_bundle = tmp_path / "existing.json"
    existing_bundle.write_text("{}\n", encoding="utf-8")
    with pytest.raises(AblationOrchestratorError) as out_exc:
        _prepare_sample_workspace(fresh_ws, bundle_receipt_path=existing_bundle)
    assert out_exc.value.code == "file-exists"
    assert not fresh_ws.exists()

    # Refuses bundle_receipt_path colliding with reserved workspace file.
    with pytest.raises(AblationOrchestratorError) as res_exc:
        _prepare_sample_workspace(fresh_ws, bundle_receipt_path=fresh_ws / "manifest.json")
    assert res_exc.value.code == "reserved-path"
    assert not fresh_ws.exists()

    # Invalid spec raises structured error and creates no workspace.
    with pytest.raises(AblationOrchestratorError) as spec_exc:
        plan_and_prepare_ablation(
            **_sample_spec_kwargs(control_run_id="SYNTH_SOURCE_RUN"),
            base_stage_plan=_sample_base_plan(),
            workspace_root=fresh_ws,
            packed_dir="/synth/packed",
            parent_checkpoint_path="/synth/parent.pt",
        )
    assert spec_exc.value.code == "invalid-spec"
    assert not fresh_ws.exists()


def test_audit_rejects_tampered_or_missing_workspace(tmp_path: Path):
    ws = tmp_path / "ws"
    _prepare_sample_workspace(ws)

    ctrl_report = _make_report(SHA_CTRL, FP_CTRL, 200)
    treat_report = _make_report(SHA_TREAT, FP_TREAT, 200)
    ctrl_val = _make_receipt(SHA_CTRL, FP_CTRL, 200)
    treat_val = _make_receipt(SHA_TREAT, FP_TREAT, 200)

    # Missing workspace.
    with pytest.raises(AblationOrchestratorError) as missing_ws:
        audit_ablation_outcome(
            tmp_path / "does_not_exist",
            control_eval_report=ctrl_report,
            control_validation_receipt=ctrl_val,
            treatment_eval_report=treat_report,
            treatment_validation_receipt=treat_val,
        )
    assert missing_ws.value.code == "missing-manifest"

    # Tampered control stage plan.
    ctrl_plan_path = ws / "control" / "stage-plan.json"
    tampered = json.loads(ctrl_plan_path.read_text(encoding="utf-8"))
    tampered["repetition_weight"] = 0.5
    ctrl_plan_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(AblationOrchestratorError) as tamper_file:
        audit_ablation_outcome(
            ws,
            control_eval_report=ctrl_report,
            control_validation_receipt=ctrl_val,
            treatment_eval_report=treat_report,
            treatment_validation_receipt=treat_val,
        )
    assert tamper_file.value.code == "file-tampered"

    # Tampered manifest digest.
    manifest_path = ws / "manifest.json"
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    m["spec_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(AblationOrchestratorError) as tamper_manifest:
        audit_ablation_outcome(
            ws,
            control_eval_report=ctrl_report,
            control_validation_receipt=ctrl_val,
            treatment_eval_report=treat_report,
            treatment_validation_receipt=treat_val,
        )
    assert tamper_manifest.value.code == "manifest-tampered"

    # Corrupt manifest JSON.
    manifest_path.write_text("{not-valid-json", encoding="utf-8")
    with pytest.raises(AblationOrchestratorError) as corrupt_manifest:
        audit_ablation_outcome(
            ws,
            control_eval_report=ctrl_report,
            control_validation_receipt=ctrl_val,
            treatment_eval_report=treat_report,
            treatment_validation_receipt=treat_val,
        )
    assert corrupt_manifest.value.code == "invalid-workspace"


@pytest.mark.parametrize(
    ("ctrl_sha", "ctrl_fp", "treat_sha", "treat_fp", "expected_code"),
    [
        (SHA_PARENT, FP_CTRL, SHA_TREAT, FP_TREAT, "parent-arm-collision"),
        (SHA_CTRL, FP_PARENT, SHA_TREAT, FP_TREAT, "parent-arm-collision"),
        (SHA_CTRL, FP_CTRL, SHA_PARENT, FP_TREAT, "parent-arm-collision"),
        (SHA_CTRL, FP_CTRL, SHA_TREAT, FP_PARENT, "parent-arm-collision"),
        (SHA_CTRL, FP_CTRL, SHA_CTRL, FP_TREAT, "arm-identity-collision"),
        (SHA_CTRL, FP_CTRL, SHA_TREAT, FP_CTRL, "arm-identity-collision"),
    ],
)
def test_audit_rejects_parent_and_arm_identity_collisions(
    tmp_path: Path,
    ctrl_sha: str,
    ctrl_fp: str,
    treat_sha: str,
    treat_fp: str,
    expected_code: str,
):
    ws = tmp_path / "ws"
    _prepare_sample_workspace(ws)

    with pytest.raises(AblationOrchestratorError) as exc_info:
        audit_ablation_outcome(
            ws,
            control_eval_report=_make_report(ctrl_sha, ctrl_fp, 200),
            control_validation_receipt=_make_receipt(ctrl_sha, ctrl_fp, 200),
            treatment_eval_report=_make_report(treat_sha, treat_fp, 200),
            treatment_validation_receipt=_make_receipt(treat_sha, treat_fp, 200),
        )
    assert exc_info.value.code == expected_code


def test_audit_rejects_data_identity_and_run_id_mismatches(tmp_path: Path):
    ws = tmp_path / "ws"
    _prepare_sample_workspace(ws)

    # Mismatched data_identity in treatment eval report.
    with pytest.raises(AblationOrchestratorError) as rep_di:
        audit_ablation_outcome(
            ws,
            control_eval_report=_make_report(SHA_CTRL, FP_CTRL, 200),
            control_validation_receipt=_make_receipt(SHA_CTRL, FP_CTRL, 200),
            treatment_eval_report=_make_report(
                SHA_TREAT, FP_TREAT, 200, data_identity="OTHER_DATA_IDENTITY"
            ),
            treatment_validation_receipt=_make_receipt(SHA_TREAT, FP_TREAT, 200),
        )
    assert rep_di.value.code == "data-identity-mismatch"

    # Asymmetric data_identity between control and treatment receipts.
    with pytest.raises(AblationOrchestratorError) as asym_di:
        audit_ablation_outcome(
            ws,
            control_eval_report=_make_report(SHA_CTRL, FP_CTRL, 200),
            control_validation_receipt=_make_receipt(
                SHA_CTRL, FP_CTRL, 200, data_identity="SYNTH_DATA_IDENTITY"
            ),
            treatment_eval_report=_make_report(SHA_TREAT, FP_TREAT, 200),
            treatment_validation_receipt=_make_receipt(
                SHA_TREAT, FP_TREAT, 200, data_identity=None
            ),
        )
    assert asym_di.value.code == "data-identity-mismatch"

    # Mismatched validation split sha256 across arms.
    with pytest.raises(AblationOrchestratorError) as split_sha:
        audit_ablation_outcome(
            ws,
            control_eval_report=_make_report(SHA_CTRL, FP_CTRL, 200),
            control_validation_receipt=_make_receipt(
                SHA_CTRL, FP_CTRL, 200, old_split_sha="1" * 64
            ),
            treatment_eval_report=_make_report(SHA_TREAT, FP_TREAT, 200),
            treatment_validation_receipt=_make_receipt(
                SHA_TREAT, FP_TREAT, 200, old_split_sha="2" * 64
            ),
        )
    assert split_sha.value.code == "data-identity-mismatch"

    # Mismatched run_id (treatment receipt references control or source run_id).
    with pytest.raises(AblationOrchestratorError) as run_id_exc:
        audit_ablation_outcome(
            ws,
            control_eval_report=_make_report(SHA_CTRL, FP_CTRL, 200),
            control_validation_receipt=_make_receipt(
                SHA_CTRL, FP_CTRL, 200, run_id="SYNTH_SOURCE_RUN"
            ),
            treatment_eval_report=_make_report(SHA_TREAT, FP_TREAT, 200),
            treatment_validation_receipt=_make_receipt(
                SHA_TREAT, FP_TREAT, 200, run_id="SYNTH_TREATMENT_RUN"
            ),
        )
    assert run_id_exc.value.code == "arm-run-id-mismatch"

    # Output path colliding with reserved workspace file is rejected.
    with pytest.raises(AblationOrchestratorError) as reserved_exc:
        audit_ablation_outcome(
            ws,
            control_eval_report=_make_report(SHA_CTRL, FP_CTRL, 200),
            control_validation_receipt=_make_receipt(SHA_CTRL, FP_CTRL, 200),
            treatment_eval_report=_make_report(SHA_TREAT, FP_TREAT, 200),
            treatment_validation_receipt=_make_receipt(SHA_TREAT, FP_TREAT, 200),
            output_verdict_path=ws / "ablation-spec.json",
        )
    assert reserved_exc.value.code == "output-exists"


def test_cli_subprocess_prepare_bundle_and_audit_outcome(tmp_path: Path):
    ws = tmp_path / "cli_ws"
    base_path = tmp_path / "base.json"
    bundle_path = tmp_path / "bundle.json"
    verdict_path = tmp_path / "verdict.json"
    base_path.write_text(json.dumps(_sample_base_plan()), encoding="utf-8")

    # 1. Direct CLI flags --prepare-bundle
    prep = subprocess.run(
        [
            sys.executable,
            str(ORCHESTRATOR_PATH),
            "--prepare-bundle",
            "--workspace-root",
            str(ws),
            "--base-plan",
            str(base_path),
            "--packed-dir",
            "/synth/packed",
            "--parent-checkpoint-path",
            "/synth/parent.pt",
            "--file-id",
            "SYNTH_PARENT_FILE",
            "--sha256",
            SHA_PARENT,
            "--fingerprint",
            FP_PARENT,
            "--parent-updates",
            "500",
            "--parent-tokens",
            "1000000",
            "--source-run-id",
            "SYNTH_SOURCE_RUN",
            "--source-folder-id",
            "SYNTH_SOURCE_FOLDER",
            "--control-run-id",
            "SYNTH_CONTROL_RUN",
            "--control-folder-id",
            "SYNTH_CONTROL_FOLDER",
            "--treatment-run-id",
            "SYNTH_TREATMENT_RUN",
            "--treatment-folder-id",
            "SYNTH_TREATMENT_FOLDER",
            "--budget-updates",
            "200",
            "--han-local",
            "--unlikelihood-weight",
            "0.1",
            "--epoch-window-shifts",
            "0",
            "128",
            "--allow-extra-window",
            "--data-identity",
            "SYNTH_DATA_IDENTITY",
            "--eval-every",
            "100",
            "--out",
            str(bundle_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    bundle = json.loads(prep.stdout)
    assert bundle["format"] == BUNDLE_FORMAT
    assert bundle["quality_passed"] is False
    assert bundle_path.is_file()

    # 2. --audit-outcome promoting -> exit code 0
    ctrl_report_path = tmp_path / "ctrl_report.json"
    ctrl_val_path = tmp_path / "ctrl_val.json"
    treat_report_path = tmp_path / "treat_report.json"
    treat_val_path = tmp_path / "treat_val.json"
    ctrl_report_path.write_text(
        json.dumps(_make_report(SHA_CTRL, FP_CTRL, 200, cloze_top1=0.35)),
        encoding="utf-8",
    )
    ctrl_val_path.write_text(
        json.dumps(_make_receipt(SHA_CTRL, FP_CTRL, 200, old_ppl=20.0, new_ppl=20.0)),
        encoding="utf-8",
    )
    treat_report_path.write_text(
        json.dumps(_make_report(SHA_TREAT, FP_TREAT, 200, cloze_top1=0.55)),
        encoding="utf-8",
    )
    treat_val_path.write_text(
        json.dumps(_make_receipt(SHA_TREAT, FP_TREAT, 200, old_ppl=20.0, new_ppl=16.5)),
        encoding="utf-8",
    )

    audit_pass = subprocess.run(
        [
            sys.executable,
            str(ORCHESTRATOR_PATH),
            "--audit-outcome",
            "--workspace-root",
            str(ws),
            "--control-report",
            str(ctrl_report_path),
            "--control-validation",
            str(ctrl_val_path),
            "--treatment-report",
            str(treat_report_path),
            "--treatment-validation",
            str(treat_val_path),
            "--out",
            str(verdict_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    verdict = json.loads(audit_pass.stdout)
    assert verdict["format"] == AUDIT_VERDICT_FORMAT
    assert verdict["quality_passed"] is False
    assert verdict["workspace_manifest_sha256"] == bundle["manifest_sha256"]
    assert verdict["gate"]["promote"] is True
    assert verdict_path.is_file()

    # 3. --audit-outcome non-promoting (treatment regresses) -> exit code 1
    bad_treat_val_path = tmp_path / "bad_treat_val.json"
    bad_treat_val_path.write_text(
        json.dumps(_make_receipt(SHA_TREAT, FP_TREAT, 200, old_ppl=20.0, new_ppl=25.0)),
        encoding="utf-8",
    )
    audit_fail = subprocess.run(
        [
            sys.executable,
            str(ORCHESTRATOR_PATH),
            "--audit-outcome",
            "--workspace-root",
            str(ws),
            "--control-report",
            str(ctrl_report_path),
            "--control-validation",
            str(ctrl_val_path),
            "--treatment-report",
            str(treat_report_path),
            "--treatment-validation",
            str(bad_treat_val_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert audit_fail.returncode == 1
    failed_verdict = json.loads(audit_fail.stdout)
    assert failed_verdict["quality_passed"] is False
    assert failed_verdict["gate"]["promote"] is False

    # 3b. --audit-outcome on tampered workspace -> non-zero exit
    (ws / "commands.json").unlink()
    audit_tampered = subprocess.run(
        [
            sys.executable,
            str(ORCHESTRATOR_PATH),
            "--audit-outcome",
            "--workspace-root",
            str(ws),
            "--control-report",
            str(ctrl_report_path),
            "--control-validation",
            str(ctrl_val_path),
            "--treatment-report",
            str(treat_report_path),
            "--treatment-validation",
            str(treat_val_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert audit_tampered.returncode != 0
    assert "missing-file" in audit_tampered.stderr

    # 4. --prepare-bundle using --spec-params JSON file
    ws2 = tmp_path / "cli_ws_params"
    spec_params_path = tmp_path / "spec_params.json"
    spec_params_path.write_text(json.dumps(_sample_spec_kwargs()), encoding="utf-8")
    rc = main(
        [
            "--prepare-bundle",
            "--workspace-root",
            str(ws2),
            "--spec-params",
            str(spec_params_path),
            "--base-plan",
            str(base_path),
            "--packed-dir",
            "/synth/packed",
            "--parent-checkpoint-path",
            "/synth/parent.pt",
        ]
    )
    assert rc == 0
    assert verify_ablation_workspace(ws2)["format"] == WORKSPACE_FORMAT


def test_ablation_orchestrator_is_pure_stdlib():
    tree = ast.parse(ORCHESTRATOR_PATH.read_text(encoding="utf-8"))
    forbidden = {"torch", "numpy", "mlx", "google", "googleapiclient", "requests", "pytest"}
    allowed_non_stdlib = {"scripts"}
    stdlib_names = set(getattr(sys, "stdlib_module_names", ()))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top not in forbidden
                if stdlib_names:
                    assert top in stdlib_names or top in allowed_non_stdlib
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            assert top not in forbidden
            if stdlib_names:
                assert top in stdlib_names or top in allowed_non_stdlib
