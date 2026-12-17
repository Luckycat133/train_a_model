"""Offline unit tests for scripts/colab_r4/ablation_plan.py.

Pure standard library. No PyTorch, GPU, MLX, or real Drive IDs/paths. Only
synthetic placeholder IDs and hashes appear here.
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.colab_r4.ablation_plan import (
    AblationSpecError,
    build_ablation_spec,
    evaluate_ablation_gate,
    parser,
    verify_ablation_spec,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ABLATION_PLAN = REPO_ROOT / "scripts" / "colab_r4" / "ablation_plan.py"


def synth_spec(**overrides):
    base = dict(
        file_id="SYNTH_PARENT_FILE",
        sha256="a" * 64,
        fingerprint="b" * 64,
        updates=12056,
        tokens=75003132,
        source_run_id="SYNTH_SOURCE_RUN",
        source_folder_id="SYNTH_SOURCE_FOLDER",
        control_run_id="SYNTH_CONTROL_RUN",
        control_folder_id="SYNTH_CONTROL_FOLDER",
        treatment_run_id="SYNTH_TREATMENT_RUN",
        treatment_folder_id="SYNTH_TREATMENT_FOLDER",
        budget_updates=200,
        data_identity="SYNTH_DATA_IDENTITY",
    )
    base.update(overrides)
    return build_ablation_spec(**base)


# ---------------------------------------------------------------------------
# Valid builds
# ---------------------------------------------------------------------------

def test_build_valid_spec_has_all_fields():
    spec = synth_spec()
    assert spec["format"] == "t4-ablation-plan-v1"
    assert spec["parent"]["file_id"] == "SYNTH_PARENT_FILE"
    assert spec["parent"]["sha256"] == "a" * 64
    assert spec["parent"]["fingerprint"] == "b" * 64
    assert spec["parent"]["updates"] == 12056
    assert spec["parent"]["tokens"] == 75003132
    assert spec["parent"]["source_run_id"] == "SYNTH_SOURCE_RUN"
    assert spec["parent"]["source_folder_id"] == "SYNTH_SOURCE_FOLDER"
    assert spec["control"]["run_id"] == "SYNTH_CONTROL_RUN"
    assert spec["control"]["folder_id"] == "SYNTH_CONTROL_FOLDER"
    assert spec["treatment"]["run_id"] == "SYNTH_TREATMENT_RUN"
    assert spec["treatment"]["folder_id"] == "SYNTH_TREATMENT_FOLDER"
    assert spec["budget_updates"] == 200
    assert spec["han_local"] is False
    assert spec["unlikelihood_weight"] == 0.0
    assert spec["epoch_window_shifts"] == []
    assert spec["allow_extra_window"] is False
    assert spec["data_identity"] == "SYNTH_DATA_IDENTITY"
    assert spec["eval_seed"] == 8675309
    assert spec["eval_batches"] == 8
    assert spec["eval_every"] == 500
    assert isinstance(spec["spec_sha256"], str) and len(spec["spec_sha256"]) == 64


def test_build_han_local_with_weight_and_shifts():
    spec = synth_spec(
        han_local=True,
        unlikelihood_weight=0.1,
        epoch_window_shifts=[0, 7, 4],
        allow_extra_window=True,
        budget_updates=300,
    )
    assert spec["han_local"] is True
    assert spec["unlikelihood_weight"] == 0.1
    assert spec["epoch_window_shifts"] == [0, 7, 4]
    assert spec["allow_extra_window"] is True
    assert spec["budget_updates"] == 300
    verify_ablation_spec(spec)


def test_build_canonical_json_is_deterministic():
    spec_a = synth_spec()
    spec_b = synth_spec()
    assert spec_a == spec_b
    assert spec_a["spec_sha256"] == spec_b["spec_sha256"]
    canonical = json.dumps(
        {k: v for k, v in spec_a.items() if k != "spec_sha256"},
        sort_keys=True, ensure_ascii=False, separators=(",", ":"),
    ).encode()
    assert hashlib.sha256(canonical).hexdigest() == spec_a["spec_sha256"]


def test_spec_sha256_changes_when_any_field_changes():
    base = synth_spec()
    altered = synth_spec(budget_updates=201)
    assert altered["spec_sha256"] != base["spec_sha256"]


def test_verify_accepts_valid_spec():
    spec = synth_spec()
    out = verify_ablation_spec(spec)
    assert out is spec


def test_verify_rejects_tampered_spec_sha256():
    spec = synth_spec()
    spec["spec_sha256"] = "f" * 64
    with pytest.raises(AblationSpecError) as exc:
        verify_ablation_spec(spec)
    assert any(e["field"] == "spec_sha256" for e in exc.value.errors)


def test_verify_rejects_malformed_spec_sha256():
    spec = synth_spec()
    spec["spec_sha256"] = "not-hex"
    with pytest.raises(AblationSpecError) as exc:
        verify_ablation_spec(spec)
    assert any(e["field"] == "spec_sha256" for e in exc.value.errors)


# ---------------------------------------------------------------------------
# Negative rejection rules
# ---------------------------------------------------------------------------

def test_rejects_invalid_parent_sha256():
    with pytest.raises(AblationSpecError) as exc:
        synth_spec(sha256="g" * 64)
    assert any(e["field"] == "parent.sha256" for e in exc.value.errors)


def test_rejects_invalid_parent_fingerprint():
    with pytest.raises(AblationSpecError) as exc:
        synth_spec(fingerprint="G" * 64)
    assert any(e["field"] == "parent.fingerprint" for e in exc.value.errors)


def test_rejects_negative_parent_updates():
    with pytest.raises(AblationSpecError) as exc:
        synth_spec(updates=-1)
    assert any(e["field"] == "parent.updates" for e in exc.value.errors)


def test_rejects_negative_parent_tokens():
    with pytest.raises(AblationSpecError) as exc:
        synth_spec(tokens=-5)
    assert any(e["field"] == "parent.tokens" for e in exc.value.errors)


def test_rejects_empty_source_ids():
    with pytest.raises(AblationSpecError) as exc:
        synth_spec(source_run_id="")
    assert any(e["field"] == "parent.source_run_id" for e in exc.value.errors)
    with pytest.raises(AblationSpecError) as exc:
        synth_spec(source_folder_id="")
    assert any(e["field"] == "parent.source_folder_id" for e in exc.value.errors)


def test_rejects_arm_collision_control_vs_treatment_run_id():
    with pytest.raises(AblationSpecError) as exc:
        synth_spec(treatment_run_id="SYNTH_CONTROL_RUN")
    assert any(e["code"] == "arm-collision" for e in exc.value.errors)


def test_rejects_arm_collision_control_vs_treatment_folder_id():
    with pytest.raises(AblationSpecError) as exc:
        synth_spec(treatment_folder_id="SYNTH_CONTROL_FOLDER")
    assert any(e["code"] == "arm-collision" for e in exc.value.errors)


def test_rejects_control_collides_with_source_run_id():
    with pytest.raises(AblationSpecError) as exc:
        synth_spec(control_run_id="SYNTH_SOURCE_RUN")
    assert any(e["code"] == "arm-collision" for e in exc.value.errors)


def test_rejects_control_collides_with_source_folder_id():
    with pytest.raises(AblationSpecError) as exc:
        synth_spec(control_folder_id="SYNTH_SOURCE_FOLDER")
    assert any(e["code"] == "arm-collision" for e in exc.value.errors)


def test_rejects_treatment_collides_with_source_run_id():
    with pytest.raises(AblationSpecError) as exc:
        synth_spec(treatment_run_id="SYNTH_SOURCE_RUN")
    assert any(e["code"] == "arm-collision" for e in exc.value.errors)


def test_rejects_treatment_collides_with_source_folder_id():
    with pytest.raises(AblationSpecError) as exc:
        synth_spec(treatment_folder_id="SYNTH_SOURCE_FOLDER")
    assert any(e["code"] == "arm-collision" for e in exc.value.errors)


def test_rejects_budget_updates_zero():
    with pytest.raises(AblationSpecError) as exc:
        synth_spec(budget_updates=0)
    assert any(e["field"] == "budget_updates" for e in exc.value.errors)


def test_rejects_budget_updates_negative():
    with pytest.raises(AblationSpecError) as exc:
        synth_spec(budget_updates=-10)
    assert any(e["field"] == "budget_updates" for e in exc.value.errors)


def test_rejects_budget_updates_float():
    with pytest.raises(AblationSpecError) as exc:
        synth_spec(budget_updates=200.5)
    assert any(e["field"] == "budget_updates" for e in exc.value.errors)


def test_rejects_negative_unlikelihood_weight():
    with pytest.raises(AblationSpecError) as exc:
        synth_spec(unlikelihood_weight=-0.1)
    assert any(e["field"] == "unlikelihood_weight" for e in exc.value.errors)


def test_rejects_non_finite_unlikelihood_weight():
    with pytest.raises(AblationSpecError) as exc:
        synth_spec(unlikelihood_weight=float("inf"))
    assert any(e["field"] == "unlikelihood_weight" for e in exc.value.errors)
    with pytest.raises(AblationSpecError) as exc:
        synth_spec(unlikelihood_weight=float("nan"))
    assert any(e["field"] == "unlikelihood_weight" for e in exc.value.errors)


def test_rejects_han_local_with_zero_weight():
    with pytest.raises(AblationSpecError) as exc:
        synth_spec(han_local=True, unlikelihood_weight=0.0)
    assert any(e["field"] == "unlikelihood_weight" for e in exc.value.errors)


def test_rejects_invalid_epoch_window_shifts():
    with pytest.raises(AblationSpecError) as exc:
        synth_spec(epoch_window_shifts=[0, -1])
    assert any(e["field"] == "epoch_window_shifts" for e in exc.value.errors)
    with pytest.raises(AblationSpecError) as exc:
        synth_spec(epoch_window_shifts=[0, 2.5])
    assert any(e["field"] == "epoch_window_shifts" for e in exc.value.errors)


def test_rejects_empty_run_id_or_folder_id():
    with pytest.raises(AblationSpecError) as exc:
        synth_spec(control_run_id="")
    assert any(e["field"] == "control_run_id" for e in exc.value.errors)
    with pytest.raises(AblationSpecError) as exc:
        synth_spec(treatment_folder_id="")
    assert any(e["field"] == "treatment_folder_id" for e in exc.value.errors)


def test_rejects_empty_data_identity():
    with pytest.raises(AblationSpecError) as exc:
        synth_spec(data_identity="")
    assert any(e["field"] == "data_identity" for e in exc.value.errors)


# ---------------------------------------------------------------------------
# verify rejects tampered / inconsistent specs
# ---------------------------------------------------------------------------

def test_verify_rejects_arm_collision_tampered():
    spec = synth_spec()
    spec["treatment"]["run_id"] = spec["control"]["run_id"]
    with pytest.raises(AblationSpecError) as exc:
        verify_ablation_spec(spec)
    assert any(e["code"] == "arm-collision" for e in exc.value.errors)


def test_verify_rejects_tampered_digest_still_flags_collision():
    spec = synth_spec()
    spec["treatment"]["run_id"] = spec["control"]["run_id"]
    spec["spec_sha256"] = "0" * 64
    with pytest.raises(AblationSpecError) as exc:
        verify_ablation_spec(spec)
    codes = {e["code"] for e in exc.value.errors}
    assert "arm-collision" in codes or "digest-mismatch" in codes


def test_verify_rejects_missing_parent():
    spec = synth_spec()
    del spec["parent"]
    with pytest.raises(AblationSpecError):
        verify_ablation_spec(spec)


def test_verify_rejects_wrong_format():
    spec = synth_spec()
    spec["format"] = "other-format"
    with pytest.raises(AblationSpecError) as exc:
        verify_ablation_spec(spec)
    assert any(e["field"] == "format" for e in exc.value.errors)


# ---------------------------------------------------------------------------
# Promotion gate
# ---------------------------------------------------------------------------

def control_metrics():
    return {
        "old_ppl": 3.0,
        "new_ppl": 3.0,
        "cloze_top1": 0.60,
        "variant_acc": 0.70,
        "loop_count": 2,
        "short_eos_count": 1,
    }


def treatment_metrics(**overrides):
    base = {
        "new_ppl": 2.9,
        "cloze_top1": 0.65,
        "variant_acc": 0.75,
        "loop_count": 1,
        "short_eos_count": 0,
    }
    base.update(overrides)
    return base


def test_gate_promotes_on_measurable_improvement_no_regression():
    result = evaluate_ablation_gate(control_metrics(), treatment_metrics())
    assert result["promote"] is True
    assert result["reasons"] == []
    assert all(check["passed"] for check in result["checks"])


def test_gate_rejects_when_ppl_worsens_beyond_tolerance():
    result = evaluate_ablation_gate(control_metrics(), treatment_metrics(new_ppl=3.6))
    assert result["promote"] is False
    assert any(check["name"] == "ppl" and not check["passed"] for check in result["checks"])
    assert any("ppl" in r.lower() for r in result["reasons"])


def test_gate_rejects_when_loop_regresses():
    result = evaluate_ablation_gate(control_metrics(), treatment_metrics(loop_count=5))
    assert result["promote"] is False
    assert any(check["name"] == "loop_count" and not check["passed"] for check in result["checks"])


def test_gate_rejects_when_short_eos_regresses():
    result = evaluate_ablation_gate(control_metrics(), treatment_metrics(short_eos_count=4))
    assert result["promote"] is False
    assert any(check["name"] == "short_eos_count" and not check["passed"] for check in result["checks"])


def test_gate_rejects_cloze_top1_regression():
    result = evaluate_ablation_gate(control_metrics(), treatment_metrics(cloze_top1=0.50))
    assert result["promote"] is False
    assert any(check["name"] == "cloze_top1" and not check["passed"] for check in result["checks"])


def test_gate_rejects_variant_acc_regression():
    result = evaluate_ablation_gate(control_metrics(), treatment_metrics(variant_acc=0.60))
    assert result["promote"] is False
    assert any(check["name"] == "variant_acc" and not check["passed"] for check in result["checks"])


def test_gate_no_measurable_improvement_is_rejected():
    # treatment equals control on everything: no measurable improvement.
    result = evaluate_ablation_gate(
        control_metrics(),
        treatment_metrics(new_ppl=3.0, cloze_top1=0.60, variant_acc=0.70, loop_count=2, short_eos_count=1),
    )
    assert result["promote"] is False
    assert any(check["name"] == "measurable_improvement" and not check["passed"] for check in result["checks"])


def test_gate_allows_ppl_increase_within_custom_tolerance():
    policy = {"ppl_max_relative_increase": 0.25}  # 25% tolerance
    result = evaluate_ablation_gate(control_metrics(), treatment_metrics(new_ppl=3.5), policy=policy)
    # 3.5 <= 3.0 * 1.25 = 3.75, and cloze/variant improve -> promote
    assert result["promote"] is True


def test_gate_rejects_ppl_increase_beyond_custom_tolerance():
    policy = {"ppl_max_relative_increase": 0.10}  # 10% tolerance -> limit 3.3
    result = evaluate_ablation_gate(control_metrics(), treatment_metrics(new_ppl=3.5), policy=policy)
    assert result["promote"] is False
    assert any(check["name"] == "ppl" and not check["passed"] for check in result["checks"])


def test_gate_allows_loop_regression_when_policy_permits():
    policy = {"allow_loop_regression": True, "allow_short_eos_regression": True}
    result = evaluate_ablation_gate(
        control_metrics(),
        treatment_metrics(new_ppl=2.9, cloze_top1=0.65, variant_acc=0.75, loop_count=9, short_eos_count=9),
        policy=policy,
    )
    assert result["promote"] is True


def test_gate_ppl_improvement_counts_as_measurable_improvement():
    # Only PPL improves; cloze/variant equal. Should still promote via PPL improvement.
    result = evaluate_ablation_gate(
        control_metrics(),
        treatment_metrics(new_ppl=2.5, cloze_top1=0.60, variant_acc=0.70, loop_count=2, short_eos_count=1),
    )
    assert result["promote"] is True


def test_gate_missing_metrics_are_rejected():
    result = evaluate_ablation_gate(
        {"old_ppl": 3.0},
        {"new_ppl": 3.0},  # no PPL improvement; other metrics missing
    )
    assert result["promote"] is False
    failed_names = {check["name"] for check in result["checks"] if not check["passed"]}
    assert {"cloze_top1", "variant_acc", "loop_count", "short_eos_count", "measurable_improvement"} <= failed_names


def test_gate_non_finite_metrics_are_rejected():
    result = evaluate_ablation_gate(
        control_metrics(),
        treatment_metrics(new_ppl=float("nan")),
    )
    assert result["promote"] is False
    assert any(check["name"] == "ppl" and not check["passed"] for check in result["checks"])


def test_gate_non_dict_input_raises():
    with pytest.raises(ValueError):
        evaluate_ablation_gate({}, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        evaluate_ablation_gate(None, {})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# CLI smoke tests
# ---------------------------------------------------------------------------

def _run_cli(*args):
    return subprocess.run(
        [sys.executable, str(ABLATION_PLAN), *args],
        capture_output=True,
        text=True,
    )


def test_cli_build_writes_canonical_json(tmp_path):
    out = tmp_path / "spec.json"
    res = _run_cli(
        "--build",
        "--file-id", "SYNTH_PARENT_FILE",
        "--sha256", "a" * 64,
        "--fingerprint", "b" * 64,
        "--parent-updates", "12056",
        "--parent-tokens", "75003132",
        "--source-run-id", "SYNTH_SOURCE_RUN",
        "--source-folder-id", "SYNTH_SOURCE_FOLDER",
        "--control-run-id", "SYNTH_CONTROL_RUN",
        "--control-folder-id", "SYNTH_CONTROL_FOLDER",
        "--treatment-run-id", "SYNTH_TREATMENT_RUN",
        "--treatment-folder-id", "SYNTH_TREATMENT_FOLDER",
        "--budget-updates", "200",
        "--data-identity", "SYNTH_DATA_IDENTITY",
        "--output", str(out),
    )
    assert res.returncode == 0, res.stderr
    spec = json.loads(out.read_text())
    verify_ablation_spec(spec)
    assert spec["spec_sha256"] == hashlib.sha256(
        json.dumps({k: v for k, v in spec.items() if k != "spec_sha256"}, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def test_cli_build_han_local_and_shifts(tmp_path):
    out = tmp_path / "spec2.json"
    res = _run_cli(
        "--build",
        "--file-id", "SYNTH_PARENT_FILE",
        "--sha256", "a" * 64,
        "--fingerprint", "b" * 64,
        "--parent-updates", "12056",
        "--parent-tokens", "75003132",
        "--source-run-id", "SYNTH_SOURCE_RUN",
        "--source-folder-id", "SYNTH_SOURCE_FOLDER",
        "--control-run-id", "SYNTH_CONTROL_RUN",
        "--control-folder-id", "SYNTH_CONTROL_FOLDER",
        "--treatment-run-id", "SYNTH_TREATMENT_RUN",
        "--treatment-folder-id", "SYNTH_TREATMENT_FOLDER",
        "--budget-updates", "300",
        "--han-local",
        "--unlikelihood-weight", "0.1",
        "--epoch-window-shifts", "0", "7", "4",
        "--allow-extra-window",
        "--data-identity", "SYNTH_DATA_IDENTITY",
        "--output", str(out),
    )
    assert res.returncode == 0, res.stderr
    spec = json.loads(out.read_text())
    assert spec["han_local"] is True
    assert spec["unlikelihood_weight"] == 0.1
    assert spec["epoch_window_shifts"] == [0, 7, 4]
    assert spec["allow_extra_window"] is True
    verify_ablation_spec(spec)


def test_cli_build_rejects_invalid_budget(tmp_path):
    out = tmp_path / "spec3.json"
    res = _run_cli(
        "--build",
        "--file-id", "SYNTH_PARENT_FILE",
        "--sha256", "a" * 64,
        "--fingerprint", "b" * 64,
        "--parent-updates", "12056",
        "--parent-tokens", "75003132",
        "--source-run-id", "SYNTH_SOURCE_RUN",
        "--source-folder-id", "SYNTH_SOURCE_FOLDER",
        "--control-run-id", "SYNTH_CONTROL_RUN",
        "--control-folder-id", "SYNTH_CONTROL_FOLDER",
        "--treatment-run-id", "SYNTH_TREATMENT_RUN",
        "--treatment-folder-id", "SYNTH_TREATMENT_FOLDER",
        "--budget-updates", "0",
        "--data-identity", "SYNTH_DATA_IDENTITY",
        "--output", str(out),
    )
    assert res.returncode != 0
    assert "budget_updates" in res.stderr


def test_cli_verify_accepts_valid_spec(tmp_path):
    spec = synth_spec()
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    res = _run_cli("--verify", str(path))
    assert res.returncode == 0, res.stderr
    assert "VALID" in res.stdout


def test_cli_verify_rejects_tampered_spec(tmp_path):
    spec = synth_spec()
    spec["spec_sha256"] = "0" * 64
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    res = _run_cli("--verify", str(path))
    assert res.returncode != 0


def test_cli_gate_promote_and_reject(tmp_path):
    ctrl = tmp_path / "ctrl.json"
    treat = tmp_path / "treat.json"
    ctrl.write_text(json.dumps(control_metrics()), encoding="utf-8")
    treat.write_text(json.dumps(treatment_metrics()), encoding="utf-8")
    res = _run_cli("--gate", str(ctrl), str(treat))
    assert res.returncode == 0, res.stderr
    result = json.loads(res.stdout)
    assert result["promote"] is True

    treat_bad = tmp_path / "treat_bad.json"
    treat_bad.write_text(json.dumps(treatment_metrics(new_ppl=3.6)), encoding="utf-8")
    res = _run_cli("--gate", str(ctrl), str(treat_bad))
    assert res.returncode != 0
    result = json.loads(res.stdout)
    assert result["promote"] is False


def test_module_imports_only_stdlib():
    import inspect

    import scripts.colab_r4.ablation_plan as mod

    source = inspect.getsource(mod)
    for blocked_name in ("torch", "numpy", "googleapiclient"):
        assert f"import {blocked_name}" not in source
        assert f"from {blocked_name}" not in source
    # stdlib-only import list.
    assert "import argparse" in source
    assert "import hashlib" in source
    assert "import json" in source
    assert "import math" in source
    assert "import re" in source
