from __future__ import annotations
from .ablation_orchestrator_io import _canonical_json_bytes
import copy, sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path: sys.path.insert(0, str(_REPO_ROOT))
from scripts.classical_eval.ablation_bridge import BridgeError, build_ablation_verdict, extract_arm_metrics
from scripts.colab_r4.ablation_orchestrator_io import AUDIT_VERDICT_FORMAT, BUNDLE_FORMAT, AblationOrchestratorError, _check_arm_data_identities, _check_exclusive_output_path, _check_optional_arm_run_ids, _load_json_object, _require_dict, _sha256_bytes, _write_exclusive_json
from scripts.colab_r4.ablation_plan import AblationSpecError, build_ablation_spec, verify_ablation_spec
from scripts.colab_r4.ablation_runner import ARMS, AblationRunnerError, prepare_ablation_workspace, verify_ablation_workspace
def plan_and_prepare_ablation(
    *,
    # Verified parent checkpoint identity.
    file_id: str,
    sha256: str,
    fingerprint: str,
    updates: int,
    tokens: int,
    source_run_id: str,
    source_folder_id: str,
    # Paired arm identity.
    control_run_id: str,
    control_folder_id: str,
    treatment_run_id: str,
    treatment_folder_id: str,
    # Budget and treatment knobs.
    budget_updates: int,
    data_identity: str,
    han_local: bool = False,
    unlikelihood_weight: float = 0.0,
    epoch_window_shifts: Optional[List[int]] = None,
    allow_extra_window: bool = False,
    eval_seed: int = 8675309,
    eval_batches: int = 8,
    eval_every: int = 500,
    # Base stage plan and workspace configuration.
    base_stage_plan: Dict[str, Any],
    workspace_root: Union[str, Path],
    packed_dir: str,
    parent_checkpoint_path: str,
    python_bin: str = "/usr/bin/python3",
    script_path: str = "scripts/continue_classical.py",
    device: str = "cuda",
    save_every: int = 100,
    save_seconds: int = 180,
    generation_tokens: int = 120,
    revision: Optional[str] = None,
    allow_full_stage: bool = False,
    bundle_receipt_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Build+verify spec, prepare+verify workspace, and return ``t4-ablation-bundle-v1``.

    Never overwrites existing workspace or bundle files and never mutates
    ``base_stage_plan``.
    """
    _require_dict(base_stage_plan, "base_stage_plan")
    root = Path(workspace_root)
    receipt_out = Path(bundle_receipt_path) if bundle_receipt_path is not None else None
    if receipt_out is not None:
        _check_exclusive_output_path(receipt_out, root, exists_code="file-exists")

    # Deep-copy base stage plan up front to guarantee zero mutation.
    plan_copy = copy.deepcopy(base_stage_plan)

    try:
        spec = build_ablation_spec(
            file_id=file_id,
            sha256=sha256,
            fingerprint=fingerprint,
            updates=updates,
            tokens=tokens,
            source_run_id=source_run_id,
            source_folder_id=source_folder_id,
            control_run_id=control_run_id,
            control_folder_id=control_folder_id,
            treatment_run_id=treatment_run_id,
            treatment_folder_id=treatment_folder_id,
            budget_updates=budget_updates,
            han_local=han_local,
            unlikelihood_weight=unlikelihood_weight,
            epoch_window_shifts=epoch_window_shifts,
            allow_extra_window=allow_extra_window,
            data_identity=data_identity,
            eval_seed=eval_seed,
            eval_batches=eval_batches,
            eval_every=eval_every,
        )
        verified_spec = verify_ablation_spec(spec)
    except AblationSpecError as exc:
        raise AblationOrchestratorError(
            "invalid-spec",
            str(exc),
            details={"errors": exc.errors},
        ) from exc

    try:
        manifest = prepare_ablation_workspace(
            verified_spec,
            plan_copy,
            root,
            python_bin=python_bin,
            script_path=script_path,
            packed_dir=packed_dir,
            parent_checkpoint_path=parent_checkpoint_path,
            device=device,
            save_every=save_every,
            save_seconds=save_seconds,
            generation_tokens=generation_tokens,
            revision=revision,
            allow_full_stage=allow_full_stage,
        )
        verified_manifest = verify_ablation_workspace(root)
    except AblationRunnerError as exc:
        raise AblationOrchestratorError(exc.code, exc.message) from exc

    if verified_manifest["manifest_sha256"] != manifest["manifest_sha256"]:
        raise AblationOrchestratorError(
            "manifest-mismatch",
            "verified workspace manifest_sha256 disagrees with prepared manifest",
        )
    if verified_manifest["spec_sha256"] != verified_spec["spec_sha256"]:
        raise AblationOrchestratorError(
            "spec-mismatch",
            "verified workspace spec_sha256 disagrees with built spec",
        )

    bundle_body: Dict[str, Any] = {
        "format": BUNDLE_FORMAT,
        "workspace_format": verified_manifest["format"],
        "workspace_root": str(root),
        "spec_sha256": verified_spec["spec_sha256"],
        "manifest_sha256": verified_manifest["manifest_sha256"],
        "data_identity": verified_spec["data_identity"],
        "budget_updates": verified_spec["budget_updates"],
        "parent": copy.deepcopy(verified_spec["parent"]),
        "control": {
            "run_id": verified_spec["control"]["run_id"],
            "folder_id": verified_spec["control"]["folder_id"],
            "stage_plan_path": "control/stage-plan.json",
        },
        "treatment": {
            "run_id": verified_spec["treatment"]["run_id"],
            "folder_id": verified_spec["treatment"]["folder_id"],
            "stage_plan_path": "treatment/stage-plan.json",
        },
        "files": copy.deepcopy(verified_manifest["files"]),
        "verified": True,
        "quality_passed": False,
    }
    bundle: Dict[str, Any] = {
        **bundle_body,
        "bundle_sha256": _sha256_bytes(_canonical_json_bytes(bundle_body)),
    }

    if receipt_out is not None:
        _write_exclusive_json(receipt_out, bundle, exists_code="file-exists")

    return bundle


def audit_ablation_outcome(
    workspace_root: Union[str, Path],
    *,
    control_eval_report: Dict[str, Any],
    control_validation_receipt: Dict[str, Any],
    treatment_eval_report: Dict[str, Any],
    treatment_validation_receipt: Dict[str, Any],
    control_predictions: Optional[Dict[str, Any]] = None,
    treatment_predictions: Optional[Dict[str, Any]] = None,
    policy: Optional[Dict[str, Any]] = None,
    short_han_threshold: int = 120,
    require_explicit_data_identity: bool = False,
    output_verdict_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Verify workspace integrity, arm identities, and compute deterministic audit verdict.

    ``quality_passed`` is unconditionally ``False``; promotion gate decisions
    live under ``gate["promote"]``.
    """
    root = Path(workspace_root)
    out_path = Path(output_verdict_path) if output_verdict_path is not None else None
    if out_path is not None:
        _check_exclusive_output_path(out_path, root, exists_code="output-exists")

    _require_dict(control_eval_report, "control_eval_report")
    _require_dict(control_validation_receipt, "control_validation_receipt")
    _require_dict(treatment_eval_report, "treatment_eval_report")
    _require_dict(treatment_validation_receipt, "treatment_validation_receipt")
    if control_predictions is not None:
        _require_dict(control_predictions, "control_predictions")
    if treatment_predictions is not None:
        _require_dict(treatment_predictions, "treatment_predictions")
    if (control_predictions is None) != (treatment_predictions is None):
        raise AblationOrchestratorError(
            "paired-predictions-required",
            "both control_predictions and treatment_predictions must be provided together or omitted",
        )
    if policy is not None:
        _require_dict(policy, "policy")
    if type(require_explicit_data_identity) is not bool:
        raise AblationOrchestratorError(
            "invalid-arg",
            "require_explicit_data_identity must be a bool",
        )

    # 1. Verify workspace integrity (manifest, file SHA-256s, spec, arm isolation).
    try:
        manifest = verify_ablation_workspace(root)
    except AblationRunnerError as exc:
        raise AblationOrchestratorError(exc.code, exc.message) from exc
    except Exception as exc:
        raise AblationOrchestratorError(
            "invalid-workspace",
            f"failed to verify workspace at {root}: {exc}",
        ) from exc

    spec = _load_json_object(root / "ablation-spec.json", "ablation-spec.json")
    try:
        verified_spec = verify_ablation_spec(spec)
    except AblationSpecError as exc:
        raise AblationOrchestratorError(
            "invalid-spec",
            str(exc),
            details={"errors": exc.errors},
        ) from exc

    expected_data_identity = verified_spec["data_identity"]
    parent_spec = verified_spec["parent"]
    parent_sha = parent_spec["sha256"]
    parent_fp = parent_spec["fingerprint"]

    # 2. Verify materialized arm stage plans share workspace data_identity & parent.
    for arm in ARMS:
        arm_plan = _load_json_object(
            root / arm / "stage-plan.json",
            f"{arm}/stage-plan.json",
        )
        if arm_plan.get("data_identity") != expected_data_identity:
            raise AblationOrchestratorError(
                "data-identity-mismatch",
                f"{arm}/stage-plan.json data_identity {arm_plan.get('data_identity')!r} "
                f"!= spec data_identity {expected_data_identity!r}",
            )
        arm_parent = arm_plan.get("parent")
        if (
            not isinstance(arm_parent, dict)
            or arm_parent.get("sha256") != parent_sha
            or arm_parent.get("fingerprint") != parent_fp
        ):
            raise AblationOrchestratorError(
                "parent-mismatch",
                f"{arm}/stage-plan.json parent identity disagrees with ablation-spec.json",
            )

    # 3. Validate each arm's internal artifact identity (report/receipt/predictions).
    try:
        ctrl_metrics = extract_arm_metrics(
            control_eval_report,
            control_validation_receipt,
            predictions=control_predictions,
            short_han_threshold=short_han_threshold,
        )
        treat_metrics = extract_arm_metrics(
            treatment_eval_report,
            treatment_validation_receipt,
            predictions=treatment_predictions,
            short_han_threshold=short_han_threshold,
        )
    except BridgeError as exc:
        raise AblationOrchestratorError(
            exc.code,
            str(exc),
            details=exc.details,
        ) from exc

    # 4. Enforce arm checkpoints differ from parent checkpoint AND from each other.
    for arm_name, metrics in (("control", ctrl_metrics), ("treatment", treat_metrics)):
        if metrics["checkpoint_sha256"] == parent_sha:
            raise AblationOrchestratorError(
                "parent-arm-collision",
                f"{arm_name} checkpoint_sha256 matches parent checkpoint sha256",
            )
        if metrics["fingerprint"] == parent_fp:
            raise AblationOrchestratorError(
                "parent-arm-collision",
                f"{arm_name} fingerprint matches parent checkpoint fingerprint",
            )

    if ctrl_metrics["checkpoint_sha256"] == treat_metrics["checkpoint_sha256"]:
        raise AblationOrchestratorError(
            "arm-identity-collision",
            "control and treatment checkpoint_sha256 must differ",
        )
    if ctrl_metrics["fingerprint"] == treat_metrics["fingerprint"]:
        raise AblationOrchestratorError(
            "arm-identity-collision",
            "control and treatment fingerprint must differ",
        )

    # 5. Enforce shared data_identity and optional run_id alignment across arm artifacts.
    _check_arm_data_identities(
        expected_data_identity=expected_data_identity,
        control_eval_report=control_eval_report,
        control_validation_receipt=control_validation_receipt,
        treatment_eval_report=treatment_eval_report,
        treatment_validation_receipt=treatment_validation_receipt,
        require_explicit=require_explicit_data_identity,
    )
    _check_optional_arm_run_ids(
        verified_spec=verified_spec,
        arm="control",
        eval_report=control_eval_report,
        validation_receipt=control_validation_receipt,
    )
    _check_optional_arm_run_ids(
        verified_spec=verified_spec,
        arm="treatment",
        eval_report=treatment_eval_report,
        validation_receipt=treatment_validation_receipt,
    )

    # 6. Delegate paired scoring and promotion gating to scripts/classical_eval/ablation_bridge.py.
    try:
        bridge_verdict = build_ablation_verdict(
            spec=verified_spec,
            control_report=control_eval_report,
            control_validation=control_validation_receipt,
            treatment_report=treatment_eval_report,
            treatment_validation=treatment_validation_receipt,
            control_predictions=control_predictions,
            treatment_predictions=treatment_predictions,
            policy=policy,
            short_han_threshold=short_han_threshold,
        )
    except BridgeError as exc:
        raise AblationOrchestratorError(
            exc.code,
            str(exc),
            details=exc.details,
        ) from exc

    audit_body: Dict[str, Any] = {
        "format": AUDIT_VERDICT_FORMAT,
        "bridge_format": bridge_verdict["format"],
        "quality_passed": False,
        "spec_sha256": verified_spec["spec_sha256"],
        "workspace_manifest_sha256": manifest["manifest_sha256"],
        "bridge_verdict_sha256": bridge_verdict["verdict_sha256"],
        "data_identity": expected_data_identity,
        "parent": copy.deepcopy(parent_spec),
        "arms": {
            "control": copy.deepcopy(verified_spec["control"]),
            "treatment": copy.deepcopy(verified_spec["treatment"]),
        },
        "split": bridge_verdict["split"],
        "input_sha256": bridge_verdict["input_sha256"],
        "control": bridge_verdict["control"],
        "treatment": bridge_verdict["treatment"],
        "gate": bridge_verdict["gate"],
    }
    if "paired_continuations" in bridge_verdict:
        audit_body["paired_continuations"] = bridge_verdict["paired_continuations"]

    audit_verdict: Dict[str, Any] = {
        **audit_body,
        "verdict_sha256": _sha256_bytes(_canonical_json_bytes(audit_body)),
    }

    if out_path is not None:
        _write_exclusive_json(out_path, audit_verdict, exists_code="output-exists")

    return audit_verdict

