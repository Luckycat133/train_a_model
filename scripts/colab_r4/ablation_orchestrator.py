"""Pure-stdlib end-to-end T4 controlled ablation lifecycle orchestrator.

Ties together:
- ``scripts/colab_r4/ablation_plan.py`` (spec construction and verification)
- ``scripts/colab_r4/ablation_runner.py`` (isolated workspace materialization and verification)
- ``scripts/classical_eval/ablation_bridge.py`` (paired outcome verdict and promotion gate)

Provides two deterministic offline entry points:
1. ``plan_and_prepare_ablation(...)`` -> ``t4-ablation-bundle-v1`` receipt
2. ``audit_ablation_outcome(...)`` -> ``t4-ablation-audit-v1`` verdict

No PyTorch, NumPy, GPU, or cloud access.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.classical_eval.ablation_bridge import (  # noqa: E402
    BridgeError,
    build_ablation_verdict,
    extract_arm_metrics,
)
from scripts.colab_r4.ablation_plan import (  # noqa: E402
    AblationSpecError,
    build_ablation_spec,
    verify_ablation_spec,
)
from scripts.colab_r4.ablation_runner import (  # noqa: E402
    ARMS,
    VALID_DEVICES,
    AblationRunnerError,
    prepare_ablation_workspace,
    verify_ablation_workspace,
)

BUNDLE_FORMAT = "t4-ablation-bundle-v1"
AUDIT_VERDICT_FORMAT = "t4-ablation-audit-v1"

_RESERVED_WORKSPACE_PATHS = (
    "ablation-spec.json",
    "control/stage-plan.json",
    "treatment/stage-plan.json",
    "commands.json",
    "manifest.json",
    "control/out",
    "control/upload-journal",
    "treatment/out",
    "treatment/upload-journal",
)

_SPEC_PARAM_KEYS = frozenset(
    {
        "file_id",
        "sha256",
        "fingerprint",
        "updates",
        "tokens",
        "source_run_id",
        "source_folder_id",
        "control_run_id",
        "control_folder_id",
        "treatment_run_id",
        "treatment_folder_id",
        "budget_updates",
        "han_local",
        "unlikelihood_weight",
        "epoch_window_shifts",
        "allow_extra_window",
        "data_identity",
        "eval_seed",
        "eval_batches",
        "eval_every",
    }
)


class AblationOrchestratorError(ValueError):
    """Structured error raised when ablation orchestration fails."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.code = code
        self.message = message
        self.details = details or {}
        super().__init__(f"{code}: {message}")


def _canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_exclusive_output_path(
    out_path: Path,
    workspace_root: Path,
    *,
    exists_code: str,
) -> None:
    if out_path.exists():
        raise AblationOrchestratorError(
            exists_code,
            f"refusing to overwrite existing file: {out_path}",
        )
    resolved_out = out_path.resolve()
    for rel in _RESERVED_WORKSPACE_PATHS:
        if resolved_out == (workspace_root / rel).resolve():
            raise AblationOrchestratorError(
                "reserved-path",
                f"output path collides with reserved workspace path: {rel}",
            )


def _write_exclusive_json(path: Path, payload: Any, *, exists_code: str) -> None:
    if path.exists():
        raise AblationOrchestratorError(
            exists_code,
            f"refusing to overwrite existing file: {path}",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        indent=2,
    )
    path.write_text(rendered + "\n", encoding="utf-8")


def _load_json_object(path: Path, label: str) -> Dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception as exc:
        raise AblationOrchestratorError(
            "invalid-json",
            f"failed to read {label} from {path}: {exc}",
        ) from exc
    if not isinstance(data, dict):
        raise AblationOrchestratorError(
            "invalid-json",
            f"{label} at {path} must be a JSON object",
        )
    return data


def _require_dict(value: Any, label: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise AblationOrchestratorError(
            "invalid-artifact",
            f"{label} must be a JSON object",
        )
    return value


def _extract_optional_data_identity(
    artifact: Dict[str, Any],
    *,
    label: str,
    check_nested_receipt: bool = False,
) -> Tuple[bool, Optional[str]]:
    found_values: List[Tuple[str, Any]] = []
    if "data_identity" in artifact:
        found_values.append((f"{label}.data_identity", artifact["data_identity"]))
    if check_nested_receipt and isinstance(artifact.get("receipt"), dict):
        receipt = artifact["receipt"]
        if "data_identity" in receipt:
            found_values.append((f"{label}.receipt.data_identity", receipt["data_identity"]))

    if not found_values:
        return False, None

    canonical: Optional[str] = None
    for field_name, val in found_values:
        if not isinstance(val, str) or not val.strip():
            raise AblationOrchestratorError(
                "data-identity-mismatch",
                f"{field_name} must be a non-empty string when present",
            )
        if canonical is None:
            canonical = val
        elif val != canonical:
            raise AblationOrchestratorError(
                "data-identity-mismatch",
                f"{label} has conflicting data_identity values: {canonical!r} vs {val!r}",
            )
    return True, canonical


def _check_arm_data_identities(
    *,
    expected_data_identity: str,
    control_eval_report: Dict[str, Any],
    control_validation_receipt: Dict[str, Any],
    treatment_eval_report: Dict[str, Any],
    treatment_validation_receipt: Dict[str, Any],
    require_explicit: bool,
) -> None:
    ctrl_rep_has, ctrl_rep_id = _extract_optional_data_identity(
        control_eval_report, label="control_eval_report"
    )
    treat_rep_has, treat_rep_id = _extract_optional_data_identity(
        treatment_eval_report, label="treatment_eval_report"
    )
    ctrl_val_has, ctrl_val_id = _extract_optional_data_identity(
        control_validation_receipt,
        label="control_validation_receipt",
        check_nested_receipt=True,
    )
    treat_val_has, treat_val_id = _extract_optional_data_identity(
        treatment_validation_receipt,
        label="treatment_validation_receipt",
        check_nested_receipt=True,
    )

    if ctrl_rep_has != treat_rep_has:
        raise AblationOrchestratorError(
            "data-identity-mismatch",
            "control_eval_report and treatment_eval_report must both include or both omit data_identity",
        )
    if ctrl_val_has != treat_val_has:
        raise AblationOrchestratorError(
            "data-identity-mismatch",
            "control_validation_receipt and treatment_validation_receipt must both include or both omit data_identity",
        )

    if require_explicit and not (ctrl_rep_has and treat_rep_has and ctrl_val_has and treat_val_has):
        raise AblationOrchestratorError(
            "data-identity-mismatch",
            "all arm reports and validation receipts must explicitly carry data_identity",
        )

    for label, present, val in (
        ("control_eval_report", ctrl_rep_has, ctrl_rep_id),
        ("treatment_eval_report", treat_rep_has, treat_rep_id),
        ("control_validation_receipt", ctrl_val_has, ctrl_val_id),
        ("treatment_validation_receipt", treat_val_has, treat_val_id),
    ):
        if present and val != expected_data_identity:
            raise AblationOrchestratorError(
                "data-identity-mismatch",
                f"{label} data_identity {val!r} != workspace spec data_identity {expected_data_identity!r}",
            )

    # Also verify validation split file digests match across arms when present.
    ctrl_splits = control_validation_receipt.get("splits")
    treat_splits = treatment_validation_receipt.get("splits")
    if isinstance(ctrl_splits, dict) and isinstance(treat_splits, dict):
        for split_name in ("old", "new"):
            c_split = ctrl_splits.get(split_name)
            t_split = treat_splits.get(split_name)
            if not (isinstance(c_split, dict) and isinstance(t_split, dict)):
                continue
            c_has = "sha256" in c_split
            t_has = "sha256" in t_split
            if c_has != t_has:
                raise AblationOrchestratorError(
                    "data-identity-mismatch",
                    f"validation splits.{split_name}.sha256 must be present on both arms or neither",
                )
            if c_has:
                c_sha = c_split["sha256"]
                t_sha = t_split["sha256"]
                if not isinstance(c_sha, str) or not c_sha.strip() or c_sha != t_sha:
                    raise AblationOrchestratorError(
                        "data-identity-mismatch",
                        f"validation splits.{split_name}.sha256 mismatch: {c_sha!r} != {t_sha!r}",
                    )


def _check_optional_arm_run_ids(
    *,
    verified_spec: Dict[str, Any],
    arm: str,
    eval_report: Dict[str, Any],
    validation_receipt: Dict[str, Any],
) -> None:
    expected_run_id = verified_spec[arm]["run_id"]
    candidates: List[Tuple[str, Any]] = []
    if "run_id" in eval_report:
        candidates.append((f"{arm}_eval_report.run_id", eval_report["run_id"]))
    receipt = validation_receipt.get("receipt")
    if isinstance(receipt, dict) and "run_id" in receipt:
        candidates.append((f"{arm}_validation_receipt.receipt.run_id", receipt["run_id"]))
    if "run_id" in validation_receipt:
        candidates.append((f"{arm}_validation_receipt.run_id", validation_receipt["run_id"]))

    for field_name, val in candidates:
        if val != expected_run_id:
            raise AblationOrchestratorError(
                "arm-run-id-mismatch",
                f"{field_name} {val!r} != expected {arm} run_id {expected_run_id!r}",
            )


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


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Orchestrate T4 controlled ablation bundle preparation and outcome audit (pure stdlib).",
        allow_abbrev=False,
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--prepare-bundle",
        action="store_true",
        help="build+verify spec, prepare+verify workspace, and emit t4-ablation-bundle-v1",
    )
    mode.add_argument(
        "--audit-outcome",
        action="store_true",
        help="verify workspace and audit paired control/treatment outcomes",
    )

    # Shared arguments.
    p.add_argument("--workspace-root", required=True, help="target ablation workspace directory")
    p.add_argument(
        "--out",
        default=None,
        help="optional output JSON path (bundle receipt or audit verdict; refuses overwrite)",
    )

    # --prepare-bundle spec arguments (either --spec-params JSON or individual flags).
    p.add_argument(
        "--spec-params",
        default=None,
        help="JSON file with build_ablation_spec keyword arguments (--prepare-bundle)",
    )
    p.add_argument("--file-id", default=None, help="parent checkpoint file_id")
    p.add_argument("--sha256", default=None, help="parent checkpoint lowercase SHA-256")
    p.add_argument("--fingerprint", default=None, help="parent checkpoint hex fingerprint")
    p.add_argument("--parent-updates", type=int, default=None, help="parent checkpoint updates")
    p.add_argument("--parent-tokens", type=int, default=None, help="parent checkpoint tokens")
    p.add_argument("--source-run-id", default=None, help="parent source training run_id")
    p.add_argument("--source-folder-id", default=None, help="parent source training folder_id")
    p.add_argument("--control-run-id", default=None, help="control arm run_id")
    p.add_argument("--control-folder-id", default=None, help="control arm folder_id")
    p.add_argument("--treatment-run-id", default=None, help="treatment arm run_id")
    p.add_argument("--treatment-folder-id", default=None, help="treatment arm folder_id")
    p.add_argument("--budget-updates", type=int, default=None, help="trial budget updates")
    p.add_argument("--han-local", action="store_true", help="enable han_local repetition unlikelihood")
    p.add_argument(
        "--unlikelihood-weight",
        type=float,
        default=0.0,
        help="repetition unlikelihood weight (>= 0)",
    )
    p.add_argument(
        "--epoch-window-shifts",
        nargs="*",
        type=int,
        default=None,
        help="per-epoch window shifts (non-negative ints)",
    )
    p.add_argument("--allow-extra-window", action="store_true", help="allow an extra edge window")
    p.add_argument("--data-identity", default=None, help="shared data identity string")
    p.add_argument("--eval-seed", type=int, default=8675309, help="evaluation seed")
    p.add_argument("--eval-batches", type=int, default=8, help="evaluation batches")
    p.add_argument("--eval-every", type=int, default=500, help="evaluation every N updates")

    # --prepare-bundle workspace arguments.
    p.add_argument("--base-plan", default=None, help="path to base stage-plan.json (--prepare-bundle)")
    p.add_argument("--python-bin", default="/usr/bin/python3")
    p.add_argument("--script-path", default="scripts/continue_classical.py")
    p.add_argument("--packed-dir", default=None, help="packed dataset directory (--prepare-bundle)")
    p.add_argument(
        "--parent-checkpoint-path",
        default=None,
        help="parent checkpoint path (--prepare-bundle)",
    )
    p.add_argument("--device", default="cuda", choices=VALID_DEVICES)
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--save-seconds", type=int, default=180)
    p.add_argument("--generation-tokens", type=int, default=120)
    p.add_argument("--revision", default=None)
    p.add_argument("--allow-full-stage", action="store_true")

    # --audit-outcome arguments.
    p.add_argument("--control-report", default=None, help="control eval report JSON (--audit-outcome)")
    p.add_argument(
        "--control-validation",
        default=None,
        help="control validation receipt JSON (--audit-outcome)",
    )
    p.add_argument(
        "--treatment-report",
        default=None,
        help="treatment eval report JSON (--audit-outcome)",
    )
    p.add_argument(
        "--treatment-validation",
        default=None,
        help="treatment validation receipt JSON (--audit-outcome)",
    )
    p.add_argument("--control-predictions", default=None, help="optional control predictions JSON")
    p.add_argument("--treatment-predictions", default=None, help="optional treatment predictions JSON")
    p.add_argument("--policy", default=None, help="optional gate policy JSON")
    p.add_argument("--short-han-threshold", type=int, default=120)
    p.add_argument(
        "--require-explicit-data-identity",
        action="store_true",
        help="require every arm report and validation receipt to include data_identity",
    )
    return p


def _collect_spec_kwargs(args: argparse.Namespace) -> Dict[str, Any]:
    if args.spec_params is not None:
        raw = _load_json_object(Path(args.spec_params), "spec_params")
        unknown = sorted(set(raw.keys()) - _SPEC_PARAM_KEYS)
        if unknown:
            raise AblationOrchestratorError(
                "invalid-spec-params",
                f"unknown keys in spec_params: {', '.join(unknown)}",
            )
        required_keys = (
            "file_id",
            "sha256",
            "fingerprint",
            "updates",
            "tokens",
            "source_run_id",
            "source_folder_id",
            "control_run_id",
            "control_folder_id",
            "treatment_run_id",
            "treatment_folder_id",
            "budget_updates",
            "data_identity",
        )
        missing = [k for k in required_keys if k not in raw]
        if missing:
            raise AblationOrchestratorError(
                "missing-arg",
                f"spec_params missing required keys: {', '.join(missing)}",
            )
        return raw

    required_flags = (
        ("--file-id", args.file_id),
        ("--sha256", args.sha256),
        ("--fingerprint", args.fingerprint),
        ("--parent-updates", args.parent_updates),
        ("--parent-tokens", args.parent_tokens),
        ("--source-run-id", args.source_run_id),
        ("--source-folder-id", args.source_folder_id),
        ("--control-run-id", args.control_run_id),
        ("--control-folder-id", args.control_folder_id),
        ("--treatment-run-id", args.treatment_run_id),
        ("--treatment-folder-id", args.treatment_folder_id),
        ("--budget-updates", args.budget_updates),
        ("--data-identity", args.data_identity),
    )
    for flag, val in required_flags:
        if val is None or val == "":
            raise AblationOrchestratorError(
                "missing-arg",
                f"{flag} is required with --prepare-bundle (or provide --spec-params)",
            )

    return {
        "file_id": args.file_id,
        "sha256": args.sha256,
        "fingerprint": args.fingerprint,
        "updates": args.parent_updates,
        "tokens": args.parent_tokens,
        "source_run_id": args.source_run_id,
        "source_folder_id": args.source_folder_id,
        "control_run_id": args.control_run_id,
        "control_folder_id": args.control_folder_id,
        "treatment_run_id": args.treatment_run_id,
        "treatment_folder_id": args.treatment_folder_id,
        "budget_updates": args.budget_updates,
        "han_local": args.han_local,
        "unlikelihood_weight": args.unlikelihood_weight,
        "epoch_window_shifts": list(args.epoch_window_shifts)
        if args.epoch_window_shifts is not None
        else None,
        "allow_extra_window": args.allow_extra_window,
        "data_identity": args.data_identity,
        "eval_seed": args.eval_seed,
        "eval_batches": args.eval_batches,
        "eval_every": args.eval_every,
    }


def _cmd_prepare_bundle(args: argparse.Namespace) -> int:
    for flag, val in (
        ("--base-plan", args.base_plan),
        ("--packed-dir", args.packed_dir),
        ("--parent-checkpoint-path", args.parent_checkpoint_path),
    ):
        if not val:
            raise AblationOrchestratorError(
                "missing-arg",
                f"{flag} is required with --prepare-bundle",
            )

    spec_kwargs = _collect_spec_kwargs(args)
    base_plan = _load_json_object(Path(args.base_plan), "base_plan")
    bundle = plan_and_prepare_ablation(
        **spec_kwargs,
        base_stage_plan=base_plan,
        workspace_root=args.workspace_root,
        packed_dir=args.packed_dir,
        parent_checkpoint_path=args.parent_checkpoint_path,
        python_bin=args.python_bin,
        script_path=args.script_path,
        device=args.device,
        save_every=args.save_every,
        save_seconds=args.save_seconds,
        generation_tokens=args.generation_tokens,
        revision=args.revision,
        allow_full_stage=args.allow_full_stage,
        bundle_receipt_path=args.out,
    )
    print(json.dumps(bundle, sort_keys=True, ensure_ascii=False, indent=2))
    return 0


def _cmd_audit_outcome(args: argparse.Namespace) -> int:
    for flag, val in (
        ("--control-report", args.control_report),
        ("--control-validation", args.control_validation),
        ("--treatment-report", args.treatment_report),
        ("--treatment-validation", args.treatment_validation),
    ):
        if not val:
            raise AblationOrchestratorError(
                "missing-arg",
                f"{flag} is required with --audit-outcome",
            )

    control_report = _load_json_object(Path(args.control_report), "control_report")
    control_validation = _load_json_object(Path(args.control_validation), "control_validation")
    treatment_report = _load_json_object(Path(args.treatment_report), "treatment_report")
    treatment_validation = _load_json_object(Path(args.treatment_validation), "treatment_validation")
    control_predictions = (
        _load_json_object(Path(args.control_predictions), "control_predictions")
        if args.control_predictions is not None
        else None
    )
    treatment_predictions = (
        _load_json_object(Path(args.treatment_predictions), "treatment_predictions")
        if args.treatment_predictions is not None
        else None
    )
    policy = (
        _load_json_object(Path(args.policy), "policy")
        if args.policy is not None
        else None
    )

    verdict = audit_ablation_outcome(
        args.workspace_root,
        control_eval_report=control_report,
        control_validation_receipt=control_validation,
        treatment_eval_report=treatment_report,
        treatment_validation_receipt=treatment_validation,
        control_predictions=control_predictions,
        treatment_predictions=treatment_predictions,
        policy=policy,
        short_han_threshold=args.short_han_threshold,
        require_explicit_data_identity=args.require_explicit_data_identity,
        output_verdict_path=args.out,
    )
    print(json.dumps(verdict, sort_keys=True, ensure_ascii=False, indent=2))
    return 0 if verdict["gate"]["promote"] else 1


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.prepare_bundle:
        return _cmd_prepare_bundle(args)
    if args.audit_outcome:
        return _cmd_audit_outcome(args)
    raise AblationOrchestratorError("invalid-mode", "no mode selected")


if __name__ == "__main__":
    sys.exit(main())
