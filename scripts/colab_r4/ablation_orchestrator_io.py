from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path: sys.path.insert(0, str(_REPO_ROOT))
BUNDLE_FORMAT = "t4-ablation-bundle-v1"
AUDIT_VERDICT_FORMAT = "t4-ablation-audit-v1"
_RESERVED_WORKSPACE_PATHS = ("ablation-spec.json","control/stage-plan.json","treatment/stage-plan.json","commands.json","manifest.json","control/out","control/upload-journal","treatment/out","treatment/upload-journal")
_SPEC_PARAM_KEYS = frozenset({"file_id","sha256","fingerprint","updates","tokens","source_run_id","source_folder_id","control_run_id","control_folder_id","treatment_run_id","treatment_folder_id","budget_updates","han_local","unlikelihood_weight","epoch_window_shifts","allow_extra_window","data_identity","eval_seed","eval_batches","eval_every"})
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

