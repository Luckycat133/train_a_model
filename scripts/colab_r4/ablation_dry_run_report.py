"""Pure-stdlib offline dry-run readiness and command-plan report generator.

Combines ``scripts/colab_r4/readiness_check.py``,
``scripts/colab_r4/ablation_orchestrator.py``, and
``scripts/colab_r4/ablation_runner.py`` to produce a tamper-evident
``t4-ablation-dry-run-report-v1`` JSON report and deterministic Markdown launch
checklist before any live Colab T4 execution.

Offline dry-run verification never runs PyTorch, NumPy, GPU, or cloud calls,
and always records ``quality_passed = False``.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import shlex
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.colab_r4.ablation_orchestrator import BUNDLE_FORMAT  # noqa: E402
from scripts.colab_r4.ablation_runner import (  # noqa: E402
    ARMS,
    WORKSPACE_FORMAT,
    AblationRunnerError,
    verify_ablation_workspace,
)
from scripts.colab_r4.readiness_check import (  # noqa: E402
    READINESS_REPORT_FORMAT,
    check_ablation_preflight,
    check_epoch_boundary_readiness,
)

DRY_RUN_REPORT_FORMAT = "t4-ablation-dry-run-report-v1"

ARM_DIFF_KEYS: Tuple[str, ...] = (
    "repetition_weight",
    "repetition_scope",
    "epoch_window_shifts",
    "allow_extra_window",
    "run_id",
)

_ALLOWED_ARM_PLAN_DIVERGENT_KEYS = frozenset(ARM_DIFF_KEYS) | {"ablation_arm"}

_RESERVED_WORKSPACE_PATHS: Tuple[str, ...] = (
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

_HEX64 = re.compile(r"[0-9a-f]{64}\Z")


class DryRunReportError(ValueError):
    """Structured error raised when dry-run report generation or verification fails."""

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


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64.fullmatch(value))


def _load_json_object(path: Path, label: str) -> Dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception as exc:
        raise DryRunReportError(
            "invalid-json",
            f"failed to read {label} from {path}: {exc}",
        ) from exc
    if not isinstance(data, dict):
        raise DryRunReportError(
            "invalid-json",
            f"{label} at {path} must be a JSON object",
        )
    return data


def _check_exclusive_output_path(out_path: Path, workspace_root: Path) -> None:
    if out_path.exists():
        raise DryRunReportError(
            "file-exists",
            f"refusing to overwrite existing file: {out_path}",
        )
    resolved_out = out_path.resolve()
    for rel in _RESERVED_WORKSPACE_PATHS:
        if resolved_out == (workspace_root / rel).resolve():
            raise DryRunReportError(
                "reserved-path",
                f"output path collides with reserved workspace path: {rel}",
            )


def _write_exclusive_text(path: Path, text: str) -> None:
    if path.exists():
        raise DryRunReportError(
            "file-exists",
            f"refusing to overwrite existing file: {path}",
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        fh.write(text)


def _strict_values_equal(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, list):
        return len(left) == len(right) and all(
            _strict_values_equal(a, b) for a, b in zip(left, right)
        )
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _strict_values_equal(left[k], right[k]) for k in left
        )
    return left == right


def _extract_arm_plan_diff(
    ctrl_plan: Dict[str, Any],
    treat_plan: Dict[str, Any],
) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    diff: Dict[str, Dict[str, Any]] = {}
    for key in ARM_DIFF_KEYS:
        ctrl_present = key in ctrl_plan
        treat_present = key in treat_plan
        ctrl_val = copy.deepcopy(ctrl_plan[key]) if ctrl_present else None
        treat_val = copy.deepcopy(treat_plan[key]) if treat_present else None
        changed = (ctrl_present != treat_present) or not _strict_values_equal(
            ctrl_val, treat_val
        )
        diff[key] = {
            "control": ctrl_val,
            "treatment": treat_val,
            "control_present": ctrl_present,
            "treatment_present": treat_present,
            "changed": changed,
        }

    unexpected_diffs: List[str] = []
    all_keys = sorted(set(ctrl_plan.keys()) | set(treat_plan.keys()))
    for key in all_keys:
        if key in _ALLOWED_ARM_PLAN_DIVERGENT_KEYS:
            continue
        if (key in ctrl_plan) != (key in treat_plan) or not _strict_values_equal(
            ctrl_plan.get(key), treat_plan.get(key)
        ):
            unexpected_diffs.append(key)

    return diff, unexpected_diffs


def _verify_optional_bundle_receipt(
    bundle_receipt: Any,
    *,
    expected_manifest_sha256: Optional[str],
    expected_spec_sha256: Optional[str],
) -> Tuple[Dict[str, Any], List[str]]:
    errors: List[str] = []
    bundle_sha: Optional[str] = None
    if not isinstance(bundle_receipt, dict):
        errors.append("bundle_receipt must be a JSON object")
    else:
        if bundle_receipt.get("format") != BUNDLE_FORMAT:
            errors.append(
                f"bundle_receipt format must be {BUNDLE_FORMAT!r}, got {bundle_receipt.get('format')!r}"
            )
        if bundle_receipt.get("quality_passed") is not False:
            errors.append("bundle_receipt quality_passed must be False")
        bundle_sha = bundle_receipt.get("bundle_sha256")
        if not _is_hex64(bundle_sha):
            errors.append("bundle_receipt bundle_sha256 must be lowercase 64-hex")
            bundle_sha = None
        else:
            body = {k: v for k, v in bundle_receipt.items() if k != "bundle_sha256"}
            try:
                expected_digest = _sha256_bytes(_canonical_json_bytes(body))
            except (TypeError, ValueError):
                errors.append("bundle_receipt contains non-canonical JSON values")
            else:
                if expected_digest != bundle_sha:
                    errors.append("bundle_receipt bundle_sha256 verification failed")
        if (
            expected_manifest_sha256 is not None
            and bundle_receipt.get("manifest_sha256") != expected_manifest_sha256
        ):
            errors.append("bundle_receipt manifest_sha256 disagrees with workspace manifest")
        if (
            expected_spec_sha256 is not None
            and bundle_receipt.get("spec_sha256") != expected_spec_sha256
        ):
            errors.append("bundle_receipt spec_sha256 disagrees with workspace spec")

    passed = len(errors) == 0
    summary: Dict[str, Any] = {
        "checked": True,
        "passed": passed,
        "bundle_sha256": bundle_sha,
        "detail": (
            "bundle receipt verified against workspace"
            if passed
            else "; ".join(errors)
        ),
    }
    return summary, errors


def build_ablation_dry_run_report(
    workspace_root: Union[str, Path],
    *,
    driver_status: Optional[Dict[str, Any]],
    latest_checkpoint: Optional[Dict[str, Any]],
    target_epoch_updates: int,
    source_run_id: str,
    source_folder_id: str,
    min_complete_updates: int = 1,
    bundle_receipt: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generate a deterministic, tamper-evident offline dry-run readiness report.

    Runs ``check_epoch_boundary_readiness`` and ``check_ablation_preflight``,
    verifies workspace integrity via ``verify_ablation_workspace``, extracts
    ``control`` vs ``treatment`` stage-plan diffs and arm commands, and returns
    a ``t4-ablation-dry-run-report-v1`` payload with ``quality_passed = False``
    and canonical ``report_sha256``.
    """
    epoch_readiness = check_epoch_boundary_readiness(
        driver_status,
        latest_checkpoint,
        target_epoch_updates=target_epoch_updates,
        min_complete_updates=min_complete_updates,
    )
    ablation_preflight = check_ablation_preflight(
        workspace_root,
        source_run_id=source_run_id,
        source_folder_id=source_folder_id,
        parent_checkpoint=latest_checkpoint,  # type: ignore[arg-type]
    )

    blocking_reasons: List[str] = []
    for reason in epoch_readiness["blocking_reasons"]:
        blocking_reasons.append(f"epoch_readiness: {reason}")
    for reason in ablation_preflight["blocking_reasons"]:
        blocking_reasons.append(f"ablation_preflight: {reason}")

    root = Path(workspace_root)
    workspace_verified = False
    manifest_sha256: Optional[str] = ablation_preflight.get("manifest_sha256")
    spec_sha256: Optional[str] = ablation_preflight.get("spec_sha256")
    data_identity: Optional[str] = None
    budget_updates: Optional[int] = None
    arm_plan_diff: Optional[Dict[str, Dict[str, Any]]] = None
    arm_commands: Optional[Dict[str, List[str]]] = None
    arm_metadata: Optional[Dict[str, Dict[str, Any]]] = None
    unexpected_plan_diffs: List[str] = []

    try:
        manifest = verify_ablation_workspace(root)
    except (AblationRunnerError, OSError, json.JSONDecodeError):
        workspace_verified = False
    else:
        workspace_verified = True
        manifest_sha256 = manifest.get("manifest_sha256")
        spec_sha256 = manifest.get("spec_sha256")
        try:
            spec = _load_json_object(root / "ablation-spec.json", "ablation-spec.json")
            ctrl_plan = _load_json_object(
                root / "control" / "stage-plan.json", "control/stage-plan.json"
            )
            treat_plan = _load_json_object(
                root / "treatment" / "stage-plan.json", "treatment/stage-plan.json"
            )
            commands = _load_json_object(root / "commands.json", "commands.json")
        except DryRunReportError as exc:
            workspace_verified = False
            blocking_reasons.append(f"workspace_read: {exc.message}")
        else:
            data_identity = spec.get("data_identity")
            budget_updates = spec.get("budget_updates")
            arm_plan_diff, unexpected_plan_diffs = _extract_arm_plan_diff(
                ctrl_plan, treat_plan
            )
            if unexpected_plan_diffs:
                blocking_reasons.append(
                    "stage_plan_parity: unexpected non-treatment keys differ between control and treatment: "
                    + ", ".join(unexpected_plan_diffs)
                )
            extracted_commands: Dict[str, List[str]] = {}
            extracted_meta: Dict[str, Dict[str, Any]] = {}
            for arm in ARMS:
                cmd = commands.get(arm)
                if not isinstance(cmd, list) or not all(
                    isinstance(token, str) and bool(token) for token in cmd
                ):
                    blocking_reasons.append(
                        f"arm_commands: invalid or empty command list for {arm}"
                    )
                else:
                    extracted_commands[arm] = list(cmd)
                spec_arm = spec.get(arm) if isinstance(spec.get(arm), dict) else {}
                extracted_meta[arm] = {
                    "run_id": spec_arm.get("run_id"),
                    "folder_id": spec_arm.get("folder_id"),
                }
            if len(extracted_commands) == len(ARMS):
                arm_commands = extracted_commands
            arm_metadata = extracted_meta

    bundle_check: Optional[Dict[str, Any]] = None
    if bundle_receipt is not None:
        bundle_check, bundle_errors = _verify_optional_bundle_receipt(
            bundle_receipt,
            expected_manifest_sha256=manifest_sha256,
            expected_spec_sha256=spec_sha256,
        )
        for err in bundle_errors:
            blocking_reasons.append(f"bundle_receipt: {err}")

    ready = (
        epoch_readiness["ready"] is True
        and ablation_preflight["ready"] is True
        and workspace_verified
        and arm_plan_diff is not None
        and arm_commands is not None
        and len(blocking_reasons) == 0
    )

    report_body: Dict[str, Any] = {
        "format": DRY_RUN_REPORT_FORMAT,
        "offline_dry_run": True,
        "ready": ready,
        "quality_passed": False,
        "blocking_reasons": blocking_reasons,
        "source": {
            "source_run_id": source_run_id,
            "source_folder_id": source_folder_id,
            "target_epoch_updates": target_epoch_updates,
            "min_complete_updates": min_complete_updates,
        },
        "workspace": {
            "verified": workspace_verified,
            "workspace_format": WORKSPACE_FORMAT if workspace_verified else None,
            "manifest_sha256": manifest_sha256,
            "spec_sha256": spec_sha256,
            "data_identity": data_identity,
            "budget_updates": budget_updates,
            "arms": arm_metadata,
        },
        "epoch_readiness": copy.deepcopy(epoch_readiness),
        "ablation_preflight": copy.deepcopy(ablation_preflight),
        "bundle_check": bundle_check,
        "arm_plan_diff": arm_plan_diff,
        "unexpected_plan_diffs": unexpected_plan_diffs,
        "arm_commands": arm_commands,
    }
    report_sha256 = _sha256_bytes(_canonical_json_bytes(report_body))
    return {**report_body, "report_sha256": report_sha256}


def verify_dry_run_report(report: Dict[str, Any]) -> Dict[str, Any]:
    """Verify canonical ``report_sha256`` and schema invariants of a dry-run report.

    Raises :class:`DryRunReportError` on any tampering or schema violation.
    """
    if not isinstance(report, dict):
        raise DryRunReportError("invalid-report", "report must be a JSON object")

    if report.get("format") != DRY_RUN_REPORT_FORMAT:
        raise DryRunReportError(
            "invalid-format",
            f"report format must be {DRY_RUN_REPORT_FORMAT!r}, got {report.get('format')!r}",
        )

    if report.get("offline_dry_run") is not True:
        raise DryRunReportError(
            "invalid-report",
            "report offline_dry_run must be True",
        )

    if report.get("quality_passed") is not False:
        raise DryRunReportError(
            "quality-flag-violation",
            "offline dry-run report must always keep quality_passed=False",
        )

    ready = report.get("ready")
    if type(ready) is not bool:
        raise DryRunReportError("invalid-report", "report ready must be a boolean")

    blocking_reasons = report.get("blocking_reasons")
    if not isinstance(blocking_reasons, list) or not all(
        isinstance(item, str) and bool(item.strip()) for item in blocking_reasons
    ):
        raise DryRunReportError(
            "invalid-report",
            "report blocking_reasons must be a list of non-empty strings",
        )

    source = report.get("source")
    if not isinstance(source, dict):
        raise DryRunReportError("invalid-report", "report source must be an object")
    if type(source.get("target_epoch_updates")) is not int or source["target_epoch_updates"] < 1:
        raise DryRunReportError(
            "invalid-report",
            "report source.target_epoch_updates must be an int >= 1",
        )
    if type(source.get("min_complete_updates")) is not int or source["min_complete_updates"] < 1:
        raise DryRunReportError(
            "invalid-report",
            "report source.min_complete_updates must be an int >= 1",
        )

    workspace = report.get("workspace")
    if not isinstance(workspace, dict) or type(workspace.get("verified")) is not bool:
        raise DryRunReportError(
            "invalid-report",
            "report workspace must be an object with boolean verified",
        )

    epoch_readiness = report.get("epoch_readiness")
    if (
        not isinstance(epoch_readiness, dict)
        or epoch_readiness.get("format") != READINESS_REPORT_FORMAT
        or epoch_readiness.get("mode") != "epoch_boundary"
        or type(epoch_readiness.get("ready")) is not bool
        or not isinstance(epoch_readiness.get("checks"), list)
        or not isinstance(epoch_readiness.get("blocking_reasons"), list)
    ):
        raise DryRunReportError(
            "invalid-report",
            "report epoch_readiness must be a valid epoch_boundary t4-readiness-report-v1",
        )

    ablation_preflight = report.get("ablation_preflight")
    if (
        not isinstance(ablation_preflight, dict)
        or ablation_preflight.get("format") != READINESS_REPORT_FORMAT
        or ablation_preflight.get("mode") != "ablation_preflight"
        or type(ablation_preflight.get("ready")) is not bool
        or not isinstance(ablation_preflight.get("checks"), list)
        or not isinstance(ablation_preflight.get("blocking_reasons"), list)
    ):
        raise DryRunReportError(
            "invalid-report",
            "report ablation_preflight must be a valid ablation_preflight t4-readiness-report-v1",
        )

    bundle_check = report.get("bundle_check")
    if bundle_check is not None:
        if (
            not isinstance(bundle_check, dict)
            or bundle_check.get("checked") is not True
            or type(bundle_check.get("passed")) is not bool
        ):
            raise DryRunReportError(
                "invalid-report",
                "report bundle_check must be null or a valid check object",
            )

    unexpected_diffs = report.get("unexpected_plan_diffs")
    if not isinstance(unexpected_diffs, list) or not all(
        isinstance(k, str) and bool(k) for k in unexpected_diffs
    ):
        raise DryRunReportError(
            "invalid-report",
            "report unexpected_plan_diffs must be a list of strings",
        )

    arm_plan_diff = report.get("arm_plan_diff")
    if arm_plan_diff is not None:
        if not isinstance(arm_plan_diff, dict):
            raise DryRunReportError("invalid-report", "arm_plan_diff must be null or an object")
        for key in ARM_DIFF_KEYS:
            entry = arm_plan_diff.get(key)
            if (
                not isinstance(entry, dict)
                or type(entry.get("changed")) is not bool
                or type(entry.get("control_present")) is not bool
                or type(entry.get("treatment_present")) is not bool
                or "control" not in entry
                or "treatment" not in entry
            ):
                raise DryRunReportError(
                    "invalid-report",
                    f"arm_plan_diff missing or malformed entry for {key!r}",
                )

    arm_commands = report.get("arm_commands")
    if arm_commands is not None:
        if not isinstance(arm_commands, dict):
            raise DryRunReportError("invalid-report", "arm_commands must be null or an object")
        for arm in ARMS:
            cmd = arm_commands.get(arm)
            if not isinstance(cmd, list) or not cmd or not all(
                isinstance(token, str) and bool(token) for token in cmd
            ):
                raise DryRunReportError(
                    "invalid-report",
                    f"arm_commands[{arm!r}] must be a non-empty list of strings",
                )

    # Cross-field readiness consistency checks.
    if ready:
        if blocking_reasons:
            raise DryRunReportError(
                "inconsistent-readiness",
                "ready=True is inconsistent with non-empty blocking_reasons",
            )
        if not (
            epoch_readiness["ready"]
            and ablation_preflight["ready"]
            and workspace["verified"]
            and arm_plan_diff is not None
            and arm_commands is not None
            and not unexpected_diffs
        ):
            raise DryRunReportError(
                "inconsistent-readiness",
                "ready=True requires passing epoch_readiness, ablation_preflight, workspace, arm_plan_diff, and arm_commands",
            )
        if bundle_check is not None and not bundle_check["passed"]:
            raise DryRunReportError(
                "inconsistent-readiness",
                "ready=True is inconsistent with failed bundle_check",
            )
    else:
        if not blocking_reasons:
            raise DryRunReportError(
                "inconsistent-readiness",
                "ready=False must record at least one blocking reason",
            )

    # Canonical SHA-256 verification.
    recorded_sha = report.get("report_sha256")
    if not _is_hex64(recorded_sha):
        raise DryRunReportError(
            "digest-mismatch",
            "report_sha256 must be lowercase 64-hex",
        )
    report_body = {k: v for k, v in report.items() if k != "report_sha256"}
    try:
        computed_sha = _sha256_bytes(_canonical_json_bytes(report_body))
    except (TypeError, ValueError) as exc:
        raise DryRunReportError(
            "invalid-report",
            f"report contains non-canonical JSON values: {exc}",
        ) from exc
    if computed_sha != recorded_sha:
        raise DryRunReportError(
            "digest-mismatch",
            f"report_sha256 mismatch: recorded {recorded_sha}, computed {computed_sha}",
        )

    return report


def _format_cell(present: bool, value: Any) -> str:
    if not present:
        return "`(absent)`"
    rendered = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return f"`{rendered}`"


def render_dry_run_markdown(report: Dict[str, Any]) -> str:
    """Render a deterministic concise Markdown launch checklist from a verified report."""
    verified = verify_dry_run_report(report)
    epoch = verified["epoch_readiness"]
    preflight = verified["ablation_preflight"]
    ws = verified["workspace"]
    src = verified["source"]

    status_label = "READY FOR T4 LAUNCH" if verified["ready"] else "BLOCKED (NOT READY)"
    updates_str = str(epoch["updates"]) if epoch.get("updates") is not None else "n/a"
    target_str = str(epoch.get("target_epoch_updates", src["target_epoch_updates"]))
    remaining_str = str(epoch.get("remaining_updates", "n/a"))
    progress_val = epoch.get("progress_ratio", 0.0)
    progress_pct = f"{progress_val * 100.0:.2f}%" if isinstance(progress_val, (int, float)) else "n/a"

    lines: List[str] = [
        "# T4 Ablation Offline Dry-Run Launch Checklist",
        "",
        "> **Offline Dry-Run Only:** This checklist validates local readiness, workspace integrity, "
        "and launch commands offline. It does **not** execute live Colab T4 training or evaluate "
        "model quality (`quality_passed = false`).",
        "",
        "## Summary",
        "",
        f"- **Verdict:** `{status_label}` (`ready={str(verified['ready']).lower()}`, `quality_passed=false`)",
        f"- **Format:** `{verified['format']}`",
        f"- **Report SHA-256:** `{verified['report_sha256']}`",
        f"- **Epoch Progress:** `{updates_str} / {target_str}` updates (`remaining={remaining_str}`, `progress={progress_pct}`, `driver_state={epoch.get('driver_state')}`)",
        f"- **Source Stream:** `run_id={src['source_run_id']}`, `folder_id={src['source_folder_id']}`",
        f"- **Workspace Verified:** `{str(ws['verified']).lower()}` (`manifest_sha256={ws['manifest_sha256']}`, `spec_sha256={ws['spec_sha256']}`)",
        f"- **Data Identity / Budget:** `data_identity={ws['data_identity']}`, `budget_updates={ws['budget_updates']}`",
        "",
        "## Readiness & Preflight Checks",
        "",
    ]

    for chk in epoch["checks"]:
        mark = "x" if chk.get("passed") else " "
        lines.append(f"- [{mark}] `epoch:{chk.get('name')}` — {chk.get('detail')}")
    for chk in preflight["checks"]:
        mark = "x" if chk.get("passed") else " "
        lines.append(f"- [{mark}] `preflight:{chk.get('name')}` — {chk.get('detail')}")
    if verified["bundle_check"] is not None:
        bchk = verified["bundle_check"]
        mark = "x" if bchk["passed"] else " "
        lines.append(f"- [{mark}] `bundle_receipt` — {bchk.get('detail')}")

    lines.extend(["", "## Blocking Reasons", ""])
    if not verified["blocking_reasons"]:
        lines.append("- None.")
    else:
        for reason in verified["blocking_reasons"]:
            lines.append(f"- {reason}")

    lines.extend(["", "## Arm Stage-Plan Diff (`control` vs `treatment`)", ""])
    arm_diff = verified["arm_plan_diff"]
    if arm_diff is None:
        lines.append("_Unavailable: workspace did not pass integrity verification._")
    else:
        lines.extend(
            [
                "| Key | Control | Treatment | Changed |",
                "| --- | --- | --- | --- |",
            ]
        )
        for key in ARM_DIFF_KEYS:
            entry = arm_diff[key]
            ctrl_cell = _format_cell(entry["control_present"], entry["control"])
            treat_cell = _format_cell(entry["treatment_present"], entry["treatment"])
            changed_cell = "yes" if entry["changed"] else "no"
            lines.append(f"| `{key}` | {ctrl_cell} | {treat_cell} | {changed_cell} |")

    lines.extend(["", "## Arm Launch Commands", ""])
    arm_cmds = verified["arm_commands"]
    if arm_cmds is None:
        lines.append("_Unavailable: workspace did not pass integrity verification._")
    else:
        for arm in ARMS:
            lines.append(f"### `{arm}`")
            lines.append("")
            lines.append("```bash")
            lines.append(shlex.join(arm_cmds[arm]))
            lines.append("```")
            lines.append("")

    if lines[-1] != "":
        lines.append("")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Generate or verify an offline T4 ablation dry-run readiness report "
            "and Markdown launch checklist (pure stdlib)."
        ),
        allow_abbrev=False,
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--generate",
        action="store_true",
        help="generate an offline dry-run readiness report from workspace and driver state",
    )
    mode.add_argument(
        "--verify-report",
        metavar="REPORT_JSON",
        help="verify an existing t4-ablation-dry-run-report-v1 JSON file",
    )

    # --generate arguments.
    p.add_argument("--workspace-root", default=None, help="ablation workspace directory (--generate)")
    p.add_argument("--driver-status", default=None, help="path to driver-status.json (--generate)")
    p.add_argument(
        "--latest-checkpoint",
        default=None,
        help="path to latest checkpoint JSON (defaults to driver_status.last_cloud_checkpoint)",
    )
    p.add_argument(
        "--target-epoch-updates",
        type=int,
        default=None,
        help="target epoch updates threshold (--generate)",
    )
    p.add_argument(
        "--min-complete-updates",
        type=int,
        default=1,
        help="minimum complete checkpoint updates (default: 1)",
    )
    p.add_argument("--source-run-id", default=None, help="live source run_id (--generate)")
    p.add_argument("--source-folder-id", default=None, help="live source folder_id (--generate)")
    p.add_argument(
        "--bundle-receipt",
        default=None,
        help="optional path to t4-ablation-bundle-v1 JSON receipt (--generate)",
    )
    p.add_argument(
        "--json-out",
        default=None,
        help="optional exclusive output path for canonical JSON report (--generate)",
    )
    p.add_argument(
        "--md-out",
        default=None,
        help="optional exclusive output path for Markdown launch checklist (--generate)",
    )
    return p


def _cmd_generate(args: argparse.Namespace) -> int:
    for flag, val in (
        ("--workspace-root", args.workspace_root),
        ("--driver-status", args.driver_status),
        ("--target-epoch-updates", args.target_epoch_updates),
        ("--source-run-id", args.source_run_id),
        ("--source-folder-id", args.source_folder_id),
    ):
        if val is None or val == "":
            raise DryRunReportError(
                "missing-arg",
                f"{flag} is required with --generate",
            )

    workspace_root = Path(args.workspace_root)
    json_out = Path(args.json_out) if args.json_out is not None else None
    md_out = Path(args.md_out) if args.md_out is not None else None

    if json_out is not None and md_out is not None and json_out.resolve() == md_out.resolve():
        raise DryRunReportError(
            "path-collision",
            "--json-out and --md-out must refer to distinct files",
        )
    if json_out is not None:
        _check_exclusive_output_path(json_out, workspace_root)
    if md_out is not None:
        _check_exclusive_output_path(md_out, workspace_root)

    driver_status = _load_json_object(Path(args.driver_status), "driver_status")
    if args.latest_checkpoint is not None:
        latest_checkpoint: Optional[Dict[str, Any]] = _load_json_object(
            Path(args.latest_checkpoint), "latest_checkpoint"
        )
    else:
        raw_ckpt = driver_status.get("last_cloud_checkpoint")
        latest_checkpoint = raw_ckpt if isinstance(raw_ckpt, dict) else None

    bundle_receipt = (
        _load_json_object(Path(args.bundle_receipt), "bundle_receipt")
        if args.bundle_receipt is not None
        else None
    )

    report = build_ablation_dry_run_report(
        workspace_root,
        driver_status=driver_status,
        latest_checkpoint=latest_checkpoint,
        target_epoch_updates=args.target_epoch_updates,
        source_run_id=args.source_run_id,
        source_folder_id=args.source_folder_id,
        min_complete_updates=args.min_complete_updates,
        bundle_receipt=bundle_receipt,
    )
    rendered_json = json.dumps(
        report, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2
    )
    rendered_md = render_dry_run_markdown(report) if md_out is not None else None

    if json_out is not None:
        _write_exclusive_text(json_out, rendered_json + "\n")
    if md_out is not None and rendered_md is not None:
        _write_exclusive_text(md_out, rendered_md)

    print(rendered_json)
    return 0 if report["ready"] is True else 2


def _cmd_verify_report(args: argparse.Namespace) -> int:
    report = _load_json_object(Path(args.verify_report), "dry_run_report")
    verified = verify_dry_run_report(report)
    print(
        json.dumps(
            {
                "verified": True,
                "format": verified["format"],
                "ready": verified["ready"],
                "quality_passed": verified["quality_passed"],
                "report_sha256": verified["report_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.generate:
        return _cmd_generate(args)
    if args.verify_report:
        return _cmd_verify_report(args)
    raise DryRunReportError("invalid-mode", "no mode selected")


if __name__ == "__main__":
    sys.exit(main())
