"""Pure-stdlib readiness and preflight checks for T4 epoch boundaries and ablations.

No PyTorch, NumPy, GPU, or cloud access. Only synthetic IDs appear in tests.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.colab_r4.ablation_runner import (  # noqa: E402
    ARMS,
    AblationRunnerError,
    verify_ablation_workspace,
)

READINESS_REPORT_FORMAT = "t4-readiness-report-v1"

_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_HEX32 = re.compile(r"[0-9a-f]{32}\Z")
_HEX = re.compile(r"[0-9a-f]+\Z")

_QUIESCENT_DRIVER_STATES = frozenset(
    {
        "paused",
        "stage_complete",
        "worker_finished",
        "stopped",
        "idle",
        "completed",
    }
)

_BLOCKING_DRIVER_STATES = frozenset(
    {
        "running",
        "stale_running",
        "prepared",
        "launching",
        "starting",
        "launch_intent_unresolved",
        "driver_started_no_optimizer_progress_claimed",
        "worker_failed",
        "both_pilots_failed_quality_guards",
        "completed_budget_reconcile_final_artifacts",
    }
)


def _flag_values(cmd: List[str], flag: str) -> List[str]:
    values: List[str] = []
    for idx, token in enumerate(cmd):
        if token == flag and idx + 1 < len(cmd):
            values.append(cmd[idx + 1])
    return values


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64.fullmatch(value))


def _is_hex32(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX32.fullmatch(value))


def _is_lowercase_hex(value: Any) -> bool:
    return isinstance(value, str) and bool(value) and bool(_HEX.fullmatch(value))


def _validate_threshold_int(value: Any, name: str) -> int:
    if not _is_strict_int(value) or value < 1:
        raise ValueError(f"{name} must be an int >= 1, got {value!r}")
    return value


def _validate_checkpoint_fields(
    checkpoint: Any,
    *,
    require_complete: bool,
    min_complete_updates: int = 0,
    require_positive_tokens_when_updated: bool = True,
) -> List[str]:
    errors: List[str] = []
    if not isinstance(checkpoint, dict):
        return ["checkpoint must be a dict"]

    if require_complete:
        if checkpoint.get("complete") is not True:
            errors.append("checkpoint complete must be True")
    elif "complete" in checkpoint and checkpoint.get("complete") is not True:
        errors.append("checkpoint complete must be True when present")

    sha256 = checkpoint.get("sha256")
    if not _is_hex64(sha256):
        errors.append("checkpoint sha256 must be lowercase 64-hex")

    fingerprint = checkpoint.get("fingerprint")
    if not _is_lowercase_hex(fingerprint):
        errors.append("checkpoint fingerprint must be non-empty lowercase hex")

    updates = checkpoint.get("updates")
    if not _is_strict_int(updates) or updates < min_complete_updates:
        errors.append(f"checkpoint updates must be an int >= {min_complete_updates}")

    tokens = checkpoint.get("tokens")
    if not _is_strict_int(tokens) or tokens < 0:
        errors.append("checkpoint tokens must be a non-negative int")
    elif (
        require_positive_tokens_when_updated
        and _is_strict_int(updates)
        and updates > 0
        and tokens <= 0
    ):
        errors.append("checkpoint tokens must be > 0 when updates > 0")

    if "attempts" in checkpoint and checkpoint.get("attempts") is not None:
        attempts = checkpoint.get("attempts")
        if not _is_strict_int(attempts) or attempts < 0:
            errors.append("checkpoint attempts must be a non-negative int")
        elif _is_strict_int(updates) and attempts < updates:
            errors.append("checkpoint attempts must be >= updates")

    if "bytes" in checkpoint and checkpoint.get("bytes") is not None:
        size_bytes = checkpoint.get("bytes")
        if not _is_strict_int(size_bytes) or size_bytes <= 0:
            errors.append("checkpoint bytes must be a positive int")

    if "md5" in checkpoint and checkpoint.get("md5") is not None:
        md5 = checkpoint.get("md5")
        if not _is_hex32(md5):
            errors.append("checkpoint md5 must be lowercase 32-hex")

    if "file_id" in checkpoint and checkpoint.get("file_id") is not None:
        file_id = checkpoint.get("file_id")
        if not isinstance(file_id, str) or not file_id.strip():
            errors.append("checkpoint file_id must be a non-empty string when present")

    return errors


def _checkpoint_conflict_reason(
    cloud_ckpt: Dict[str, Any],
    latest_ckpt: Dict[str, Any],
) -> Optional[str]:
    cloud_updates = cloud_ckpt.get("updates")
    latest_updates = latest_ckpt.get("updates")
    if not (_is_strict_int(cloud_updates) and _is_strict_int(latest_updates)):
        return None

    if cloud_updates > latest_updates:
        return (
            f"driver last_cloud_checkpoint updates ({cloud_updates}) exceed "
            f"latest_checkpoint updates ({latest_updates})"
        )

    if cloud_updates == latest_updates:
        if cloud_ckpt.get("complete") is False:
            return "driver last_cloud_checkpoint is incomplete at latest_checkpoint updates"

        cloud_sha = cloud_ckpt.get("sha256")
        latest_sha = latest_ckpt.get("sha256")
        if cloud_sha is not None and latest_sha is not None and cloud_sha != latest_sha:
            return "driver last_cloud_checkpoint sha256 conflicts with latest_checkpoint"

        cloud_fp = cloud_ckpt.get("fingerprint")
        latest_fp = latest_ckpt.get("fingerprint")
        if cloud_fp is not None and latest_fp is not None and cloud_fp != latest_fp:
            return "driver last_cloud_checkpoint fingerprint conflicts with latest_checkpoint"

        cloud_tokens = cloud_ckpt.get("tokens")
        latest_tokens = latest_ckpt.get("tokens")
        if (
            _is_strict_int(cloud_tokens)
            and _is_strict_int(latest_tokens)
            and cloud_tokens != latest_tokens
        ):
            return "driver last_cloud_checkpoint tokens conflict with latest_checkpoint"

    return None


def check_epoch_boundary_readiness(
    driver_status: Optional[Dict[str, Any]],
    latest_checkpoint: Optional[Dict[str, Any]],
    *,
    target_epoch_updates: int,
    min_complete_updates: int = 1,
) -> Dict[str, Any]:
    """Check whether a driver and checkpoint are ready at an epoch boundary."""
    target = _validate_threshold_int(target_epoch_updates, "target_epoch_updates")
    min_updates = _validate_threshold_int(min_complete_updates, "min_complete_updates")

    checks: List[Dict[str, Any]] = []
    blocking_reasons: List[str] = []

    def record_check(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": passed, "detail": detail})
        if not passed:
            blocking_reasons.append(detail)

    # 1. Checkpoint validation.
    ckpt_errors = _validate_checkpoint_fields(
        latest_checkpoint,
        require_complete=True,
        min_complete_updates=min_updates,
        require_positive_tokens_when_updated=True,
    )
    if ckpt_errors:
        record_check("latest_checkpoint", False, "; ".join(ckpt_errors))
    else:
        record_check("latest_checkpoint", True, "latest checkpoint is complete and well-formed")

    raw_updates = (
        latest_checkpoint.get("updates")
        if isinstance(latest_checkpoint, dict)
        else None
    )
    valid_updates = _is_strict_int(raw_updates) and raw_updates >= 0
    updates_out: Optional[int] = raw_updates if valid_updates else None

    if valid_updates:
        remaining_updates = max(0, target - raw_updates)
        progress_ratio = min(1.0, raw_updates / float(target))
    else:
        remaining_updates = target
        progress_ratio = 0.0

    if valid_updates:
        if raw_updates >= target:
            record_check(
                "target_epoch_updates",
                True,
                f"checkpoint updates ({raw_updates}) >= target_epoch_updates ({target})",
            )
        else:
            record_check(
                "target_epoch_updates",
                False,
                f"checkpoint updates ({raw_updates}) < target_epoch_updates ({target})",
            )
    else:
        record_check(
            "target_epoch_updates",
            False,
            f"checkpoint updates missing or invalid vs target_epoch_updates ({target})",
        )

    # 2. Driver status and conflict checks.
    driver_state: Optional[str]
    if not isinstance(driver_status, dict):
        driver_state = None
        record_check("driver_state", False, "driver_status must be a dict")
    else:
        state_val = driver_status.get("state")
        if not isinstance(state_val, str) or not state_val.strip():
            driver_state = None
            record_check("driver_state", False, "driver_status missing non-empty state")
        else:
            driver_state = state_val.strip()
            if driver_state in _QUIESCENT_DRIVER_STATES:
                record_check("driver_state", True, f"driver state is quiescent ({driver_state})")
            elif driver_state in _BLOCKING_DRIVER_STATES:
                record_check("driver_state", False, f"driver state is active or failed ({driver_state})")
            else:
                record_check("driver_state", False, f"driver state is unknown ({driver_state})")

        conflict_details: List[str] = []
        if bool(driver_status.get("stale_running")):
            conflict_details.append("driver_status.stale_running is set")
        if bool(driver_status.get("stale")):
            conflict_details.append("driver_status.stale is set")
        if bool(driver_status.get("active_worker")):
            conflict_details.append("driver_status.active_worker is set")
        if bool(driver_status.get("validation_guard_stop")):
            conflict_details.append("driver_status.validation_guard_stop is set")

        worker_exit = driver_status.get("worker_exit")
        if worker_exit is not None and (not _is_strict_int(worker_exit) or worker_exit != 0):
            conflict_details.append(f"driver_status.worker_exit is non-zero ({worker_exit!r})")

        last_cloud_ckpt = driver_status.get("last_cloud_checkpoint")
        if isinstance(last_cloud_ckpt, dict) and isinstance(latest_checkpoint, dict):
            ckpt_conflict = _checkpoint_conflict_reason(last_cloud_ckpt, latest_checkpoint)
            if ckpt_conflict:
                conflict_details.append(ckpt_conflict)

        if conflict_details:
            record_check("driver_conflicts", False, "; ".join(conflict_details))
        else:
            record_check("driver_conflicts", True, "no active, stale, or checkpoint conflicts")

    ready = len(blocking_reasons) == 0
    return {
        "format": READINESS_REPORT_FORMAT,
        "mode": "epoch_boundary",
        "ready": ready,
        "checks": checks,
        "blocking_reasons": blocking_reasons,
        "remaining_updates": remaining_updates,
        "progress_ratio": progress_ratio,
        "updates": updates_out,
        "target_epoch_updates": target,
        "driver_state": driver_state,
    }


def _compare_checkpoint_identity(
    label: str,
    actual: Dict[str, Any],
    expected: Dict[str, Any],
) -> List[str]:
    mismatches: List[str] = []
    for key in ("sha256", "fingerprint", "updates", "tokens"):
        act_val = actual.get(key)
        exp_val = expected.get(key)
        if type(act_val) is not type(exp_val) or act_val != exp_val:
            mismatches.append(
                f"{label} {key} mismatch: got {act_val!r}, expected {exp_val!r}"
            )
    if expected.get("file_id") is not None and actual.get("file_id") != expected.get("file_id"):
        mismatches.append(
            f"{label} file_id mismatch: got {actual.get('file_id')!r}, expected {expected.get('file_id')!r}"
        )
    return mismatches


def check_ablation_preflight(
    workspace_root: Union[str, Path],
    *,
    source_run_id: str,
    source_folder_id: str,
    parent_checkpoint: Dict[str, Any],
) -> Dict[str, Any]:
    """Verify workspace integrity, parent binding, and arm/source ID isolation."""
    checks: List[Dict[str, Any]] = []
    blocking_reasons: List[str] = []
    manifest_sha256: Optional[str] = None
    spec_sha256: Optional[str] = None

    def record_check(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": passed, "detail": detail})
        if not passed:
            blocking_reasons.append(detail)

    # 1. Validate caller inputs.
    input_errors: List[str] = []
    if not isinstance(source_run_id, str) or not source_run_id.strip():
        input_errors.append("source_run_id must be a non-empty string")
    if not isinstance(source_folder_id, str) or not source_folder_id.strip():
        input_errors.append("source_folder_id must be a non-empty string")
    ckpt_errors = _validate_checkpoint_fields(
        parent_checkpoint,
        require_complete=False,
        min_complete_updates=0,
        require_positive_tokens_when_updated=False,
    )
    input_errors.extend(ckpt_errors)
    if input_errors:
        record_check("caller_inputs", False, "; ".join(input_errors))
    else:
        record_check("caller_inputs", True, "source IDs and parent_checkpoint are valid")

    # 2. Verify ablation workspace manifest and files.
    workspace_ok = False
    try:
        manifest = verify_ablation_workspace(workspace_root)
        manifest_sha256 = manifest.get("manifest_sha256")
        spec_sha256 = manifest.get("spec_sha256")
        workspace_ok = True
        record_check("workspace_integrity", True, "ablation workspace verified")
    except (AblationRunnerError, OSError, json.JSONDecodeError) as exc:
        record_check("workspace_integrity", False, f"workspace verification failed: {exc}")

    if not workspace_ok:
        return {
            "format": READINESS_REPORT_FORMAT,
            "mode": "ablation_preflight",
            "ready": False,
            "checks": checks,
            "blocking_reasons": blocking_reasons,
            "manifest_sha256": manifest_sha256,
            "spec_sha256": spec_sha256,
        }

    root = Path(workspace_root)
    try:
        spec = json.loads((root / "ablation-spec.json").read_text(encoding="utf-8"))
        ctrl_plan = json.loads((root / "control/stage-plan.json").read_text(encoding="utf-8"))
        treat_plan = json.loads((root / "treatment/stage-plan.json").read_text(encoding="utf-8"))
        commands = json.loads((root / "commands.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        record_check("workspace_artifacts", False, f"failed to read workspace JSON: {exc}")
        return {
            "format": READINESS_REPORT_FORMAT,
            "mode": "ablation_preflight",
            "ready": False,
            "checks": checks,
            "blocking_reasons": blocking_reasons,
            "manifest_sha256": manifest_sha256,
            "spec_sha256": spec_sha256,
        }

    # 3. Verify parent checkpoint binding across spec and both arm stage plans.
    if not ckpt_errors:
        mismatches: List[str] = []
        spec_parent = spec.get("parent")
        if not isinstance(spec_parent, dict):
            mismatches.append("ablation-spec.json missing parent object")
        else:
            mismatches.extend(_compare_checkpoint_identity("spec.parent", spec_parent, parent_checkpoint))

        for arm_name, arm_plan in (("control", ctrl_plan), ("treatment", treat_plan)):
            plan_parent = arm_plan.get("parent") if isinstance(arm_plan, dict) else None
            if not isinstance(plan_parent, dict):
                mismatches.append(f"{arm_name}/stage-plan.json missing parent object")
            else:
                mismatches.extend(
                    _compare_checkpoint_identity(f"{arm_name}.parent", plan_parent, parent_checkpoint)
                )

        if mismatches:
            record_check("parent_checkpoint_binding", False, "; ".join(mismatches))
        else:
            record_check("parent_checkpoint_binding", True, "parent checkpoint matches spec and arm plans")

    # 4. Verify arm isolation against caller live source_run_id/source_folder_id and each other.
    collision_errors: List[str] = []
    arm_plans = {"control": ctrl_plan, "treatment": treat_plan}
    arm_run_ids: Dict[str, Optional[str]] = {}
    arm_folder_ids: Dict[str, Optional[str]] = {}

    for arm in ARMS:
        spec_arm = spec.get(arm) if isinstance(spec.get(arm), dict) else {}
        plan_arm = arm_plans[arm] if isinstance(arm_plans[arm], dict) else {}
        cmd_arm = commands.get(arm) if isinstance(commands.get(arm), list) else []

        spec_run_id = spec_arm.get("run_id")
        plan_run_id = plan_arm.get("run_id")
        arm_run_ids[arm] = plan_run_id if isinstance(plan_run_id, str) else spec_run_id

        if isinstance(spec_run_id, str) and spec_run_id == source_run_id:
            collision_errors.append(f"{arm} spec run_id collides with live source_run_id")
        if isinstance(plan_run_id, str) and plan_run_id == source_run_id:
            collision_errors.append(f"{arm} stage-plan run_id collides with live source_run_id")
        if isinstance(spec_run_id, str) and isinstance(plan_run_id, str) and spec_run_id != plan_run_id:
            collision_errors.append(f"{arm} spec run_id differs from stage-plan run_id")

        spec_folder_id = spec_arm.get("folder_id")
        cmd_folder_ids = _flag_values(cmd_arm, "--folder-id")
        cmd_folder_id = cmd_folder_ids[0] if len(cmd_folder_ids) == 1 else None
        arm_folder_ids[arm] = cmd_folder_id if isinstance(cmd_folder_id, str) else spec_folder_id

        if len(cmd_folder_ids) != 1:
            collision_errors.append(f"{arm} command must specify exactly one --folder-id")
        if isinstance(spec_folder_id, str) and spec_folder_id == source_folder_id:
            collision_errors.append(f"{arm} spec folder_id collides with live source_folder_id")
        if any(fid == source_folder_id for fid in cmd_folder_ids):
            collision_errors.append(f"{arm} command --folder-id collides with live source_folder_id")
        if (
            isinstance(spec_folder_id, str)
            and isinstance(cmd_folder_id, str)
            and spec_folder_id != cmd_folder_id
        ):
            collision_errors.append(f"{arm} spec folder_id differs from command --folder-id")

    if (
        arm_run_ids.get("control")
        and arm_run_ids.get("treatment")
        and arm_run_ids["control"] == arm_run_ids["treatment"]
    ):
        collision_errors.append("control and treatment run_id collide")

    if (
        arm_folder_ids.get("control")
        and arm_folder_ids.get("treatment")
        and arm_folder_ids["control"] == arm_folder_ids["treatment"]
    ):
        collision_errors.append("control and treatment folder_id collide")

    if collision_errors:
        record_check("arm_isolation", False, "; ".join(collision_errors))
    else:
        record_check("arm_isolation", True, "control and treatment arms are isolated from source and each other")

    ready = len(blocking_reasons) == 0
    return {
        "format": READINESS_REPORT_FORMAT,
        "mode": "ablation_preflight",
        "ready": ready,
        "checks": checks,
        "blocking_reasons": blocking_reasons,
        "manifest_sha256": manifest_sha256,
        "spec_sha256": spec_sha256,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Check T4 epoch boundary readiness or ablation workspace preflight (pure stdlib).",
        allow_abbrev=False,
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-epoch", action="store_true", help="check epoch boundary readiness")
    mode.add_argument(
        "--check-ablation-preflight",
        action="store_true",
        help="check ablation workspace preflight",
    )

    # Epoch mode flags.
    p.add_argument("--driver-status", help="path to driver-status.json (--check-epoch)")
    p.add_argument(
        "--latest-checkpoint",
        help="path to latest checkpoint JSON (defaults to driver_status.last_cloud_checkpoint)",
    )
    p.add_argument(
        "--target-epoch-updates",
        type=int,
        help="target epoch updates threshold (--check-epoch)",
    )
    p.add_argument(
        "--min-complete-updates",
        type=int,
        default=1,
        help="minimum complete checkpoint updates (default: 1)",
    )

    # Ablation preflight flags.
    p.add_argument("--workspace-root", help="path to ablation workspace (--check-ablation-preflight)")
    p.add_argument("--source-run-id", help="live source run_id (--check-ablation-preflight)")
    p.add_argument("--source-folder-id", help="live source folder_id (--check-ablation-preflight)")
    p.add_argument(
        "--parent-checkpoint",
        help="path to parent checkpoint JSON (--check-ablation-preflight)",
    )
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.check_epoch:
        if not args.driver_status or args.target_epoch_updates is None:
            raise ValueError("--driver-status and --target-epoch-updates are required with --check-epoch")
        driver_status = json.loads(Path(args.driver_status).read_text(encoding="utf-8"))
        if args.latest_checkpoint:
            latest_checkpoint = json.loads(Path(args.latest_checkpoint).read_text(encoding="utf-8"))
        else:
            latest_checkpoint = (
                driver_status.get("last_cloud_checkpoint")
                if isinstance(driver_status, dict)
                else None
            )
        report = check_epoch_boundary_readiness(
            driver_status,
            latest_checkpoint,
            target_epoch_updates=args.target_epoch_updates,
            min_complete_updates=args.min_complete_updates,
        )
    else:
        for flag, val in (
            ("--workspace-root", args.workspace_root),
            ("--source-run-id", args.source_run_id),
            ("--source-folder-id", args.source_folder_id),
            ("--parent-checkpoint", args.parent_checkpoint),
        ):
            if not val:
                raise ValueError(f"{flag} is required with --check-ablation-preflight")
        parent_checkpoint = json.loads(Path(args.parent_checkpoint).read_text(encoding="utf-8"))
        report = check_ablation_preflight(
            args.workspace_root,
            source_run_id=args.source_run_id,
            source_folder_id=args.source_folder_id,
            parent_checkpoint=parent_checkpoint,
        )

    print(json.dumps(report, sort_keys=True, indent=2))
    return 0 if report["ready"] is True else 2


if __name__ == "__main__":
    sys.exit(main())
