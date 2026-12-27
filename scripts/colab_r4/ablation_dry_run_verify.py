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

import hashlib
import json
import re
import shlex
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.colab_r4.ablation_runner import (  # noqa: E402
    ARMS,
)
from scripts.colab_r4.readiness_check import (  # noqa: E402
    READINESS_REPORT_FORMAT,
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
