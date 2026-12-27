"""Pure-stdlib cloud checkpoint inventory auditor, gap checker, and conservative retention planner.

Provides deterministic audit reports (``t4-checkpoint-inventory-v1``), purely
advisory retention plans (``t4-checkpoint-retention-plan-v1``), and tamper-evident
report verification for Colab R4 checkpoint receipts.

No PyTorch, NumPy, GPU, or third-party dependencies.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


INVENTORY_REPORT_FORMAT = "t4-checkpoint-inventory-v1"
RETENTION_PLAN_FORMAT = "t4-checkpoint-retention-plan-v1"
from scripts.colab_r4.receipt_validator import scan_text_for_leaks as scan_text_for_leaks

_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_HEX32 = re.compile(r"[0-9a-f]{32}\Z")


class CheckpointInventoryError(ValueError):
    """Raised on usage, schema, or I/O errors during inventory operations."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def _is_strict_bool(value: Any) -> bool:
    return type(value) is bool


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64.fullmatch(value))


def _is_hex32(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX32.fullmatch(value))


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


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

from scripts.colab_r4.checkpoint_inventory_io import (
    _analyze_receipts,
    _load_receipts_json,
    _load_report_json,
    _make_finding,
    _validate_receipt_thresholds,
    _write_exclusive_atomic,
)
from scripts.colab_r4.checkpoint_inventory_retention import plan_conservative_retention

def audit_checkpoint_inventory(
    receipts: Sequence[Dict[str, Any]],
    *,
    expected_step_cadence: int = 100,
    expected_run_id: Optional[str] = None,
    expected_fingerprint: Optional[str] = None,
    max_size_deviation_pct: float = 15.0,
) -> Dict[str, Any]:
    """Audit a sequence of checkpoint receipt dicts and return a canonical report."""
    _validate_receipt_thresholds(
        expected_step_cadence=expected_step_cadence,
        max_size_deviation_pct=max_size_deviation_pct,
    )

    errors, warnings, by_step, same_sha_dup_steps, conflict_sha_dup_steps = _analyze_receipts(
        receipts,
        expected_step_cadence=expected_step_cadence,
        expected_run_id=expected_run_id,
        expected_fingerprint=expected_fingerprint,
        max_size_deviation_pct=max_size_deviation_pct,
    )

    complete_steps: List[int] = []
    total_bytes = 0
    receipt_count = len(receipts) if isinstance(receipts, Sequence) and not isinstance(receipts, (str, bytes)) else 0

    for step, entries in by_step.items():
        if any(rec.get("complete") is True for _, rec in entries):
            complete_steps.append(step)
        for _, rec in entries:
            size_bytes = rec.get("bytes")
            if _is_strict_int(size_bytes) and size_bytes > 0:
                total_bytes += size_bytes

    complete_count = len(complete_steps)
    latest_complete_step: Optional[int] = max(complete_steps) if complete_steps else None

    body: Dict[str, Any] = {
        "format": INVENTORY_REPORT_FORMAT,
        "quality_passed": False,
        "ok": len(errors) == 0,
        "receipt_count": receipt_count,
        "complete_count": complete_count,
        "latest_complete_step": latest_complete_step,
        "total_bytes": total_bytes,
        "expected_step_cadence": expected_step_cadence,
        "expected_run_id": expected_run_id,
        "expected_fingerprint": expected_fingerprint,
        "max_size_deviation_pct": float(max_size_deviation_pct),
        "duplicate_steps": {
            "identical_sha": sorted(same_sha_dup_steps),
            "conflicting_sha": sorted(conflict_sha_dup_steps),
        },
        "errors": errors,
        "warnings": warnings,
    }
    report = copy.deepcopy(body)
    report["report_sha256"] = _sha256_bytes(_canonical_json_bytes(body))
    return report

def verify_inventory_report(report: Any) -> Dict[str, Any]:
    """Verify digest parity and ``quality_passed is False`` on an inventory or plan report."""
    errors: List[Dict[str, Any]] = []

    if not isinstance(report, dict):
        return {
            "ok": False,
            "quality_passed": False,
            "format": None,
            "errors": [_make_finding("invalid-type", field="report", message="report must be a JSON object")],
        }

    fmt = report.get("format")
    if fmt == INVENTORY_REPORT_FORMAT:
        digest_field = "report_sha256"
    elif fmt == RETENTION_PLAN_FORMAT:
        digest_field = "plan_sha256"
    else:
        return {
            "ok": False,
            "quality_passed": False,
            "format": fmt,
            "errors": [
                _make_finding(
                    "schema-mismatch",
                    field="format",
                    message=f"unsupported report format: {fmt!r}",
                )
            ],
        }

    if report.get("quality_passed") is not False:
        errors.append(
            _make_finding(
                "policy-violation",
                field="quality_passed",
                message="quality_passed must be False",
            )
        )

    if fmt == RETENTION_PLAN_FORMAT:
        if report.get("dry_run") is not True:
            errors.append(
                _make_finding(
                    "policy-violation",
                    field="dry_run",
                    message="retention plan must have dry_run is True",
                )
            )
        if report.get("destructive_action_taken") is not False:
            errors.append(
                _make_finding(
                    "policy-violation",
                    field="destructive_action_taken",
                    message="retention plan must have destructive_action_taken is False",
                )
            )
        for count_key, list_key in (
            ("keep_count", "keep"),
            ("manual_review_count", "manual_review"),
            ("prunable_count", "prunable_candidates"),
        ):
            cnt = report.get(count_key)
            lst = report.get(list_key)
            if not _is_strict_int(cnt) or not isinstance(lst, list) or cnt != len(lst):
                errors.append(
                    _make_finding(
                        "count-mismatch",
                        field=count_key,
                        message=f"{count_key} must equal len({list_key})",
                    )
                )

    digest = report.get(digest_field)
    if not _is_hex64(digest):
        errors.append(
            _make_finding(
                "invalid-sha256",
                field=digest_field,
                message=f"{digest_field} must be lowercase 64-hex",
            )
        )
    else:
        without_digest = {k: v for k, v in report.items() if k != digest_field}
        expected_digest = _sha256_bytes(_canonical_json_bytes(without_digest))
        if expected_digest != digest:
            errors.append(
                _make_finding(
                    "digest-mismatch",
                    field=digest_field,
                    message=f"{digest_field} does not match canonical report body",
                )
            )

    return {
        "ok": len(errors) == 0,
        "quality_passed": False,
        "format": fmt,
        "errors": errors,
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Audit cloud checkpoint inventory, plan conservative retention, and verify reports.",
        allow_abbrev=False,
    )
    sub = p.add_subparsers(dest="subcommand", required=True)

    p_audit = sub.add_parser("audit", help="audit checkpoint receipts JSON")
    p_audit.add_argument("path", type=Path)
    p_audit.add_argument("--expected-step-cadence", type=int, default=100)
    p_audit.add_argument("--expected-run-id", default=None)
    p_audit.add_argument("--expected-fingerprint", default=None)
    p_audit.add_argument("--max-size-deviation-pct", type=float, default=15.0)
    p_audit.add_argument("--out", default=None)

    p_plan = sub.add_parser("plan-retention", help="build advisory conservative retention plan")
    p_plan.add_argument("path", type=Path)
    p_plan.add_argument("--keep-latest", type=int, default=3)
    p_plan.add_argument("--milestone-every", type=int, default=1000)
    p_plan.add_argument("--protect-steps", type=int, nargs="*", default=())
    p_plan.add_argument("--out", default=None)

    p_verify = sub.add_parser("verify", help="verify digest parity and quality_passed on a report")
    p_verify.add_argument("path", type=Path)
    p_verify.add_argument("--out", default=None)

    return p


def _emit_output(payload: Dict[str, Any], out_arg: Optional[str]) -> None:
    rendered = json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    if out_arg:
        _write_exclusive_atomic(Path(out_arg), rendered)
    else:
        sys.stdout.write(rendered)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return 2 if exc.code != 0 else 0

    try:
        if args.subcommand == "audit":
            receipts = _load_receipts_json(args.path)
            report = audit_checkpoint_inventory(
                receipts,
                expected_step_cadence=args.expected_step_cadence,
                expected_run_id=args.expected_run_id,
                expected_fingerprint=args.expected_fingerprint,
                max_size_deviation_pct=args.max_size_deviation_pct,
            )
            _emit_output(report, args.out)
            return 0 if report["ok"] else 1

        if args.subcommand == "plan-retention":
            receipts = _load_receipts_json(args.path)
            plan = plan_conservative_retention(
                receipts,
                keep_latest=args.keep_latest,
                milestone_every=args.milestone_every,
                protect_steps=args.protect_steps,
            )
            _emit_output(plan, args.out)
            return 0

        if args.subcommand == "verify":
            report = _load_report_json(args.path)
            verification = verify_inventory_report(report)
            _emit_output(verification, args.out)
            return 0 if verification["ok"] else 1

        raise CheckpointInventoryError("usage-error", f"unknown subcommand: {args.subcommand}")
    except CheckpointInventoryError as exc:
        sys.stderr.write(json.dumps({"ok": False, "error": exc.code, "message": exc.message}) + "\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())
