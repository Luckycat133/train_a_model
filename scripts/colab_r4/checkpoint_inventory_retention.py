from __future__ import annotations
from scripts.colab_r4.checkpoint_inventory_io import _analyze_receipts, _receipt_identity_key
"""Pure-stdlib cloud checkpoint inventory auditor, gap checker, and conservative retention planner.

Provides deterministic audit reports (``t4-checkpoint-inventory-v1``), purely
advisory retention plans (``t4-checkpoint-retention-plan-v1``), and tamper-evident
report verification for Colab R4 checkpoint receipts.

No PyTorch, NumPy, GPU, or third-party dependencies.
"""


import copy
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Set

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


INVENTORY_REPORT_FORMAT = "t4-checkpoint-inventory-v1"
RETENTION_PLAN_FORMAT = "t4-checkpoint-retention-plan-v1"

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


def plan_conservative_retention(
    receipts: Sequence[Dict[str, Any]],
    *,
    keep_latest: int = 3,
    milestone_every: int = 1000,
    protect_steps: Iterable[int] = (),
) -> Dict[str, Any]:
    """Build a purely advisory, conservative checkpoint retention plan."""
    if not _is_strict_int(keep_latest) or keep_latest < 0:
        raise CheckpointInventoryError(
            "usage-error",
            f"keep_latest must be a non-negative int, got {keep_latest!r}",
        )
    if not _is_strict_int(milestone_every) or milestone_every <= 0:
        raise CheckpointInventoryError(
            "usage-error",
            f"milestone_every must be a positive int, got {milestone_every!r}",
        )

    protected_set: Set[int] = set()
    for step_val in protect_steps:
        if not _is_strict_int(step_val) or step_val < 0:
            raise CheckpointInventoryError(
                "usage-error",
                f"protect_steps entries must be non-negative ints, got {step_val!r}",
            )
        protected_set.add(step_val)

    _, _, by_step, same_sha_dup_steps, conflict_sha_dup_steps = _analyze_receipts(receipts)
    duplicate_steps_all = same_sha_dup_steps | conflict_sha_dup_steps

    non_dup_complete_steps = sorted(
        {
            step
            for step, entries in by_step.items()
            if step not in duplicate_steps_all
            and any(rec.get("complete") is True for _, rec in entries)
        }
    )
    latest_keep_steps: Set[int] = (
        set(non_dup_complete_steps[-keep_latest:]) if keep_latest > 0 else set()
    )

    keep: List[Dict[str, Any]] = []
    manual_review: List[Dict[str, Any]] = []
    prunable_candidates: List[Dict[str, Any]] = []
    reclaimable_bytes = 0

    if isinstance(receipts, Sequence) and not isinstance(receipts, (str, bytes)):
        for idx, rec in enumerate(receipts):
            if not isinstance(rec, dict):
                manual_review.append(
                    {
                        "key": f"idx:{idx}:invalid-receipt",
                        "updates": None,
                        "complete": False,
                        "sha256": None,
                        "bytes": 0,
                        "reasons": ["invalid-updates", "invalid-receipt"],
                    }
                )
                continue
            updates = rec.get("updates")
            if _is_strict_int(updates) and updates >= 0:
                continue
            size_bytes = rec.get("bytes") if _is_strict_int(rec.get("bytes")) and rec.get("bytes") > 0 else 0
            item: Dict[str, Any] = {
                "key": _receipt_identity_key(rec, idx),
                "updates": None,
                "complete": rec.get("complete") is True,
                "sha256": rec.get("sha256"),
                "bytes": size_bytes,
                "reasons": ["invalid-updates"],
            }
            if _is_non_empty_str(rec.get("file_id")):
                item["file_id"] = rec["file_id"]
            if _is_non_empty_str(rec.get("name")):
                item["name"] = rec["name"]
            manual_review.append(item)

    for step in sorted(by_step.keys()):
        entries = by_step[step]
        for idx, rec in entries:
            size_bytes = rec.get("bytes") if _is_strict_int(rec.get("bytes")) and rec.get("bytes") > 0 else 0
            item: Dict[str, Any] = {
                "key": _receipt_identity_key(rec, idx),
                "updates": step,
                "complete": rec.get("complete") is True,
                "sha256": rec.get("sha256"),
                "bytes": size_bytes,
            }
            if _is_non_empty_str(rec.get("file_id")):
                item["file_id"] = rec["file_id"]
            if _is_non_empty_str(rec.get("name")):
                item["name"] = rec["name"]

            is_complete = rec.get("complete") is True
            is_dup = step in duplicate_steps_all

            if not is_complete or is_dup:
                reasons: List[str] = []
                if not is_complete:
                    reasons.append("incomplete-checkpoint")
                if step in conflict_sha_dup_steps:
                    reasons.append("duplicate-step-conflicting-sha")
                elif step in same_sha_dup_steps:
                    reasons.append("duplicate-step-identical-sha")
                item["reasons"] = reasons
                manual_review.append(item)
                continue

            keep_reasons: List[str] = []
            if step == 0:
                keep_reasons.append("step-zero-seed")
            if step % milestone_every == 0:
                keep_reasons.append("milestone-step")
            if step in latest_keep_steps:
                keep_reasons.append("latest-complete")
            if step in protected_set:
                keep_reasons.append("protected-step")

            if keep_reasons:
                item["reasons"] = keep_reasons
                keep.append(item)
            else:
                item["reasons"] = ["superseded-non-milestone"]
                prunable_candidates.append(item)
                reclaimable_bytes += size_bytes

    body: Dict[str, Any] = {
        "format": RETENTION_PLAN_FORMAT,
        "dry_run": True,
        "destructive_action_taken": False,
        "quality_passed": False,
        "keep_latest": keep_latest,
        "milestone_every": milestone_every,
        "protect_steps": sorted(protected_set),
        "keep_count": len(keep),
        "manual_review_count": len(manual_review),
        "prunable_count": len(prunable_candidates),
        "reclaimable_bytes": reclaimable_bytes,
        "keep": keep,
        "manual_review": manual_review,
        "prunable_candidates": prunable_candidates,
    }
    plan = copy.deepcopy(body)
    plan["plan_sha256"] = _sha256_bytes(_canonical_json_bytes(body))
    return plan
