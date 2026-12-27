"""Pure-stdlib cloud checkpoint inventory auditor, gap checker, and conservative retention planner.

Provides deterministic audit reports (``t4-checkpoint-inventory-v1``), purely
advisory retention plans (``t4-checkpoint-retention-plan-v1``), and tamper-evident
report verification for Colab R4 checkpoint receipts.

No PyTorch, NumPy, GPU, or third-party dependencies.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.colab_r4.receipt_validator import scan_text_for_leaks  # noqa: E402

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


def _make_finding(
    code: str,
    *,
    updates: Optional[int] = None,
    field: Optional[str] = None,
    message: str,
    detail: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    entry: Dict[str, Any] = {"code": code, "message": message}
    if updates is not None:
        entry["updates"] = updates
    if field is not None:
        entry["field"] = field
    if detail is not None:
        entry["detail"] = detail
    return entry

def _load_receipts_json(path: Path) -> List[Dict[str, Any]]:
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception as exc:
        raise CheckpointInventoryError("io-error", f"failed to read receipts from {path}: {exc}") from exc

    if isinstance(data, list):
        receipts_raw = data
    elif isinstance(data, dict) and isinstance(data.get("receipts"), list):
        receipts_raw = data["receipts"]
    else:
        raise CheckpointInventoryError(
            "io-error",
            f"receipts file {path} must contain a JSON list or an object with a 'receipts' list",
        )

    receipts: List[Dict[str, Any]] = []
    for idx, item in enumerate(receipts_raw):
        if not isinstance(item, dict):
            raise CheckpointInventoryError(
                "io-error",
                f"receipt entry {idx} in {path} must be a JSON object",
            )
        receipts.append(item)
    return receipts


def _load_report_json(path: Path) -> Dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception as exc:
        raise CheckpointInventoryError("io-error", f"failed to read report from {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise CheckpointInventoryError("io-error", f"report at {path} must be a JSON object")
    return data


def _receipt_identity_key(receipt: Dict[str, Any], index: int) -> str:
    file_id = receipt.get("file_id")
    if _is_non_empty_str(file_id):
        return f"file_id:{file_id}"
    name = receipt.get("name")
    if _is_non_empty_str(name):
        return f"name:{name}"
    updates = receipt.get("updates")
    attempts = receipt.get("attempts")
    sha = receipt.get("sha256")
    return f"idx:{index}:u={updates!r}:a={attempts!r}:sha={sha!r}"


def _validate_receipt_thresholds(
    *,
    expected_step_cadence: int,
    max_size_deviation_pct: float,
) -> None:
    if not _is_strict_int(expected_step_cadence) or expected_step_cadence <= 0:
        raise CheckpointInventoryError(
            "usage-error",
            f"expected_step_cadence must be a positive int, got {expected_step_cadence!r}",
        )
    if (
        isinstance(max_size_deviation_pct, bool)
        or not isinstance(max_size_deviation_pct, (int, float))
        or not math.isfinite(max_size_deviation_pct)
        or max_size_deviation_pct < 0
    ):
        raise CheckpointInventoryError(
            "usage-error",
            f"max_size_deviation_pct must be a finite non-negative number, got {max_size_deviation_pct!r}",
        )


def _analyze_receipts(
    receipts: Sequence[Dict[str, Any]],
    *,
    expected_step_cadence: int = 100,
    expected_run_id: Optional[str] = None,
    expected_fingerprint: Optional[str] = None,
    max_size_deviation_pct: float = 15.0,
) -> Tuple[
    List[Dict[str, Any]],
    List[Dict[str, Any]],
    Dict[int, List[Tuple[int, Dict[str, Any]]]],
    Set[int],
    Set[int],
]:
    errors: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []
    by_step: Dict[int, List[Tuple[int, Dict[str, Any]]]] = {}
    same_sha_dup_steps: Set[int] = set()
    conflict_sha_dup_steps: Set[int] = set()

    if not isinstance(receipts, Sequence) or isinstance(receipts, (str, bytes)):
        errors.append(
            _make_finding(
                "invalid-input",
                field="receipts",
                message="receipts must be a sequence of checkpoint receipt dicts",
            )
        )
        return errors, warnings, by_step, same_sha_dup_steps, conflict_sha_dup_steps

    for idx, rec in enumerate(receipts):
        if not isinstance(rec, dict):
            errors.append(
                _make_finding(
                    "invalid-receipt",
                    field=f"receipts[{idx}]",
                    message="receipt entry must be a dict",
                )
            )
            continue

        for leak in scan_text_for_leaks(
            json.dumps(rec, ensure_ascii=False),
            artifact=f"receipts[{idx}]",
        ):
            errors.append(
                _make_finding(
                    leak["code"],
                    updates=rec.get("updates") if _is_strict_int(rec.get("updates")) else None,
                    field=leak.get("field"),
                    message=leak["message"],
                )
            )

        updates = rec.get("updates")
        valid_updates = _is_strict_int(updates) and updates >= 0
        if not valid_updates:
            errors.append(
                _make_finding(
                    "invalid-updates",
                    field=f"receipts[{idx}].updates",
                    message="updates must be a strict non-negative int",
                )
            )
        else:
            by_step.setdefault(updates, []).append((idx, rec))

        attempts = rec.get("attempts")
        if not _is_strict_int(attempts) or attempts < 0:
            errors.append(
                _make_finding(
                    "invalid-attempts",
                    updates=updates if valid_updates else None,
                    field=f"receipts[{idx}].attempts",
                    message="attempts must be a strict non-negative int",
                )
            )

        complete = rec.get("complete")
        if not _is_strict_bool(complete):
            errors.append(
                _make_finding(
                    "invalid-complete",
                    updates=updates if valid_updates else None,
                    field=f"receipts[{idx}].complete",
                    message="complete must be a strict bool",
                )
            )
        elif complete is not True:
            errors.append(
                _make_finding(
                    "incomplete-checkpoint",
                    updates=updates if valid_updates else None,
                    field=f"receipts[{idx}].complete",
                    message="checkpoint receipt is not complete",
                )
            )

        sha = rec.get("sha256")
        if not _is_hex64(sha):
            errors.append(
                _make_finding(
                    "invalid-sha256",
                    updates=updates if valid_updates else None,
                    field=f"receipts[{idx}].sha256",
                    message="sha256 must be lowercase 64-hex",
                )
            )

        size_bytes = rec.get("bytes")
        if not _is_strict_int(size_bytes) or size_bytes <= 0:
            errors.append(
                _make_finding(
                    "invalid-bytes",
                    updates=updates if valid_updates else None,
                    field=f"receipts[{idx}].bytes",
                    message="bytes must be a positive strict int",
                )
            )

        run_id = rec.get("run_id")
        if not _is_non_empty_str(run_id):
            errors.append(
                _make_finding(
                    "invalid-run-id",
                    updates=updates if valid_updates else None,
                    field=f"receipts[{idx}].run_id",
                    message="run_id must be a non-empty string",
                )
            )
        elif expected_run_id is not None and run_id != expected_run_id:
            errors.append(
                _make_finding(
                    "run-id-mismatch",
                    updates=updates if valid_updates else None,
                    field=f"receipts[{idx}].run_id",
                    message=f"run_id {run_id!r} != expected {expected_run_id!r}",
                )
            )

        fingerprint = rec.get("fingerprint")
        if not _is_non_empty_str(fingerprint):
            errors.append(
                _make_finding(
                    "invalid-fingerprint",
                    updates=updates if valid_updates else None,
                    field=f"receipts[{idx}].fingerprint",
                    message="fingerprint must be a non-empty string",
                )
            )
        elif expected_fingerprint is not None and fingerprint != expected_fingerprint:
            errors.append(
                _make_finding(
                    "fingerprint-mismatch",
                    updates=updates if valid_updates else None,
                    field=f"receipts[{idx}].fingerprint",
                    message=f"fingerprint {fingerprint!r} != expected {expected_fingerprint!r}",
                )
            )

        if "md5" in rec and rec.get("md5") is not None and not _is_hex32(rec.get("md5")):
            warnings.append(
                _make_finding(
                    "invalid-md5",
                    updates=updates if valid_updates else None,
                    field=f"receipts[{idx}].md5",
                    message="md5 should be lowercase 32-hex when present",
                )
            )

    for step, entries in sorted(by_step.items()):
        if len(entries) <= 1:
            continue
        shas = {rec.get("sha256") for _, rec in entries}
        valid_shas = {s for s in shas if _is_hex64(s)}
        has_conflict = len(valid_shas) > 1 or (None in shas and len(valid_shas) >= 1) or (shas == {None})
        if has_conflict:
            conflict_sha_dup_steps.add(step)
            errors.append(
                _make_finding(
                    "duplicate-step",
                    updates=step,
                    field="updates",
                    message=f"conflicting-SHA duplicate receipts at step {step} (count={len(entries)})",
                    detail={
                        "variant": "conflicting-sha",
                        "count": len(entries),
                        "sha256_values": sorted(str(s) for s in shas),
                    },
                )
            )
        else:
            same_sha_dup_steps.add(step)
            warnings.append(
                _make_finding(
                    "duplicate-step",
                    updates=step,
                    field="updates",
                    message=f"identical-SHA duplicate receipts at step {step} (count={len(entries)})",
                    detail={
                        "variant": "identical-sha",
                        "count": len(entries),
                        "sha256": next(iter(valid_shas)),
                    },
                )
            )

    positive_complete_steps = sorted(
        {
            step
            for step, entries in by_step.items()
            if step > 0 and any(rec.get("complete") is True for _, rec in entries)
        }
    )
    if len(positive_complete_steps) >= 2:
        for prev_step, curr_step in zip(positive_complete_steps, positive_complete_steps[1:]):
            delta = curr_step - prev_step
            if delta > expected_step_cadence:
                missing_steps = list(
                    range(prev_step + expected_step_cadence, curr_step, expected_step_cadence)
                )
                errors.append(
                    _make_finding(
                        "step-gap",
                        updates=curr_step,
                        field="updates",
                        message=(
                            f"step gap between {prev_step} and {curr_step} "
                            f"(delta={delta} > cadence={expected_step_cadence})"
                        ),
                        detail={
                            "previous_step": prev_step,
                            "current_step": curr_step,
                            "expected_cadence": expected_step_cadence,
                            "missing_steps": missing_steps,
                        },
                    )
                )

    sized_entries: List[Tuple[int, int, Dict[str, Any]]] = []
    for step, entries in sorted(by_step.items()):
        if step <= 0:
            continue
        for idx, rec in entries:
            size_bytes = rec.get("bytes")
            if rec.get("complete") is True and _is_strict_int(size_bytes) and size_bytes > 0:
                sized_entries.append((step, idx, rec))

    if len(sized_entries) >= 3:
        sizes_sorted = sorted(rec["bytes"] for _, _, rec in sized_entries)
        mid = len(sizes_sorted) // 2
        if len(sizes_sorted) % 2 == 1:
            median_bytes = float(sizes_sorted[mid])
        else:
            median_bytes = (sizes_sorted[mid - 1] + sizes_sorted[mid]) / 2.0
        if median_bytes > 0:
            for step, idx, rec in sized_entries:
                size_bytes = rec["bytes"]
                deviation_pct = abs(size_bytes - median_bytes) / median_bytes * 100.0
                if deviation_pct > max_size_deviation_pct:
                    errors.append(
                        _make_finding(
                            "size-outlier",
                            updates=step,
                            field=f"receipts[{idx}].bytes",
                            message=(
                                f"checkpoint at step {step} bytes={size_bytes} deviates "
                                f"{deviation_pct:.2f}% from median {median_bytes:.1f} "
                                f"(threshold={max_size_deviation_pct:.2f}%)"
                            ),
                            detail={
                                "bytes": size_bytes,
                                "median_bytes": median_bytes,
                                "deviation_pct": round(deviation_pct, 4),
                                "threshold_pct": float(max_size_deviation_pct),
                            },
                        )
                    )

    return errors, warnings, by_step, same_sha_dup_steps, conflict_sha_dup_steps


def _write_exclusive_atomic(target_path: Path, data: bytes) -> None:
    """Atomically write ``data`` to ``target_path``; fail if ``target_path`` exists."""
    import os
    import tempfile

    if target_path.exists() or target_path.is_symlink():
        raise CheckpointInventoryError(
            "output-exists",
            f"refusing to overwrite existing output file: {target_path}",
        )
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        fd, tmp_name = tempfile.mkstemp(
            prefix=".tmp_ckpt_inv_",
            suffix=".json",
            dir=str(target_path.parent),
        )
        tmp_path = Path(tmp_name)
        try:
            view = memoryview(data)
            written = 0
            while written < len(data):
                written += os.write(fd, view[written:])
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            os.link(tmp_path, target_path)
        except FileExistsError as exc:
            raise CheckpointInventoryError(
                "output-exists",
                f"refusing to overwrite existing output file: {target_path}",
            ) from exc
        os.unlink(tmp_path)
        tmp_path = None
    except CheckpointInventoryError:
        raise
    except Exception as exc:
        raise CheckpointInventoryError(
            "io-error",
            f"failed to write output atomically to {target_path}: {exc}",
        ) from exc
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
