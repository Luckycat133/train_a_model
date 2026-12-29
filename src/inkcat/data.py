"""JSONL dataset validation and auditing (pure stdlib)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, List, Optional

SUPPORTED_DOMAINS: tuple[str, ...] = (
    "classical",
    "multilingual",
    "vision",
    "tool_use",
    "reasoning_agent",
)

_REQUIRED_FIELDS = ("id", "domain", "content")


def validate_record(rec: dict) -> List[str]:
    """Return a list of human-readable validation errors for a dataset record."""
    errors: List[str] = []
    if not isinstance(rec, dict):
        return ["record is not a JSON object"]
    for field in _REQUIRED_FIELDS:
        if field not in rec:
            errors.append(f"missing required field: {field}")
    if "id" in rec and not isinstance(rec["id"], (str, int)):
        errors.append("field 'id' must be a string or integer")
    if "domain" in rec and rec["domain"] not in SUPPORTED_DOMAINS:
        errors.append(
            f"domain {rec['domain']!r} not in {list(SUPPORTED_DOMAINS)}"
        )
    if "content" in rec and not isinstance(rec["content"], str):
        errors.append("field 'content' must be a string")
    if "content" in rec and isinstance(rec["content"], str) and not rec["content"].strip():
        errors.append("field 'content' must not be blank")
    return errors


def _finite_object_hook(pairs: list) -> dict:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"non-finite JSON number for key {key!r}: {value}")
        result[key] = value
    return result


def _parse_line(line: str, lineno: int) -> dict:
    try:
        return json.loads(line, object_pairs_hook=_finite_object_hook)
    except json.JSONDecodeError as exc:
        raise ValueError(f"line {lineno}: invalid JSON: {exc}") from exc


def audit_jsonl_dataset(
    input_path: Path,
    out_path: Optional[Path] = None,
) -> dict:
    """Audit a JSONL dataset and return a report dict.

    Rejects symlink inputs and non-finite JSON numbers.  Computes SHA-256,
    domain counts, and vision/thinking/tool statistics.  Always sets
    ``schema_version="inkcat-dataset-audit-v2"`` and ``quality_passed=False``.
    Writes atomically to ``out_path`` when provided.
    """
    input_path = Path(input_path)
    if input_path.is_symlink():
        raise ValueError(f"refusing to audit symlink: {input_path}")
    if not input_path.exists():
        raise FileNotFoundError(f"input not found: {input_path}")

    raw_bytes = input_path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()

    domain_counts: dict[str, int] = {domain: 0 for domain in SUPPORTED_DOMAINS}
    total_records = 0
    valid_records = 0
    error_records = 0
    vision_records = 0
    thinking_records = 0
    tool_records = 0
    errors: List[str] = []

    with input_path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            total_records += 1
            try:
                rec = _parse_line(stripped, lineno)
            except ValueError as exc:
                error_records += 1
                errors.append(str(exc))
                continue
            record_errors = validate_record(rec)
            if record_errors:
                error_records += 1
                errors.extend(f"line {lineno}: {e}" for e in record_errors)
                continue
            valid_records += 1
            domain = rec["domain"]
            if domain in domain_counts:
                domain_counts[domain] += 1
            content = rec["content"]
            if "<|image_start|>" in content or "<|image_pad|>" in content:
                vision_records += 1
            if "<|think|>" in content or "<|/think|>" in content:
                thinking_records += 1
            if "<|tool_call|>" in content or "<|/tool_call|>" in content:
                tool_records += 1

    report: dict[str, Any] = {
        "schema_version": "inkcat-dataset-audit-v2",
        "quality_passed": False,
        "input_path": str(input_path),
        "sha256": digest,
        "total_records": total_records,
        "valid_records": valid_records,
        "error_records": error_records,
        "domain_counts": domain_counts,
        "vision_records": vision_records,
        "thinking_records": thinking_records,
        "tool_records": tool_records,
        "errors": errors,
    }

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(dir=str(out_path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as tmp:
                tmp.write(payload)
            os.replace(tmp_name, out_path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    return report
