"""JSONL dataset validation and auditing (pure stdlib)."""
from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import tempfile
from pathlib import Path
from typing import Any, BinaryIO, Iterator, List, Optional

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


def _reject_non_finite_constant(value: str) -> Any:
    raise ValueError(f"non-finite JSON number: {value}")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"non-finite JSON number: {value}")
    return number


def _unique_json_object(pairs: list) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def parse_strict_json(line: str) -> Any:
    """Decode one JSON value without silently accepting shadowed fields or NaN."""
    return json.loads(line, parse_constant=_reject_non_finite_constant,
                      parse_float=_finite_float, object_pairs_hook=_unique_json_object)


def _parse_line(line: str, lineno: int) -> Any:
    try:
        return parse_strict_json(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"line {lineno}: invalid JSON: {exc}") from exc
    except ValueError as exc:
        raise ValueError(f"line {lineno}: {exc}") from exc


def _reject_input_output_alias(
    input_path: Path, out_path: Path, source_stat: os.stat_result
) -> None:
    if input_path.resolve() == out_path.resolve():
        raise ValueError("audit input and output refer to the same file")
    try:
        output_stat = out_path.stat()
    except FileNotFoundError:
        return
    if os.path.samestat(source_stat, output_stat):
        raise ValueError("audit input and output refer to the same file")


def _same_snapshot(original: os.stat_result, current: os.stat_result) -> bool:
    return (
        os.path.samestat(original, current)
        and original.st_size == current.st_size
        and original.st_mtime_ns == current.st_mtime_ns
        and original.st_ctime_ns == current.st_ctime_ns
    )


def _require_unchanged_source(input_path: Path, source_stat: os.stat_result) -> None:
    if input_path.is_symlink() or not _same_snapshot(source_stat, input_path.stat()):
        raise ValueError("input changed during dataset audit")


def _hashing_lines(handle: BinaryIO, digest: Any) -> Iterator[bytes]:
    """Hash exact bytes and split universal CR/LF lines from one open stream."""
    for chunk in handle:
        digest.update(chunk)
        for line in chunk.splitlines():
            yield line


def audit_jsonl_dataset(
    input_path: Path,
    out_path: Optional[Path] = None,
) -> dict:
    """Audit a JSONL dataset and return a report dict.

    Rejects symlink inputs, aliased outputs and non-finite JSON numbers.
    Computes SHA-256, domain counts, and vision/thinking/tool statistics from
    one input stream. Refuses a changed input before publishing. Always sets
    ``schema_version="inkcat-dataset-audit-v2"`` and ``quality_passed=False``.
    Writes atomically to ``out_path`` when provided.
    """
    input_path = Path(input_path)
    if input_path.is_symlink():
        raise ValueError(f"refusing to audit symlink: {input_path}")
    if not input_path.exists():
        raise FileNotFoundError(f"input not found: {input_path}")

    source_stat = input_path.stat()
    if not stat.S_ISREG(source_stat.st_mode):
        raise ValueError(f"dataset input is not a regular file: {input_path}")
    out_path = Path(out_path) if out_path is not None else None
    if out_path is not None:
        _reject_input_output_alias(input_path, out_path, source_stat)
    digest = hashlib.sha256()

    domain_counts: dict[str, int] = {domain: 0 for domain in SUPPORTED_DOMAINS}
    total_records = 0
    valid_records = 0
    error_records = 0
    vision_records = 0
    thinking_records = 0
    tool_records = 0
    errors: List[str] = []

    with input_path.open("rb") as handle:
        if not _same_snapshot(source_stat, os.fstat(handle.fileno())):
            raise ValueError("input changed during dataset audit")
        for lineno, raw_line in enumerate(_hashing_lines(handle, digest), start=1):
            try:
                line = raw_line.decode("utf-8")
            except UnicodeDecodeError as exc:
                total_records += 1
                error_records += 1
                errors.append(f"line {lineno}: invalid UTF-8: {exc}")
                continue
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
        if not _same_snapshot(source_stat, os.fstat(handle.fileno())):
            raise ValueError("input changed during dataset audit")
    _require_unchanged_source(input_path, source_stat)

    report: dict[str, Any] = {
        "schema_version": "inkcat-dataset-audit-v2",
        "quality_passed": False,
        "input_path": str(input_path),
        "sha256": digest.hexdigest(),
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
        _reject_input_output_alias(input_path, out_path, source_stat)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(dir=str(out_path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as tmp:
                tmp.write(payload)
            _require_unchanged_source(input_path, source_stat)
            _reject_input_output_alias(input_path, out_path, source_stat)
            os.replace(tmp_name, out_path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    return report
