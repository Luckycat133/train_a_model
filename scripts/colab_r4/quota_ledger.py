"""Pure-stdlib Colab GPU quota and disconnect ledger validator/summarizer.

Provides deterministic validation, JSONL loading, interval summarization,
atomic append/summary updates, and a CLI for ``t4-quota-ledger-v1`` and
``t4-quota-summary-v1`` artifacts.

No PyTorch, NumPy, GPU, or third-party dependencies.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

LEDGER_SCHEMA_VERSION = "t4-quota-ledger-v1"
SUMMARY_SCHEMA_VERSION = "t4-quota-summary-v1"

VALID_EVENT_KINDS: Tuple[str, ...] = (
    "t4_granted",
    "t4_observed",
    "disconnected",
    "limit",
    "no_attempt",
    "other",
)
_VALID_EVENT_KIND_SET = frozenset(VALID_EVENT_KINDS)
_POSITIVE_EVIDENCE_KINDS = frozenset(("t4_granted", "t4_observed"))
_NON_LIMIT_DISALLOW_EXPLICIT = frozenset(
    ("disconnected", "t4_granted", "t4_observed", "no_attempt")
)
_T4_TOKEN_RE = re.compile(r"\bt4\b", re.IGNORECASE)


class QuotaLedgerError(ValueError):
    """Raised on CLI usage, I/O, or ledger validation errors."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


def _is_strict_bool(value: Any) -> bool:
    return type(value) is bool


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def parse_aware_timestamp(value: Any) -> Optional[_dt.datetime]:
    """Parse an ISO-8601 timezone-aware timestamp string into ``datetime``."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = _dt.datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.tzinfo.utcoffset(parsed) is None:
        return None
    return parsed


def _has_t4_evidence(evidence: str) -> bool:
    return bool(_T4_TOKEN_RE.search(evidence))


def validate_event(
    record: Any,
    *,
    require_device_evidence: bool = True,
) -> List[Dict[str, str]]:
    """Validate a single quota-ledger event record.

    Returns a list of error dicts ``{"code": ..., "field": ..., "message": ...}``.
    An empty list indicates a valid event.
    """
    errors: List[Dict[str, str]] = []
    if not isinstance(record, dict):
        return [
            {
                "code": "invalid-event-type",
                "field": "record",
                "message": "Event record must be a JSON object.",
            }
        ]

    at_raw = record.get("at")
    if parse_aware_timestamp(at_raw) is None:
        errors.append(
            {
                "code": "invalid-timestamp",
                "field": "at",
                "message": "Field 'at' must be an ISO-8601 timezone-aware timestamp string.",
            }
        )

    kind = record.get("kind")
    if not isinstance(kind, str) or kind not in _VALID_EVENT_KIND_SET:
        errors.append(
            {
                "code": "invalid-kind",
                "field": "kind",
                "message": f"Field 'kind' must be one of {sorted(_VALID_EVENT_KIND_SET)}.",
            }
        )

    source = record.get("source")
    if not _is_non_empty_str(source):
        errors.append(
            {
                "code": "missing-source",
                "field": "source",
                "message": "Field 'source' must be a non-empty string.",
            }
        )

    evidence = record.get("evidence")
    if not _is_non_empty_str(evidence):
        errors.append(
            {
                "code": "missing-evidence",
                "field": "evidence",
                "message": "Field 'evidence' must be a non-empty string.",
            }
        )
    evidence_text = evidence.strip() if isinstance(evidence, str) else ""

    if "explicit_limit" not in record:
        explicit_limit = kind == "limit" if isinstance(kind, str) else False
    else:
        explicit_limit = record.get("explicit_limit")
        if not _is_strict_bool(explicit_limit):
            errors.append(
                {
                    "code": "invalid-explicit-limit",
                    "field": "explicit_limit",
                    "message": "Field 'explicit_limit' must be a strict boolean.",
                }
            )
        elif isinstance(kind, str) and kind in _VALID_EVENT_KIND_SET:
            if kind == "limit" and explicit_limit is not True:
                errors.append(
                    {
                        "code": "limit-requires-explicit-true",
                        "field": "explicit_limit",
                        "message": "Event with kind='limit' must have explicit_limit=True.",
                    }
                )
            elif kind in _NON_LIMIT_DISALLOW_EXPLICIT and explicit_limit is True:
                errors.append(
                    {
                        "code": "non-limit-forbids-explicit-true",
                        "field": "explicit_limit",
                        "message": f"Event with kind='{kind}' must not have explicit_limit=True.",
                    }
                )

    if (
        require_device_evidence
        and isinstance(kind, str)
        and kind in _POSITIVE_EVIDENCE_KINDS
        and evidence_text
        and not _has_t4_evidence(evidence_text)
    ):
        errors.append(
            {
                "code": "missing-t4-evidence",
                "field": "evidence",
                "message": f"Event with kind='{kind}' must include T4 evidence.",
            }
        )

    return errors


def load_ledger(
    path: Path | str,
    *,
    require_device_evidence: bool = True,
) -> Dict[str, Any]:
    """Load a JSONL quota ledger and report structural, schema, and ordering errors.

    Returns a dict with keys:
    - ``schema_version``: ``LEDGER_SCHEMA_VERSION``
    - ``path``: string path
    - ``records``: parsed valid/object records in order
    - ``errors``: list of error dicts with ``line`` / ``code`` / ``field`` / ``message``
    - ``valid``: boolean indicating zero errors
    """
    ledger_path = Path(path)
    records: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    if not ledger_path.exists():
        return {
            "schema_version": LEDGER_SCHEMA_VERSION,
            "path": str(ledger_path),
            "records": [],
            "errors": [
                {
                    "line": 0,
                    "code": "ledger-not-found",
                    "field": "path",
                    "message": f"Ledger file does not exist: {ledger_path}",
                }
            ],
            "valid": False,
        }

    raw_text = ledger_path.read_text(encoding="utf-8")
    prev_ts: Optional[_dt.datetime] = None
    seen_keys: set[Tuple[float, str, str]] = set()

    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue

        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            errors.append(
                {
                    "line": line_no,
                    "code": "malformed-json",
                    "field": "line",
                    "message": f"Malformed JSON on line {line_no}: {exc.msg}",
                }
            )
            continue

        if not isinstance(obj, dict):
            errors.append(
                {
                    "line": line_no,
                    "code": "non-object-line",
                    "field": "line",
                    "message": f"Ledger line {line_no} must be a JSON object.",
                }
            )
            continue

        records.append(obj)

        event_errors = validate_event(obj, require_device_evidence=require_device_evidence)
        for err in event_errors:
            errors.append({"line": line_no, **err})

        parsed_ts = parse_aware_timestamp(obj.get("at"))
        if parsed_ts is not None:
            if prev_ts is not None and parsed_ts < prev_ts:
                errors.append(
                    {
                        "line": line_no,
                        "code": "out-of-order-timestamp",
                        "field": "at",
                        "message": (
                            f"Event timestamp {obj.get('at')} on line {line_no} "
                            f"precedes previous timestamp {prev_ts.isoformat()}."
                        ),
                    }
                )
            else:
                prev_ts = parsed_ts

            kind_val = obj.get("kind") if isinstance(obj.get("kind"), str) else ""
            source_val = obj.get("source") if isinstance(obj.get("source"), str) else ""
            dedup_key = (parsed_ts.timestamp(), kind_val, source_val.strip())
            if dedup_key in seen_keys:
                errors.append(
                    {
                        "line": line_no,
                        "code": "duplicate-event",
                        "field": "at",
                        "message": (
                            f"Duplicate event detected on line {line_no} "
                            f"for timestamp {obj.get('at')} and kind '{kind_val}'."
                        ),
                    }
                )
            else:
                seen_keys.add(dedup_key)

    return {
        "schema_version": LEDGER_SCHEMA_VERSION,
        "path": str(ledger_path),
        "records": records,
        "errors": errors,
        "valid": len(errors) == 0,
    }


def _resolve_timezone(timezone_name: str) -> Tuple[str, _dt.tzinfo]:
    if not isinstance(timezone_name, str) or not timezone_name.strip():
        return "UTC", _dt.timezone.utc
    name = timezone_name.strip()
    try:
        return name, ZoneInfo(name)
    except ZoneInfoNotFoundError:
        return "UTC", _dt.timezone.utc


def summarize_ledger(
    records: Sequence[Dict[str, Any]],
    *,
    timezone_name: str = "Asia/Shanghai",
    require_device_evidence: bool = True,
) -> Dict[str, Any]:
    """Produce a deterministic summary JSON dict for a sequence of ledger events."""
    tz_label, _tzinfo = _resolve_timezone(timezone_name)

    counts: Dict[str, int] = {kind: 0 for kind in VALID_EVENT_KINDS}
    errors: List[Dict[str, Any]] = []

    closed_intervals: List[Dict[str, Any]] = []
    open_negative_observations: List[str] = []
    pending_limit_events: List[Tuple[_dt.datetime, str]] = []
    non_limit_disconnect_streak = 0

    prev_ts: Optional[_dt.datetime] = None

    for idx, rec in enumerate(records):
        rec_errors = validate_event(rec, require_device_evidence=require_device_evidence)
        for err in rec_errors:
            errors.append({"index": idx, **err})

        if not isinstance(rec, dict):
            continue

        kind = rec.get("kind")
        if isinstance(kind, str) and kind in counts:
            counts[kind] += 1

        parsed_ts = parse_aware_timestamp(rec.get("at"))
        if parsed_ts is not None:
            if prev_ts is not None and parsed_ts < prev_ts:
                errors.append(
                    {
                        "index": idx,
                        "code": "out-of-order-timestamp",
                        "field": "at",
                        "message": (
                            f"Event timestamp {rec.get('at')} at index {idx} "
                            f"precedes previous timestamp {prev_ts.isoformat()}."
                        ),
                    }
                )
            prev_ts = parsed_ts

        source_str = rec.get("source").strip() if isinstance(rec.get("source"), str) else ""
        explicit_limit = rec.get("explicit_limit") is True

        if kind == "limit" and explicit_limit and parsed_ts is not None:
            pending_limit_events.append((parsed_ts, source_str))
            non_limit_disconnect_streak = 0
        elif kind in _POSITIVE_EVIDENCE_KINDS and parsed_ts is not None:
            if pending_limit_events:
                last_limit_ts, last_limit_source = pending_limit_events[-1]
                delta_minutes = (parsed_ts - last_limit_ts).total_seconds() / 60.0
                closed_intervals.append(
                    {
                        "last_explicit_limit": last_limit_ts.isoformat(),
                        "first_positive_evidence": parsed_ts.isoformat(),
                        "gap_minutes": round(delta_minutes, 2),
                        "basis": "observed_ledger_pair",
                        "positive_source": source_str,
                        "negative_source": last_limit_source,
                    }
                )
                pending_limit_events.clear()
            non_limit_disconnect_streak = 0
        elif kind == "disconnected":
            non_limit_disconnect_streak += 1
        elif kind == "no_attempt":
            pass

    for limit_ts, _limit_source in pending_limit_events:
        open_negative_observations.append(limit_ts.isoformat())

    return {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "timezone": tz_label,
        "event_count": len(records),
        "counts": counts,
        "closed_observation_intervals": closed_intervals,
        "open_negative_observations": open_negative_observations,
        "non_limit_disconnect_streak": non_limit_disconnect_streak,
        "fixed_reset_time_known": False,
        "errors": errors,
        "valid": len(errors) == 0,
    }


def _atomic_write_bytes(target_path: Path, data: bytes) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _canonical_summary_bytes(summary: Dict[str, Any]) -> bytes:
    return (
        json.dumps(summary, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def append_event(
    ledger_path: Path | str,
    summary_path: Path | str,
    event: Dict[str, Any],
    *,
    timezone_name: str = "Asia/Shanghai",
    require_device_evidence: bool = True,
) -> Dict[str, Any]:
    """Validate an event, append atomically to JSONL, and atomically update summary JSON."""
    event_errors = validate_event(event, require_device_evidence=require_device_evidence)
    if event_errors:
        raise QuotaLedgerError(
            event_errors[0]["code"],
            event_errors[0]["message"],
        )

    ledger_file = Path(ledger_path)
    summary_file = Path(summary_path)

    existing_records: List[Dict[str, Any]] = []
    if ledger_file.exists():
        loaded = load_ledger(ledger_file, require_device_evidence=require_device_evidence)
        if not loaded["valid"]:
            first = loaded["errors"][0]
            raise QuotaLedgerError(first["code"], first["message"])
        existing_records = list(loaded["records"])

    new_ts = parse_aware_timestamp(event["at"])
    new_kind = event.get("kind") if isinstance(event.get("kind"), str) else ""
    new_source = event.get("source") if isinstance(event.get("source"), str) else ""
    if new_ts is not None and existing_records:
        last_ts = parse_aware_timestamp(existing_records[-1].get("at"))
        if last_ts is not None and new_ts < last_ts:
            raise QuotaLedgerError(
                "out-of-order-timestamp",
                f"Event timestamp {event['at']} precedes last ledger timestamp {last_ts.isoformat()}.",
            )
        new_key = (new_ts.timestamp(), new_kind, new_source.strip())
        for existing in existing_records:
            ex_ts = parse_aware_timestamp(existing.get("at"))
            ex_kind = existing.get("kind") if isinstance(existing.get("kind"), str) else ""
            ex_source = existing.get("source") if isinstance(existing.get("source"), str) else ""
            if ex_ts is not None and (ex_ts.timestamp(), ex_kind, ex_source.strip()) == new_key:
                raise QuotaLedgerError(
                    "duplicate-event",
                    f"Duplicate event detected for timestamp {event['at']} and kind '{new_kind}'.",
                )

    updated_records = [*existing_records, event]
    summary = summarize_ledger(
        updated_records,
        timezone_name=timezone_name,
        require_device_evidence=require_device_evidence,
    )
    if not summary["valid"]:
        first = summary["errors"][0]
        raise QuotaLedgerError(first["code"], first["message"])

    existing_bytes = ledger_file.read_bytes() if ledger_file.exists() else b""
    if existing_bytes and not existing_bytes.endswith(b"\n"):
        existing_bytes += b"\n"
    line_bytes = (
        json.dumps(event, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")

    _atomic_write_bytes(ledger_file, existing_bytes + line_bytes)
    _atomic_write_bytes(summary_file, _canonical_summary_bytes(summary))
    return summary


def _load_event_json(event_arg: Optional[str], event_file_arg: Optional[str]) -> Dict[str, Any]:
    if event_file_arg:
        raw = Path(event_file_arg).read_text(encoding="utf-8")
        obj = json.loads(raw)
    elif event_arg:
        obj = json.loads(event_arg)
    else:
        raise QuotaLedgerError("missing-event", "Provide --event-json or --event-file.")
    if not isinstance(obj, dict):
        raise QuotaLedgerError("invalid-event-type", "Event payload must be a JSON object.")
    return obj


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quota_ledger.py",
        description="Validate and summarize Colab GPU quota & disconnect ledgers.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_validate = sub.add_parser("validate", help="Validate a quota ledger JSONL file.")
    p_validate.add_argument("--ledger", required=True, help="Path to ledger JSONL file.")
    p_validate.add_argument(
        "--no-require-device-evidence",
        action="store_true",
        help="Allow positive events without explicit T4 evidence.",
    )

    p_summary = sub.add_parser("summarize", help="Summarize a quota ledger JSONL file.")
    p_summary.add_argument("--ledger", required=True, help="Path to ledger JSONL file.")
    p_summary.add_argument(
        "--timezone",
        default="Asia/Shanghai",
        help="IANA timezone name for summary metadata (default: Asia/Shanghai).",
    )
    p_summary.add_argument("--out", default=None, help="Optional output path for summary JSON.")
    p_summary.add_argument(
        "--no-require-device-evidence",
        action="store_true",
        help="Allow positive events without explicit T4 evidence.",
    )

    p_append = sub.add_parser(
        "append",
        help="Validate and atomically append an event, updating summary JSON.",
    )
    p_append.add_argument("--ledger", required=True, help="Path to ledger JSONL file.")
    p_append.add_argument("--summary", required=True, help="Path to summary JSON file.")
    p_append.add_argument("--event-json", default=None, help="Inline JSON event string.")
    p_append.add_argument("--event-file", default=None, help="Path to JSON event file.")
    p_append.add_argument(
        "--timezone",
        default="Asia/Shanghai",
        help="IANA timezone name for summary metadata (default: Asia/Shanghai).",
    )
    p_append.add_argument(
        "--no-require-device-evidence",
        action="store_true",
        help="Allow positive events without explicit T4 evidence.",
    )

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint returning 0 on success and 2 on validation/input error."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    require_device = not getattr(args, "no_require_device_evidence", False)

    try:
        if args.command == "validate":
            loaded = load_ledger(args.ledger, require_device_evidence=require_device)
            payload = {
                "schema_version": loaded["schema_version"],
                "path": loaded["path"],
                "event_count": len(loaded["records"]),
                "errors": loaded["errors"],
                "valid": loaded["valid"],
            }
            sys.stdout.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
            return 0 if loaded["valid"] else 2

        if args.command == "summarize":
            loaded = load_ledger(args.ledger, require_device_evidence=require_device)
            if not loaded["valid"]:
                payload = {
                    "schema_version": SUMMARY_SCHEMA_VERSION,
                    "path": loaded["path"],
                    "errors": loaded["errors"],
                    "valid": False,
                }
                sys.stdout.write(json.dumps(payload, sort_keys=True, indent=2) + "\n")
                return 2
            summary = summarize_ledger(
                loaded["records"],
                timezone_name=args.timezone,
                require_device_evidence=require_device,
            )
            if args.out:
                _atomic_write_bytes(Path(args.out), _canonical_summary_bytes(summary))
            sys.stdout.write(json.dumps(summary, sort_keys=True, indent=2) + "\n")
            return 0

        if args.command == "append":
            event = _load_event_json(args.event_json, args.event_file)
            summary = append_event(
                args.ledger,
                args.summary,
                event,
                timezone_name=args.timezone,
                require_device_evidence=require_device,
            )
            sys.stdout.write(json.dumps(summary, sort_keys=True, indent=2) + "\n")
            return 0

    except (QuotaLedgerError, OSError, json.JSONDecodeError) as exc:
        err_payload = {
            "schema_version": SUMMARY_SCHEMA_VERSION,
            "valid": False,
            "error": str(exc),
        }
        sys.stderr.write(json.dumps(err_payload, sort_keys=True) + "\n")
        return 2

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
