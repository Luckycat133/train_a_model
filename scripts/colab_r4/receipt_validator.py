"""Pure-stdlib schema, provenance, quota-ledger, and leak validator for Colab R4.

Validates stage receipts, ablation manifests, quota-ledger JSON/JSONL snapshots,
ablation bundles, and public-artifact leak scans. Emits deterministic
``t4-receipt-validation-v1`` JSON reports.

No PyTorch, NumPy, GPU, or third-party dependencies.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

REPORT_FORMAT = "t4-receipt-validation-v1"

SUPPORTED_RECEIPT_FORMATS = (
    "t4-stage-receipt-v1",
    "t4-validation-receipt-v1",
    "t4-ablation-audit-v1",
    "t4-ablation-dry-run-report-v1",
    "t4-readiness-report-v1",
)
SUPPORTED_MANIFEST_FORMATS = (
    "t4-ablation-workspace-v1",
    "t4-ablation-manifest-v1",
)
SUPPORTED_QUOTA_LEDGER_FORMATS = (
    "t4-quota-ledger-v1",
    "t4-quota-snapshot-v1",
)
SUPPORTED_BUNDLE_FORMATS = (
    "t4-ablation-bundle-v1",
)

_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_HEX_DIGEST_RE = re.compile(r"^[0-9a-f]{32}$|^[0-9a-f]{40}$|^[0-9a-f]{64}$")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_LOCAL_HOME_RE = re.compile(r"/(?:Users|home)/[A-Za-z0-9._-]+")
_DRIVE_ID_RE = re.compile(r"\b(?:1[A-Za-z0-9_-]{25,}|0B[A-Za-z0-9_-]{20,})\b")
_TOKEN_RE = re.compile(
    r"(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AIza[0-9A-Za-z_-]{30,}|sk-[A-Za-z0-9]{20,}|Bearer\s+[A-Za-z0-9._-]{16,})"
)


class ReceiptValidationError(ValueError):
    """Raised on usage or I/O errors during validation."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64.fullmatch(value))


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


def _parse_timestamp_epoch(value: Any) -> Optional[float]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = _dt.datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_dt.timezone.utc)
    return dt.timestamp()


def _make_error(code: str, field: str, message: str, artifact: Optional[str] = None) -> Dict[str, Any]:
    entry: Dict[str, Any] = {"code": code, "field": field, "message": message}
    if artifact is not None:
        entry["artifact"] = artifact
    return entry


def _make_warning(code: str, field: str, message: str, artifact: Optional[str] = None) -> Dict[str, Any]:
    entry: Dict[str, Any] = {"code": code, "field": field, "message": message}
    if artifact is not None:
        entry["artifact"] = artifact
    return entry


def _build_report(
    command: str,
    checked_artifacts: List[Dict[str, Any]],
    errors: List[Dict[str, Any]],
    warnings: List[Dict[str, Any]],
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "format": REPORT_FORMAT,
        "command": command,
        "ok": len(errors) == 0,
        "checked_artifacts": checked_artifacts,
        "errors": errors,
        "warnings": warnings,
    }
    body["report_sha256"] = _sha256_bytes(_canonical_json_bytes(body))
    return body


def _load_json_object(path: Path, label: str) -> Dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception as exc:
        raise ReceiptValidationError("io-error", f"failed to read {label} from {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ReceiptValidationError("io-error", f"{label} at {path} must be a JSON object")
    return data


def _load_quota_ledger_payload(path: Path) -> Tuple[str, Dict[str, Any], List[Dict[str, Any]]]:
    try:
        raw = path.read_text(encoding="utf-8")
    except Exception as exc:
        raise ReceiptValidationError("io-error", f"failed to read quota ledger from {path}: {exc}") from exc

    stripped = raw.strip()
    if not stripped:
        raise ReceiptValidationError("io-error", f"quota ledger at {path} is empty")

    if path.suffix == ".jsonl" or (not stripped.startswith("{") and "\n" in stripped):
        records: List[Dict[str, Any]] = []
        for idx, line in enumerate(raw.splitlines(), start=1):
            line_s = line.strip()
            if not line_s:
                continue
            try:
                obj = json.loads(line_s)
            except Exception as exc:
                raise ReceiptValidationError("io-error", f"invalid JSONL at {path}:{idx}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ReceiptValidationError("io-error", f"JSONL line {idx} must be an object")
            records.append(obj)
        return "jsonl", {"format": "t4-quota-ledger-v1", "records": records}, records

    try:
        obj = json.loads(raw)
    except Exception as exc:
        raise ReceiptValidationError("io-error", f"invalid JSON at {path}: {exc}") from exc
    if not isinstance(obj, dict):
        raise ReceiptValidationError("io-error", f"quota ledger at {path} must be a JSON object")
    records_raw = obj.get("records", obj.get("entries", []))
    if not isinstance(records_raw, list):
        raise ReceiptValidationError("io-error", f"quota ledger records/entries at {path} must be a list")
    records: List[Dict[str, Any]] = []
    for idx, entry in enumerate(records_raw):
        if not isinstance(entry, dict):
            raise ReceiptValidationError("io-error", f"quota ledger record {idx} must be an object")
        records.append(entry)
    return "json", obj, records


def scan_text_for_leaks(text: str, *, artifact: Optional[str] = None) -> List[Dict[str, Any]]:
    """Scan text for email addresses, local home paths, Drive IDs, and tokens."""
    findings: List[Dict[str, Any]] = []
    for match in _EMAIL_RE.finditer(text):
        findings.append(_make_error("leak-email", "text", f"email-like string detected: {match.group(0)}", artifact))
    for match in _LOCAL_HOME_RE.finditer(text):
        findings.append(_make_error("leak-home-path", "text", f"local home path detected: {match.group(0)}", artifact))
    for match in _DRIVE_ID_RE.finditer(text):
        candidate = match.group(0)
        if _HEX_DIGEST_RE.match(candidate):
            continue
        findings.append(_make_error("leak-drive-id", "text", f"Drive-like identifier detected: {candidate}", artifact))
    for match in _TOKEN_RE.finditer(text):
        findings.append(_make_error("leak-credential", "text", "credential-like token detected", artifact))
    return findings


def validate_receipt_payload(payload: Dict[str, Any], *, artifact: str = "receipt") -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    errors: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []

    fmt = payload.get("format")
    if fmt not in SUPPORTED_RECEIPT_FORMATS:
        errors.append(_make_error("schema-mismatch", "format", f"unsupported receipt format: {fmt!r}", artifact))

    if "complete" in payload and type(payload["complete"]) is not bool:
        errors.append(_make_error("invalid-type", "complete", "complete must be a boolean", artifact))

    if "sha256" in payload and payload["sha256"] is not None:
        if not _is_hex64(payload["sha256"]):
            errors.append(_make_error("invalid-sha256", "sha256", "sha256 must be lowercase 64-hex", artifact))

    steps = payload.get("steps")
    if steps is not None:
        if not isinstance(steps, list):
            errors.append(_make_error("invalid-type", "steps", "steps must be a list", artifact))
        else:
            prev_step: Optional[int] = None
            for idx, entry in enumerate(steps):
                if not isinstance(entry, dict):
                    errors.append(_make_error("invalid-type", f"steps[{idx}]", "step entry must be an object", artifact))
                    continue
                step_val = entry.get("step")
                if not _is_strict_int(step_val) or step_val < 0:
                    errors.append(_make_error("invalid-step", f"steps[{idx}].step", "step must be a non-negative int", artifact))
                    continue
                if prev_step is not None and step_val < prev_step:
                    errors.append(_make_error("counter-regression", f"steps[{idx}].step", f"step regressed from {prev_step} to {step_val}", artifact))
                prev_step = step_val

    for field in ("updates", "tokens", "checkpoint_updates"):
        if field in payload and payload[field] is not None:
            val = payload[field]
            if not _is_strict_int(val) or val < 0:
                errors.append(_make_error("invalid-counter", field, f"{field} must be a non-negative int", artifact))

    errors.extend(scan_text_for_leaks(json.dumps(payload, ensure_ascii=False), artifact=artifact))
    return errors, warnings


def validate_manifest_payload(payload: Dict[str, Any], *, artifact: str = "manifest") -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    errors: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []

    fmt = payload.get("format")
    if fmt not in SUPPORTED_MANIFEST_FORMATS:
        errors.append(_make_error("schema-mismatch", "format", f"unsupported manifest format: {fmt!r}", artifact))

    for digest_field in ("manifest_sha256", "spec_sha256"):
        if digest_field in payload and payload[digest_field] is not None:
            if not _is_hex64(payload[digest_field]):
                errors.append(_make_error("invalid-sha256", digest_field, f"{digest_field} must be lowercase 64-hex", artifact))

    files = payload.get("files")
    if not isinstance(files, dict):
        errors.append(_make_error("invalid-type", "files", "files must be a JSON object", artifact))
    else:
        for rel_path, meta in files.items():
            if not isinstance(meta, dict):
                errors.append(_make_error("invalid-type", f"files.{rel_path}", "file entry must be an object", artifact))
                continue
            sha = meta.get("sha256")
            if not _is_hex64(sha):
                errors.append(_make_error("invalid-sha256", f"files.{rel_path}.sha256", "file sha256 must be lowercase 64-hex", artifact))

    errors.extend(scan_text_for_leaks(json.dumps(payload, ensure_ascii=False), artifact=artifact))
    return errors, warnings


def _is_positive_limit_value(value: Any) -> bool:
    if type(value) is bool:
        return value is True
    if _is_strict_int(value):
        return value > 0
    return False


def validate_quota_ledger_payload(
    payload: Dict[str, Any],
    records: List[Dict[str, Any]],
    *,
    artifact: str = "quota-ledger",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    errors: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []

    fmt = payload.get("format")
    if fmt not in SUPPORTED_QUOTA_LEDGER_FORMATS:
        errors.append(_make_error("schema-mismatch", "format", f"unsupported quota ledger format: {fmt!r}", artifact))

    counts = payload.get("counts")
    if counts is not None:
        if not isinstance(counts, dict):
            errors.append(_make_error("invalid-type", "counts", "counts must be an object", artifact))
        else:
            for k, v in counts.items():
                if not _is_strict_int(v) or v < 0:
                    errors.append(_make_error("invalid-type", f"counts.{k}", "count value must be a non-negative int", artifact))

    intervals = payload.get("closed_observation_intervals")
    if intervals is not None:
        if not isinstance(intervals, list):
            errors.append(_make_error("invalid-type", "closed_observation_intervals", "must be a list", artifact))
        else:
            for idx, iv in enumerate(intervals):
                if isinstance(iv, dict):
                    gap = iv.get("gap_minutes")
                    if gap is not None and (not isinstance(gap, (int, float)) or isinstance(gap, bool) or gap < 0):
                        errors.append(_make_error("invalid-interval", f"closed_observation_intervals[{idx}].gap_minutes", "gap_minutes must be non-negative", artifact))
                    t0_raw = iv.get("last_explicit_limit", iv.get("start"))
                    t1_raw = iv.get("first_positive_evidence", iv.get("end"))
                    if t0_raw is not None and t1_raw is not None:
                        t0 = _parse_timestamp_epoch(t0_raw)
                        t1 = _parse_timestamp_epoch(t1_raw)
                        if t0 is None or t1 is None or t1 < t0:
                            errors.append(_make_error("invalid-interval", f"closed_observation_intervals[{idx}]", "interval timestamps invalid or reversed", artifact))
                    continue
                if not isinstance(iv, (list, tuple)) or len(iv) != 2:
                    errors.append(_make_error("invalid-interval", f"closed_observation_intervals[{idx}]", "interval must be [start, end] or dict", artifact))
                    continue
                t0 = _parse_timestamp_epoch(iv[0])
                t1 = _parse_timestamp_epoch(iv[1])
                if t0 is None or t1 is None or t1 < t0:
                    errors.append(_make_error("invalid-interval", f"closed_observation_intervals[{idx}]", "interval timestamps invalid or reversed", artifact))

    prev_ts: Optional[float] = None
    prev_step: Optional[int] = None
    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            errors.append(_make_error("invalid-type", f"records[{idx}]", "record must be an object", artifact))
            continue

        ts_raw = rec.get("at", rec.get("timestamp", rec.get("ts")))
        if ts_raw is not None:
            ts = _parse_timestamp_epoch(ts_raw)
            if ts is None:
                errors.append(_make_error("invalid-timestamp", f"records[{idx}].timestamp", "unparseable timestamp", artifact))
            else:
                if prev_ts is not None and ts < prev_ts:
                    errors.append(_make_error("timestamp-regression", f"records[{idx}].timestamp", "timestamps must be non-decreasing", artifact))
                prev_ts = ts

        step_raw = rec.get("step")
        if step_raw is not None:
            if not _is_strict_int(step_raw) or step_raw < 0:
                errors.append(_make_error("invalid-step", f"records[{idx}].step", "step must be non-negative int", artifact))
            else:
                if prev_step is not None and step_raw < prev_step:
                    errors.append(_make_error("counter-regression", f"records[{idx}].step", f"step regressed from {prev_step} to {step_raw}", artifact))
                prev_step = step_raw

        kind = rec.get("kind")
        explicit_limit = rec.get("explicit_limit")
        if kind == "limit":
            if not _is_positive_limit_value(explicit_limit):
                errors.append(_make_error("limit-consistency", f"records[{idx}].explicit_limit", "kind=='limit' requires explicit_limit to be True or a positive int", artifact))
        else:
            if _is_positive_limit_value(explicit_limit):
                errors.append(_make_error("limit-consistency", f"records[{idx}].kind", "positive/True explicit_limit requires kind=='limit'", artifact))

    errors.extend(scan_text_for_leaks(json.dumps(payload, ensure_ascii=False), artifact=artifact))
    return errors, warnings


def validate_bundle_payload(payload: Dict[str, Any], *, artifact: str = "bundle") -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    errors: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []

    fmt = payload.get("format")
    if fmt not in SUPPORTED_BUNDLE_FORMATS:
        errors.append(_make_error("schema-mismatch", "format", f"unsupported bundle format: {fmt!r}", artifact))

    for digest_field in ("spec_sha256", "manifest_sha256", "bundle_sha256"):
        val = payload.get(digest_field)
        if not _is_hex64(val):
            errors.append(_make_error("invalid-sha256", digest_field, f"{digest_field} must be lowercase 64-hex", artifact))

    if "quality_passed" in payload and type(payload.get("quality_passed")) is not bool:
        errors.append(_make_error("invalid-type", "quality_passed", "quality_passed must be a boolean", artifact))

    errors.extend(scan_text_for_leaks(json.dumps(payload, ensure_ascii=False), artifact=artifact))
    return errors, warnings


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Validate Colab R4 receipts, manifests, quota ledgers, bundles, and leak scans.",
        allow_abbrev=False,
    )
    sub = p.add_subparsers(dest="subcommand", required=True)

    p_rec = sub.add_parser("validate-receipt", help="validate a stage or validation receipt JSON")
    p_rec.add_argument("path", type=Path)

    p_man = sub.add_parser("validate-manifest", help="validate an ablation workspace manifest JSON")
    p_man.add_argument("path", type=Path)

    p_q = sub.add_parser("validate-quota-ledger", help="validate a quota-ledger JSON or JSONL file")
    p_q.add_argument("path", type=Path)

    p_b = sub.add_parser("validate-bundle", help="validate an ablation bundle JSON")
    p_b.add_argument("path", type=Path)

    p_l = sub.add_parser("leak-scan", help="scan a file for public-repo leaks")
    p_l.add_argument("path", type=Path)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code != 0 else 0

    try:
        path: Path = args.path
        if args.subcommand == "validate-receipt":
            payload = _load_json_object(path, "receipt")
            errs, warns = validate_receipt_payload(payload, artifact=str(path))
            report = _build_report("validate-receipt", [{"path": str(path), "kind": "receipt"}], errs, warns)
        elif args.subcommand == "validate-manifest":
            payload = _load_json_object(path, "manifest")
            errs, warns = validate_manifest_payload(payload, artifact=str(path))
            report = _build_report("validate-manifest", [{"path": str(path), "kind": "manifest"}], errs, warns)
        elif args.subcommand == "validate-quota-ledger":
            mode, payload, records = _load_quota_ledger_payload(path)
            errs, warns = validate_quota_ledger_payload(payload, records, artifact=str(path))
            report = _build_report(
                "validate-quota-ledger",
                [{"path": str(path), "kind": "quota-ledger", "mode": mode, "records": len(records)}],
                errs,
                warns,
            )
        elif args.subcommand == "validate-bundle":
            payload = _load_json_object(path, "bundle")
            errs, warns = validate_bundle_payload(payload, artifact=str(path))
            report = _build_report("validate-bundle", [{"path": str(path), "kind": "bundle"}], errs, warns)
        elif args.subcommand == "leak-scan":
            try:
                text = path.read_text(encoding="utf-8")
            except Exception as exc:
                raise ReceiptValidationError("io-error", f"failed to read {path}: {exc}") from exc
            errs = scan_text_for_leaks(text, artifact=str(path))
            report = _build_report("leak-scan", [{"path": str(path), "kind": "text"}], errs, [])
        else:
            raise ReceiptValidationError("usage-error", f"unknown subcommand: {args.subcommand}")
    except ReceiptValidationError as exc:
        sys.stderr.write(json.dumps({"ok": False, "error": exc.code, "message": exc.message}) + "\n")
        return 2

    sys.stdout.write(json.dumps(report, sort_keys=True, indent=2) + "\n")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
