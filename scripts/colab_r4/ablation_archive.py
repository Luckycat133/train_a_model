"""Pure-stdlib offline ablation artifact archiver and replay bundle verifier.

Packages T4 ablation artifacts (required + optional typed slots plus extra
artifacts) into either a deterministic directory bundle or a deterministic
``.zip`` archive accompanied by ``archive-index.json``
(``t4-ablation-archive-index-v1``) and ``SHA256SUMS``. Verifies member
SHA-256 digests, byte sizes, index/SUMS parity, path safety, declared schema
formats, and cross-artifact stage/run identity consistency without importing
PyTorch, NumPy, or touching GPUs.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import posixpath
import re
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.classical_eval.panel_regression import TREND_FORMAT as PANEL_TREND_FORMAT  # noqa: E402
from scripts.colab_r4.ablation_dry_run_report import DRY_RUN_REPORT_FORMAT  # noqa: E402
from scripts.colab_r4.ablation_orchestrator import AUDIT_VERDICT_FORMAT  # noqa: E402
from scripts.colab_r4.ablation_plan import _FORMAT as ABLATION_SPEC_FORMAT  # noqa: E402
from scripts.colab_r4.ablation_runner import WORKSPACE_FORMAT as MANIFEST_FORMAT  # noqa: E402

ARCHIVE_INDEX_FORMAT = "t4-ablation-archive-index-v1"
ARCHIVE_VERIFY_FORMAT = "t4-ablation-archive-verify-v1"

FIXED_ZIP_TIMESTAMP: Tuple[int, int, int, int, int, int] = (2020, 1, 1, 0, 0, 0)

TYPED_SLOTS: Tuple[str, ...] = (
    "ablation_spec",
    "manifest",
    "dry_run_report",
    "panel_trend",
    "audit_verdict",
)

SLOT_DEFAULT_PATHS: Dict[str, str] = {
    "ablation_spec": "ablation-spec.json",
    "manifest": "manifest.json",
    "dry_run_report": "dry-run-report.json",
    "panel_trend": "panel-trend.json",
    "audit_verdict": "audit-verdict.json",
}

SLOT_EXPECTED_FORMATS: Dict[str, str] = {
    "ablation_spec": ABLATION_SPEC_FORMAT,
    "manifest": MANIFEST_FORMAT,
    "dry_run_report": DRY_RUN_REPORT_FORMAT,
    "panel_trend": PANEL_TREND_FORMAT,
    "audit_verdict": AUDIT_VERDICT_FORMAT,
}

_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_SHA256SUMS_LINE = re.compile(r"^([0-9a-f]{64})  (.+)$")


class AblationArchiveError(ValueError):
    """Structured error for archive usage, IO, or validation failures."""

    def __init__(self, code: str, message: str, *, details: Optional[Dict[str, Any]] = None) -> None:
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

def _validate_member_path(member_path: str) -> str:
    if not isinstance(member_path, str) or not member_path:
        raise AblationArchiveError("invalid-path", "archive member path must be a non-empty string")
    if "\\" in member_path:
        raise AblationArchiveError("path-traversal", f"backslash not allowed in archive path: {member_path!r}")
    if member_path.startswith("/") or (len(member_path) >= 2 and member_path[1] == ":"):
        raise AblationArchiveError("path-traversal", f"absolute path not allowed in archive: {member_path!r}")
    parts = member_path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise AblationArchiveError("path-traversal", f"unsafe path segments in archive path: {member_path!r}")
    normalized = posixpath.normpath(member_path)
    if normalized != member_path or normalized.startswith("../") or normalized == "..":
        raise AblationArchiveError("path-traversal", f"non-normalized archive path: {member_path!r}")
    return normalized

def _build_sha256sums_bytes(entries: List[Dict[str, Any]]) -> bytes:
    lines = [f"{e['sha256']}  {e['path']}" for e in sorted(entries, key=lambda item: item["path"])]
    return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")

def _parse_sha256sums(raw_bytes: bytes) -> Dict[str, str]:
    text = raw_bytes.decode("utf-8")
    parsed: Dict[str, str] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        if not raw_line:
            continue
        match = _SHA256SUMS_LINE.match(raw_line)
        if not match:
            raise AblationArchiveError("invalid-sums", f"malformed SHA256SUMS line {line_no}")
        digest, rel_path = match.group(1), match.group(2)
        _validate_member_path(rel_path)
        if rel_path in parsed:
            raise AblationArchiveError("duplicate-sums", f"duplicate SHA256SUMS entry: {rel_path}")
        parsed[rel_path] = digest
    return parsed

def _try_parse_json_object(data: bytes) -> Optional[Dict[str, Any]]:
    try:
        parsed = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None

def _extract_role_run_ids(obj: Dict[str, Any]) -> Dict[str, List[str]]:
    roles: Dict[str, List[str]] = {"source": [], "control": [], "treatment": []}
    source_val = obj.get("source_run_id")
    if isinstance(source_val, str) and source_val.strip():
        roles["source"].append(source_val)
    control_val = obj.get("control_run_id")
    if isinstance(control_val, str) and control_val.strip():
        roles["control"].append(control_val)
    treatment_val = obj.get("treatment_run_id")
    if isinstance(treatment_val, str) and treatment_val.strip():
        roles["treatment"].append(treatment_val)

    parent = obj.get("parent")
    if isinstance(parent, dict):
        for key in ("run_id", "source_run_id"):
            val = parent.get(key)
            if isinstance(val, str) and val.strip():
                roles["source"].append(val)

    control = obj.get("control")
    if isinstance(control, dict):
        val = control.get("run_id")
        if isinstance(val, str) and val.strip():
            roles["control"].append(val)

    treatment = obj.get("treatment")
    if isinstance(treatment, dict):
        val = treatment.get("run_id")
        if isinstance(val, str) and val.strip():
            roles["treatment"].append(val)

    arms = obj.get("arms")
    if isinstance(arms, dict):
        for arm_name in ("control", "treatment"):
            arm_obj = arms.get(arm_name)
            if isinstance(arm_obj, dict):
                val = arm_obj.get("run_id")
                if isinstance(val, str) and val.strip():
                    roles[arm_name].append(val)

    return roles

def _extract_spec_sha256(obj: Dict[str, Any]) -> Optional[str]:
    val = obj.get("spec_sha256")
    return val if isinstance(val, str) and val.strip() else None

def _extract_data_identity(obj: Dict[str, Any]) -> Optional[str]:
    val = obj.get("data_identity")
    return val if isinstance(val, str) and val.strip() else None

def _read_artifact_inputs(
    *,
    ablation_spec: Optional[Union[str, Path]] = None,
    manifest: Optional[Union[str, Path]] = None,
    dry_run_report: Optional[Union[str, Path]] = None,
    panel_trend: Optional[Union[str, Path]] = None,
    audit_verdict: Optional[Union[str, Path]] = None,
    extra_artifacts: Optional[List[Union[str, Path]]] = None,
) -> Dict[str, Tuple[Optional[str], bytes]]:
    slot_inputs: Dict[str, Optional[Union[str, Path]]] = {
        "ablation_spec": ablation_spec,
        "manifest": manifest,
        "dry_run_report": dry_run_report,
        "panel_trend": panel_trend,
        "audit_verdict": audit_verdict,
    }
    members: Dict[str, Tuple[Optional[str], bytes]] = {}
    used_paths = set()

    for slot in TYPED_SLOTS:
        src_path = slot_inputs[slot]
        if src_path is None:
            continue
        p = Path(src_path)
        if not p.is_file():
            raise AblationArchiveError("missing-input", f"artifact for slot {slot!r} not found: {p}")
        rel = _validate_member_path(SLOT_DEFAULT_PATHS[slot])
        if rel in used_paths:
            raise AblationArchiveError("duplicate-member", f"duplicate archive path: {rel}")
        used_paths.add(rel)
        members[rel] = (slot, p.read_bytes())

    for extra in extra_artifacts or []:
        p = Path(extra)
        if not p.is_file():
            raise AblationArchiveError("missing-input", f"extra artifact not found: {p}")
        rel = _validate_member_path(f"extra/{p.name}")
        if rel in used_paths:
            raise AblationArchiveError("duplicate-member", f"duplicate archive path: {rel}")
        used_paths.add(rel)
        members[rel] = (None, p.read_bytes())

    if not members:
        raise AblationArchiveError("empty-bundle", "at least one artifact must be provided to pack")

    return members

def _build_index_payload(member_records: List[Dict[str, Any]], slots: Dict[str, Optional[str]]) -> Dict[str, Any]:
    sorted_records = sorted(member_records, key=lambda item: item["path"])
    body: Dict[str, Any] = {
        "format": ARCHIVE_INDEX_FORMAT,
        "quality_passed": False,
        "slots": {slot: slots.get(slot) for slot in TYPED_SLOTS},
        "artifacts": sorted_records,
        "artifact_count": len(sorted_records),
        "total_bytes": sum(int(item["size_bytes"]) for item in sorted_records),
    }
    index_sha256 = _sha256_bytes(_canonical_json_bytes(body))
    return {**body, "index_sha256": index_sha256}

def pack_ablation_archive(
    output_path: Union[str, Path],
    *,
    as_zip: Optional[bool] = None,
    ablation_spec: Optional[Union[str, Path]] = None,
    manifest: Optional[Union[str, Path]] = None,
    dry_run_report: Optional[Union[str, Path]] = None,
    panel_trend: Optional[Union[str, Path]] = None,
    audit_verdict: Optional[Union[str, Path]] = None,
    extra_artifacts: Optional[List[Union[str, Path]]] = None,
) -> Dict[str, Any]:
    """Pack ablation artifacts into a deterministic directory or ``.zip`` bundle."""
    out = Path(output_path)
    if out.exists():
        raise AblationArchiveError("output-exists", f"refusing to overwrite existing output: {out}")

    use_zip = out.suffix.lower() == ".zip" if as_zip is None else bool(as_zip)
    members = _read_artifact_inputs(
        ablation_spec=ablation_spec,
        manifest=manifest,
        dry_run_report=dry_run_report,
        panel_trend=panel_trend,
        audit_verdict=audit_verdict,
        extra_artifacts=extra_artifacts,
    )

    slots: Dict[str, Optional[str]] = {slot: None for slot in TYPED_SLOTS}
    records: List[Dict[str, Any]] = []
    for rel_path in sorted(members.keys()):
        slot, data = members[rel_path]
        if slot is not None:
            slots[slot] = rel_path
        parsed_obj = _try_parse_json_object(data)
        declared_format = parsed_obj.get("format") if parsed_obj and isinstance(parsed_obj.get("format"), str) else None
        records.append(
            {
                "path": rel_path,
                "slot": slot,
                "sha256": _sha256_bytes(data),
                "size_bytes": len(data),
                "format": declared_format,
            }
        )

    index_payload = _build_index_payload(records, slots)
    index_bytes = (json.dumps(index_payload, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    sums_bytes = _build_sha256sums_bytes(records)

    all_files: List[Tuple[str, bytes]] = sorted(
        [(rel, members[rel][1]) for rel in members]
        + [("SHA256SUMS", sums_bytes), ("archive-index.json", index_bytes)],
        key=lambda item: item[0],
    )

    if use_zip:
        out.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for rel_path, payload in all_files:
                info = zipfile.ZipInfo(filename=rel_path, date_time=FIXED_ZIP_TIMESTAMP)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                zf.writestr(info, payload)
        out.write_bytes(buf.getvalue())
    else:
        out.mkdir(parents=True, exist_ok=False)
        for rel_path, payload in all_files:
            target = out / rel_path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)

    return {
        "format": ARCHIVE_INDEX_FORMAT,
        "archive_path": str(out),
        "archive_type": "zip" if use_zip else "directory",
        "artifact_count": len(records),
        "total_bytes": index_payload["total_bytes"],
        "index_sha256": index_payload["index_sha256"],
        "slots": slots,
    }

def _load_archive_entries(archive_path: Path) -> Tuple[str, Dict[str, bytes]]:
    if archive_path.is_symlink():
        raise AblationArchiveError("symlink-forbidden", f"archive path must not be a symlink: {archive_path}")
    if not archive_path.exists():
        raise AblationArchiveError("missing-archive", f"archive does not exist: {archive_path}")
    if archive_path.is_file():
        entries: Dict[str, bytes] = {}
        try:
            with zipfile.ZipFile(archive_path, mode="r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        stripped = info.filename.rstrip("/")
                        if stripped:
                            _validate_member_path(stripped)
                        continue
                    name = _validate_member_path(info.filename)
                    if name in entries:
                        raise AblationArchiveError("duplicate-entry", f"duplicate zip entry: {name}")
                    entries[name] = zf.read(info)
        except zipfile.BadZipFile as exc:
            raise AblationArchiveError("invalid-zip", f"invalid zip archive: {archive_path}") from exc
        return "zip", entries

    if archive_path.is_dir():
        entries = {}
        for root_dir, _dirs, files in os.walk(archive_path, followlinks=False):
            root_path = Path(root_dir)
            if root_path.is_symlink():
                raise AblationArchiveError("symlink-forbidden", f"symlinked directory in archive: {root_path}")
            for d in _dirs:
                d_path = root_path / d
                if d_path.is_symlink():
                    raise AblationArchiveError("symlink-forbidden", f"symlinked subdirectory in archive: {d_path}")
            for fname in files:
                full = root_path / fname
                if full.is_symlink():
                    raise AblationArchiveError("symlink-forbidden", f"symlinked file in archive: {full}")
                rel = full.relative_to(archive_path).as_posix()
                rel = _validate_member_path(rel)
                entries[rel] = full.read_bytes()
        return "directory", entries

    raise AblationArchiveError("invalid-archive", f"unsupported archive path: {archive_path}")

def verify_ablation_archive(archive_path: Union[str, Path]) -> Dict[str, Any]:
    """Verify a directory or ``.zip`` ablation archive bundle."""
    target = Path(archive_path)
    archive_type, entries = _load_archive_entries(target)

    errors: List[Dict[str, str]] = []
    warnings: List[str] = []

    def fail(code: str, path: str, message: str) -> None:
        errors.append({"code": code, "path": path, "message": message})

    if "archive-index.json" not in entries:
        fail("missing-index", "archive-index.json", "archive-index.json missing from archive")
    if "SHA256SUMS" not in entries:
        fail("missing-sums", "SHA256SUMS", "SHA256SUMS missing from archive")

    index_obj: Optional[Dict[str, Any]] = None
    if "archive-index.json" in entries:
        parsed = _try_parse_json_object(entries["archive-index.json"])
        if parsed is None:
            fail("invalid-index", "archive-index.json", "archive-index.json is not a JSON object")
        else:
            index_obj = parsed
            if index_obj.get("format") != ARCHIVE_INDEX_FORMAT:
                fail("invalid-index-format", "archive-index.json", f"unexpected index format: {index_obj.get('format')!r}")
            rec_sha = index_obj.get("index_sha256")
            if not _is_hex64(rec_sha):
                fail("invalid-index-digest", "archive-index.json", "index_sha256 must be lowercase 64-hex")
            else:
                body = {k: v for k, v in index_obj.items() if k != "index_sha256"}
                if _sha256_bytes(_canonical_json_bytes(body)) != rec_sha:
                    fail("index-tampered", "archive-index.json", "index_sha256 verification failed")

    sums_map: Dict[str, str] = {}
    if "SHA256SUMS" in entries:
        try:
            sums_map = _parse_sha256sums(entries["SHA256SUMS"])
        except AblationArchiveError as exc:
            fail(exc.code, "SHA256SUMS", exc.message)

    indexed_records: Dict[str, Dict[str, Any]] = {}
    if index_obj is not None:
        raw_artifacts = index_obj.get("artifacts")
        if not isinstance(raw_artifacts, list):
            fail("invalid-index", "archive-index.json", "artifacts must be a list")
        else:
            for item in raw_artifacts:
                if not isinstance(item, dict) or not isinstance(item.get("path"), str):
                    fail("invalid-index", "archive-index.json", "malformed artifact record")
                    continue
                try:
                    rel = _validate_member_path(item["path"])
                except AblationArchiveError as exc:
                    fail(exc.code, str(item["path"]), exc.message)
                    continue
                if rel in indexed_records:
                    fail("duplicate-index-entry", rel, "duplicate artifact entry in archive-index.json")
                    continue
                indexed_records[rel] = item

    # Check SHA256SUMS parity with archive-index.json.
    if index_obj is not None and "SHA256SUMS" in entries and not any(e["code"] == "invalid-sums" for e in errors):
        indexed_shas = {rel: rec.get("sha256") for rel, rec in indexed_records.items()}
        if set(sums_map.keys()) != set(indexed_shas.keys()):
            fail("sums-index-mismatch", "SHA256SUMS", "SHA256SUMS paths do not match archive-index.json")
        else:
            for rel, s_sha in sums_map.items():
                if s_sha != indexed_shas.get(rel):
                    fail("sums-index-mismatch", rel, "SHA256SUMS digest disagrees with archive-index.json")

    # Check member digests, sizes, missing, and unexpected files.
    expected_paths = set(indexed_records.keys())
    actual_artifact_paths = set(entries.keys()) - {"archive-index.json", "SHA256SUMS"}

    for rel in sorted(expected_paths - actual_artifact_paths):
        fail("missing-artifact", rel, "indexed artifact missing from archive")
    for rel in sorted(actual_artifact_paths - expected_paths):
        fail("unexpected-artifact", rel, "unexpected file present in archive")

    parsed_slots: Dict[str, Dict[str, Any]] = {}
    for rel in sorted(expected_paths & actual_artifact_paths):
        data = entries[rel]
        actual_sha = _sha256_bytes(data)
        rec = indexed_records[rel]
        expected_sha = rec.get("sha256")
        expected_size = rec.get("size_bytes")
        if actual_sha != expected_sha:
            fail("digest-mismatch", rel, f"SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")
        if type(expected_size) is not int or len(data) != expected_size:
            fail("size-mismatch", rel, f"size mismatch: expected {expected_size}, got {len(data)}")
        slot = rec.get("slot")
        if slot in TYPED_SLOTS:
            parsed_obj = _try_parse_json_object(data)
            if parsed_obj is None:
                fail("invalid-json", rel, f"typed slot {slot} must be a JSON object")
            else:
                expected_fmt = SLOT_EXPECTED_FORMATS[slot]
                actual_fmt = parsed_obj.get("format")
                if actual_fmt != expected_fmt:
                    fail("schema-mismatch", rel, f"slot {slot} expected format {expected_fmt!r}, got {actual_fmt!r}")
                parsed_slots[slot] = parsed_obj

    # Cross-artifact consistency checks when present.
    spec_sha_values: List[Tuple[str, str]] = []
    data_id_values: List[Tuple[str, str]] = []
    role_run_ids: Dict[str, List[Tuple[str, str]]] = {"source": [], "control": [], "treatment": []}

    for slot, obj in sorted(parsed_slots.items()):
        s_sha = _extract_spec_sha256(obj)
        if s_sha is not None:
            spec_sha_values.append((slot, s_sha))
        d_id = _extract_data_identity(obj)
        if d_id is not None:
            data_id_values.append((slot, d_id))
        extracted = _extract_role_run_ids(obj)
        for role in ("source", "control", "treatment"):
            for r_id in extracted[role]:
                role_run_ids[role].append((slot, r_id))

    if len({sha for _slot, sha in spec_sha_values}) > 1:
        fail("spec-sha-mismatch", "archive", f"conflicting spec_sha256 across slots: {spec_sha_values}")
    if len({did for _slot, did in data_id_values}) > 1:
        fail("data-identity-mismatch", "archive", f"conflicting data_identity across slots: {data_id_values}")

    for role in ("source", "control", "treatment"):
        pairs = sorted(set(role_run_ids[role]))
        distinct_ids = sorted({r_id for _slot, r_id in pairs})
        if len(distinct_ids) > 1:
            fail(
                "run-id-mismatch",
                "archive",
                f"conflicting {role} run_id across slots: {pairs}",
            )

    valid = len(errors) == 0
    result_body: Dict[str, Any] = {
        "format": ARCHIVE_VERIFY_FORMAT,
        "valid": valid,
        "quality_passed": False,
        "archive_path": str(target),
        "archive_type": archive_type,
        "artifact_count": len(actual_artifact_paths),
        "indexed_artifact_count": len(indexed_records),
        "index_sha256": index_obj.get("index_sha256") if isinstance(index_obj, dict) else None,
        "slots": index_obj.get("slots") if isinstance(index_obj, dict) else {},
        "errors": errors,
        "warnings": warnings,
    }
    result_sha256 = _sha256_bytes(_canonical_json_bytes(result_body))
    return {**result_body, "verify_sha256": result_sha256}

def inspect_ablation_archive(archive_path: Union[str, Path], *, as_markdown: bool = False) -> str:
    """Inspect archive index and metadata without extracting members to disk."""
    target = Path(archive_path)
    archive_type, entries = _load_archive_entries(target)
    if "archive-index.json" not in entries:
        raise AblationArchiveError("missing-index", "archive-index.json missing from archive")
    index_obj = _try_parse_json_object(entries["archive-index.json"])
    if index_obj is None:
        raise AblationArchiveError("invalid-index", "archive-index.json is not a JSON object")

    summary = {
        "format": index_obj.get("format"),
        "archive_path": str(target),
        "archive_type": archive_type,
        "index_sha256": index_obj.get("index_sha256"),
        "artifact_count": index_obj.get("artifact_count"),
        "total_bytes": index_obj.get("total_bytes"),
        "slots": index_obj.get("slots", {}),
        "artifacts": index_obj.get("artifacts", []),
    }
    if not as_markdown:
        return json.dumps(summary, sort_keys=True, ensure_ascii=False, indent=2)

    lines = [
        f"# Ablation Archive Inspection: `{target.name}`",
        "",
        f"- **Type:** `{archive_type}`",
        f"- **Index SHA-256:** `{summary['index_sha256']}`",
        f"- **Artifacts:** `{summary['artifact_count']}` (`{summary['total_bytes']}` bytes)",
        "",
        "| Path | Slot | Format | Size (bytes) | SHA-256 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for art in summary["artifacts"]:
        lines.append(
            f"| `{art.get('path')}` | `{art.get('slot') or '-'}` | `{art.get('format') or '-'}` | "
            f"{art.get('size_bytes')} | `{str(art.get('sha256', ''))[:12]}...` |"
        )
    return "\n".join(lines) + "\n"

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pack, verify, and inspect deterministic T4 ablation archives (pure stdlib).",
        allow_abbrev=False,
    )
    sub = p.add_subparsers(dest="command", required=True)

    pack_p = sub.add_parser("pack", help="Pack ablation artifacts into a directory or .zip bundle")
    pack_p.add_argument("--out", required=True, help="Output directory or .zip path (refuses overwrite)")
    pack_p.add_argument("--zip", action="store_true", help="Force .zip bundle output")
    pack_p.add_argument("--dir", action="store_true", help="Force directory bundle output")
    pack_p.add_argument("--ablation-spec", default=None)
    pack_p.add_argument("--manifest", default=None)
    pack_p.add_argument("--dry-run-report", default=None)
    pack_p.add_argument("--panel-trend", default=None)
    pack_p.add_argument("--audit-verdict", default=None)
    pack_p.add_argument("--extra", action="append", default=[], help="Extra artifact path (repeatable)")

    verify_p = sub.add_parser("verify", help="Verify a directory or .zip ablation archive")
    verify_p.add_argument("archive", help="Path to archive directory or .zip file")

    inspect_p = sub.add_parser("inspect", help="Inspect archive index metadata without extracting")
    inspect_p.add_argument("archive", help="Path to archive directory or .zip file")
    inspect_p.add_argument("--markdown", action="store_true", help="Render Markdown summary")
    return p

def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "pack":
            if args.zip and args.dir:
                raise AblationArchiveError("invalid-args", "cannot specify both --zip and --dir")
            as_zip: Optional[bool] = True if args.zip else (False if args.dir else None)
            receipt = pack_ablation_archive(
                args.out,
                as_zip=as_zip,
                ablation_spec=args.ablation_spec,
                manifest=args.manifest,
                dry_run_report=args.dry_run_report,
                panel_trend=args.panel_trend,
                audit_verdict=args.audit_verdict,
                extra_artifacts=args.extra,
            )
            sys.stdout.write(json.dumps(receipt, sort_keys=True, ensure_ascii=False, indent=2) + "\n")
            return 0

        if args.command == "verify":
            report = verify_ablation_archive(args.archive)
            sys.stdout.write(json.dumps(report, sort_keys=True, ensure_ascii=False, indent=2) + "\n")
            return 0 if report["valid"] else 1

        if args.command == "inspect":
            output = inspect_ablation_archive(args.archive, as_markdown=args.markdown)
            sys.stdout.write(output)
            return 0

        raise AblationArchiveError("invalid-command", f"unknown command: {args.command}")
    except AblationArchiveError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2

if __name__ == "__main__":
    sys.exit(main())
