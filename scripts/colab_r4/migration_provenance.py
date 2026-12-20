"""Pure-stdlib cross-runtime weights-only stage migration provenance checker.

Constructs and verifies canonical, tamper-evident ``t4-migration-receipt-v1``
provenance receipts for weights-only migrations across incompatible runtime
policies (for example, cuDNN/CUDA/PyTorch drift), enforcing strict run, fingerprint,
and namespace isolation plus leak checks.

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
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.colab_r4.receipt_validator import scan_text_for_leaks  # noqa: E402

RECEIPT_FORMAT = "t4-migration-receipt-v1"
REPORT_FORMAT = "t4-migration-provenance-v1"
MIGRATION_MODE = "weights_only"

_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_HEX = re.compile(r"[0-9a-f]+\Z")
_RUNTIME_POLICY_KEYS = ("cudnn_version", "cuda_runtime", "torch_version", "device_name")


class MigrationProvenanceError(ValueError):
    """Raised on usage or I/O errors during receipt building or verification."""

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


def _is_lowercase_hex(value: Any) -> bool:
    return isinstance(value, str) and bool(value) and bool(_HEX.fullmatch(value))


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


def _normalize_runtime_policy(policy: Optional[Dict[str, Any]]) -> Dict[str, Optional[str]]:
    if not isinstance(policy, dict):
        return {key: None for key in _RUNTIME_POLICY_KEYS}
    normalized: Dict[str, Optional[str]] = {}
    for key in _RUNTIME_POLICY_KEYS:
        val = policy.get(key)
        if val is None:
            normalized[key] = None
        elif isinstance(val, str) and val.strip():
            normalized[key] = val.strip()
        else:
            normalized[key] = str(val)
    return normalized


def _make_error(code: str, field: str, message: str) -> Dict[str, str]:
    return {"code": code, "field": field, "message": message}


def _make_warning(code: str, field: str, message: str) -> Dict[str, str]:
    return {"code": code, "field": field, "message": message}


def _compute_runtime_diff(
    parent_policy: Dict[str, Any],
    target_policy: Dict[str, Any],
) -> Tuple[Dict[str, Dict[str, Optional[str]]], List[str]]:
    p_norm = _normalize_runtime_policy(parent_policy)
    t_norm = _normalize_runtime_policy(target_policy)
    diff: Dict[str, Dict[str, Optional[str]]] = {}
    changed_keys: List[str] = []
    for key in _RUNTIME_POLICY_KEYS:
        p_val = p_norm[key]
        t_val = t_norm[key]
        if p_val != t_val:
            diff[key] = {"parent": p_val, "target": t_val}
            changed_keys.append(key)
    return diff, changed_keys


def _normalize_run_id(value: str) -> str:
    return value.strip()


def _normalize_fingerprint(value: str) -> str:
    return value.strip().lower()


def _normalize_namespace(value: str) -> str:
    text = value.strip().lower()
    if "://" in text:
        scheme, rest = text.split("://", 1)
        rest = re.sub(r"/+", "/", rest).rstrip("/")
        return f"{scheme}://{rest}"
    return re.sub(r"/+", "/", text).rstrip("/")


def build_migration_receipt(
    *,
    parent_run_id: str,
    parent_updates: int,
    parent_tokens: int,
    parent_sha256: str,
    parent_fingerprint: str,
    parent_namespace: str,
    parent_runtime_policy: Optional[Dict[str, Any]] = None,
    parent_complete: bool = True,
    target_run_id: str,
    target_fingerprint: str,
    target_namespace: str,
    target_runtime_policy: Optional[Dict[str, Any]] = None,
    migration_mode: str = MIGRATION_MODE,
    optimizer_state_carried: bool = False,
    scheduler_state_carried: bool = False,
    data_stream_position_carried: bool = False,
    reason: Optional[str] = None,
) -> Dict[str, Any]:
    """Construct a canonical, tamper-evident ``t4-migration-receipt-v1`` receipt."""
    parent_policy = _normalize_runtime_policy(parent_runtime_policy)
    target_policy = _normalize_runtime_policy(target_runtime_policy)

    body: Dict[str, Any] = {
        "format": RECEIPT_FORMAT,
        "quality_passed": False,
        "parent": {
            "run_id": parent_run_id,
            "updates": parent_updates,
            "tokens": parent_tokens,
            "sha256": parent_sha256,
            "fingerprint": parent_fingerprint,
            "namespace": parent_namespace,
            "complete": parent_complete,
            "immutable": True,
            "runtime_policy": parent_policy,
        },
        "target": {
            "run_id": target_run_id,
            "fingerprint": target_fingerprint,
            "namespace": target_namespace,
            "migration_mode": migration_mode,
            "optimizer_state_carried": optimizer_state_carried,
            "scheduler_state_carried": scheduler_state_carried,
            "data_stream_position_carried": data_stream_position_carried,
            "runtime_policy": target_policy,
            "reason": reason,
        },
        "isolation": {
            "distinct_run_id": _normalize_run_id(parent_run_id) != _normalize_run_id(target_run_id),
            "distinct_fingerprint": _normalize_fingerprint(parent_fingerprint) != _normalize_fingerprint(target_fingerprint),
            "distinct_namespace": _normalize_namespace(parent_namespace) != _normalize_namespace(target_namespace),
            "parent_checkpoint_immutable": True,
        },
    }
    receipt: Dict[str, Any] = copy.deepcopy(body)
    receipt["receipt_sha256"] = _sha256_bytes(_canonical_json_bytes(body))
    return receipt


def verify_migration_provenance(
    receipt: Any,
    *,
    expected_parent_sha256: Optional[str] = None,
    require_runtime_drift: bool = False,
) -> Dict[str, Any]:
    """Strictly validate a ``t4-migration-receipt-v1`` provenance receipt."""
    errors: List[Dict[str, str]] = []
    warnings: List[Dict[str, str]] = []

    if not isinstance(receipt, dict):
        errors.append(_make_error("invalid-type", "receipt", "receipt must be a JSON object"))
        body: Dict[str, Any] = {
            "format": REPORT_FORMAT,
            "receipt_format": None,
            "ok": False,
            "quality_passed": False,
            "errors": errors,
            "warnings": warnings,
            "runtime_diff": {},
            "runtime_drift_detected": False,
        }
        body["report_sha256"] = _sha256_bytes(_canonical_json_bytes(body))
        return body

    fmt = receipt.get("format")
    if fmt != RECEIPT_FORMAT:
        errors.append(
            _make_error("schema-mismatch", "format", f"unsupported receipt format: {fmt!r}")
        )

    if "quality_passed" in receipt and receipt.get("quality_passed") is not False:
        errors.append(
            _make_error("policy-violation", "quality_passed", "quality_passed must be False")
        )

    # Canonical receipt_sha256 verification when present.
    if "receipt_sha256" not in receipt or receipt.get("receipt_sha256") is None:
        warnings.append(
            _make_warning(
                "missing-receipt-sha256",
                "receipt_sha256",
                "receipt_sha256 is omitted; integrity digest could not be verified",
            )
        )
    else:
        receipt_sha = receipt.get("receipt_sha256")
        if not _is_hex64(receipt_sha):
            errors.append(
                _make_error("invalid-sha256", "receipt_sha256", "receipt_sha256 must be lowercase 64-hex")
            )
        else:
            without_digest = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
            expected_digest = _sha256_bytes(_canonical_json_bytes(without_digest))
            if expected_digest != receipt_sha:
                errors.append(
                    _make_error(
                        "digest-mismatch",
                        "receipt_sha256",
                        "receipt_sha256 does not match canonical receipt body",
                    )
                )

    parent = receipt.get("parent")
    target = receipt.get("target")
    if not isinstance(parent, dict):
        errors.append(_make_error("invalid-type", "parent", "parent must be an object"))
        parent = {}
    if not isinstance(target, dict):
        errors.append(_make_error("invalid-type", "target", "target must be an object"))
        target = {}

    # Parent checkpoint identity checks.
    parent_run_id = parent.get("run_id")
    if not _is_non_empty_str(parent_run_id):
        errors.append(_make_error("invalid-parent", "parent.run_id", "parent.run_id must be non-empty str"))

    if not _is_strict_bool(parent.get("complete")) or parent.get("complete") is not True:
        errors.append(
            _make_error("incomplete-parent", "parent.complete", "parent checkpoint must have complete is True")
        )

    parent_sha = parent.get("sha256")
    if not _is_hex64(parent_sha):
        errors.append(
            _make_error("invalid-sha256", "parent.sha256", "parent.sha256 must be lowercase 64-hex")
        )
    elif expected_parent_sha256 is not None and parent_sha != expected_parent_sha256:
        errors.append(
            _make_error(
                "parent-sha-mismatch",
                "parent.sha256",
                f"parent.sha256 {parent_sha} != expected {expected_parent_sha256}",
            )
        )

    parent_fp = parent.get("fingerprint")
    if not _is_lowercase_hex(parent_fp):
        errors.append(
            _make_error("invalid-fingerprint", "parent.fingerprint", "parent.fingerprint must be lowercase hex")
        )

    parent_ns = parent.get("namespace")
    if not _is_non_empty_str(parent_ns):
        errors.append(
            _make_error("invalid-namespace", "parent.namespace", "parent.namespace must be non-empty str")
        )

    for counter_field in ("updates", "tokens"):
        val = parent.get(counter_field)
        if not _is_strict_int(val) or val < 0:
            errors.append(
                _make_error(
                    "invalid-counter",
                    f"parent.{counter_field}",
                    f"parent.{counter_field} must be a non-negative int",
                )
            )

    # Target migration mode and weights-only invariants.
    target_run_id = target.get("run_id")
    if not _is_non_empty_str(target_run_id):
        errors.append(_make_error("invalid-target", "target.run_id", "target.run_id must be non-empty str"))

    target_fp = target.get("fingerprint")
    if not _is_lowercase_hex(target_fp):
        errors.append(
            _make_error("invalid-fingerprint", "target.fingerprint", "target.fingerprint must be lowercase hex")
        )

    target_ns = target.get("namespace")
    if not _is_non_empty_str(target_ns):
        errors.append(
            _make_error("invalid-namespace", "target.namespace", "target.namespace must be non-empty str")
        )

    migration_mode = target.get("migration_mode")
    if migration_mode != MIGRATION_MODE:
        errors.append(
            _make_error(
                "invalid-migration-mode",
                "target.migration_mode",
                f"migration_mode must be {MIGRATION_MODE!r}, got {migration_mode!r}",
            )
        )

    for carried_field in (
        "optimizer_state_carried",
        "scheduler_state_carried",
        "data_stream_position_carried",
    ):
        val = target.get(carried_field)
        if not _is_strict_bool(val):
            errors.append(
                _make_error(
                    "invalid-type",
                    f"target.{carried_field}",
                    f"target.{carried_field} must be a boolean",
                )
            )
        elif val is not False:
            errors.append(
                _make_error(
                    "state-carryover-forbidden",
                    f"target.{carried_field}",
                    f"target.{carried_field} must be False for weights-only cross-runtime migration",
                )
            )

    # Isolation invariants (detect run/fingerprint/namespace reuse).
    if _is_non_empty_str(parent_run_id) and _is_non_empty_str(target_run_id):
        if _normalize_run_id(parent_run_id) == _normalize_run_id(target_run_id):
            errors.append(
                _make_error("run-id-collision", "target.run_id", "target.run_id must differ from parent.run_id")
            )

    if _is_lowercase_hex(parent_fp) and _is_lowercase_hex(target_fp):
        if _normalize_fingerprint(parent_fp) == _normalize_fingerprint(target_fp):
            errors.append(
                _make_error(
                    "fingerprint-reuse",
                    "target.fingerprint",
                    "target.fingerprint must differ from parent.fingerprint (forged reuse detected)",
                )
            )

    if _is_non_empty_str(parent_ns) and _is_non_empty_str(target_ns):
        if _normalize_namespace(parent_ns) == _normalize_namespace(target_ns):
            errors.append(
                _make_error(
                    "namespace-collision",
                    "target.namespace",
                    "target.namespace must differ from parent.namespace",
                )
            )

    isolation = receipt.get("isolation")
    if isinstance(isolation, dict):
        if isolation.get("parent_checkpoint_immutable") is not True:
            warnings.append(
                _make_warning(
                    "parent-immutability-unconfirmed",
                    "isolation.parent_checkpoint_immutable",
                    "parent_checkpoint_immutable should be True",
                )
            )

    # Runtime policy diff.
    parent_policy = parent.get("runtime_policy") if isinstance(parent.get("runtime_policy"), dict) else {}
    target_policy = target.get("runtime_policy") if isinstance(target.get("runtime_policy"), dict) else {}
    runtime_diff, changed_keys = _compute_runtime_diff(parent_policy, target_policy)
    drift_detected = len(changed_keys) > 0

    if require_runtime_drift and not drift_detected:
        errors.append(
            _make_error(
                "missing-runtime-drift",
                "target.runtime_policy",
                "require_runtime_drift is True but no runtime policy difference was detected",
            )
        )

    # Leak scan.
    leak_findings = scan_text_for_leaks(json.dumps(receipt, ensure_ascii=False), artifact="migration-receipt")
    errors.extend(leak_findings)

    report_body: Dict[str, Any] = {
        "format": REPORT_FORMAT,
        "receipt_format": fmt,
        "ok": len(errors) == 0,
        "quality_passed": False,
        "migration_mode": migration_mode,
        "parent_run_id": parent_run_id,
        "target_run_id": target_run_id,
        "parent_sha256": parent_sha,
        "runtime_diff": runtime_diff,
        "runtime_drift_detected": drift_detected,
        "errors": errors,
        "warnings": warnings,
    }
    report: Dict[str, Any] = copy.deepcopy(report_body)
    report["report_sha256"] = _sha256_bytes(_canonical_json_bytes(report_body))
    return report


def _load_json_object(path: Path, label: str) -> Dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except Exception as exc:
        raise MigrationProvenanceError("io-error", f"failed to read {label} from {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise MigrationProvenanceError("io-error", f"{label} at {path} must be a JSON object")
    return data


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Build and verify weights-only cross-runtime migration provenance receipts.",
        allow_abbrev=False,
    )
    sub = p.add_subparsers(dest="subcommand", required=True)

    p_build = sub.add_parser("build-receipt", help="build a canonical t4-migration-receipt-v1 JSON")
    p_build.add_argument("--parent-run-id", required=True)
    p_build.add_argument("--parent-updates", type=int, required=True)
    p_build.add_argument("--parent-tokens", type=int, required=True)
    p_build.add_argument("--parent-sha256", required=True)
    p_build.add_argument("--parent-fingerprint", required=True)
    p_build.add_argument("--parent-namespace", required=True)
    p_build.add_argument("--parent-runtime-policy", default=None, help="JSON string or path")
    p_build.add_argument("--parent-incomplete", action="store_true")
    p_build.add_argument("--target-run-id", required=True)
    p_build.add_argument("--target-fingerprint", required=True)
    p_build.add_argument("--target-namespace", required=True)
    p_build.add_argument("--target-runtime-policy", default=None, help="JSON string or path")
    p_build.add_argument("--migration-mode", default=MIGRATION_MODE)
    p_build.add_argument("--optimizer-state-carried", action="store_true")
    p_build.add_argument("--scheduler-state-carried", action="store_true")
    p_build.add_argument("--data-stream-position-carried", action="store_true")
    p_build.add_argument("--reason", default=None)
    p_build.add_argument("--out", default=None)

    p_verify = sub.add_parser("verify-migration", help="verify a t4-migration-receipt-v1 JSON")
    p_verify.add_argument("path", type=Path)
    p_verify.add_argument("--expected-parent-sha256", default=None)
    p_verify.add_argument("--require-runtime-drift", action="store_true")

    return p


def _parse_policy_arg(raw: Optional[str]) -> Optional[Dict[str, Any]]:
    if raw is None:
        return None
    candidate_path = Path(raw)
    try:
        if candidate_path.is_file():
            data = json.loads(candidate_path.read_text(encoding="utf-8"))
        else:
            data = json.loads(raw)
    except Exception as exc:
        raise MigrationProvenanceError("io-error", f"invalid runtime policy JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise MigrationProvenanceError("usage-error", "runtime policy must be a JSON object")
    return data


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code != 0 else 0

    try:
        if args.subcommand == "build-receipt":
            receipt = build_migration_receipt(
                parent_run_id=args.parent_run_id,
                parent_updates=args.parent_updates,
                parent_tokens=args.parent_tokens,
                parent_sha256=args.parent_sha256,
                parent_fingerprint=args.parent_fingerprint,
                parent_namespace=args.parent_namespace,
                parent_runtime_policy=_parse_policy_arg(args.parent_runtime_policy),
                parent_complete=not args.parent_incomplete,
                target_run_id=args.target_run_id,
                target_fingerprint=args.target_fingerprint,
                target_namespace=args.target_namespace,
                target_runtime_policy=_parse_policy_arg(args.target_runtime_policy),
                migration_mode=args.migration_mode,
                optimizer_state_carried=args.optimizer_state_carried,
                scheduler_state_carried=args.scheduler_state_carried,
                data_stream_position_carried=args.data_stream_position_carried,
                reason=args.reason,
            )
            rendered = json.dumps(receipt, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
            if args.out:
                out_path = Path(args.out)
                if out_path.exists():
                    raise MigrationProvenanceError(
                        "output-exists",
                        f"refusing to overwrite existing file: {out_path}",
                    )
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(rendered, encoding="utf-8")
            else:
                sys.stdout.write(rendered)
            return 0

        if args.subcommand == "verify-migration":
            receipt = _load_json_object(args.path, "migration receipt")
            report = verify_migration_provenance(
                receipt,
                expected_parent_sha256=args.expected_parent_sha256,
                require_runtime_drift=args.require_runtime_drift,
            )
            sys.stdout.write(json.dumps(report, sort_keys=True, ensure_ascii=False, indent=2) + "\n")
            return 0 if report["ok"] else 1

        raise MigrationProvenanceError("usage-error", f"unknown subcommand: {args.subcommand}")
    except MigrationProvenanceError as exc:
        sys.stderr.write(json.dumps({"ok": False, "error": exc.code, "message": exc.message}) + "\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())
