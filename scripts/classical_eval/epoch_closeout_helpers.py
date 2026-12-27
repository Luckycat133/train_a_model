from __future__ import annotations
import hashlib
import os
import tempfile
_CHUNK_SIZE = 65536
_CHUNK_SIZE = 65536
"""Helper loaders, metric calculators, and artifact writers for epoch closeout."""

import json
import math
from pathlib import Path
from typing import Any, Dict


class CloseoutError(ValueError):
    """Raised when epoch closeout bundling or verification fails."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


EpochCloseoutError = CloseoutError


def _is_strict_int(value: Any) -> bool:
    return type(value) is int


def _is_strict_int(value: Any) -> bool:
    return type(value) is int

def _strict_int(value: Any, default: int = 0) -> int:
    return value if type(value) is int else default

def _reject_non_finite(token: str) -> None:
    raise ValueError(f"non-finite JSON constant not allowed: {token}")

def _loads_strict_json(raw: str) -> Any:
    return json.loads(raw, parse_constant=_reject_non_finite)

def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))

def _sha256_file(path: Path) -> str:
    import hashlib
    d = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            c = fh.read(65536)
            if not c: break
            d.update(c)
    return d.hexdigest()

def _atomic_write_bytes(target_path: Path, data: bytes) -> None:
    import os, tempfile
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target_path.name}.", suffix=".tmp", dir=str(target_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            view = memoryview(data)
            written = 0
            while written < len(data):
                written += fh.write(view[written:])
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        try:
            if tmp_path.exists(): tmp_path.unlink()
        except OSError:
            pass
        raise

def _strict_int(value: Any, default: int = 0) -> int:
    if type(value) is int:
        return value
    return default

def _reject_non_finite(token: str) -> None:
    raise ValueError(f"non-finite JSON constant not allowed: {token}")

def _loads_strict_json(raw: str) -> Any:
    return json.loads(raw, parse_constant=_reject_non_finite)

def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )

def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()

def _atomic_write_bytes(target_path: Path, data: bytes) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            view = memoryview(data)
            written = 0
            while written < len(data):
                written += fh.write(view[written:])
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(target_path))
    except Exception:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise

def _load_json_object(path: Path, label: str) -> Dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
        data = _loads_strict_json(raw)
    except Exception as exc:
        raise EpochCloseoutError("invalid-json", f"failed to read {label} from {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise EpochCloseoutError("invalid-json", f"{label} at {path} must be a JSON object")
    return data

