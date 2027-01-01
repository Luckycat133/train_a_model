"""Pure-stdlib zero-FUSE cloud checkpoint and status sync helper.

Designed for ephemeral cloud runtimes (e.g. Colab Tesla T4) where local disk
holds hot training checkpoints and a pluggable :class:`SyncBackend` uploads
snapshots out-of-band without relying on flaky FUSE mounts.

Key safety invariants:
* Zero third-party imports (Python 3.9–3.12 stdlib only).
* Atomic staging snapshot: copies the newest committed checkpoint into a
  private staging file before invoking ``backend.upload_checkpoint(...)``, so
  concurrent local ``prune_old_checkpoints`` cannot race mid-upload.
* Size-verified retention: verifies ``receipt.remote_bytes == local_bytes``
  before invoking ``backend.trash_file(previous_remote_id)``.
* Guaranteed cleanup: staging files are always removed in ``finally``.
* Guaranteed final flush: :meth:`BackgroundSyncLoop.stop` wakes the daemon
  thread, joins it, and executes one final ``run_once()`` flush.
"""
from __future__ import annotations

import math
import os
import shutil
import stat
import tempfile
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol, runtime_checkable

from .checkpoints import checkpoint_candidates

_COPY_BUFFER_BYTES = 1024 * 1024


@dataclass(frozen=True)
class UploadReceipt:
    """Receipt returned by :meth:`SyncBackend.upload_checkpoint`."""

    remote_id: str
    remote_bytes: int


@runtime_checkable
class SyncBackend(Protocol):
    """Dependency-injected cloud storage backend (Drive API, S3, GCS, fake)."""

    def upload_status(self, local_path: Path, remote_name: str) -> Any:
        """Upload or update a status JSON file."""
        ...

    def upload_checkpoint(self, staged_path: Path, remote_name: str, *, step: int) -> UploadReceipt:
        """Upload an immutable staged checkpoint snapshot and return its receipt."""
        ...

    def trash_file(self, remote_id: str) -> None:
        """Trash or delete a superseded remote checkpoint by ID."""
        ...


def _validate_optional_step(value: Optional[int], label: str) -> Optional[int]:
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError(f"{label} must be a non-negative integer or None")
    return value


def _validate_optional_remote_id(value: Optional[str], label: str) -> Optional[str]:
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValueError(f"{label} must be a nonblank string or None")
    return value


def _validate_positive_finite(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be a finite positive number")
    return float(value)


def _validate_nonnegative_timeout(value: Optional[float], label: str) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{label} must be a finite non-negative number or None")
    return float(value)


def _fd_signature(info: os.stat_result) -> tuple[int, int, int, int]:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def _stage_atomic_copy(source_path: Path, staging_dir: Path, *, step: int) -> tuple[Path, int]:
    """Copy ``source_path`` into an atomic snapshot inside ``staging_dir``.

    Returns ``(staged_path, local_bytes)``. If any step fails, temporary files
    are cleaned up before re-raising.
    """
    staging_dir.mkdir(parents=True, exist_ok=True)
    nonce = uuid.uuid4().hex[:12]
    staged_path = staging_dir / f".staged_step_{step:06d}_{nonce}.pt"
    fd, tmp_name = tempfile.mkstemp(
        dir=str(staging_dir),
        prefix=f".copy_step_{step:06d}_",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with source_path.open("rb") as src, os.fdopen(fd, "wb") as dst:
            fd = -1  # owned by dst now
            before = os.fstat(src.fileno())
            if not stat.S_ISREG(before.st_mode) or before.st_size <= 0:
                raise ValueError(f"{source_path}: checkpoint must be a nonempty regular file")
            shutil.copyfileobj(src, dst, length=_COPY_BUFFER_BYTES)
            dst.flush()
            os.fsync(dst.fileno())
            after = os.fstat(src.fileno())
            if _fd_signature(before) != _fd_signature(after):
                raise ValueError(f"{source_path}: checkpoint mutated in-place while staging")
            written_bytes = os.fstat(dst.fileno()).st_size
            if written_bytes != before.st_size:
                raise ValueError(
                    f"{source_path}: staged size {written_bytes} differs from source size {before.st_size}"
                )
        os.replace(tmp_path, staged_path)
        return staged_path, written_bytes
    except BaseException:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        for candidate in (tmp_path, staged_path):
            try:
                candidate.unlink()
            except OSError:
                pass
        raise


def _validate_receipt(receipt: Any, remote_name: str) -> UploadReceipt:
    if not isinstance(receipt, UploadReceipt):
        raise TypeError(
            f"backend.upload_checkpoint({remote_name!r}) must return UploadReceipt, "
            f"got {type(receipt).__name__}"
        )
    if not isinstance(receipt.remote_id, str) or not receipt.remote_id.strip():
        raise ValueError(f"backend returned invalid remote_id for {remote_name!r}")
    if type(receipt.remote_bytes) is not int or receipt.remote_bytes < 0:
        raise ValueError(f"backend returned invalid remote_bytes for {remote_name!r}: {receipt.remote_bytes!r}")
    return receipt


class ZeroFuseSyncManager:
    """Thread-safe zero-FUSE status and checkpoint sync state machine."""

    def __init__(
        self,
        backend: SyncBackend,
        *,
        checkpoint_dir: Optional[Path | str] = None,
        staging_dir: Optional[Path | str] = None,
        status_path: Optional[Path | str] = None,
        remote_status_name: Optional[str] = None,
        initial_uploaded_step: Optional[int] = None,
        initial_remote_id: Optional[str] = None,
    ) -> None:
        if not isinstance(backend, SyncBackend):
            raise TypeError("backend must implement SyncBackend protocol")
        if remote_status_name is not None and (
            not isinstance(remote_status_name, str) or not remote_status_name.strip()
        ):
            raise ValueError("remote_status_name must be a nonblank string or None")
        self._backend = backend
        self._checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
        self._staging_dir = Path(staging_dir) if staging_dir is not None else None
        self._status_path = Path(status_path) if status_path is not None else None
        self._remote_status_name = remote_status_name
        self._last_uploaded_step = _validate_optional_step(initial_uploaded_step, "initial_uploaded_step")
        self._last_remote_id = _validate_optional_remote_id(initial_remote_id, "initial_remote_id")
        self._last_status_signature: Optional[tuple[int, int]] = None
        self._status_upload_count = 0
        self._checkpoint_upload_count = 0
        self._trash_count = 0
        self._error_count = 0
        self._status_error_count = 0
        self._checkpoint_error_count = 0
        self._trash_error_count = 0
        self._last_error: Optional[str] = None
        self._lock = threading.Lock()

    @property
    def last_uploaded_step(self) -> Optional[int]:
        with self._lock:
            return self._last_uploaded_step

    @property
    def last_remote_id(self) -> Optional[str]:
        with self._lock:
            return self._last_remote_id

    @property
    def status_upload_count(self) -> int:
        with self._lock:
            return self._status_upload_count

    @property
    def checkpoint_upload_count(self) -> int:
        with self._lock:
            return self._checkpoint_upload_count

    @property
    def trash_count(self) -> int:
        with self._lock:
            return self._trash_count

    @property
    def error_count(self) -> int:
        with self._lock:
            return self._error_count

    @property
    def status_error_count(self) -> int:
        with self._lock:
            return self._status_error_count

    @property
    def checkpoint_error_count(self) -> int:
        with self._lock:
            return self._checkpoint_error_count

    @property
    def trash_error_count(self) -> int:
        with self._lock:
            return self._trash_error_count

    @property
    def last_error(self) -> Optional[str]:
        with self._lock:
            return self._last_error

    def snapshot(self) -> dict[str, Any]:
        """Return a consistent copy of all sync counters and pointers."""
        with self._lock:
            return {
                "last_uploaded_step": self._last_uploaded_step,
                "last_remote_id": self._last_remote_id,
                "status_upload_count": self._status_upload_count,
                "checkpoint_upload_count": self._checkpoint_upload_count,
                "trash_count": self._trash_count,
                "error_count": self._error_count,
                "status_error_count": self._status_error_count,
                "checkpoint_error_count": self._checkpoint_error_count,
                "trash_error_count": self._trash_error_count,
                "last_error": self._last_error,
            }

    def _record_status_error(self, message: str) -> None:
        self._error_count += 1
        self._status_error_count += 1
        self._last_error = message

    def _record_checkpoint_error(self, message: str) -> None:
        self._error_count += 1
        self._checkpoint_error_count += 1
        self._last_error = message

    def _record_trash_error(self, message: str) -> None:
        self._error_count += 1
        self._trash_error_count += 1
        self._last_error = message

    def sync_status_if_changed(self, status_path: Optional[Path | str] = None) -> bool:
        """Upload ``status_path`` only when its ``(mtime_ns, size)`` changes."""
        target = Path(status_path) if status_path is not None else self._status_path
        if target is None:
            raise ValueError("status_path must be provided or configured on ZeroFuseSyncManager")
        with self._lock:
            try:
                info = target.stat()
            except FileNotFoundError:
                return False
            except OSError as exc:
                self._record_status_error(f"status stat failed: {type(exc).__name__}: {exc}")
                return False

            if not stat.S_ISREG(info.st_mode):
                self._record_status_error(f"status path is not a regular file: {target}")
                return False

            signature = (info.st_mtime_ns, info.st_size)
            if signature == self._last_status_signature:
                return False

            remote_name = self._remote_status_name or target.name
            try:
                self._backend.upload_status(target, remote_name)
            except Exception as exc:
                self._record_status_error(f"status upload failed: {type(exc).__name__}: {exc}")
                return False

            self._last_status_signature = signature
            self._status_upload_count += 1
            return True

    def sync_latest_checkpoint(
        self,
        checkpoint_dir: Optional[Path | str] = None,
        staging_dir: Optional[Path | str] = None,
    ) -> Optional[UploadReceipt]:
        """Stage, upload, size-verify, and rotate the newest committed checkpoint.

        Returns the verified :class:`UploadReceipt` if a newer checkpoint was
        uploaded, or ``None`` if no newer checkpoint exists or sync failed.
        """
        ckpt_root = Path(checkpoint_dir) if checkpoint_dir is not None else self._checkpoint_dir
        stage_root = Path(staging_dir) if staging_dir is not None else self._staging_dir
        if ckpt_root is None or stage_root is None:
            raise ValueError("checkpoint_dir and staging_dir must be provided or configured on ZeroFuseSyncManager")

        with self._lock:
            try:
                candidates = checkpoint_candidates(ckpt_root)
            except (OSError, ValueError) as exc:
                self._record_checkpoint_error(f"checkpoint discovery failed: {type(exc).__name__}: {exc}")
                return None

            if not candidates:
                return None

            latest_step, latest_path = candidates[-1]
            if self._last_uploaded_step is not None and latest_step <= self._last_uploaded_step:
                return None

            staged_path: Optional[Path] = None
            try:
                staged_path, local_bytes = _stage_atomic_copy(latest_path, stage_root, step=latest_step)
                raw_receipt = self._backend.upload_checkpoint(
                    staged_path,
                    latest_path.name,
                    step=latest_step,
                )
                receipt = _validate_receipt(raw_receipt, latest_path.name)
                if receipt.remote_bytes != local_bytes:
                    self._record_checkpoint_error(
                        f"remote size mismatch for {latest_path.name}: "
                        f"expected {local_bytes} bytes, got {receipt.remote_bytes} bytes"
                    )
                    return None
            except Exception as exc:
                self._record_checkpoint_error(f"checkpoint upload failed: {type(exc).__name__}: {exc}")
                return None
            finally:
                if staged_path is not None:
                    try:
                        staged_path.unlink()
                    except OSError:
                        pass

            previous_remote_id = self._last_remote_id
            self._last_uploaded_step = latest_step
            self._last_remote_id = receipt.remote_id
            self._checkpoint_upload_count += 1

            if previous_remote_id is not None and previous_remote_id != receipt.remote_id:
                try:
                    self._backend.trash_file(previous_remote_id)
                except Exception as exc:
                    self._record_trash_error(
                        f"failed to trash previous remote {previous_remote_id!r}: {type(exc).__name__}: {exc}"
                    )
                else:
                    self._trash_count += 1

            return receipt

    def run_once(
        self,
        *,
        status_path: Optional[Path | str] = None,
        checkpoint_dir: Optional[Path | str] = None,
        staging_dir: Optional[Path | str] = None,
    ) -> dict[str, Any]:
        """Run one sync cycle over configured (or overridden) status and checkpoint targets."""
        eff_status = Path(status_path) if status_path is not None else self._status_path
        eff_ckpt_dir = Path(checkpoint_dir) if checkpoint_dir is not None else self._checkpoint_dir
        eff_staging_dir = Path(staging_dir) if staging_dir is not None else self._staging_dir
        if (eff_ckpt_dir is None) != (eff_staging_dir is None):
            raise ValueError("checkpoint_dir and staging_dir must either both be set or both be omitted")

        status_synced = self.sync_status_if_changed(eff_status) if eff_status is not None else False
        receipt = (
            self.sync_latest_checkpoint(eff_ckpt_dir, eff_staging_dir)
            if eff_ckpt_dir is not None and eff_staging_dir is not None
            else None
        )
        stats = self.snapshot()
        return {
            "status_synced": status_synced,
            "checkpoint_synced": receipt is not None,
            "uploaded_step": stats["last_uploaded_step"] if receipt is not None else None,
            "remote_id": receipt.remote_id if receipt is not None else None,
            "remote_bytes": receipt.remote_bytes if receipt is not None else None,
            **stats,
        }


class BackgroundSyncLoop:
    """Daemon thread loop around :class:`ZeroFuseSyncManager` with final flush on stop."""

    def __init__(
        self,
        manager: ZeroFuseSyncManager,
        *,
        interval_seconds: float = 30.0,
        thread_name: str = "inkcat-zero-fuse-sync",
    ) -> None:
        if not isinstance(manager, ZeroFuseSyncManager):
            raise TypeError("manager must be a ZeroFuseSyncManager instance")
        self._manager = manager
        self._interval_seconds = _validate_positive_finite(interval_seconds, "interval_seconds")
        if not isinstance(thread_name, str) or not thread_name.strip():
            raise ValueError("thread_name must be a nonblank string")
        self._thread_name = thread_name
        self._stop_event = threading.Event()
        self._lifecycle_lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._cycles = 0

    @property
    def manager(self) -> ZeroFuseSyncManager:
        return self._manager

    @property
    def interval_seconds(self) -> float:
        return self._interval_seconds

    @property
    def is_running(self) -> bool:
        with self._lifecycle_lock:
            return self._thread is not None and self._thread.is_alive()

    @property
    def cycles(self) -> int:
        with self._lifecycle_lock:
            return self._cycles

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._manager.run_once()
            except Exception:
                pass
            with self._lifecycle_lock:
                self._cycles += 1
            if self._stop_event.wait(timeout=self._interval_seconds):
                break

    def start(self) -> None:
        """Start the background daemon sync thread (idempotent if already running)."""
        with self._lifecycle_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            thread = threading.Thread(
                target=self._run_loop,
                name=self._thread_name,
                daemon=True,
            )
            self._thread = thread
            thread.start()

    def stop(self, timeout: Optional[float] = 30.0) -> dict[str, Any]:
        """Signal stop, join the daemon thread, and perform one guaranteed final flush."""
        timeout = _validate_nonnegative_timeout(timeout, "timeout")
        with self._lifecycle_lock:
            self._stop_event.set()
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)
        with self._lifecycle_lock:
            if self._thread is thread and (thread is None or not thread.is_alive()):
                self._thread = None
        return self._manager.run_once()

    def __enter__(self) -> "BackgroundSyncLoop":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
