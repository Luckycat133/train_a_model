"""Pure-stdlib zero-FUSE cloud checkpoint and status sync helper.

Designed for ephemeral cloud runtimes (e.g. Colab Tesla T4) where local disk
holds hot training checkpoints and a pluggable :class:`SyncBackend` uploads
snapshots out-of-band without relying on flaky FUSE mounts.

Key safety invariants:
* Zero third-party imports (Python 3.9–3.12 stdlib only).
* Both status and checkpoint uploads consume private identity-checked staging
  files, never live mutable paths. Sources are opened without following links.
* A manager owns one checkpoint stream; remote retention advances only after
  verifying the new size, then retries previously failed superseded-ID trash.
* Staging cleanup is attempted on every exit and failures are observable.
* One worker owns periodic and final flushes. Stop waits within its timeout
  (including the final flush); it never starts an overlapping sync.
"""
from __future__ import annotations

import copy
import os
import shutil
import stat
import tempfile
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Protocol, runtime_checkable

from .artifact_io import file_signature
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
        """Upload a staged status snapshot synchronously; use remote_name, not its temp filename."""
        ...

    def upload_checkpoint(self, staged_path: Path, remote_name: str, *, step: int) -> UploadReceipt:
        """Upload an immutable staged checkpoint snapshot and return its receipt."""
        ...

    def trash_file(self, remote_id: str) -> None:
        """Idempotently trash/delete a superseded remote checkpoint by immutable ID."""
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
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= threading.TIMEOUT_MAX:
        raise ValueError(f"{label} must be a finite positive number")
    return float(value)


def _validate_nonnegative_timeout(value: Optional[float], label: str) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= threading.TIMEOUT_MAX:
        raise ValueError(f"{label} must be a finite non-negative number or None")
    return float(value)


def _stage_atomic_copy(
    source_path: Path, staging_dir: Path, *, step: Optional[int] = None, expected_info=None,
) -> tuple[Path, int]:
    """Stage one regular file, verifying the opened identity and copied size.

    A concurrent atomic replacement/prune before the copy completes is a
    retryable staging failure. After staging, the live name can disappear
    without affecting the backend's snapshot.
    """
    info = source_path.lstat() if expected_info is None else expected_info
    if not stat.S_ISREG(info.st_mode) or info.st_size <= 0:
        raise ValueError(f"{source_path}: sync source must be a nonempty regular file, not a symlink")
    staging_dir.mkdir(parents=True, exist_ok=True)
    nonce = uuid.uuid4().hex[:12]
    label = "status" if step is None else f"step_{step:06d}"
    suffix = ".json" if step is None else ".pt"
    staged_path = staging_dir / f".staged_{label}_{nonce}{suffix}"
    fd, tmp_name = tempfile.mkstemp(dir=str(staging_dir), prefix=f".copy_{label}_", suffix=".tmp")
    tmp_path = Path(tmp_name)
    src_fd = -1
    try:
        # NOFOLLOW prevents a discovery/open symlink swap; NONBLOCK prevents
        # a replaced FIFO from hanging before fstat. The fstat comparison
        # also checks the identity on platforms without NOFOLLOW.
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        src_fd = os.open(source_path, flags)
        with os.fdopen(src_fd, "rb") as src:
            src_fd = -1
            before = os.fstat(src.fileno())
            if not stat.S_ISREG(before.st_mode) or file_signature(info) != file_signature(before):
                raise ValueError(f"{source_path}: sync source changed before staging")
            with os.fdopen(fd, "wb") as dst:
                fd = -1
                shutil.copyfileobj(src, dst, length=_COPY_BUFFER_BYTES)
                dst.flush()
                os.fsync(dst.fileno())
                after = os.fstat(src.fileno())
                if file_signature(before) != file_signature(after):
                    raise ValueError(f"{source_path}: sync source mutated while staging")
                written_bytes = os.fstat(dst.fileno()).st_size
                if written_bytes != before.st_size:
                    raise ValueError(
                        f"{source_path}: staged size {written_bytes} differs from source size {before.st_size}"
                    )
        os.replace(tmp_path, staged_path)
        return staged_path, written_bytes
    except BaseException as exc:
        cleanup_errors = []
        for open_fd in (src_fd, fd):
            if open_fd >= 0:
                try:
                    os.close(open_fd)
                except OSError as cleanup:
                    cleanup_errors.append(str(cleanup))
        for candidate in (tmp_path, staged_path):
            try:
                candidate.unlink()
            except FileNotFoundError:
                pass
            except OSError as cleanup:
                cleanup_errors.append(f"{candidate}: {cleanup}")
        if cleanup_errors and isinstance(exc, Exception):
            raise OSError(f"{exc}; staging cleanup failed: {'; '.join(cleanup_errors)}") from exc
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
        self._checkpoint_root = self._checkpoint_dir.resolve() if self._checkpoint_dir is not None else None
        self._checkpoint_root_identity: Optional[tuple[int, int]] = None
        if self._checkpoint_root is not None:
            try:
                root_info = self._checkpoint_root.stat()
            except OSError:
                pass  # discovery reports inaccessible/missing paths later
            else:
                if stat.S_ISDIR(root_info.st_mode):
                    self._checkpoint_root_identity = (root_info.st_dev, root_info.st_ino)
        self._staging_dir = Path(staging_dir) if staging_dir is not None else None
        self._status_path = Path(status_path) if status_path is not None else None
        self._remote_status_name = remote_status_name
        self._last_uploaded_step = _validate_optional_step(initial_uploaded_step, "initial_uploaded_step")
        self._last_remote_id = _validate_optional_remote_id(initial_remote_id, "initial_remote_id")
        self._last_status_signature: Optional[tuple] = None
        self._pending_trash_ids: list[str] = []
        self._status_upload_count = 0
        self._checkpoint_upload_count = 0
        self._trash_count = 0
        self._error_count = 0
        self._status_error_count = 0
        self._checkpoint_error_count = 0
        self._trash_error_count = 0
        self._cleanup_error_count = 0
        self._last_error: Optional[str] = None
        # I/O is serialized separately; monitoring and backend callbacks can
        # inspect committed counters even when a slow upload is in flight.
        self._lock = threading.Lock()
        self._sync_lock = threading.RLock()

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
    def cleanup_error_count(self) -> int:
        with self._lock:
            return self._cleanup_error_count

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
                "cleanup_error_count": self._cleanup_error_count,
                "pending_trash_ids": list(self._pending_trash_ids),
                "last_error": self._last_error,
            }

    def _record_error(self, category: str, message: str) -> None:
        with self._lock:
            self._error_count += 1
            field_name = f"_{category}_error_count"
            setattr(self, field_name, getattr(self, field_name) + 1)
            self._last_error = message

    def _cleanup_stage(self, path: Path) -> None:
        try:
            path.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            self._record_error("cleanup", f"staging cleanup failed for {path}: {type(exc).__name__}: {exc}")

    def _bind_checkpoint_root(self, root: Path, *, verify_directory=True) -> Path:
        canonical = root.resolve()
        if root.is_symlink():
            try:
                canonical.stat()
            except FileNotFoundError:
                raise ValueError("checkpoint root symlink target is missing") from None
        if self._checkpoint_root is None:
            self._checkpoint_root = canonical
        elif canonical != self._checkpoint_root:
            raise ValueError("checkpoint root differs from this sync manager's bound training stream; use a new manager")
        if verify_directory:
            try:
                info = canonical.stat()
            except FileNotFoundError:
                if self._checkpoint_root_identity is not None:
                    raise ValueError("bound checkpoint root disappeared; use a new manager for a new stream") from None
            else:
                if stat.S_ISDIR(info.st_mode):
                    identity = (info.st_dev, info.st_ino)
                    if self._checkpoint_root_identity is None:
                        self._checkpoint_root_identity = identity
                    elif self._checkpoint_root_identity != identity:
                        raise ValueError("bound checkpoint root directory was replaced; use a new manager")
        return canonical

    def _retry_trash(self) -> None:
        """Retry only verified-superseded IDs, never the current remote pointer."""
        with self._lock:
            pending = list(self._pending_trash_ids)
        for remote_id in pending:
            with self._lock:
                if remote_id == self._last_remote_id:
                    self._pending_trash_ids.remove(remote_id)
                    continue
            try:
                self._backend.trash_file(remote_id)
            except Exception as exc:
                self._record_error("trash", f"failed to trash previous remote {remote_id!r}: {type(exc).__name__}: {exc}")
            else:
                with self._lock:
                    self._pending_trash_ids.remove(remote_id)
                    self._trash_count += 1

    def sync_status_if_changed(self, status_path: Optional[Path | str] = None) -> bool:
        """Upload an immutable status snapshot when its source identity changes."""
        target = Path(status_path) if status_path is not None else self._status_path
        if target is None:
            raise ValueError("status_path must be provided or configured on ZeroFuseSyncManager")
        with self._sync_lock:
            try:
                info = target.lstat()
            except FileNotFoundError:
                return False
            except OSError as exc:
                self._record_error("status", f"status stat failed: {type(exc).__name__}: {exc}")
                return False
            if not stat.S_ISREG(info.st_mode) or info.st_size <= 0:
                self._record_error("status", f"status path is not a nonempty regular file: {target}")
                return False

            remote_name = self._remote_status_name or target.name
            signature = (str(target.absolute()), remote_name, *file_signature(info))
            with self._lock:
                if signature == self._last_status_signature:
                    return False
            staged_path = None
            try:
                stage_root = self._staging_dir or Path(tempfile.gettempdir())
                staged_path, _ = _stage_atomic_copy(target, stage_root, expected_info=info)
                self._backend.upload_status(staged_path, remote_name)
            except Exception as exc:
                self._record_error("status", f"status upload failed: {type(exc).__name__}: {exc}")
                return False
            finally:
                if staged_path is not None:
                    self._cleanup_stage(staged_path)
            with self._lock:
                self._last_status_signature = signature
                self._status_upload_count += 1
            return True

    def sync_latest_checkpoint(
        self,
        checkpoint_dir: Optional[Path | str] = None,
        staging_dir: Optional[Path | str] = None,
    ) -> Optional[UploadReceipt]:
        """Stage, size-verify and rotate the newest checkpoint in one bound stream."""
        ckpt_root = Path(checkpoint_dir) if checkpoint_dir is not None else self._checkpoint_dir
        stage_root = Path(staging_dir) if staging_dir is not None else self._staging_dir
        if ckpt_root is None or stage_root is None:
            raise ValueError("checkpoint_dir and staging_dir must be provided or configured on ZeroFuseSyncManager")

        with self._sync_lock:
            ckpt_root = self._bind_checkpoint_root(ckpt_root, verify_directory=False)
            try:
                ckpt_root = self._bind_checkpoint_root(ckpt_root)
                candidates = checkpoint_candidates(ckpt_root)
                self._bind_checkpoint_root(ckpt_root)
            except (OSError, ValueError) as exc:
                self._record_error("checkpoint", f"checkpoint discovery failed: {type(exc).__name__}: {exc}")
                return None
            if not candidates:
                self._retry_trash()
                return None
            latest_step, latest_path = candidates[-1]
            with self._lock:
                already_uploaded = self._last_uploaded_step is not None and latest_step <= self._last_uploaded_step
            if already_uploaded:
                self._retry_trash()
                return None

            staged_path: Optional[Path] = None
            try:
                staged_path, local_bytes = _stage_atomic_copy(latest_path, stage_root, step=latest_step)
                self._bind_checkpoint_root(ckpt_root)
                raw_receipt = self._backend.upload_checkpoint(staged_path, latest_path.name, step=latest_step)
                receipt = _validate_receipt(raw_receipt, latest_path.name)
                if receipt.remote_bytes != local_bytes:
                    self._record_error("checkpoint", f"remote size mismatch for {latest_path.name}: "
                                       f"expected {local_bytes} bytes, got {receipt.remote_bytes} bytes")
                    return None
            except Exception as exc:
                self._record_error("checkpoint", f"checkpoint upload failed: {type(exc).__name__}: {exc}")
                return None
            finally:
                if staged_path is not None:
                    self._cleanup_stage(staged_path)

            with self._lock:
                previous_remote_id = self._last_remote_id
                self._last_uploaded_step = latest_step
                self._last_remote_id = receipt.remote_id
                self._checkpoint_upload_count += 1
                # A backend may return a reused ID; it must not be deleted
                # even if that ID was pending from a prior failed rotation.
                if receipt.remote_id in self._pending_trash_ids:
                    self._pending_trash_ids.remove(receipt.remote_id)
                if (previous_remote_id is not None and previous_remote_id != receipt.remote_id
                        and previous_remote_id not in self._pending_trash_ids):
                    self._pending_trash_ids.append(previous_remote_id)
            self._retry_trash()
            return receipt

    def run_once(
        self,
        *,
        status_path: Optional[Path | str] = None,
        checkpoint_dir: Optional[Path | str] = None,
        staging_dir: Optional[Path | str] = None,
    ) -> dict[str, Any]:
        """Run one coherent serialized cycle; monitoring does not wait for I/O."""
        eff_status = Path(status_path) if status_path is not None else self._status_path
        eff_ckpt_dir = Path(checkpoint_dir) if checkpoint_dir is not None else self._checkpoint_dir
        eff_staging_dir = Path(staging_dir) if staging_dir is not None else self._staging_dir
        if (eff_ckpt_dir is None) != (eff_staging_dir is None):
            raise ValueError("checkpoint_dir and staging_dir must either both be set or both be omitted")
        with self._sync_lock:
            if eff_ckpt_dir is not None:
                self._bind_checkpoint_root(eff_ckpt_dir, verify_directory=False)  # reject wrong stream before any upload
            status_synced = self.sync_status_if_changed(eff_status) if eff_status is not None else False
            receipt = self.sync_latest_checkpoint(eff_ckpt_dir, eff_staging_dir) if eff_ckpt_dir is not None else None
            stats = self.snapshot()
            return {
                "status_synced": status_synced,
                "checkpoint_synced": receipt is not None,
                "uploaded_step": stats["last_uploaded_step"] if receipt is not None else None,
                "remote_id": receipt.remote_id if receipt is not None else None,
                "remote_bytes": receipt.remote_bytes if receipt is not None else None,
                "quality_passed": False,
                **stats,
            }


@dataclass
class _SyncRun:
    stop_event: threading.Event = field(default_factory=threading.Event)
    thread: Optional[threading.Thread] = None
    final_result: Optional[dict[str, Any]] = None
    final_error: Optional[BaseException] = None


class BackgroundSyncLoop:
    """One daemon owner for periodic and final flushes; bounded stop waits."""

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
        self._lifecycle_lock = threading.Lock()
        self._run: Optional[_SyncRun] = None
        self._cycles = 0
        self._loop_error_count = 0
        self._last_loop_error: Optional[str] = None

    @property
    def manager(self) -> ZeroFuseSyncManager:
        return self._manager

    @property
    def interval_seconds(self) -> float:
        return self._interval_seconds

    @property
    def is_running(self) -> bool:
        with self._lifecycle_lock:
            return self._run is not None and self._run.thread is not None and self._run.thread.is_alive()

    @property
    def cycles(self) -> int:
        with self._lifecycle_lock:
            return self._cycles

    @property
    def loop_error_count(self) -> int:
        with self._lifecycle_lock:
            return self._loop_error_count

    @property
    def last_loop_error(self) -> Optional[str]:
        with self._lifecycle_lock:
            return self._last_loop_error

    def _run_loop(self, run: _SyncRun) -> None:
        while not run.stop_event.is_set():
            try:
                self._manager.run_once()
            except Exception as exc:
                with self._lifecycle_lock:
                    self._loop_error_count += 1
                    self._last_loop_error = f"{type(exc).__name__}: {exc}"
            with self._lifecycle_lock:
                self._cycles += 1
            if run.stop_event.wait(timeout=self._interval_seconds):
                break
        # The SAME worker owns the final flush, including after a caller's
        # stop timeout. No second caller tries to enter a locked backend.
        try:
            run.final_result = self._manager.run_once()
        except BaseException as exc:
            run.final_error = exc

    def _new_run(self, *, flush_only=False) -> _SyncRun:
        run = _SyncRun()
        if flush_only:
            run.stop_event.set()
        run.thread = threading.Thread(target=self._run_loop, args=(run,), name=self._thread_name, daemon=True)
        self._run = run
        run.thread.start()
        return run

    def start(self) -> None:
        """Start a new lifecycle; refuse restart while a prior final flush runs."""
        with self._lifecycle_lock:
            if self._run is not None and self._run.thread.is_alive():
                if self._run.stop_event.is_set():
                    raise RuntimeError("previous background sync is still stopping")
                return
            self._new_run()

    def stop(self, timeout: Optional[float] = 30.0) -> dict[str, Any]:
        """Join the current lifecycle including its one final flush.

        On timeout the worker continues; call stop again to obtain its result.
        Concurrent/repeated stop calls share the same final result until start.
        """
        timeout = _validate_nonnegative_timeout(timeout, "timeout")
        with self._lifecycle_lock:
            run = self._run
            if run is None:
                run = self._new_run(flush_only=True)
            thread = run.thread
            if thread is threading.current_thread():
                raise RuntimeError("a background sync worker cannot stop/join itself")
            run.stop_event.set()
        thread.join(timeout=timeout)
        if thread.is_alive():
            raise TimeoutError("background sync stop timed out; final flush is still pending")
        if run.final_error is not None:
            raise run.final_error
        if run.final_result is None:
            raise RuntimeError("background sync stopped without a final flush result")
        return copy.deepcopy(run.final_result)

    def __enter__(self) -> "BackgroundSyncLoop":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
