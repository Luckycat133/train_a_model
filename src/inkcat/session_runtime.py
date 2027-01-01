"""Pure runner progress accounting and same-host session writer exclusion."""
from __future__ import annotations

import contextlib
import errno
import hashlib
import os
import stat
import tempfile
from collections.abc import Mapping
from pathlib import Path

_PROGRESS_SCHEMA = "inkcat-runner-progress-v1"


class CyclicTargetCounter:
    """Exact prefix/cycle target counts, independent of batching and huge cursors."""
    def __init__(self, counts):
        self.prefix = [0]
        for count in counts:
            if type(count) is not int or count <= 0:
                raise ValueError("training target counts must be positive integers")
            self.prefix.append(self.prefix[-1] + count)
        if len(self.prefix) == 1:
            raise ValueError("training target counter requires nonempty data")

    def __call__(self, cursor: int) -> int:
        if type(cursor) is not int or cursor < 0:
            raise ValueError("training cursor must be a non-negative integer")
        cycles, tail = divmod(cursor, len(self.prefix) - 1)
        return cycles * self.prefix[-1] + self.prefix[tail]


def new_progress_ledger(stage: str, *, step: int, cursor: int, tokens: int, micro_batch: int, grad_accum: int) -> dict:
    """Bind the base of one session segment; batch sizes may change next session."""
    return {"schema_version": _PROGRESS_SCHEMA, "stage": stage, "base_step": step,
            "base_cursor": cursor, "base_tokens": tokens, "micro_batch": micro_batch, "grad_accum": grad_accum}


def verify_progress_ledger(meta, *, stage: str, step: int, cursor: int, tokens: int, target_counter,
                           token_basis: str) -> str:
    """Check committed deltas against source targets, retaining explicit old-format limits."""
    if "progress_ledger" not in meta:
        # Old fingerprinted checkpoints with exact shifted counters can still
        # prove cumulative target count from the same deterministic data order.
        if meta.get("resume_context") is not None and token_basis == "shifted_targets":
            if tokens != target_counter(cursor):
                raise ValueError("checkpoint legacy target count differs from training cursor")
            return "legacy_cursor_targets_verified"
        return "legacy_cursor_only"
    ledger = meta["progress_ledger"]
    if (not isinstance(ledger, Mapping) or set(ledger) != {"schema_version", "stage", "base_step", "base_cursor",
                                                         "base_tokens", "micro_batch", "grad_accum"}
            or ledger["schema_version"] != _PROGRESS_SCHEMA or ledger["stage"] != stage):
        raise ValueError("invalid checkpoint progress ledger schema/stage")
    if meta.get("resume_context") is None:
        raise ValueError("checkpoint progress ledger requires a training data fingerprint")
    for key in ("base_step", "base_cursor", "base_tokens", "micro_batch", "grad_accum"):
        value = ledger[key]
        if type(value) is not int or value < (1 if key in ("micro_batch", "grad_accum") else 0):
            raise ValueError(f"invalid checkpoint progress ledger {key}")
    base_step, base_cursor, base_tokens = (ledger[key] for key in ("base_step", "base_cursor", "base_tokens"))
    if (base_step > step or base_cursor > cursor or base_tokens > tokens
            or (base_step == 0 and (base_cursor != 0 or base_tokens != 0))
            or (base_step > 0 and (base_cursor == 0 or base_tokens == 0))):
        raise ValueError("checkpoint progress ledger has invalid base step/cursor/targets")
    updates = step - base_step
    if cursor - base_cursor != updates * ledger["micro_batch"] * ledger["grad_accum"]:
        raise ValueError("checkpoint cursor differs from committed update ledger")
    if tokens - base_tokens != target_counter(cursor) - target_counter(base_cursor):
        raise ValueError("checkpoint target count differs from committed data ledger")
    if token_basis == "shifted_targets" and tokens != target_counter(cursor):
        raise ValueError("checkpoint cumulative target count differs from training cursor")
    return "verified_commit_ledger"


def _lock_file(resource: str):
    # Local OS advisory locks release on process exit (including abrupt VM
    # termination); no persistent stale lock marker in the checkpoint folder.
    uid = os.getuid() if hasattr(os, "getuid") else "user"
    directory = Path(tempfile.gettempdir()) / f"inkcat-session-locks-{uid}"
    directory.mkdir(mode=0o700, exist_ok=True)
    info = directory.lstat()
    if (not stat.S_ISDIR(info.st_mode) or (os.name != "nt" and info.st_mode & 0o022)
            or (hasattr(os, "getuid") and info.st_uid != os.getuid())):
        raise RuntimeError("Inkcat local session lock directory is not a trusted directory")
    lockname = hashlib.sha256(resource.encode("utf-8")).hexdigest() + ".lock"
    fd = os.open(directory / lockname, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        file_info = os.fstat(fd)
        if not stat.S_ISREG(file_info.st_mode) or (hasattr(os, "getuid") and file_info.st_uid != os.getuid()):
            raise RuntimeError("Inkcat local session lock must be a trusted regular file")
        try:
            if os.name == "nt":
                import msvcrt
                if os.fstat(fd).st_size == 0:
                    os.write(fd, b"\x00")
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise RuntimeError(f"another training session owns this local writer resource ({resource})") from exc
            raise RuntimeError(f"could not acquire local training writer lock for {resource}: {exc}") from exc
        return fd
    except BaseException:
        os.close(fd)
        raise


@contextlib.contextmanager
def session_writer_lock(checkpoint_dir, status_file):
    """Nonblocking same-host exclusivity for checkpoint directory AND status path."""
    resources = sorted({"path:" + os.path.normcase(str(Path(checkpoint_dir).resolve())),
                        "path:" + os.path.normcase(str(Path(status_file).resolve()))})
    locks = []
    try:
        for resource in resources:
            locks.append(_lock_file(resource))
        yield
    finally:
        for fd in reversed(locks):
            os.close(fd)  # releases the advisory lock even on exceptional exits
