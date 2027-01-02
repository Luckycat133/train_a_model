"""Pure-stdlib staged artifact publication with explicit commit boundaries."""
from __future__ import annotations

import errno
import os
import stat
import sys
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path

from .source_io import FileSnapshot


class PublicationCommittedError(RuntimeError):
    """The new name is visible, but its directory durability is unconfirmed."""

    def __init__(self, path, cause):
        self.path = Path(path)
        super().__init__(f"{path}: publication is visible but directory durability is unconfirmed: {cause}")


_UNSUPPORTED = {errno.EINVAL, errno.ENOSYS, getattr(errno, "ENOTSUP", errno.EINVAL),
                getattr(errno, "EOPNOTSUPP", errno.EINVAL)}


@dataclass(frozen=True)
class StagedFile:
    """Private staging pathname and the identity actually synced."""
    path: Path
    signature: tuple

    def __fspath__(self):
        return os.fspath(self.path)

    def __str__(self):
        return str(self.path)

    def exists(self):
        return self.path.exists()

    def read_bytes(self):
        return self.path.read_bytes()


def _check_staged(path, signature=None):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or (
        signature is not None and FileSnapshot.signature(info) != signature
    ):
        raise ValueError(f"{path}: publication staging changed after writing")


def cleanup_stage(path):
    if path is None:
        return
    try:
        Path(path).unlink(missing_ok=True)
    except OSError as exc:
        warnings.warn(f"could not remove publication staging file {path}: {exc}", RuntimeWarning, stacklevel=2)


def stage_file(path, writer, *, binary, require_nonempty=True):
    """Write and sync a private regular file in the destination directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    temp = Path(name)
    try:
        options = {} if binary else {"encoding": "utf-8"}
        handle = os.fdopen(fd, "wb" if binary else "w", **options)
        fd = None
        with handle:
            writer(handle)
            handle.flush()
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or (require_nonempty and info.st_size <= 0):
                raise ValueError(f"{path}: publication staging must be a nonempty regular file")
            os.fsync(handle.fileno())
            signature = FileSnapshot.signature(os.fstat(handle.fileno()))
        _check_staged(temp, signature)
        return StagedFile(temp, signature)
    except BaseException:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        cleanup_stage(temp)
        raise


def sync_directory(path):
    """Sync the immediate directory entry where supported, never fake success."""
    path = Path(path)
    if os.name == "nt":
        warnings.warn(f"{path}: directory fsync unavailable; directory durability is unverified",
                      RuntimeWarning, stacklevel=2)
        return False
    fd = None
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0))
        os.fsync(fd)
    except OSError as exc:
        if exc.errno not in _UNSUPPORTED:
            raise
        warnings.warn(f"{path}: directory fsync unsupported; directory durability is unverified",
                      RuntimeWarning, stacklevel=2)
        return False
    finally:
        if fd is not None:
            os.close(fd)
    return True


def _rename_noreplace(source, destination):
    if os.name == "nt":
        # Windows os.rename does not overwrite an existing destination.
        os.rename(source, destination)
        return
    if sys.platform.startswith("linux"):
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        rename = getattr(libc, "renameat2", None)
        if rename is not None:
            rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
            rename.restype = ctypes.c_int
            # Linux AT_FDCWD / RENAME_NOREPLACE. Same-directory rename.
            if rename(-100, os.fsencode(source), -100, os.fsencode(destination), 1) == 0:
                return
            code = ctypes.get_errno()
            if code not in _UNSUPPORTED:
                raise OSError(code, os.strerror(code), str(destination))
    raise OSError(errno.ENOTSUP, "atomic no-clobber publication unsupported; use a local checkpoint directory",
                  str(destination))


def publish_staged(source, destination, *, exclusive=False):
    """Commit a checked staging file; distinguish errors before/after visibility.

    Exclusive commit atomically refuses an existing name, never falls back to
    an unchecked replacement. Return only after directory sync (or explicit
    unsupported-filesystem warning).
    """
    signature = source.signature if isinstance(source, StagedFile) else None
    source, destination = Path(source), Path(destination)
    _check_staged(source, signature)
    if type(exclusive) is not bool:
        raise ValueError("exclusive publication must be a bool")
    if exclusive:
        try:
            os.link(source, destination, follow_symlinks=False)
        except NotImplementedError:
            _rename_noreplace(source, destination)
        except OSError as exc:
            if exc.errno not in _UNSUPPORTED | {errno.EPERM, errno.EACCES, errno.EXDEV}:
                raise
            _rename_noreplace(source, destination)
        else:
            # The destination is already visible; removing the temporary
            # second name cannot undo its commit.
            cleanup_stage(source)
    else:
        os.replace(source, destination)
    try:
        sync_directory(destination.parent)
    except BaseException as exc:
        raise PublicationCommittedError(destination, exc) from exc


def atomic_publish(path, writer, *, binary, exclusive=False, before_commit=None):
    temp = stage_file(path, writer, binary=binary)
    try:
        if before_commit is not None:
            before_commit()
        publish_staged(temp, path, exclusive=exclusive)
    finally:
        cleanup_stage(temp)
