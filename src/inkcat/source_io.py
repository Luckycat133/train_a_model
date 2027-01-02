"""Checked regular-file reads and bounded universal-newline byte streaming."""
from __future__ import annotations

import contextlib
import os
import re
import stat
from pathlib import Path

_LINE_BREAK = re.compile(rb"\r\n|\r|\n")
_READ_BLOCK_BYTES = 64 * 1024


class FileSnapshot:
    """Stable source identity, preserving optionally allowed regular symlinks.

    On POSIX, open with O_NONBLOCK before checking the actual descriptor to
    avoid waiting on a FIFO substituted after the path stat. Restore normal
    blocking I/O only once a matching regular descriptor is verified.
    """

    def __init__(self, path: Path | str, *, subject: str = "training data",
                 reject_symlink: bool = False, changed_message: str | None = None,
                 require_nonempty: bool = False):
        self.path = Path(path)
        self.subject = subject
        self.reject_symlink = reject_symlink
        self.changed_message = changed_message or f"{subject} changed after opening the snapshot"
        self.info = self.path.lstat() if reject_symlink else self.path.stat()
        if reject_symlink and stat.S_ISLNK(self.info.st_mode):
            raise ValueError(f"{self.path}: refusing symlink {subject}")
        if not stat.S_ISREG(self.info.st_mode) or (require_nonempty and self.info.st_size <= 0):
            requirement = "nonempty regular file" if require_nonempty else "regular file"
            raise ValueError(f"{self.path}: {subject} must be a {requirement}")

    @staticmethod
    def signature(info):
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    def check(self, info=None) -> None:
        try:
            current = (self.path.lstat() if self.reject_symlink else self.path.stat()) if info is None else info
        except (FileNotFoundError, NotADirectoryError) as exc:
            raise ValueError(f"{self.path}: {self.changed_message} or disappeared") from exc
        if not stat.S_ISREG(current.st_mode) or self.signature(current) != self.signature(self.info):
            raise ValueError(f"{self.path}: {self.changed_message}")

    @contextlib.contextmanager
    def open(self):
        self.check()
        nonblock = getattr(os, "O_NONBLOCK", 0)
        flags = os.O_RDONLY | nonblock | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_BINARY", 0)
        if self.reject_symlink:
            flags |= getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(self.path, flags)
        except OSError:
            self.check()  # explicit identity failure, otherwise preserve the OS error
            raise
        try:
            self.check(os.fstat(fd))
            self.check()
            if nonblock and hasattr(os, "set_blocking"):
                os.set_blocking(fd, True)
            handle = os.fdopen(fd, "rb")
            fd = None  # the file object owns it now
            with handle:
                try:
                    yield handle
                finally:
                    self.check(os.fstat(handle.fileno()))
                    self.check()
        finally:
            if fd is not None:
                os.close(fd)


def iter_jsonl_lines(handle, digest=None):
    """Yield physical CR/LF/CRLF lines while hashing the exact input bytes.

    CR-only files must not use binary newline iteration (which waits for LF).
    Memory scales with the largest individual record plus one bounded block,
    not the total corpus or the number of CR-separated records.
    """
    pending = bytearray()
    skip_leading_lf = False
    while True:
        block = handle.read(_READ_BLOCK_BYTES)
        if not block:
            break
        if digest is not None:
            digest.update(block)
        start = 1 if skip_leading_lf and block.startswith(b"\n") else 0
        skip_leading_lf = False
        for match in _LINE_BREAK.finditer(block, start):
            pending.extend(block[start:match.start()])
            yield bytes(pending)
            pending.clear()
            start = match.end()
        pending.extend(block[start:])
        # A trailing CR was already emitted; consume a possible LF in the
        # next block as the same CRLF, not another blank physical line.
        skip_leading_lf = block.endswith(b"\r")
    if pending:
        yield bytes(pending)
