"""Generalized retired-checkpoint fetch for deferred read-only dev eval.

Pure standard library. Lazily imports
``googleapiclient.http.MediaIoBaseDownload`` only when ``reader is None``.
No hardcoded step, Drive file ID, fingerprint, or hash.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
import time
from dataclasses import dataclass
from pathlib import Path

_NO_FOLLOW = getattr(os, "O_NOFOLLOW", 0)
CLOUD_METADATA_FIELDS = (
    "id,name,parents,trashed,size,sha256Checksum,md5Checksum,"
    "appProperties,modifiedTime,shared,ownedByMe,mimeType,"
    "capabilities(canAddChildren)"
)

_PANEL_LO = 25
_PANEL_HI = 300
_VALIDATION_BOUND = 760
_EPOCH_MARGIN = 100
_MAX_STEPS_MARGIN = 200

_DIGEST_RE = re.compile(r"[0-9a-f]{64}")


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


@dataclass(frozen=True)
class StreamSchedule:
    """Token-stream schedule used to compute expected tokens per step.

    Defaults mirror the frozen stream baked into the R4d observation scripts:
    75,003,132 targets per epoch, 146,491 permuted 512-token windows per pass,
    9156 steps per epoch, with per-epoch tail trims.
    """

    targets_per_epoch: int = 75_003_132
    windows_per_pass: int = 146_491
    steps_per_epoch: int = 9156
    window_tokens: int = 512
    tail_offset: int = 260
    tail_steps: tuple[int, ...] = (6154, 80, 908)


def compute_target_count(step: int, schedule: StreamSchedule) -> int:
    """Generalized, bounds-checked replacement for the hardcoded target_count(step)."""
    if type(step) is not int or step <= 0:
        raise ValueError("invalid step")
    epoch, local = divmod(step - 1, schedule.steps_per_epoch)
    local += 1
    if epoch < 0 or epoch >= len(schedule.tail_steps):
        raise ValueError("step beyond schedule")
    tail_step = schedule.tail_steps[epoch]
    return (
        epoch * schedule.targets_per_epoch
        + schedule.window_tokens * min(local * 16, schedule.windows_per_pass)
        - (schedule.tail_offset if local >= tail_step else 0)
    )


@dataclass(frozen=True)
class EvalCopyPolicy:
    folder_id: str
    run_id: str
    fingerprint: str
    boot_step: int
    max_steps: int
    steps_per_epoch: int
    min_free_bytes: int = 10 * 2**30
    max_checkpoint_bytes: int = 2 * 2**30
    panel_interval: int = 500
    validation_interval: int = 1000
    max_save_lag: int = 45
    max_wait_lag: int = 22


def sha256_file(path, chunk_size=4 << 20):
    """Python 3.9-compatible streaming SHA-256 digest (no hashlib.file_digest)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_cloud_point_identity(point_meta, *, step, expected_sha256, policy, expected_tokens_fn):
    """Validate a retired cloud checkpoint's identity and appProperties.

    Returns the canonical filename on success.
    """
    if type(step) is not int or step <= 0:
        raise ValueError("invalid step")
    if not isinstance(expected_sha256, str) or not _DIGEST_RE.fullmatch(expected_sha256):
        raise ValueError("invalid digest")
    props = point_meta.get("appProperties") or {}
    try:
        size = int(point_meta.get("size") or 0)
        attempts = int(props.get("attempts") or 0)
        size_bytes = int(props.get("bytes") or 0)
    except (TypeError, ValueError):
        raise ValueError("invalid point metadata")
    if (
        point_meta.get("parents") != [policy.folder_id]
        or point_meta.get("trashed") is not False
        or point_meta.get("shared") is not False
        or point_meta.get("ownedByMe") is not True
        or props.get("complete") != "true"
        or point_meta.get("sha256Checksum") != expected_sha256
        or point_meta.get("md5Checksum") != props.get("md5")
        or size <= 0
        or size != size_bytes
        or size > policy.max_checkpoint_bytes
        or props.get("step") != str(step)
        or props.get("run_id") != policy.run_id
        or props.get("fingerprint") != policy.fingerprint
        or props.get("tokens") != str(expected_tokens_fn(step))
        or not (step <= attempts <= 8 * step)
    ):
        raise ValueError("cloud point identity")
    name = f"checkpoint_step_{step:06d}_attempt_{attempts:06d}.pt"
    if point_meta.get("name") != name:
        raise ValueError("point filename mismatch")
    return name


def copy_for_inference(src, dst, *, expected_size, expected_sha256, min_free_bytes=10 * 2**30):
    """Take an independent, verified copy of a local checkpoint.

    Rejects symlinks/aliases (O_NOFOLLOW), enforces free-disk headroom,
    enforces a distinct inode, streams with a SHA-256 check, and verifies the
    source did not change size or mtime during the copy.
    """
    src_p = Path(src)
    dst_p = Path(dst)
    need(src_p.resolve() == src_p and dst_p.parent.resolve() == dst_p.parent, "alias in path")
    h = hashlib.sha256()
    with os.fdopen(os.open(src_p, os.O_RDONLY | _NO_FOLLOW), "rb") as inp:
        old = os.fstat(inp.fileno())
        need(stat.S_ISREG(old.st_mode) and old.st_size == expected_size, "source size changed")
        need(
            shutil.disk_usage(dst_p.parent).free >= expected_size + min_free_bytes,
            "preserve training space",
        )
        with open(dst_p, "xb") as out:
            need(
                not os.path.samestat(old, os.fstat(out.fileno())),
                "source and copy share an inode",
            )
            copied = 0
            while True:
                chunk = inp.read(4 << 20)
                if not chunk:
                    break
                copied += len(chunk)
                need(copied <= expected_size, "source grew")
                h.update(chunk)
                out.write(chunk)
        new = os.fstat(inp.fileno())
        need(
            copied == expected_size == new.st_size
            and old.st_mtime_ns == new.st_mtime_ns
            and h.hexdigest() == expected_sha256,
            "private copy failed checksum",
        )
    need(dst_p.stat().st_size == expected_size, "private copy length mismatch")


def fetch_retired_checkpoint(api, point_meta, dst, *, inbox_dir, policy, reader=None, meta_fetcher=None):
    """Isolated download of ANY verified retired cloud checkpoint.

    ``dst`` must live inside a direct temp subdir of ``inbox_dir``. Validates
    disk headroom and size bounds, monotonic chunk progress, final size +
    SHA-256, and re-fetches metadata to assert the remote did not mutate during
    the download. No hardcoded step or Drive ID.
    """
    size = int(point_meta.get("size") or 0)
    need(isinstance(point_meta.get("id"), str) and point_meta["id"], "invalid point id")
    need("sha256Checksum" in point_meta, "missing sha256Checksum")
    need(0 < size <= policy.max_checkpoint_bytes, "invalid checkpoint size")
    inbox = Path(inbox_dir)
    dst_p = Path(dst)
    need(
        dst_p.parent.parent == inbox
        and dst_p.parent.resolve() == dst_p.parent
        and dst_p.name == "candidate.pt",
        "isolated evaluation destination",
    )
    need(
        shutil.disk_usage(dst_p.parent).free >= size + policy.min_free_bytes,
        "reserve training space",
    )
    if reader is None:
        from googleapiclient.http import MediaIoBaseDownload as reader

    with open(dst_p, "xb") as dst_file:
        transfer = reader(
            dst_file, api.files().get_media(fileId=point_meta["id"]), chunksize=16 << 20
        )
        complete = False
        before = 0
        while not complete:
            before = dst_file.tell()
            _, complete = transfer.next_chunk(num_retries=3)
            need(before < dst_file.tell() <= size, "unexpected download length")
    need(
        dst_p.stat().st_size == size and sha256_file(dst_p) == point_meta["sha256Checksum"],
        "expired evaluation hash mismatch",
    )
    fetcher = meta_fetcher or (
        lambda uid: api.files()
        .get(fileId=uid, fields=CLOUD_METADATA_FIELDS)
        .execute(num_retries=3)
    )
    current = fetcher(point_meta["id"])
    need(current == point_meta, "remote changed during download")


def check_quiet_window(driver_status, metric, *, policy, expected_tokens_fn):
    """Verify the live-training protection window before a deferred eval starts."""
    latest = driver_status["last_cloud_checkpoint"]["updates"]
    now = metric["updates"]
    need(
        metric.get("fingerprint") == policy.fingerprint
        and metric.get("tokens") == expected_tokens_fn(now)
        and type(latest) is int
        and latest > policy.boot_step
        and 0 <= now - latest <= policy.max_save_lag
        and latest // policy.panel_interval == now // policy.panel_interval
        and _PANEL_LO <= now % policy.panel_interval <= _PANEL_HI
        and now % policy.validation_interval <= _VALIDATION_BOUND
        and (-now) % policy.steps_per_epoch > _EPOCH_MARGIN
        and now <= policy.max_steps - _MAX_STEPS_MARGIN
        and not driver_status.get("validation_guard_stop"),
        "defer to live training",
    )
    if latest // policy.validation_interval > policy.boot_step // policy.validation_interval:
        validated = driver_status.get("last_validation", {}).get("updates", 0)
        need(
            latest // policy.validation_interval == validated // policy.validation_interval
            and validated <= latest,
            "wait for full validation",
        )


def select_checkpoint_source(
    local_path,
    *,
    step,
    expected_sha256,
    cloud_meta,
    policy,
    expected_tokens_fn,
    allow_retired_fetch=True,
):
    """Pick the checkpoint source: local copy or retired cloud fetch.

    Verifies cloud identity first. Returns "local_copy" when the local path is
    a regular non-symlink file, "retired_cloud_fetch" when it was evicted and
    fetching is allowed, or raises RuntimeError when fetching is disallowed.
    """
    verify_cloud_point_identity(
        cloud_meta,
        step=step,
        expected_sha256=expected_sha256,
        policy=policy,
        expected_tokens_fn=expected_tokens_fn,
    )
    lp = Path(local_path)
    if lp.is_file() and not lp.is_symlink():
        return "local_copy"
    if allow_retired_fetch:
        return "retired_cloud_fetch"
    raise RuntimeError("local checkpoint evicted and retired fetch is disallowed")


def wait_for_save_window(
    status_loader,
    metric_loader,
    resource_checker,
    *,
    expected_driver,
    policy,
    expected_tokens_fn,
    budget_seconds=480.0,
    poll_interval=4.0,
    clock=time.monotonic,
    sleeper=time.sleep,
):
    """Injectable polling helper that waits for a quiet save window.

    Deterministic timeout via ``clock``/``sleeper``; verifies worker identity
    and cursor monotonicity on every poll.
    """
    deadline = clock() + budget_seconds
    while True:
        status = status_loader()
        need(
            all(status[k] == expected_driver[k] for k in ("pid", "worker_pid"))
            and status["last_cloud_checkpoint"]["updates"]
            >= expected_driver["last_cloud_checkpoint"]["updates"],
            "worker identity or cursor changed",
        )
        metric = metric_loader()
        try:
            check_quiet_window(
                status, metric, policy=policy, expected_tokens_fn=expected_tokens_fn
            )
        except ValueError as exc:
            if str(exc) not in ("defer to live training", "wait for full validation"):
                raise
        else:
            lag = metric["updates"] - status["last_cloud_checkpoint"]["updates"]
            if 0 <= lag <= policy.max_wait_lag:
                resource_checker(status)
                return status
        need(clock() < deadline, "evaluation deferred")
        sleeper(poll_interval)
