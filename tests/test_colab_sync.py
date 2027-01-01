"""Pure-stdlib unit tests for inkcat.colab_sync (zero third-party deps)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import pytest

from inkcat.colab_runner import prune_old_checkpoints
from inkcat.colab_sync import (
    BackgroundSyncLoop,
    SyncBackend,
    UploadReceipt,
    ZeroFuseSyncManager,
)


class FakeCloudBackend:
    """In-memory SyncBackend fake for deterministic unit testing."""

    def __init__(
        self,
        *,
        on_upload_checkpoint: Optional[Callable[[Path, str, int], Optional[UploadReceipt]]] = None,
        on_upload_status: Optional[Callable[[Path, str], None]] = None,
        on_trash_file: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self.status_uploads: list[tuple[str, bytes]] = []
        self.checkpoint_uploads: list[tuple[str, int, str, bytes]] = []
        self.remote_files: dict[str, bytes] = {}
        self.trashed_ids: list[str] = []
        self._on_upload_checkpoint = on_upload_checkpoint
        self._on_upload_status = on_upload_status
        self._on_trash_file = on_trash_file

    def upload_status(self, local_path: Path, remote_name: str) -> str:
        if self._on_upload_status is not None:
            self._on_upload_status(local_path, remote_name)
        data = local_path.read_bytes()
        with self._lock:
            self.status_uploads.append((remote_name, data))
        return f"status:{remote_name}"

    def upload_checkpoint(self, staged_path: Path, remote_name: str, *, step: int) -> UploadReceipt:
        if self._on_upload_checkpoint is not None:
            override = self._on_upload_checkpoint(staged_path, remote_name, step)
            if override is not None:
                return override
        data = staged_path.read_bytes()
        with self._lock:
            self._seq += 1
            remote_id = f"remote-ckpt-{self._seq:04d}"
            self.remote_files[remote_id] = data
            self.checkpoint_uploads.append((remote_name, step, remote_id, data))
        return UploadReceipt(remote_id=remote_id, remote_bytes=len(data))

    def trash_file(self, remote_id: str) -> None:
        if self._on_trash_file is not None:
            self._on_trash_file(remote_id)
        with self._lock:
            self.trashed_ids.append(remote_id)
            self.remote_files.pop(remote_id, None)


def _write_checkpoint(ckpt_dir: Path, step: int, payload: bytes) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / f"checkpoint_step_{step:06d}.pt"
    path.write_bytes(payload)
    return path


def test_colab_sync_imports_without_torch_or_cloud_sdks() -> None:
    code = (
        "import sys\n"
        "for mod in ('torch', 'google', 'googleapiclient', 'boto3'):\n"
        "    sys.modules[mod] = None\n"
        "import inkcat.colab_sync as cs\n"
        "assert hasattr(cs, 'SyncBackend') and hasattr(cs, 'ZeroFuseSyncManager') "
        "and hasattr(cs, 'BackgroundSyncLoop')\n"
    )
    env = {"PYTHONPATH": str(Path(__file__).resolve().parent.parent / "src")}
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert proc.returncode == 0, proc.stderr


def test_protocol_conformance_and_constructor_validation() -> None:
    backend = FakeCloudBackend()
    assert isinstance(backend, SyncBackend)
    with pytest.raises(TypeError, match="SyncBackend"):
        ZeroFuseSyncManager(object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="initial_uploaded_step"):
        ZeroFuseSyncManager(backend, initial_uploaded_step=-1)
    with pytest.raises(ValueError, match="initial_uploaded_step"):
        ZeroFuseSyncManager(backend, initial_uploaded_step=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="initial_remote_id"):
        ZeroFuseSyncManager(backend, initial_remote_id="   ")
    with pytest.raises(ValueError, match="interval_seconds"):
        BackgroundSyncLoop(ZeroFuseSyncManager(backend), interval_seconds=0)


def test_status_sync_deduplicates_by_mtime_and_size_and_retries_after_error(tmp_path: Path) -> None:
    should_fail = {"flag": False}

    def maybe_fail(local_path: Path, remote_name: str) -> None:
        if should_fail["flag"]:
            raise RuntimeError("transient network timeout")

    backend = FakeCloudBackend(on_upload_status=maybe_fail)
    status_path = tmp_path / "status.json"
    manager = ZeroFuseSyncManager(backend, status_path=status_path, remote_status_name="live_status.json")

    # Missing status file is a silent no-op (not an error).
    assert manager.sync_status_if_changed() is False
    assert manager.error_count == 0
    assert backend.status_uploads == []

    # First write triggers upload.
    status_path.write_text(json.dumps({"step": 1}), encoding="utf-8")
    assert manager.sync_status_if_changed() is True
    assert manager.status_upload_count == 1
    assert len(backend.status_uploads) == 1
    assert backend.status_uploads[-1][0] == "live_status.json"

    # Unchanged mtime + size is deduplicated.
    assert manager.sync_status_if_changed() is False
    assert manager.status_upload_count == 1
    assert len(backend.status_uploads) == 1

    # Same size but bumped mtime triggers upload.
    stat_before = status_path.stat()
    os.utime(status_path, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns + 5_000_000))
    assert manager.sync_status_if_changed() is True
    assert manager.status_upload_count == 2

    # Different size triggers upload even if mtime is reset back.
    status_path.write_text(json.dumps({"step": 100, "loss": 2.5}), encoding="utf-8")
    os.utime(status_path, ns=(stat_before.st_atime_ns, stat_before.st_mtime_ns + 5_000_000))
    assert manager.sync_status_if_changed() is True
    assert manager.status_upload_count == 3

    # Upload failure does NOT mark the new version as synced; next retry succeeds.
    should_fail["flag"] = True
    status_path.write_text(json.dumps({"step": 101, "loss": 2.4}), encoding="utf-8")
    assert manager.sync_status_if_changed() is False
    assert manager.error_count == 1
    assert manager.status_error_count == 1
    assert manager.last_error is not None and "transient network timeout" in manager.last_error

    should_fail["flag"] = False
    assert manager.sync_status_if_changed() is True
    assert manager.status_upload_count == 4


def test_checkpoint_sync_survives_mid_upload_local_pruning_and_cleans_staging(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpts"
    staging_dir = tmp_path / "staging"
    payload_step10 = b"checkpoint-10-weights-" * 128
    payload_step20 = b"checkpoint-20-weights-" * 256
    ckpt10 = _write_checkpoint(ckpt_dir, 10, payload_step10)

    deleted_during_upload: list[Path] = []
    staged_paths_seen: list[Path] = []

    def simulate_prune_mid_upload(staged_path: Path, remote_name: str, step: int) -> Optional[UploadReceipt]:
        staged_paths_seen.append(staged_path)
        assert staged_path.parent == staging_dir
        assert staged_path.exists()
        # Simulate trainer writing a newer checkpoint and pruning the source
        # checkpoint while upload_checkpoint is still reading from staged_path!
        if step == 10 and ckpt10.exists():
            ckpt10.unlink()
            deleted_during_upload.append(ckpt10)
        elif step == 20:
            _write_checkpoint(ckpt_dir, 30, b"newer-step-30")
            prune_old_checkpoints(ckpt_dir, keep_last=1)
            assert not (ckpt_dir / "checkpoint_step_000020.pt").exists()
        return None  # continue with FakeCloudBackend default upload from staged_path

    backend = FakeCloudBackend(on_upload_checkpoint=simulate_prune_mid_upload)
    manager = ZeroFuseSyncManager(backend, checkpoint_dir=ckpt_dir, staging_dir=staging_dir)

    receipt10 = manager.sync_latest_checkpoint()
    assert receipt10 is not None
    assert receipt10.remote_bytes == len(payload_step10)
    assert deleted_during_upload == [ckpt10]
    assert not ckpt10.exists()
    assert backend.remote_files[receipt10.remote_id] == payload_step10
    assert manager.last_uploaded_step == 10
    assert manager.last_remote_id == receipt10.remote_id
    assert backend.trashed_ids == []
    # Staging snapshot was cleaned up in finally.
    assert list(staging_dir.iterdir()) == []
    assert not staged_paths_seen[-1].exists()

    # Upload step 20; local step 20 gets pruned mid-upload by prune_old_checkpoints!
    _write_checkpoint(ckpt_dir, 20, payload_step20)
    receipt20 = manager.sync_latest_checkpoint()
    assert receipt20 is not None
    assert receipt20.remote_bytes == len(payload_step20)
    assert backend.remote_files[receipt20.remote_id] == payload_step20
    assert manager.last_uploaded_step == 20
    assert manager.last_remote_id == receipt20.remote_id
    # Previous remote checkpoint (step 10) was trashed only after step 20 size-verified.
    assert backend.trashed_ids == [receipt10.remote_id]
    assert receipt10.remote_id not in backend.remote_files
    assert manager.trash_count == 1
    assert list(staging_dir.iterdir()) == []


def test_checkpoint_size_mismatch_aborts_trash_preserves_state_and_cleans_staging(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpts"
    staging_dir = tmp_path / "staging"
    _write_checkpoint(ckpt_dir, 50, b"good-checkpoint-50")

    corrupt_next = {"flag": False}

    def maybe_corrupt_size(staged_path: Path, remote_name: str, step: int) -> Optional[UploadReceipt]:
        if corrupt_next["flag"]:
            data = staged_path.read_bytes()
            return UploadReceipt(remote_id="remote-corrupt-60", remote_bytes=len(data) - 1)
        return None

    backend = FakeCloudBackend(on_upload_checkpoint=maybe_corrupt_size)
    manager = ZeroFuseSyncManager(backend, checkpoint_dir=ckpt_dir, staging_dir=staging_dir)

    receipt50 = manager.sync_latest_checkpoint()
    assert receipt50 is not None
    assert manager.last_uploaded_step == 50
    assert manager.last_remote_id == receipt50.remote_id

    # Now step 60 uploads with mismatched remote_bytes.
    corrupt_next["flag"] = True
    _write_checkpoint(ckpt_dir, 60, b"truncated-checkpoint-60-bytes")
    receipt60 = manager.sync_latest_checkpoint()
    assert receipt60 is None
    # Old checkpoint MUST NOT be trashed and pointers MUST remain at step 50!
    assert backend.trashed_ids == []
    assert receipt50.remote_id in backend.remote_files
    assert manager.last_uploaded_step == 50
    assert manager.last_remote_id == receipt50.remote_id
    assert manager.error_count == 1
    assert manager.checkpoint_error_count == 1
    assert manager.last_error is not None and "size mismatch" in manager.last_error
    # Staging directory must still be spotless.
    assert list(staging_dir.iterdir()) == []

    # Once backend returns the exact byte count, retry succeeds and trashes step 50.
    corrupt_next["flag"] = False
    receipt60_ok = manager.sync_latest_checkpoint()
    assert receipt60_ok is not None
    assert manager.last_uploaded_step == 60
    assert manager.last_remote_id == receipt60_ok.remote_id
    assert backend.trashed_ids == [receipt50.remote_id]
    assert list(staging_dir.iterdir()) == []


def test_checkpoint_upload_exception_and_trash_failure_and_same_id_guard(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpts"
    staging_dir = tmp_path / "staging"
    _write_checkpoint(ckpt_dir, 1, b"ckpt-1")

    mode = {"behavior": "normal"}

    def hook_upload(staged_path: Path, remote_name: str, step: int) -> Optional[UploadReceipt]:
        if mode["behavior"] == "raise":
            raise OSError("socket reset")
        if mode["behavior"] == "same_id":
            data = staged_path.read_bytes()
            return UploadReceipt(remote_id="fixed-slot-id", remote_bytes=len(data))
        return None

    def hook_trash(remote_id: str) -> None:
        if mode["behavior"] == "trash_fail":
            raise RuntimeError("quota exceeded during trash")

    backend = FakeCloudBackend(on_upload_checkpoint=hook_upload, on_trash_file=hook_trash)
    manager = ZeroFuseSyncManager(backend, checkpoint_dir=ckpt_dir, staging_dir=staging_dir)

    r1 = manager.sync_latest_checkpoint()
    assert r1 is not None

    # Step already uploaded -> skipped.
    assert manager.sync_latest_checkpoint() is None

    # Upload exception preserves old state and cleans staging.
    mode["behavior"] = "raise"
    _write_checkpoint(ckpt_dir, 2, b"ckpt-2")
    assert manager.sync_latest_checkpoint() is None
    assert manager.last_uploaded_step == 1
    assert manager.last_remote_id == r1.remote_id
    assert backend.trashed_ids == []
    assert manager.checkpoint_error_count == 1
    assert list(staging_dir.iterdir()) == []

    # Trash failure still commits verified upload of step 2, and tracks trash_error_count.
    mode["behavior"] = "trash_fail"
    r2 = manager.sync_latest_checkpoint()
    assert r2 is not None
    assert manager.last_uploaded_step == 2
    assert manager.last_remote_id == r2.remote_id
    assert manager.trash_error_count == 1
    assert manager.error_count == 2

    # Same remote_id returned across steps never trashes the newly uploaded ID.
    mode["behavior"] = "same_id"
    _write_checkpoint(ckpt_dir, 3, b"ckpt-3")
    r3 = manager.sync_latest_checkpoint()
    assert r3 is not None and r3.remote_id == "fixed-slot-id"
    backend.trashed_ids.clear()
    _write_checkpoint(ckpt_dir, 4, b"ckpt-4")
    r4 = manager.sync_latest_checkpoint()
    assert r4 is not None and r4.remote_id == "fixed-slot-id"
    assert backend.trashed_ids == []


def test_background_sync_loop_performs_guaranteed_final_flush_on_stop(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpts"
    staging_dir = tmp_path / "staging"
    status_path = tmp_path / "status.json"
    backend = FakeCloudBackend()
    manager = ZeroFuseSyncManager(
        backend,
        checkpoint_dir=ckpt_dir,
        staging_dir=staging_dir,
        status_path=status_path,
    )

    # Very long interval so the final checkpoint written before stop() can ONLY
    # be uploaded by stop()'s guaranteed final flush (not the periodic timer).
    loop = BackgroundSyncLoop(manager, interval_seconds=60.0)
    status_path.write_text(json.dumps({"step": 1}), encoding="utf-8")
    _write_checkpoint(ckpt_dir, 1, b"step-1-data")

    loop.start()
    loop.start()  # idempotent
    assert loop.is_running

    # Wait briefly for the initial background cycle to finish.
    deadline = time.monotonic() + 5.0
    while manager.last_uploaded_step != 1 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert manager.last_uploaded_step == 1
    assert manager.status_upload_count == 1

    # Write final status + final checkpoint while thread is parked on 60s wait.
    status_path.write_text(json.dumps({"step": 2, "state": "completed"}), encoding="utf-8")
    _write_checkpoint(ckpt_dir, 2, b"step-2-final-data")

    t0 = time.monotonic()
    final_result = loop.stop(timeout=5.0)
    elapsed = time.monotonic() - t0

    # stop() woke immediately (did not wait 60s) and flushed step 2 + status!
    assert elapsed < 5.0
    assert not loop.is_running
    assert final_result["status_synced"] is True
    assert final_result["checkpoint_synced"] is True
    assert final_result["uploaded_step"] == 2
    assert manager.last_uploaded_step == 2
    assert manager.status_upload_count == 2
    assert manager.checkpoint_upload_count == 2
    assert len(backend.trashed_ids) == 1
    assert list(staging_dir.iterdir()) == []


def test_background_sync_loop_context_manager(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpts"
    staging_dir = tmp_path / "staging"
    status_path = tmp_path / "status.json"
    backend = FakeCloudBackend()
    manager = ZeroFuseSyncManager(
        backend,
        checkpoint_dir=ckpt_dir,
        staging_dir=staging_dir,
        status_path=status_path,
    )

    with BackgroundSyncLoop(manager, interval_seconds=30.0) as loop:
        assert loop.is_running
        status_path.write_text(json.dumps({"step": 5}), encoding="utf-8")
        _write_checkpoint(ckpt_dir, 5, b"step-5-ctx")

    assert not loop.is_running
    assert manager.last_uploaded_step == 5
    assert manager.status_upload_count >= 1
    assert list(staging_dir.iterdir()) == []
