from tests.test_colab_eval_copy_windows import FakeAPI, FakeReader, StuckReader
"""Offline unit tests for scripts/colab_r4/eval_copy.py.

All cloud access is faked; no PyTorch, GPU, MLX, or real Drive IDs/paths are used.
Only synthetic placeholder IDs and hashes appear here.
"""

import hashlib

import os

import shutil

import pytest

from scripts.colab_r4.eval_copy import (
    EvalCopyPolicy,
    StreamSchedule,
    compute_target_count,
    copy_for_inference,
    fetch_retired_checkpoint,
    sha256_file,
    verify_cloud_point_identity,
)

POLICY = EvalCopyPolicy(
    folder_id="folder-synthetic",
    run_id="run-synthetic",
    fingerprint="f" * 64,
    boot_step=12056,
    max_steps=27468,
    steps_per_epoch=9156,
)

SCHEDULE = StreamSchedule()

def tokens_fn(step: int) -> int:
    return compute_target_count(step, SCHEDULE)

def make_meta(step=12056, attempts=None, data=b"x" * 1024, **overrides):
    if attempts is None:
        attempts = step
    digest = hashlib.sha256(data).hexdigest()
    md5 = hashlib.md5(data).hexdigest()
    size = len(data)
    props = {
        "attempts": str(attempts),
        "tokens": str(tokens_fn(step)),
        "fingerprint": POLICY.fingerprint,
        "run_id": POLICY.run_id,
        "sha256": digest,
        "md5": md5,
        "bytes": str(size),
        "step": str(step),
        "complete": "true",
    }
    meta = {
        "id": "file-id-synthetic",
        "name": f"checkpoint_step_{step:06d}_attempt_{attempts:06d}.pt",
        "parents": [POLICY.folder_id],
        "trashed": False,
        "shared": False,
        "ownedByMe": True,
        "size": str(size),
        "sha256Checksum": digest,
        "md5Checksum": md5,
        "appProperties": props,
    }
    meta.update(overrides)
    return meta

def test_compute_target_count_matches_boot_tokens():
    # Step 12056 in epoch 1 of the reference schedule must reproduce
    # BOOT_TOKENS = 98759672 from t4_observe_12056.py.
    assert compute_target_count(12056, SCHEDULE) == 98759672

def test_compute_target_count_first_step():
    # epoch 0, local 1, below the epoch-0 tail step (6154).
    assert compute_target_count(1, SCHEDULE) == 512 * min(16, 146491)

def test_compute_target_count_tail_subtraction():
    # Epoch 0 tail step is 6154. Advancing local 6153 -> 6154 adds 16 windows
    # (8192 targets) then trims 260 once local >= tail_step.
    before = compute_target_count(6153, SCHEDULE)  # local 6153, no trim
    after = compute_target_count(6154, SCHEDULE)   # local 6154, trim applies
    assert before == 512 * 6153 * 16
    assert after == 512 * 6154 * 16 - 260
    assert after == before + 8192 - 260

def test_compute_target_count_rejects_non_int():
    with pytest.raises(ValueError, match="invalid step"):
        compute_target_count("12056", SCHEDULE)
    with pytest.raises(ValueError, match="invalid step"):
        compute_target_count(12056.0, SCHEDULE)

def test_compute_target_count_rejects_non_positive():
    with pytest.raises(ValueError, match="invalid step"):
        compute_target_count(0, SCHEDULE)
    with pytest.raises(ValueError, match="invalid step"):
        compute_target_count(-5, SCHEDULE)

def test_compute_target_count_rejects_beyond_schedule():
    # Default schedule only defines tail steps for epochs 0, 1, 2.
    with pytest.raises(ValueError, match="step beyond schedule"):
        compute_target_count(9156 * 3 + 1, SCHEDULE)

def test_sha256_file_matches_hashlib(tmp_path):
    p = tmp_path / "blob.bin"
    p.write_bytes(b"zero" * 1000)
    assert sha256_file(p) == hashlib.sha256(b"zero" * 1000).hexdigest()

def test_sha256_file_empty(tmp_path):
    p = tmp_path / "empty.bin"
    p.write_bytes(b"")
    assert sha256_file(p) == hashlib.sha256(b"").hexdigest()

def test_sha256_file_larger_than_chunk(tmp_path):
    p = tmp_path / "big.bin"
    data = os.urandom(5 * 4 << 20)  # larger than default 4 MiB chunk
    p.write_bytes(data)
    assert sha256_file(p) == hashlib.sha256(data).hexdigest()

def test_sha256_file_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        sha256_file(tmp_path / "does-not-exist.bin")

def test_verify_cloud_point_identity_returns_canonical_name():
    meta = make_meta()
    name = verify_cloud_point_identity(
        meta,
        step=12056,
        expected_sha256=meta["sha256Checksum"],
        policy=POLICY,
        expected_tokens_fn=tokens_fn,
    )
    assert name == "checkpoint_step_012056_attempt_012056.pt"

def test_verify_cloud_point_identity_wrong_parents():
    meta = make_meta(parents=["folder-other"])
    with pytest.raises(ValueError, match="cloud point identity"):
        verify_cloud_point_identity(
            meta, step=12056, expected_sha256=meta["sha256Checksum"],
            policy=POLICY, expected_tokens_fn=tokens_fn,
        )

def test_verify_cloud_point_identity_trashed():
    meta = make_meta(trashed=True)
    with pytest.raises(ValueError, match="cloud point identity"):
        verify_cloud_point_identity(
            meta, step=12056, expected_sha256=meta["sha256Checksum"],
            policy=POLICY, expected_tokens_fn=tokens_fn,
        )

def test_verify_cloud_point_identity_shared():
    meta = make_meta(shared=True)
    with pytest.raises(ValueError, match="cloud point identity"):
        verify_cloud_point_identity(
            meta, step=12056, expected_sha256=meta["sha256Checksum"],
            policy=POLICY, expected_tokens_fn=tokens_fn,
        )

def test_verify_cloud_point_identity_not_owned():
    meta = make_meta(ownedByMe=False)
    with pytest.raises(ValueError, match="cloud point identity"):
        verify_cloud_point_identity(
            meta, step=12056, expected_sha256=meta["sha256Checksum"],
            policy=POLICY, expected_tokens_fn=tokens_fn,
        )

def test_verify_cloud_point_identity_incomplete():
    meta = make_meta(appProperties=dict(make_meta()["appProperties"], complete="false"))
    with pytest.raises(ValueError, match="cloud point identity"):
        verify_cloud_point_identity(
            meta, step=12056, expected_sha256=meta["sha256Checksum"],
            policy=POLICY, expected_tokens_fn=tokens_fn,
        )

def test_verify_cloud_point_identity_wrong_sha256():
    meta = make_meta()
    with pytest.raises(ValueError, match="cloud point identity"):
        verify_cloud_point_identity(
            meta, step=12056, expected_sha256="0" * 64,
            policy=POLICY, expected_tokens_fn=tokens_fn,
        )

def test_verify_cloud_point_identity_md5_mismatch():
    meta = make_meta()
    meta["md5Checksum"] = "d41d8cd98f00b204e9800998ecf8427e"
    with pytest.raises(ValueError, match="cloud point identity"):
        verify_cloud_point_identity(
            meta, step=12056, expected_sha256=meta["sha256Checksum"],
            policy=POLICY, expected_tokens_fn=tokens_fn,
        )

def test_verify_cloud_point_identity_size_mismatch():
    meta = make_meta()
    meta["size"] = "999999"
    with pytest.raises(ValueError, match="cloud point identity"):
        verify_cloud_point_identity(
            meta, step=12056, expected_sha256=meta["sha256Checksum"],
            policy=POLICY, expected_tokens_fn=tokens_fn,
        )

def test_verify_cloud_point_identity_wrong_step():
    meta = make_meta(step=12057)
    with pytest.raises(ValueError, match="cloud point identity"):
        verify_cloud_point_identity(
            meta, step=12056, expected_sha256=meta["sha256Checksum"],
            policy=POLICY, expected_tokens_fn=tokens_fn,
        )

def test_verify_cloud_point_identity_wrong_run_id():
    meta = make_meta(appProperties=dict(make_meta()["appProperties"], run_id="other"))
    with pytest.raises(ValueError, match="cloud point identity"):
        verify_cloud_point_identity(
            meta, step=12056, expected_sha256=meta["sha256Checksum"],
            policy=POLICY, expected_tokens_fn=tokens_fn,
        )

def test_verify_cloud_point_identity_wrong_fingerprint():
    meta = make_meta(appProperties=dict(make_meta()["appProperties"], fingerprint="x" * 64))
    with pytest.raises(ValueError, match="cloud point identity"):
        verify_cloud_point_identity(
            meta, step=12056, expected_sha256=meta["sha256Checksum"],
            policy=POLICY, expected_tokens_fn=tokens_fn,
        )

def test_verify_cloud_point_identity_wrong_tokens():
    meta = make_meta(appProperties=dict(make_meta()["appProperties"], tokens="0"))
    with pytest.raises(ValueError, match="cloud point identity"):
        verify_cloud_point_identity(
            meta, step=12056, expected_sha256=meta["sha256Checksum"],
            policy=POLICY, expected_tokens_fn=tokens_fn,
        )

def test_verify_cloud_point_identity_attempts_below_step():
    meta = make_meta(attempts=100)
    with pytest.raises(ValueError, match="cloud point identity"):
        verify_cloud_point_identity(
            meta, step=12056, expected_sha256=meta["sha256Checksum"],
            policy=POLICY, expected_tokens_fn=tokens_fn,
        )

def test_verify_cloud_point_identity_attempts_above_eight_step():
    meta = make_meta(attempts=12056 * 8 + 1)
    with pytest.raises(ValueError, match="cloud point identity"):
        verify_cloud_point_identity(
            meta, step=12056, expected_sha256=meta["sha256Checksum"],
            policy=POLICY, expected_tokens_fn=tokens_fn,
        )

def test_verify_cloud_point_identity_wrong_filename():
    meta = make_meta(name="wrong_name.pt")
    with pytest.raises(ValueError, match="point filename mismatch"):
        verify_cloud_point_identity(
            meta, step=12056, expected_sha256=meta["sha256Checksum"],
            policy=POLICY, expected_tokens_fn=tokens_fn,
        )

def test_verify_cloud_point_identity_invalid_step():
    meta = make_meta()
    with pytest.raises(ValueError, match="invalid step"):
        verify_cloud_point_identity(
            meta, step="12056", expected_sha256=meta["sha256Checksum"],
            policy=POLICY, expected_tokens_fn=tokens_fn,
        )

def test_verify_cloud_point_identity_invalid_digest():
    meta = make_meta()
    with pytest.raises(ValueError, match="invalid digest"):
        verify_cloud_point_identity(
            meta, step=12056, expected_sha256="not-a-digest",
            policy=POLICY, expected_tokens_fn=tokens_fn,
        )

def _write_source(tmp_path, data=b"checkpoint-payload"):
    src = tmp_path / "src.pt"
    src.write_bytes(data)
    return src

def test_copy_for_inference_happy(tmp_path):
    src = _write_source(tmp_path)
    dst = tmp_path / "out" / "copy.pt"
    dst.parent.mkdir()
    copy_for_inference(
        src, dst, expected_size=len(src.read_bytes()),
        expected_sha256=sha256_file(src),
    )
    assert dst.read_bytes() == src.read_bytes()
    assert sha256_file(dst) == sha256_file(src)

def test_copy_for_inference_rejects_symlink_src(tmp_path):
    src = _write_source(tmp_path)
    link = tmp_path / "src-link.pt"
    os.symlink(src, link)
    dst = tmp_path / "out" / "copy.pt"
    dst.parent.mkdir()
    with pytest.raises((ValueError, OSError)):
        copy_for_inference(
            link, dst, expected_size=len(src.read_bytes()),
            expected_sha256=sha256_file(src),
        )

def test_copy_for_inference_insufficient_disk(tmp_path, monkeypatch):
    src = _write_source(tmp_path)
    dst = tmp_path / "out" / "copy.pt"
    dst.parent.mkdir()
    monkeypatch.setattr(shutil, "disk_usage", lambda p: type("U", (), {"free": 0})())
    with pytest.raises(ValueError, match="preserve training space"):
        copy_for_inference(
            src, dst, expected_size=len(src.read_bytes()),
            expected_sha256=sha256_file(src),
        )

def test_copy_for_inference_same_inode(tmp_path, monkeypatch):
    src = _write_source(tmp_path)
    dst = tmp_path / "out" / "copy.pt"
    dst.parent.mkdir()
    monkeypatch.setattr(os.path, "samestat", lambda a, b: True)
    with pytest.raises(ValueError, match="share an inode"):
        copy_for_inference(
            src, dst, expected_size=len(src.read_bytes()),
            expected_sha256=sha256_file(src),
        )

def _stat_with_size(st, size):
    return os.stat_result((
        st.st_mode, st.st_ino, st.st_dev, st.st_nlink,
        st.st_uid, st.st_gid, size,
        st.st_atime, st.st_mtime, st.st_ctime,
    ))

def _stat_with_mtime(st, mtime):
    return os.stat_result((
        st.st_mode, st.st_ino, st.st_dev, st.st_nlink,
        st.st_uid, st.st_gid, st.st_size,
        st.st_atime, mtime, st.st_ctime,
    ))

def test_copy_for_inference_source_size_changed(tmp_path, monkeypatch):
    src = _write_source(tmp_path)
    dst = tmp_path / "out" / "copy.pt"
    dst.parent.mkdir()
    real_fstat = os.fstat
    seen = set()

    def fake_fstat(fd):
        st = real_fstat(fd)
        if fd in seen:
            # second fstat on the source fd reports a larger size
            return _stat_with_size(st, st.st_size + 1)
        seen.add(fd)
        return st

    monkeypatch.setattr(os, "fstat", fake_fstat)
    with pytest.raises(ValueError, match="private copy failed checksum"):
        copy_for_inference(
            src, dst, expected_size=len(src.read_bytes()),
            expected_sha256=sha256_file(src),
        )

def test_copy_for_inference_source_mtime_changed(tmp_path, monkeypatch):
    src = _write_source(tmp_path)
    dst = tmp_path / "out" / "copy.pt"
    dst.parent.mkdir()
    real_fstat = os.fstat
    seen = set()

    def fake_fstat(fd):
        st = real_fstat(fd)
        if fd in seen:
            # second fstat on the source fd reports a newer mtime
            return _stat_with_mtime(st, st.st_mtime + 1)
        seen.add(fd)
        return st

    monkeypatch.setattr(os, "fstat", fake_fstat)
    with pytest.raises(ValueError, match="private copy failed checksum"):
        copy_for_inference(
            src, dst, expected_size=len(src.read_bytes()),
            expected_sha256=sha256_file(src),
        )

def test_copy_for_inference_wrong_expected_size(tmp_path):
    src = _write_source(tmp_path)
    dst = tmp_path / "out" / "copy.pt"
    dst.parent.mkdir()
    with pytest.raises(ValueError, match="source size changed"):
        copy_for_inference(
            src, dst, expected_size=999999,
            expected_sha256=sha256_file(src),
        )

def test_copy_for_inference_wrong_expected_sha256(tmp_path):
    src = _write_source(tmp_path)
    dst = tmp_path / "out" / "copy.pt"
    dst.parent.mkdir()
    with pytest.raises(ValueError, match="private copy failed checksum"):
        copy_for_inference(
            src, dst, expected_size=len(src.read_bytes()),
            expected_sha256="0" * 64,
        )

def test_copy_for_inference_dst_exists(tmp_path):
    src = _write_source(tmp_path)
    dst = tmp_path / "copy.pt"
    dst.write_bytes(b"preexisting")
    with pytest.raises(FileExistsError):
        copy_for_inference(
            src, dst, expected_size=len(src.read_bytes()),
            expected_sha256=sha256_file(src),
        )

def _inbox_dst(tmp_path, sub="worker-tmp"):
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    dst = inbox / sub / "candidate.pt"
    dst.parent.mkdir(parents=True)
    return inbox, dst

def test_fetch_retired_checkpoint_happy(tmp_path):
    data = b"retired-checkpoint-bytes" * 100
    meta = make_meta(data=data)
    inbox, dst = _inbox_dst(tmp_path)
    reader = FakeReader(data)
    api = FakeAPI(meta)

    fetch_retired_checkpoint(
        api, meta, dst, inbox_dir=inbox, policy=POLICY, reader=reader,
    )

    assert dst.read_bytes() == data
    assert dst.stat().st_size == len(data)
    assert sha256_file(dst) == meta["sha256Checksum"]
    assert reader.opened
    assert api.get_calls and api.get_calls[0][1] is not None
    assert "sha256Checksum" in api.get_calls[0][1]

def test_fetch_retired_checkpoint_invalid_size(tmp_path):
    meta = make_meta(data=b"")
    inbox, dst = _inbox_dst(tmp_path)
    with pytest.raises(ValueError, match="invalid checkpoint size"):
        fetch_retired_checkpoint(
            api=FakeAPI(meta), point_meta=meta, dst=dst,
            inbox_dir=inbox, policy=POLICY, reader=FakeReader(b""),
        )

def test_fetch_retired_checkpoint_dst_not_in_box(tmp_path):
    data = b"x" * 100
    meta = make_meta(data=data)
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    dst = tmp_path / "outside" / "candidate.pt"  # parent.parent != inbox
    dst.parent.mkdir(parents=True)
    with pytest.raises(ValueError, match="isolated evaluation destination"):
        fetch_retired_checkpoint(
            api=FakeAPI(meta), point_meta=meta, dst=dst,
            inbox_dir=inbox, policy=POLICY, reader=FakeReader(data),
        )

def test_fetch_retired_checkpoint_wrong_dst_name(tmp_path):
    data = b"x" * 100
    meta = make_meta(data=data)
    inbox, dst = _inbox_dst(tmp_path, sub="worker-tmp")
    dst = dst.parent / "other-name.pt"  # name != candidate.pt
    with pytest.raises(ValueError, match="isolated evaluation destination"):
        fetch_retired_checkpoint(
            api=FakeAPI(meta), point_meta=meta, dst=dst,
            inbox_dir=inbox, policy=POLICY, reader=FakeReader(data),
        )

def test_fetch_retired_checkpoint_insufficient_disk(tmp_path, monkeypatch):
    data = b"x" * 100
    meta = make_meta(data=data)
    inbox, dst = _inbox_dst(tmp_path)
    monkeypatch.setattr(shutil, "disk_usage", lambda p: type("U", (), {"free": 0})())
    with pytest.raises(ValueError, match="reserve training space"):
        fetch_retired_checkpoint(
            api=FakeAPI(meta), point_meta=meta, dst=dst,
            inbox_dir=inbox, policy=POLICY, reader=FakeReader(data),
        )

def test_fetch_retired_checkpoint_non_monotonic_progress(tmp_path):
    data = b"x" * 100
    meta = make_meta(data=data)
    inbox, dst = _inbox_dst(tmp_path)
    with pytest.raises(ValueError, match="unexpected download length"):
        fetch_retired_checkpoint(
            api=FakeAPI(meta), point_meta=meta, dst=dst,
            inbox_dir=inbox, policy=POLICY, reader=StuckReader(),
        )

def test_fetch_retired_checkpoint_final_size_mismatch(tmp_path):
    data = b"x" * 100
    meta = make_meta(data=data)
    inbox, dst = _inbox_dst(tmp_path)

    class ShortReader(FakeReader):
        def next_chunk(self, num_retries=3):
            # write only half, then claim complete
            half = self.data[: len(self.data) // 2]
            self.dst.write(half)
            self.pos = len(self.data)
            return (None, True)

    with pytest.raises(ValueError, match="expired evaluation hash mismatch"):
        fetch_retired_checkpoint(
            api=FakeAPI(meta), point_meta=meta, dst=dst,
            inbox_dir=inbox, policy=POLICY, reader=ShortReader(data),
        )

def test_fetch_retired_checkpoint_sha_mismatch(tmp_path):
    data = b"x" * 100
    meta = make_meta(data=data)
    inbox, dst = _inbox_dst(tmp_path)

    class WrongReader(FakeReader):
        def next_chunk(self, num_retries=3):
            # Wrong content, but exactly `size` bytes so the length check passes.
            self.dst.write(b"y" * len(self.data))
            self.pos = len(self.data)
            return (None, True)

    with pytest.raises(ValueError, match="expired evaluation hash mismatch"):
        fetch_retired_checkpoint(
            api=FakeAPI(meta), point_meta=meta, dst=dst,
            inbox_dir=inbox, policy=POLICY, reader=WrongReader(data),
        )

def test_fetch_retired_checkpoint_remote_mutated(tmp_path):
    data = b"x" * 100
    meta = make_meta(data=data)
    inbox, dst = _inbox_dst(tmp_path, sub="worker-tmp")

    def meta_fetcher(uid):
        # return mutated metadata (different sha256Checksum)
        return dict(meta, sha256Checksum="0" * 64)

    with pytest.raises(ValueError, match="remote changed during download"):
        fetch_retired_checkpoint(
            api=FakeAPI(meta), point_meta=meta, dst=dst,
            inbox_dir=inbox, policy=POLICY, reader=FakeReader(data),
            meta_fetcher=meta_fetcher,
        )

def test_fetch_retired_checkpoint_uses_default_meta_fetcher(tmp_path):
    data = b"x" * 100
    meta = make_meta(data=data)
    inbox, dst = _inbox_dst(tmp_path)
    api = FakeAPI(meta)
    fetch_retired_checkpoint(
        api, meta, dst, inbox_dir=inbox, policy=POLICY, reader=FakeReader(data),
    )
    assert dst.read_bytes() == data
