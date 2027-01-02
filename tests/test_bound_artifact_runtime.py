"""Descriptor-bound artifact reads, real Torch mmap and eager isolation."""
from __future__ import annotations

import hashlib
import json
import mmap
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from inkcat.artifact_io import ArtifactSnapshot, LegacyCheckpointFormatError, read_torch_artifact
from inkcat.training import build_checkpoint_manifest
from inkcat.weight_artifacts import verify_fp16_sidecar


@pytest.mark.skipif(not hasattr(os, "mkfifo") or not hasattr(os, "O_NONBLOCK"), reason="POSIX FIFO race")
@pytest.mark.parametrize("action", ["magic", "digest", "manifest", "sidecar"])
def test_artifact_open_race_rejects_fifo_without_waiting(tmp_path, action):
    # Real FIFO; the old blocking pathname open has no writer and hangs.
    # For the sidecar's former unguarded open, replace immediately after stat;
    # for the other methods replace after the last path check before open.
    source = tmp_path / "model.pt"
    source.write_bytes(b"artifact")
    config = tmp_path / "model.json"
    config.write_text(json.dumps({"schema_version": "inkcat-0.2-fp16-sidecar-v1", "dtype": "float16",
                                  "weights_sha256": hashlib.sha256(b"artifact").hexdigest(),
                                  "weights_bytes": 8}))
    code = r"""
from pathlib import Path
import os, sys
from inkcat.artifact_io import ArtifactSnapshot
from inkcat.training import build_checkpoint_manifest
from inkcat.weight_artifacts import verify_fp16_sidecar
source, config, action = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
target = config if action == "sidecar" else source
changed = False
def replace():
    global changed
    if not changed:
        changed = True
        target.rename(target.with_suffix(".original"))
        os.mkfifo(target)
original_init, original_check = ArtifactSnapshot.__init__, ArtifactSnapshot.check
def init(self, path, **kwargs):
    original_init(self, path, **kwargs)
    if action == "sidecar" and self.path == target:
        replace()
def check(self, info=None):
    original_check(self, info)
    if action != "sidecar" and self.path == target and info is None:
        replace()
ArtifactSnapshot.__init__, ArtifactSnapshot.check = init, check
try:
    if action == "manifest":
        build_checkpoint_manifest(source, model_name="tiny", step=1, stage="sft", backend="cpu")
    elif action == "sidecar":
        verify_fp16_sidecar(source, config)
    else:
        snapshot = ArtifactSnapshot(source)
        (snapshot.sha256 if action == "digest" else snapshot.zip_serialized)()
except ValueError as exc:
    assert changed and "changed" in str(exc), str(exc)
    print("rejected without waiting")
else:
    raise AssertionError("changed artifact was accepted")
"""
    result = subprocess.run([sys.executable, "-c", code, str(source), str(config), action],
                            text=True, capture_output=True, timeout=3, check=True)
    assert result.stdout.strip() == "rejected without waiting"


def test_non_pickle_load_error_rechecks_source_identity(tmp_path):
    source = tmp_path / "model.pt"
    source.write_bytes(b"old")
    def load(reference, **kwargs):
        replacement = source.with_suffix(".new")
        replacement.write_bytes(b"new")
        os.replace(replacement, source)
        raise RuntimeError("backend read error")
    with pytest.raises(ValueError, match="checkpoint changed"):
        read_torch_artifact(source, SimpleNamespace(load=load))


def test_unchanged_non_pickle_error_is_not_misreported(tmp_path):
    source = tmp_path / "model.pt"
    source.write_bytes(b"old")
    def load(reference, **kwargs):
        raise RuntimeError("backend read error")
    with pytest.raises(RuntimeError, match="^backend read error$"):
        read_torch_artifact(source, SimpleNamespace(load=load))


def test_artifact_symlink_policy_and_manifest_digests(tmp_path):
    source = tmp_path / "model.pt"
    source.write_bytes(b"PK\x03\x04payload")
    link = tmp_path / "alias.pt"
    try:
        link.symlink_to(source)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation unavailable")
    assert ArtifactSnapshot(link).zip_serialized()
    assert ArtifactSnapshot(link).sha256() == hashlib.sha256(source.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="symlink"):
        ArtifactSnapshot(link, reject_symlink=True)
    with pytest.raises(ValueError, match="symlink"):
        build_checkpoint_manifest(link, model_name="tiny", step=1, stage="sft", backend="cpu")


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux pinned proc fd mmap")
def test_real_zip_load_uses_one_bound_regular_descriptor(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    source = tmp_path / "model.pt"
    expected = torch.arange(17, dtype=torch.float32)
    torch.save({"x": expected}, source)
    info = source.stat()
    calls, opens = [], []
    original_load, original_open = torch.load, os.open
    def tracked_open(path, *args, **kwargs):
        if Path(path) == source:
            opens.append(path)
        return original_open(path, *args, **kwargs)
    def load(reference, **kwargs):
        calls.append((reference, kwargs))
        assert Path(reference) != source
        assert str(reference).startswith("/proc/self/fd/")
        fd = int(Path(reference).name)
        assert os.path.samestat(os.fstat(fd), info)
        assert os.path.samestat(os.stat(reference), info)
        return original_load(reference, **kwargs)
    monkeypatch.setattr(os, "open", tracked_open)
    monkeypatch.setattr(torch, "load", load)
    artifact = read_torch_artifact(source, torch)
    assert artifact.mapped and torch.equal(artifact.payload["x"], expected)
    assert len(calls) == len(opens) == 1
    assert calls[0][1] == {"map_location": "cpu", "weights_only": True, "mmap": True}
    with pytest.raises(OSError):
        os.fstat(int(Path(calls[0][0]).name))
    # The mapping is usable after the original descriptor closes.
    assert torch.equal(artifact.payload["x"] * 2, expected * 2)
    artifact.check()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux pinned proc fd mmap")
def test_real_zip_metadata_and_storage_never_mix_replaced_inode(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    source = tmp_path / "model.pt"
    replacement_dir = tmp_path / "replacement"
    replacement_dir.mkdir()
    replacement = replacement_dir / source.name
    torch.save({"x": torch.full((16,), 3.0)}, source)
    torch.save({"x": torch.full((16,), 99.0)}, replacement)
    assert source.stat().st_size == replacement.stat().st_size
    real_storage, real_load = torch.UntypedStorage.from_file, torch.load
    observed = []
    def storage(path, *args, **kwargs):
        # Torch already opened ZIP metadata. Change the public name just
        # before its *second* open for mapped tensor storage.
        os.replace(replacement, source)
        return real_storage(path, *args, **kwargs)
    def load(*args, **kwargs):
        payload = real_load(*args, **kwargs)
        observed.append(payload["x"].clone())
        return payload
    monkeypatch.setattr(torch.UntypedStorage, "from_file", storage)
    monkeypatch.setattr(torch, "load", load)
    with pytest.raises(ValueError, match="checkpoint changed"):
        read_torch_artifact(source, torch)
    assert len(observed) == 1
    assert torch.equal(observed[0], torch.full((16,), 3.0))


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux pinned proc fd mmap")
def test_real_zip_path_replaced_by_fifo_after_magic_does_not_hang(tmp_path):
    torch = pytest.importorskip("torch")
    source = tmp_path / "model.pt"
    torch.save({"x": torch.ones(5)}, source)
    code = r"""
from pathlib import Path
import os, sys, torch
from inkcat.artifact_io import read_torch_artifact
path = Path(sys.argv[1])
real_load = torch.load
def load(reference, **kwargs):
    path.rename(path.with_suffix(".original"))
    os.mkfifo(path)
    result = real_load(reference, **kwargs)
    assert result["x"].tolist() == [1.0] * 5
    print("original descriptor read")
    return result
torch.load = load
try:
    read_torch_artifact(path, torch)
except ValueError as exc:
    assert "changed" in str(exc), str(exc)
    print("rejected without waiting")
else:
    raise AssertionError("changed artifact accepted")
"""
    # Torch import can be slow on a shared CPU; only guard an actual hang.
    result = subprocess.run([sys.executable, "-c", code, str(source)],
                            text=True, capture_output=True, timeout=10, check=True)
    assert result.stdout.splitlines() == ["original descriptor read", "rejected without waiting"]


def test_verified_descriptor_alias_unavailable_uses_safe_eager(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    source = tmp_path / "model.pt"
    torch.save({"x": torch.arange(4)}, source)
    real_stat, real_load = Path.stat, torch.load
    def stat_path(path, *args, **kwargs):
        if str(path).startswith("/proc/self/fd/"):
            raise FileNotFoundError("proc fd namespace unavailable")
        return real_stat(path, *args, **kwargs)
    calls = []
    def load(reference, **kwargs):
        calls.append(kwargs)
        assert hasattr(reference, "fileno") and os.path.samestat(os.fstat(reference.fileno()), source.stat())
        return real_load(reference, **kwargs)
    monkeypatch.setattr(Path, "stat", stat_path)
    monkeypatch.setattr(torch, "load", load)
    artifact = read_torch_artifact(source, torch)
    assert calls == [{"map_location": "cpu", "weights_only": True, "mmap": False}]
    assert not artifact.mapped and torch.equal(artifact.payload["x"], torch.arange(4))


@pytest.mark.skipif(os.name == "nt", reason="shared mmap unsupported by Torch on Windows")
def test_ambient_mmap_enabled_shared_is_really_eager_and_never_writes_source(tmp_path, ambient_mmap_enabled):
    torch = pytest.importorskip("torch")
    from torch.utils.serialization import config

    source = tmp_path / "model.pt"
    torch.save({"x": torch.arange(8, dtype=torch.float32)}, source)
    before = source.read_bytes()
    previous = config.load.mmap
    with ambient_mmap_enabled(config), torch.serialization.set_default_mmap_options(mmap.MAP_SHARED):
        artifact = read_torch_artifact(source, torch)
        assert config.load.mmap is True
        assert torch.serialization.get_default_mmap_options() == mmap.MAP_SHARED
        assert not artifact.mapped
        artifact.payload["x"].fill_(999)
        assert source.read_bytes() == before
        artifact.check()
    assert config.load.mmap == previous


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux pinned proc fd mmap")
def test_mapping_policy_change_during_real_load_is_rejected(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    source = tmp_path / "model.pt"
    torch.save({"x": torch.ones(8)}, source)
    before = source.read_bytes()
    real_load = torch.load
    old_flags = torch.serialization.get_default_mmap_options()
    def load(*args, **kwargs):
        torch.serialization.set_default_mmap_options(mmap.MAP_SHARED)
        return real_load(*args, **kwargs)
    monkeypatch.setattr(torch, "load", load)
    try:
        with pytest.raises(ValueError, match="mmap options changed"):
            read_torch_artifact(source, torch)
        assert torch.serialization.get_default_mmap_options() == mmap.MAP_SHARED
        assert source.read_bytes() == before
    finally:
        torch.serialization.set_default_mmap_options(old_flags)


def test_legacy_safe_capability_ignores_ambient_mmap_default(tmp_path, ambient_mmap_enabled, legacy_safe_load_supported):
    torch = pytest.importorskip("torch")
    from torch.utils.serialization import config

    source = tmp_path / "legacy.pt"
    torch.save({"x": torch.arange(4)}, source, _use_new_zipfile_serialization=False)
    supported = legacy_safe_load_supported(source, torch)
    previous = source.read_bytes()
    prior_mmap = config.load.mmap
    with ambient_mmap_enabled(config):
        if supported:
            artifact = read_torch_artifact(source, torch)
            assert not artifact.mapped and torch.equal(artifact.payload["x"], torch.arange(4))
        else:
            with pytest.raises(LegacyCheckpointFormatError, match="weights_only=True.*ZIP-format"):
                read_torch_artifact(source, torch)
        assert config.load.mmap is True and source.read_bytes() == previous
    assert config.load.mmap == prior_mmap


def test_manifest_and_sidecar_regular_bytes_still_verify(tmp_path):
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"a" * (1024 * 1024 + 17))
    manifest = build_checkpoint_manifest(weights, model_name="tiny", step=1, stage="sft", backend="cpu")
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"schema_version": "inkcat-0.2-fp16-sidecar-v1", "dtype": "float16",
                                  "weights_sha256": manifest["sha256"], "weights_bytes": manifest["bytes"]}))
    assert manifest["sha256"] == hashlib.sha256(weights.read_bytes()).hexdigest()
    assert verify_fp16_sidecar(weights, config)["weights_sha256"] == manifest["sha256"]


def test_real_eager_loader_does_not_reopen_replaced_name(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    source = tmp_path / "model.pt"
    replacement = tmp_path / "new.pt"
    torch.save({"x": torch.tensor([3.0])}, source)
    torch.save({"x": torch.tensor([99.0])}, replacement)
    real_stat, real_load = Path.stat, torch.load
    def stat_path(path, *args, **kwargs):
        if str(path).startswith("/proc/self/fd/"):
            raise FileNotFoundError("proc fd unavailable")
        return real_stat(path, *args, **kwargs)
    observed = []
    def load(reference, **kwargs):
        os.replace(replacement, source)
        observed.append(real_load(reference, **kwargs)["x"].clone())
        return {"x": observed[-1]}
    monkeypatch.setattr(Path, "stat", stat_path)
    monkeypatch.setattr(torch, "load", load)
    with pytest.raises(ValueError, match="checkpoint changed"):
        read_torch_artifact(source, torch)
    assert len(observed) == 1 and observed[0].tolist() == [3.0]
