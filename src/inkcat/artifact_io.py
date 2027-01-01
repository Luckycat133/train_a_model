"""Shared identity-checked tensor artifact reads (no eager Torch import)."""
from __future__ import annotations

import hashlib
import mmap
import os
import pickle
import stat
from dataclasses import dataclass
from pathlib import Path


def file_signature(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


class ArtifactSnapshot:
    """Check a single regular artifact identity before/after reads and publication."""
    def __init__(self, path: Path | str, *, reject_symlink: bool = False):
        self.path = Path(path)
        self.reject_symlink = reject_symlink
        if reject_symlink and self.path.is_symlink():
            raise ValueError(f"refusing symlink artifact: {self.path}")
        self.info = self.path.stat()
        if not stat.S_ISREG(self.info.st_mode) or self.info.st_size <= 0:
            raise ValueError(f"{self.path}: checkpoint must be a nonempty regular file")

    def check(self, info=None) -> None:
        if self.reject_symlink and self.path.is_symlink():
            raise ValueError(f"{self.path}: checkpoint changed to a symlink")
        try:
            current = self.path.stat() if info is None else info
        except FileNotFoundError as exc:
            raise ValueError(f"{self.path}: checkpoint changed or disappeared") from exc
        if file_signature(current) != file_signature(self.info):
            raise ValueError(f"{self.path}: checkpoint changed after opening the snapshot")

    def zip_serialized(self) -> bool:
        self.check()
        with self.path.open("rb") as handle:
            self.check(os.fstat(handle.fileno()))
            magic = handle.read(4)
            self.check(os.fstat(handle.fileno()))
        self.check()
        return magic == b"PK\x03\x04"

    def sha256(self) -> str:
        digest = hashlib.sha256()
        self.check()
        with self.path.open("rb") as handle:
            self.check(os.fstat(handle.fileno()))
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
            self.check(os.fstat(handle.fileno()))
        self.check()
        return digest.hexdigest()


@dataclass
class TorchArtifact:
    snapshot: ArtifactSnapshot
    payload: object
    mapped: bool

    def check(self) -> None:
        self.snapshot.check()


class LegacyCheckpointFormatError(ValueError):
    """The installed safe Torch loader does not support non-ZIP checkpoints."""


def read_torch_artifact(path, torch_module, *, reject_symlink=False) -> TorchArtifact:
    """Open a stable regular file with weights-only CPU deserialization.

    ZIP tensors use private mmap under the ordinary Torch default, so invalid
    metadata can be rejected without eagerly allocating all tensor storage.
    If the caller deliberately configured MAP_SHARED, use a safe eager read
    rather than allowing restored CPU optimizer tensors to modify the file.
    Pre-ZIP files remain readable only where the installed weights-only
    loader supports them. New Torch releases may reject the legacy container;
    report that explicit format refusal without unsafe pickle fallback.
    """
    snapshot = ArtifactSnapshot(path, reject_symlink=reject_symlink)
    options = {"map_location": "cpu", "weights_only": True}
    is_zip = snapshot.zip_serialized()
    mapped = is_zip
    serialization = getattr(torch_module, "serialization", None)
    get_flags = getattr(serialization, "get_default_mmap_options", None)
    if mapped and callable(get_flags) and get_flags() != getattr(mmap, "MAP_PRIVATE", 2):
        mapped = False
    if mapped:
        options["mmap"] = True
    try:
        payload = torch_module.load(snapshot.path, **options)
    except pickle.UnpicklingError as exc:
        snapshot.check()
        # Runtime capability rather than a version guess: newer Torch rejects
        # non-ZIP at the safe loader boundary; do not mislabel bad pickle
        # globals/corruption (or an actual ZIP failure) as this format change.
        message = str(exc).lower()
        if (not is_zip and "cannot use" in message and "weights_only=true" in message
                and "not in the zipfile format" in message):
            version = getattr(torch_module, "__version__", "unknown")
            raise LegacyCheckpointFormatError(
                f"{snapshot.path}: PyTorch {version} does not support legacy non-ZIP checkpoints "
                "with weights_only=True. Provide a standard ZIP-format torch.save checkpoint. "
                "Inkcat will not retry with unsafe pickle deserialization."
            ) from None
        raise
    snapshot.check()
    return TorchArtifact(snapshot, payload, mapped)


def detach_mapped_optimizer_storage(optimizer, saved, torch_module) -> None:
    """Detach host tensors that a Torch optimizer adopted without a copy.

    MAP_PRIVATE is copy-on-write, not an immutable snapshot of unread pages.
    A source rewrite could otherwise alter restored CPU moments; references
    can also prevent old checkpoint removal on some platforms. CUDA moment
    tensors are already copied to their device. Clone only retained aliases,
    preserving distinct views of the same saved storage.
    """
    def tensors(value, seen=None):
        seen = set() if seen is None else seen
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, torch_module.Tensor):
            yield value
        elif isinstance(value, dict):
            for item in value.values():
                yield from tensors(item, seen)
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from tensors(item, seen)

    def storage_key(tensor):
        if tensor.device.type != "cpu" or tensor.layout != torch_module.strided or tensor.is_meta:
            return None
        storage = tensor.untyped_storage()
        return (storage.data_ptr(), storage.nbytes()) if storage.nbytes() else None

    source_keys = {key for tensor in tensors(saved) if (key := storage_key(tensor)) is not None}
    copies = {}
    with torch_module.no_grad():
        for tensor in tensors((getattr(optimizer, "state", {}), optimizer.param_groups)):
            key = storage_key(tensor)
            if key not in source_keys:
                continue
            if key not in copies:
                copies[key] = tensor.untyped_storage().clone()
            tensor.set_(copies[key], tensor.storage_offset(), tensor.size(), tensor.stride())
