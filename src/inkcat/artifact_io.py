"""Shared identity-checked tensor artifact reads (no eager Torch import)."""
from __future__ import annotations

import hashlib
import mmap
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path

from .source_io import FileSnapshot


file_signature = FileSnapshot.signature


class ArtifactSnapshot(FileSnapshot):
    """Nonempty regular artifact; all byte reads use a checked descriptor."""

    def __init__(self, path: Path | str, *, reject_symlink: bool = False):
        super().__init__(path, subject="checkpoint", reject_symlink=reject_symlink,
                         require_nonempty=True)

    def zip_serialized(self) -> bool:
        with self.open() as handle:
            return handle.read(4) == b"PK\x03\x04"

    def sha256(self) -> str:
        digest = hashlib.sha256()
        with self.open() as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()


def _pinned_mmap_path(handle, snapshot: ArtifactSnapshot):
    """Return a Linux proc-fd pathname backed by the still-open descriptor.

    Public torch.load mmap requires a path and opens it again for tensor
    storage after opening the ZIP reader. Passing the caller's path would
    reintroduce the pathname race. A live Linux proc-fd alias pins the inode;
    don't assume equivalent pathname semantics elsewhere or without procfs.
    """
    if not sys.platform.startswith("linux"):
        return None
    alias = Path("/proc/self/fd") / str(handle.fileno())
    try:
        info = alias.stat()
    except OSError:
        return None
    if file_signature(info) != file_signature(snapshot.info):
        return None
    return alias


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

    ZIP tensors use private mmap through a checked Linux proc-fd alias when
    available, so invalid metadata can be rejected without eagerly allocating
    all tensor storage. Otherwise (including caller-configured MAP_SHARED)
    explicitly use safe eager reads on the checked file object, not its path.
    Caller-global Torch mapping settings must remain stable during a read.
    Pre-ZIP files remain readable only where the installed weights-only
    loader supports them. New Torch releases may reject the legacy container;
    report that explicit format refusal without unsafe pickle fallback.
    """
    snapshot = ArtifactSnapshot(path, reject_symlink=reject_symlink)
    with snapshot.open() as handle:
        is_zip = handle.read(4) == b"PK\x03\x04"
        handle.seek(0)
        serialization = getattr(torch_module, "serialization", None)
        get_flags = getattr(serialization, "get_default_mmap_options", None)
        private_flag = getattr(mmap, "MAP_PRIVATE", 2)
        # Only map through a stable descriptor alias and with a verified
        # private policy. Explicit False is necessary: Torch's ambient
        # config.load.mmap can otherwise re-enable even a shared mapping.
        mmap_path = None
        if is_zip and callable(get_flags) and get_flags() == private_flag:
            mmap_path = _pinned_mmap_path(handle, snapshot)
        mapped = mmap_path is not None
        reference = mmap_path if mapped else handle
        try:
            payload = torch_module.load(reference, map_location="cpu", weights_only=True, mmap=mapped)
        except pickle.UnpicklingError as exc:
            # Runtime capability rather than a version guess. The checked
            # descriptor context also rechecks identity on every exception.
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
        if mapped and get_flags() != private_flag:
            raise ValueError(f"{snapshot.path}: Torch mmap options changed during artifact read")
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
