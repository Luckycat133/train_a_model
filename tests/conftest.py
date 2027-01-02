"""Ensure src imports and share real safe-serializer capability fixtures."""
from __future__ import annotations

import pickle
from contextlib import contextmanager
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture
def legacy_safe_load_supported():
    """Probe a known locally generated non-ZIP file using Torch itself.

    Older Torch must successfully read it; a newer backend may explicitly
    refuse the container. All other exceptions remain test failures.
    """
    def probe(path, torch_module):
        try:
            torch_module.load(path, map_location="cpu", weights_only=True)
        except pickle.UnpicklingError as exc:
            message = str(exc)
            assert "weights_only=True" in message
            assert "not in the zipfile format" in message
            return False
        return True
    return probe


@pytest.fixture
def private_mmap_expected():
    """The live CPU CI target has Linux proc-fd mapping; others use eager."""
    return sys.platform.startswith("linux") and Path("/proc/self/fd").is_dir()

@pytest.fixture
def ambient_mmap_enabled():
    """Restore Torch's dynamic SubConfigProxy value, never delete its key.

    pytest 9.2 monkeypatch treats proxy attributes absent from __dict__ as
    newly added attributes, and undo() hides the actual Torch config key.
    Explicit value restoration works on both older and newer pytest.
    """
    @contextmanager
    def enable(config):
        previous = config.load.mmap
        config.load.mmap = True
        try:
            yield
        finally:
            config.load.mmap = previous
    return enable
