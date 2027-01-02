"""Pure serializer boundary regression: no unsafe legacy fallback on new Torch."""
from __future__ import annotations

import mmap
import os
import pickle
from types import SimpleNamespace

import pytest

from inkcat.artifact_io import LegacyCheckpointFormatError, read_torch_artifact

# Exact distinguishing text observed in Torch 2.16.0 CI, without the upstream
# suggestion to disable weights_only.
LEGACY_REFUSAL = (
    "Cannot use ``weights_only=True`` with a checkpoint that is not in the zipfile format, "
    "such as one saved before PyTorch 1.6 or with ``_use_new_zipfile_serialization=False``."
)


@pytest.mark.parametrize("magic,reason,expected", [
    (b"legacy", LEGACY_REFUSAL, LegacyCheckpointFormatError),
    (b"PK\x03\x04", LEGACY_REFUSAL, pickle.UnpicklingError),
    (b"legacy", "Unsupported global in weights-only payload", pickle.UnpicklingError),
])
def test_format_refusal_is_narrow_and_never_retries(tmp_path, magic, reason, expected, private_mmap_expected):
    source = tmp_path / "checkpoint.pt"
    source.write_bytes(magic + b"fixture")
    calls = []
    def load(reference, **kwargs):
        calls.append(kwargs)
        if kwargs["mmap"]:
            assert reference != source and str(reference).startswith("/proc/self/fd/")
            assert os.path.samestat(reference.stat(), source.stat())
            assert reference.read_bytes() == magic + b"fixture"
        else:
            assert os.path.samestat(os.fstat(reference.fileno()), source.stat())
            assert reference.tell() == 0
            assert reference.read() == magic + b"fixture"
        raise pickle.UnpicklingError(reason)
    runtime = SimpleNamespace(
        load=load, __version__="2.16.0+cpu",
        serialization=SimpleNamespace(get_default_mmap_options=lambda: getattr(mmap, "MAP_PRIVATE", 2)),
    )
    with pytest.raises(expected) as caught:
        read_torch_artifact(source, runtime)
    assert len(calls) == 1
    assert calls[0] == {"map_location": "cpu", "weights_only": True,
                        "mmap": magic.startswith(b"PK") and private_mmap_expected}
    if expected is LegacyCheckpointFormatError:
        assert "PyTorch 2.16.0+cpu" in str(caught.value)
        assert "standard ZIP-format torch.save" in str(caught.value)
        assert "weights_only=True" in str(caught.value)
        assert "will not retry" in str(caught.value)
        assert caught.value.__suppress_context__
    else:
        assert str(caught.value) == reason
    assert source.read_bytes() == magic + b"fixture"


def test_detects_replaced_source_even_on_safe_format_refusal(tmp_path):
    source = tmp_path / "checkpoint.pt"
    source.write_bytes(b"legacy")
    def load(path, **kwargs):
        replacement = source.with_suffix(".replacement")
        replacement.write_bytes(b"new source")
        os.replace(replacement, source)
        raise pickle.UnpicklingError(LEGACY_REFUSAL)
    with pytest.raises(ValueError, match="changed") as caught:
        read_torch_artifact(source, SimpleNamespace(load=load))
    assert not isinstance(caught.value, LegacyCheckpointFormatError)
