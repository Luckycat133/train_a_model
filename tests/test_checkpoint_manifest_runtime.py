"""Stream checkpoint manifests and reject misleading artifact identities."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from inkcat.training import build_checkpoint_manifest


def _manifest(path, step=12):
    return build_checkpoint_manifest(path, model_name="custom-preset", step=step, stage="pretrain", backend="torch-cpu")


def test_manifest_streams_without_path_read_bytes(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint_step_000012.pt"
    data = b"a" * (1024 * 1024 + 17)
    path.write_bytes(data)
    monkeypatch.setattr(Path, "read_bytes", lambda *a: pytest.fail("whole checkpoint loaded eagerly"))
    report = _manifest(path)
    assert report["sha256"] == hashlib.sha256(data).hexdigest()
    assert report["bytes"] == len(data) and report["quality_passed"] is False
    assert report["metadata_basis"] == "caller_declared"


def test_manifest_rejects_empty_nonregular_and_filename_step_mismatch(tmp_path):
    empty = tmp_path / "empty.pt"
    empty.touch()
    with pytest.raises(ValueError, match="nonempty regular"):
        _manifest(empty)
    with pytest.raises(ValueError, match="regular"):
        _manifest(tmp_path)
    named = tmp_path / "checkpoint_step_000013.pt"
    named.write_bytes(b"weights")
    with pytest.raises(ValueError, match="step"):
        _manifest(named)


def test_manifest_rejects_source_replaced_during_hash(tmp_path, monkeypatch):
    info_path = tmp_path / "model.pt"
    info_path.write_bytes(b"original")
    original = hashlib.sha256
    class Hasher:
        def __init__(self, data=b""):
            self.digest = original()
            if data:
                self.update(data)
        def update(self, data):
            self.digest.update(data)
            replacement = info_path.with_suffix(".new")
            replacement.write_bytes(b"updated!")
            replacement.replace(info_path)
        def hexdigest(self):
            return self.digest.hexdigest()
    monkeypatch.setattr(hashlib, "sha256", Hasher)
    with pytest.raises(ValueError, match="changed"):
        _manifest(info_path)


def test_verify_export_pair_without_torch_and_destroyed_binding(tmp_path, monkeypatch, capsys):
    import json
    from inkcat import colab_runner as runner
    from inkcat.weight_artifacts import verify_fp16_sidecar
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"synthetic weights")
    sidecar = tmp_path / "config.json"
    sidecar.write_text(json.dumps({"schema_version": "inkcat-0.2-fp16-sidecar-v1", "dtype": "float16",
                                  "weights_sha256": hashlib.sha256(b"synthetic weights").hexdigest(), "weights_bytes": 17}))
    monkeypatch.setattr(runner, "_require_torch", lambda: pytest.fail("verify-export reached torch"))
    result = verify_fp16_sidecar(weights, sidecar)
    assert result["binding_verified"] and result["quality_passed"] is False
    assert runner.main(["verify-export", "--weights", str(weights), "--config", str(sidecar)]) == 0
    assert json.loads(capsys.readouterr().out) == result
    weights.write_bytes(b"different weights")
    with pytest.raises(ValueError, match="do not match"):
        verify_fp16_sidecar(weights, sidecar)
