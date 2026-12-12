"""Offline integrity tests. Do not import MLX, load weights or start training."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.classical_mlx import checkpoint as cp


def digest(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def point(tmp_path):
    root = tmp_path / "step-000128"
    root.mkdir()
    files = {}
    for i in range(8):
        file = root / f"{i:02}.safetensors"
        data = bytes([i]) * 20
        file.write_bytes(data)
        files[file.name] = digest(data)
    state = {
        "identity": {"parent": None},
        "step": 128,
        "tokens": 128 * 1024,
        "files": files,
    }
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps(state))
    return root, digest(manifest.read_bytes())


def test_import_and_no_implicit_training(tmp_path):
    script = Path(cp.__file__).with_name("scratch.py")
    run = subprocess.run(
        [sys.executable, "-B", str(script)],
        cwd=tmp_path,
        check=False,
        text=True,
        capture_output=True,
    )
    assert run.returncode == 2 and "--train" in run.stderr
    assert not list(tmp_path.iterdir())


def test_mixed_transport(point):
    root, expected = point
    full = root / "01.safetensors"
    data = full.read_bytes()
    full.unlink()
    (root / "01.safetensors.part00").write_bytes(data[:8])
    (root / "01.safetensors.part01").write_bytes(data[8:])
    cp.restore(root, expected)
    assert full.read_bytes() == data
    cp.restore(root, expected)
    assert not list(root.glob("*.tmp"))


@pytest.mark.parametrize(
    "defect",
    [
        "gap",
        "wrong_bytes",
        "symlink",
        "missing",
        "foreign_manifest",
        "wrong_cursor",
        "wrong_parent",
        "extra_path",
    ],
)
def test_refuse_incomplete_checkpoint(point, defect):
    root, expected = point
    file = root / "01.safetensors"
    manifest = root / "manifest.json"
    file.unlink()
    if defect == "gap":
        (root / "01.safetensors.part01").write_bytes(bytes([1]) * 20)
    elif defect == "wrong_bytes":
        (root / "01.safetensors.part00").write_bytes(b"truncated")
    elif defect == "symlink":
        out = root.parent / "elsewhere"
        out.write_bytes(bytes([1]) * 20)
        (root / "01.safetensors.part00").symlink_to(out)
    elif defect == "foreign_manifest":
        manifest.write_bytes(manifest.read_bytes() + b"\n")
    elif defect in ("wrong_cursor", "wrong_parent", "extra_path"):
        file.write_bytes(bytes([1]) * 20)
        state = json.loads(manifest.read_text())
        if defect == "wrong_cursor":
            state["tokens"] -= 1
        if defect == "wrong_parent":
            state["identity"]["parent"] = "unknown"
        if defect == "extra_path":
            state["files"]["../evil"] = digest(b"x")
        manifest.write_text(json.dumps(state))
        expected = digest(manifest.read_bytes())
    with pytest.raises(ValueError):
        cp.restore(root, expected)
    assert not list(root.glob("*.tmp"))
    if defect in ("gap", "wrong_bytes", "symlink", "missing"):
        assert not file.exists()


def test_split_and_reassemble_without_overwrite(point, tmp_path):
    root, expected = point
    staged = cp.split(root, tmp_path / "transport", expected)
    assert not list(staged.glob("*.safetensors"))
    cp.restore(staged, expected)
    for name in cp.SHARDS:
        assert (root / name).read_bytes() == (staged / name).read_bytes()
    with pytest.raises(FileExistsError):
        cp.split(root, staged.parent, expected)


def test_other_code_cannot_silently_resume(point):
    root, expected = point
    with pytest.raises(ValueError, match="mismatch"):
        cp.read_manifest(root, expected, identity={"parent": None, "code": "different"})


def test_reject_unbounded_entry_even_without_mlx(tmp_path):
    script = Path(cp.__file__).with_name("scratch.py")
    for args in (
        ["--train"],
        ["--until", "8"],
        ["--train", "--resume", "4", "--until", "4"],
    ):
        result = subprocess.run(
            [sys.executable, "-B", str(script), *args],
            cwd=tmp_path,
            capture_output=True,
            check=False,
        )
        assert result.returncode == 2
    assert not list(tmp_path.iterdir())
