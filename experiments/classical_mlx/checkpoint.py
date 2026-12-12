"""Offline integrity checks and lossless transport. No MLX dependency."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

PILOT_MANIFEST = "11fd51acd9afa3fbcad2a8419ceceffc6f6bc923ec2c2a82e613e2e0e767e41b"
PILOT_CODE = "8c91ba62add603defae7fb5114b927007152e7aca52854e2145df2ccfa22faa3"
SHARDS = tuple(f"{i:02}.safetensors" for i in range(8))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_manifest(root, expected, *, identity=None):
    path = root / "manifest.json"
    if root.is_symlink() or path.is_symlink():
        raise ValueError("Refusing redirected checkpoint")
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if expected is not None and actual != expected:
        raise ValueError("Unexpected checkpoint manifest")
    state = json.loads(raw)
    step = state["step"]
    if (
        type(step) is not int
        or step <= 0
        or root.name != f"step-{step:06}"
        or state["tokens"] != step * 1024
        or state["identity"]["parent"] is not None
        or set(state["files"]) != set(SHARDS)
    ):
        raise ValueError("Unexpected checkpoint cursor, parent or shard list")
    if identity is not None:
        # Only the previously verified, byte-exact pilot manifest may have an older source hash.
        accepted = (
            dict(identity, code=PILOT_CODE) if actual == PILOT_MANIFEST else identity
        )
        if state["identity"] != accepted:
            raise ValueError("Model, training data, code or dependency mismatch")
    return state


def verify(path, expected):
    if path.is_symlink() or not path.is_file() or sha(path) != expected:
        raise ValueError(f"Missing or corrupt shard: {path.name}")


def restore(root, expected):
    """Accept whole files and/or numbered parts, without overwriting any file."""
    state = read_manifest(root, expected)
    for name in SHARDS:
        path = root / name
        if path.exists() or path.is_symlink():
            verify(path, state["files"][name])
            continue
        parts = sorted(root.glob(name + ".part*"))
        if not parts or any(
            part.name != f"{name}.part{i:02}" or part.is_symlink() or not part.is_file()
            for i, part in enumerate(parts)
        ):
            raise ValueError(f"Missing or unsafe parts: {name}")
        with tempfile.TemporaryDirectory(dir=root) as temp:
            staged = Path(temp) / name
            with staged.open("xb") as out:
                for part in parts:
                    with part.open("rb") as src:
                        shutil.copyfileobj(src, out, length=8 << 20)
                out.flush()
                os.fsync(out.fileno())
            verify(staged, state["files"][name])
            os.link(staged, path)
    return state


def split(root, destination, expected):
    """Build a separate upload folder. Publish its manifest only after every part is ready."""
    state = read_manifest(root, expected)
    target = destination / root.name
    target.mkdir(parents=True, exist_ok=False)
    for name in SHARDS:
        path = root / name
        verify(path, state["files"][name])
        h = hashlib.sha256()
        with path.open("rb") as source:
            number = 0
            while data := source.read(92 << 20):
                with (target / f"{name}.part{number:02}").open("xb") as part:
                    part.write(data)
                h.update(data)
                number += 1
        if h.hexdigest() != state["files"][name]:
            raise ValueError("Source changed during split")
    manifest = (root / "manifest.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != expected:
        raise ValueError("Source manifest changed during split")
    with (target / "manifest.json").open("xb") as f:
        f.write(manifest)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--manifest-sha256", default=PILOT_MANIFEST)
    parser.add_argument(
        "--split-to",
        type=Path,
        help="Create a separate upload directory instead of reassembling",
    )
    args = parser.parse_args()
    if args.split_to:
        print(split(args.folder, args.split_to, args.manifest_sha256))
    else:
        print("Verified step", restore(args.folder, args.manifest_sha256)["step"])


if __name__ == "__main__":
    main()
