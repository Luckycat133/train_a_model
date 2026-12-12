"""Safe checks only. The evaluator must reject untrusted inputs before running a model."""

import hashlib
import json
import sys
from copy import deepcopy

import pytest

from scripts.classical_eval.infer import check_identity, check_vocab, main


def state():
    cfg = {
        "format": "classical-continuation-state-v1",
        "tokenizer_sha256": "a" * 64,
        "model": {"vocab_size": 45},
        "plan": {"context": 512, "run_id": "the-arm", "isolate_documents": False},
        "source_revision": "b" * 40,
        "torch_version": "2.x",
        "data_identity": "e" * 64,
        "runtime_policy": {"device_name": "Tesla T4"},
    }
    fp = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    return {
        "config": cfg,
        "fingerprint": fp,
        "updates": 44,
        "attempts": 45,
        "tokens": 5789,
    }, fp


def test_identity_rejects_retained_old_metadata():
    s, fp = state()
    fields = (fp, 44, "a" * 64, 45, "2.x", {"device_name": "Tesla T4"})
    check_identity(s, *fields)
    for k, v in [
        ("updates", 43),
        ("attempts", 42),
        ("fingerprint", "b" * 64),
        ("tokens", 0),
    ]:
        bad = deepcopy(s)
        bad[k] = v
        with pytest.raises(ValueError):
            check_identity(bad, *fields)
    s["config"]["plan"]["context"] = 256
    with pytest.raises(ValueError):
        check_identity(s, *fields)


def test_declines_unavailable_device_or_missing_hash(tmp_path):
    p = tmp_path / "fixture"
    p.write_bytes(b"Should never try torch.load()")
    before = set(sys.modules)
    with pytest.raises(ValueError):
        main(
            [
                "--inputs",
                str(p),
                "--inputs-sha256",
                "a" * 64,
                "--checkpoint",
                str(p),
                "--checkpoint-sha256",
                "a" * 64,
                "--tokenizer",
                str(p),
                "--fingerprint",
                "b" * 64,
                "--updates",
                "30",
                "--out",
                str(tmp_path / "result"),
            ]
        )
    assert "torch" not in set(sys.modules) - before
    assert not (tmp_path / "result").exists()


def test_tokenizer_rejects_specials_and_unreachable_characters():
    vocab = {
        "<pad>": 0,
        "<unk>": 1,
        "<bos>": 2,
        "<eos>": 3,
        **{chr(0x4E00 + i): i + 4 for i in range(48)},
    }
    check_vocab(vocab)
    for item in [
        {"<eos>": 2},
        {"一": -1},
        {"二": -2},
        {"文字": len(vocab)},
        {"未": 1.5},
    ]:
        with pytest.raises(ValueError):
            check_vocab({**vocab, **item})


def test_refuse_shadowed_runtime_or_source(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from scripts.classical_eval.infer import (
        check_loaded_sources,
        check_origin,
        check_tree,
    )

    root = (tmp_path / "frozen").resolve()
    shadow = tmp_path / "other/src/model.py"
    shadow.parent.mkdir(parents=True)
    shadow.write_bytes(b"# same content, wrong path")
    sources = {}
    for rel in (
        "src/__init__.py",
        "src/model.py",
        "src/model_layers.py",
        "scripts/classical_runtime_policy.py",
    ):
        p = root / rel
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_bytes(shadow.read_bytes())
        sources[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    check_tree(root, sources)
    monkeypatch.setattr(
        "importlib.util.find_spec", lambda name: SimpleNamespace(origin=str(shadow))
    )
    with pytest.raises(ValueError, match="unexpected import location"):
        check_origin("src.model", root / "src/model.py")
    modules = {
        "src.model": SimpleNamespace(__file__=str(root / "src/model.py")),
        "unrelated": None,
    }
    check_loaded_sources(root, sources, modules)
    for bad in (shadow, root / "src/model_layers.py", None):
        modules["src.model"].__file__ = bad
        with pytest.raises(ValueError, match="unexpected loaded source"):
            check_loaded_sources(root, sources, modules)
    with pytest.raises(ValueError, match="missing source"):
        check_tree(root, {})
    with pytest.raises(ValueError, match="mismatch"):
        check_tree(root, {**sources, "../other/src/model.py": sources["src/model.py"]})
    (root / "src/model.py").write_bytes(b"modified")
    with pytest.raises(ValueError, match="mismatch"):
        check_tree(root, sources)
