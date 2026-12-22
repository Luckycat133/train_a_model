"""Build and reload the real character vocabulary from a local JSONL fixture."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.tokenizer import ClassicalTokenizer


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("invalid_primary", [False, 42])
def test_build_tokenizer_never_adds_non_string_characters(tmp_path, invalid_primary):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    source = dataset / "sample_train.jsonl"
    rows = [
        {"text": "床1", "content": "不"},
        {"text": [1, "bad token"]},
        {"text": {"not-a-character": True}},
        {"text": invalid_primary, "content": "月"},
        {"content": "光"},
    ]
    original = ("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n").encode("utf-8")
    source.write_bytes(original)

    result = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts/build_tokenizer.py")],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    first = tmp_path / "tokenizer.json"
    second = dataset / "tokenizer.json"
    assert first.read_bytes() == second.read_bytes()
    tokenizer = ClassicalTokenizer()
    tokenizer.load(first)
    assert "Loaded 3 text samples" in result.stdout
    assert list(tokenizer.token_to_id) == [
        "<pad>", "<unk>", "<bos>", "<eos>", "<sep>", "<cls>", "床", "1", "月", "光",
    ]
    assert tokenizer.decode(tokenizer.encode("床1月光")) == "床1月光"
    assert source.read_bytes() == original
