"""Test R4 text lookups, including chunk edges. No model import."""

import hashlib
import itertools
import random
import struct
from collections import Counter

import pytest

from scripts.classical_eval.concordance import concordance, rank, with_baseline


def test_count_before_breaks(tmp_path):
    seq = [4, 5, 6, 4, 5, 6, 4, 7, 6, 4, 3, 6, 4, 8, 6, 3, 4, 7, 7, 6, 3]
    file = tmp_path / "bin"
    file.write_bytes(struct.pack("<" + "H" * len(seq), *seq))
    sha = hashlib.sha256(file.read_bytes()).hexdigest()
    for n in [1, 2, 3, 5, 120]:
        counts = concordance(file, {(4, 6)}, 9, sha, block=n)
        assert counts == concordance(file, iter([(4, 6)]), 9, sha, block=n)
        assert counts["triple"][(4, 5, 6)] == 2
        assert counts["triple"][(4, 7, 6)] == 1
        assert not counts["triple"][(4, 3, 6)]
        assert counts["center"][7] == 3
        assert counts["before"][(4, 7)] == 2
        assert counts["after"][(7, 6)] == 2
        assert rank((4, 6), [7, 5, 8], counts) == [5, 7, 8]
        assert rank((4, 6), [8, 5, 7], counts) == [5, 7, 8]
    with pytest.raises(ValueError):
        concordance(file, {(4, 6)}, 9, "8" * 64)
    with pytest.raises(ValueError):
        concordance(file, {(4, 6)}, 7, sha)
    file.write_bytes(b"x")
    with pytest.raises(ValueError):
        concordance(file, {(4, 6)}, 9, hashlib.sha256(b"x").hexdigest())


def test_matches_literal_scan(tmp_path):
    rnd = random.Random(39)
    seq = [rnd.randrange(9) for _ in range(2079)]
    p = tmp_path / "s"
    p.write_bytes(struct.pack("<" + "H" * len(seq), *seq))
    c = concordance(
        p,
        {(4, 5), (4, 7), (6, 7)},
        9,
        hashlib.sha256(p.read_bytes()).hexdigest(),
        block=13,
    )
    assert c["triple"] == Counter(
        (i, j, k)
        for i, j, k in zip(seq, seq[1:], seq[2:])
        if j >= 4 and (i, k) in {(4, 5), (4, 7), (6, 7)}
    )
    assert c["before"] == Counter(
        (i, j) for i, j in itertools.pairwise(seq) if j >= 4 and i in [4, 6]
    )
    assert c["after"] == Counter(
        (i, j) for i, j in itertools.pairwise(seq) if i >= 4 and j in [5, 7]
    )
    assert c["center"] == Counter(seq)


def test_baseline_never_injects_a_label():
    vocab = {"江": 4, "日": 5, "海": 6, "月": 7, "山": 8, "。": 9}
    stats = {
        "triple": Counter({(4, 5, 6): 1}),
        "center": Counter({9: 50}),
        "before": Counter(),
        "after": Counter(),
    }
    questions = [
        {"id": "f", "task": "fill", "left": "江", "right": "海"},
        {
            "id": "v",
            "task": "variant",
            "left": "江",
            "right": "海",
            "options": ["日", "月"],
        },
        {"id": "g", "task": "continuation"},
    ]
    out = with_baseline(questions, vocab, stats)
    assert set(out) == {"f", "v"} and out["f"][0] == "日" and out["v"] == ["日", "月"]
    assert "。" not in out["f"]
