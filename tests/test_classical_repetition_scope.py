"""Pure candidate checks with no tensors or model execution."""

import random

import pytest

from src.corpus.repetition import repetition_candidates, repetition_han_ids

VOCAB = {
    "<pad>": 0,
    "<unk>": 1,
    "<bos>": 2,
    "<eos>": 3,
    "甲": 4,
    "乙": 5,
    "丙": 6,
    "，": 7,
    "。": 8,
    "丁": 9,
    "\n": 10,
    "〇": 11,
    "𠮷": 12,
    "A": 13,
    "甲乙": 14,
}
HAN = frozenset((4, 5, 6, 9, 11, 12))


class IDs:
    ndim = 2

    def __init__(self, rows):
        self.rows = rows
        self.shape = (len(rows), len(rows[0]))

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.rows


def resolve(scope="han_content", weight=0.1, ngram=4, vocab=VOCAB):
    return repetition_han_ids(vocab, scope=scope, weight=weight, ngram=ngram)


def test_only_single_han_ids_and_opt_in():
    assert resolve() == HAN
    assert isinstance(resolve(), frozenset)
    assert resolve("all", weight=0, ngram=1) is None
    assert resolve("all") is None
    with pytest.raises(ValueError, match="Han"):
        resolve(vocab={"a": 4, "甲": 1})


@pytest.mark.parametrize("scope", ["han", "", None, True, []])
def test_refuse_ambiguous_scope(scope):
    with pytest.raises(ValueError, match="repetition_scope"):
        resolve(scope)


@pytest.mark.parametrize("options", [{"weight": 0}, {"ngram": 1}, {"ngram": 2}])
def test_refuse_inert_scope(options):
    with pytest.raises(ValueError, match="han_content"):
        resolve(**options)


def endings(sequence, *, ngram, target=9):
    x = IDs([sequence])
    y = IDs([[-100] * (len(sequence) - 1) + [target]])
    default = repetition_candidates(x, y, ngram=ngram, window=64)
    limited = repetition_candidates(
        x, y, ngram=ngram, window=64, han_ids=resolve(ngram=ngram)
    )
    return ([(t, c, k) for _, t, c, k in pairs] for pairs in (default, limited))


def test_exact_punctuated_prefix_and_renormalized_count():
    # 甲，乙丙 甲，乙。 甲，乙𠮷 甲，乙[丁]
    seq = [4, 7, 5, 6, 4, 7, 5, 8, 4, 7, 5, 12, 4, 7, 5]
    plain, limited = endings(seq, ngram=4)
    assert plain == [(14, 6, 3), (14, 8, 3), (14, 12, 3)]
    assert limited == [(14, 6, 2), (14, 12, 2)]
    assert list(endings(seq, ngram=4, target=6))[1] == [(14, 12, 1)]
    assert list(endings(seq, ngram=4, target=8))[1] == limited
    assert list(endings([4, 7, 5, 6, 4, 8, 5], ngram=4))[1] == []


def test_too_little_context_and_special_boundaries():
    plain, limited = endings([4, 7, 10, 6, 4, 7, 10], ngram=4)
    assert plain == [(6, 6, 1)] and limited == []
    assert list(endings([4, 5, 6, 4, 5], ngram=3))[1] == [(4, 6, 1)]
    for token in range(4):
        assert list(endings([4, 5, 6, token, 4, 5], ngram=3))[1] == []


def test_han_scope_matches_independent_filtered_oracle():
    rng = random.Random(924)
    xs = [
        [rng.choice([4, 4, 4, 5, 5, 6, 7, 8, 9, 10, 1, 3]) for _ in range(240)]
        for _ in range(5)
    ]
    ys = [row[1:] + [-100] for row in xs]
    for n in (3, 4, 5):
        for w in (1, 9, 64):
            expected = []
            for b, seq in enumerate(xs):
                for t, target in enumerate(ys[b]):
                    if target <= 3 or t < n - 2:
                        continue
                    prefix = seq[t - n + 2 : t + 1]
                    if sum(c in HAN for c in prefix) < 2:
                        continue
                    candidates = {
                        seq[j]
                        for j in range(max(n - 1, t - w + 1), t + 1)
                        if seq[j] in HAN
                        and seq[j] != target
                        and seq[j - n + 1 : j] == prefix
                        and min(seq[j - n + 1 : t + 1]) > 3
                    }
                    expected.extend(
                        (b, t, k, len(candidates)) for k in sorted(candidates)
                    )
            assert (
                repetition_candidates(
                    IDs(xs), IDs(ys), ngram=n, window=w, han_ids=resolve(ngram=n)
                )
                == expected
            )
