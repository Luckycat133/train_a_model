"""Past-only projected Han candidate checks. No model or tensor imports."""
from types import SimpleNamespace

import pytest

from src.corpus import repetition as rep


VOCAB = {c: i + 4 for i, c in enumerate("甲乙丙丁戊己庚，。\n：\u3000\t𠮷〇□A黃黄")}
VOCAB.update({"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3})


def matrix(*rows):
    a = SimpleNamespace(ndim=2, shape=(len(rows), len(rows[0])))
    a.detach = a.cpu = lambda: a
    a.tolist = lambda: list(rows)
    return a


def options(n=3, w=0.1, vocab=VOCAB):
    return rep.repetition_options(vocab, scope="han_local", weight=w, ngram=n)


def last(text, gold="庚", *, n=3, window=64):
    labels = [-100] * (len(text) - 1) + [VOCAB[gold]]
    out = rep.repetition_candidates(
        matrix([VOCAB[c] for c in text]), matrix(labels), ngram=n, window=window,
        **options(n),
    )
    return [(t, z, k) for _, t, z, k in out]


def test_scope_defaults_and_special_ids():
    assert rep.repetition_options(VOCAB, scope="all", weight=0, ngram=1) == {"han_ids": None}
    older = rep.repetition_options(VOCAB, scope="han_content", weight=0.1, ngram=3)
    assert older == {"han_ids": options()["han_ids"]}
    assert options()["separator_ids"] == {VOCAB[c] for c in "，。\n：\u3000\t"}
    assert options()["han_ids"] == {VOCAB[c] for c in "甲乙丙丁戊己庚𠮷〇黃黄"}
    for n, w in [(2, 0.1), (3, 0)]:
        with pytest.raises(ValueError, match="han_local"):
            options(n, w)
    with pytest.raises(ValueError, match="Han"):
        options(vocab={"甲": 2, "。": 4})


@pytest.mark.parametrize("sep", ["，", "。\n", "\t", "\u3000", "：\n"])
def test_separator_projection_but_window_counts_raw_tokens(sep):
    text = "甲乙丙" + sep + "甲乙"
    assert last(text, window=2 + len(sep)) == []
    assert last(text, window=3 + len(sep)) == [(len(text) - 1, VOCAB["丙"], 1)]
    assert last(text, "丙") == []
    assert last(text, "，") == []
    assert last(text, n=4) == []


def test_no_duplicate_credit_before_punctuation_or_non_han_target():
    text = "甲乙丙，\n甲乙。\n丁"
    seq = [VOCAB[c] for c in text]
    x, y = matrix(seq[:-1]), matrix(seq[1:])
    assert rep.repetition_candidates(x, y, ngram=3, window=64, **options()) == [
        (0, 8, VOCAB["丙"], 1)
    ]


def test_longer_prefix_farther_back_and_no_glyph_folding():
    assert not last("甲乙丙丁戊己甲乙")
    assert last("甲乙丙丁戊己甲乙丙") == [(8, VOCAB["丁"], 1)]
    assert not last("甲黃丙甲黄")
    assert last("𠮷〇乙，𠮷〇") == [(5, VOCAB["乙"], 1)]


def test_earlier_valid_occurrence_survives_closer_shorter_mismatch():
    assert last("乙甲甲甲甲乙乙甲甲", "乙", window=6) == [(8, VOCAB["甲"], 1)]
    assert not last("乙甲甲甲甲乙乙甲甲", "乙", window=5)


def test_distinct_negatives_and_current_gold():
    seq = "丁甲乙丙甲乙丁甲乙"
    assert last(seq) == [(8, VOCAB["丙"], 2), (8, VOCAB["丁"], 2)]
    assert last(seq, "丁") == [(8, VOCAB["丙"], 1)]
    assert last("甲乙丙甲乙丙甲乙") == [(7, VOCAB["丙"], 1)]


@pytest.mark.parametrize("token", [0, 1, 2, 3, VOCAB["□"], VOCAB["A"]])
def test_boundaries_are_hard_and_do_not_cross_rows(token):
    a, b, c, d = map(VOCAB.__getitem__, "甲乙丙丁")
    xs = matrix([a, b, c, token, a, b], [a, b, d, a, b, c])
    ys = matrix([b, c, token, a, b, d], [b, d, a, b, c, -100])
    assert rep.repetition_candidates(xs, ys, ngram=3, window=64, **options()) == [
        (1, 4, d, 1)
    ]


def test_future_and_unrelated_labels_cannot_change_candidate():
    a, b, c, d = map(VOCAB.__getitem__, "甲乙丙丁")
    for later in (3, a, c, d):
        out = rep.repetition_candidates(
            matrix([a, b, c, a, b, later]), matrix([later] * 4 + [d, later]),
            ngram=3, window=4, **options(),
        )
        assert [z for z in out if z[1] == 4] == [(0, 4, c, 1)]


def test_incoherent_projected_filters_are_rejected():
    x = matrix([4, 5, 6])
    for h, sep in [(None, frozenset()), ({4, 5}, {4}), ({3}, set()), ({4}, {1})]:
        with pytest.raises(ValueError):
            rep.repetition_candidates(x, x, ngram=3, window=4, han_ids=h, separator_ids=sep)
