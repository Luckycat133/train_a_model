"""Local reuse regressions. All fixtures are synthetic code-point strings."""
import random

import pytest

from src.corpus.local_matches import LocalMatchIndex


def chars(n, shift=0):
    return "".join(chr(0x4E00 + shift + k) for k in range(n))


def edit_lengths(x, y):
    """Ordinary global distances for every pair of prefixes, with no seeds."""
    prev = list(range(len(y) + 1))
    for i, a in enumerate(x, 1):
        row = [i]
        for j, b in enumerate(y, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (a != b)))
            yield i, j, row[-1]
        prev = row


def accepted(width, edits):
    return edits <= 8 and (
        (width >= 24 and edits * 5 <= width)
        or (width >= 32 and edits * 4 <= width)
    )


def oracle(x, y):
    if any(x[i:i + 12] in y for i in range(len(x) - 11)):
        return True
    # Even at maximum deletion cost, the shorter side needs at least 20.
    for i in range(len(x) - 19):
        for j in range(len(y) - 19):
            if any(accepted(max(a, b), e) for a, b, e in edit_lengths(x[i:], y[j:])):
                return True
    return False


def verify(x, y, expected=True):
    hits = LocalMatchIndex({"ref": x}).find(y)
    assert len(hits) == int(expected)
    if not expected:
        return
    z, = hits
    assert z.record_id == "ref"
    l, r = z.indexed_span
    i, j = z.source_span
    assert 0 <= l < r <= len(x) and 0 <= i < j <= len(y)
    a, b = x[l:r], y[i:j]
    if z.rule == "exact12":
        assert a == b and len(a) == 12 and z.edits == 0
    else:
        assert z.rule == "local_edit"
        assert list(edit_lengths(a, b))[-1][2] == z.edits
        assert accepted(max(len(a), len(b)), z.edits)
    return z


@pytest.mark.parametrize("width,remove", [
    (24, {4, 9, 14, 19}),
    (25, {2, 7, 12, 17, 22}),  # Only 20 characters remain.
    (30, {3, 8, 13, 18, 23, 28}),
    (32, {3, 7, 11, 14, 17, 20, 24, 28}),  # Six triples, spans 29 and 21.
])
def test_insertions_and_deletions_need_no_five_character_anchor(width, remove):
    x = chars(width)
    y = "".join(c for i, c in enumerate(x) if i not in remove)
    assert all(x[i:i + 5] not in y for i in range(width - 4))
    for a, b in ((x, y), (y, x)):
        assert verify(a, b).rule == "local_edit"
        # The first feasible match straddles the end of a block on both sides.
        verify("雲" * 189 + a, "石" * 180 + b)


def test_choose_positions_not_distinct_trigram_values():
    pieces = ["甲乙丙"] * 3 + ["丁戊"] * 3 + ["甲乙丙"] * 3
    x, y = (''.join(p + s for p, s in zip(pieces, [*chars(8, offset), ""]))
            for offset in (200, 300))
    assert len(x) == len(y) == 32
    assert {x[i:i + 3] for i in range(30) if x[i:i + 3] in y} == {"甲乙丙"}
    assert verify(x, y).edits == 8


def test_first_and_last_edits_must_be_charged():
    x = chars(24)
    y = "".join("山" if i in {0, 6, 12, 18} else c for i, c in enumerate(x))
    for a, b in ((x, y), (x[::-1], y[::-1]), (y, x)):
        assert verify(a, b).edits == 4
    # Common suffix too short for an exact match. Eight mismatches in all.
    verify(x, chars(4, 100) + x[4:12] + chars(4, 120) + x[16:], False)


def test_seeded_detector_agrees_with_exhaustive_unfiltered_distance():
    rng = random.Random(120613)
    for n, count in ((24, 4), (25, 5), (30, 6), (32, 8), (34, 8)):
        for k in range(6):
            x = chars(n)
            diff = set(rng.sample(range(n), count + k % 3))
            y = "".join(c if i not in diff else ("" if k > 2 else chr(0x6200 + i))
                        for i, c in enumerate(x))
            a, b = chars(k % 2, 200) + x, y + chars(k % 3, 300)
            truth = oracle(a, b)
            verify(a, b, truth)
            verify(b, a, truth)


def test_record_boundaries_order_and_original_coordinates():
    x = "𠀀" + chars(11)
    index = LocalMatchIndex({"first": "×" * 350 + x, "other": x, "short": x[:-1]})
    assert index.find(x[:6]) == []
    assert index.find(x[6:]) == []
    assert index.find("") == []
    hits = index.find("「" + x + "」" + x)
    assert [z.record_id for z in hits] == ["first", "other"]
    assert hits[0].indexed_span == (350, 362)
    assert hits[0].source_span == (1, 13)
    assert all(z.rule == "exact12" for z in hits)
    assert index.find("「" + x + "」" + x) == hits
    assert LocalMatchIndex({}).find(x) == []


def test_does_not_silently_coerce_records():
    with pytest.raises(ValueError):
        LocalMatchIndex({"  ": "x"})
    with pytest.raises(ValueError):
        LocalMatchIndex({"x": b"not text"})
    with pytest.raises(TypeError):
        LocalMatchIndex("all records")
    with pytest.raises(TypeError):
        LocalMatchIndex({}).find(["piece one", "piece two"])
