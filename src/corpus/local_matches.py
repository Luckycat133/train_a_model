"""Check for a shared 12-code-point run or a local edit match between records.

The caller supplies comparison strings and keeps the original text and its
offset map. Never concatenate unrelated records. Hits are review evidence,
not automatic deletion, attribution or training approval.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from typing import NamedTuple


class LocalHit(NamedTuple):
    """One witness per indexed record. Spans are zero-based and half-open."""

    record_id: str
    indexed_span: tuple[int, int]
    source_span: tuple[int, int]
    edits: int
    rule: str


# For a match of width w=max(lengths), allow up to eight Levenshtein edits
# with 5e <= w for w>=24, or 4e <= w for w>=32. Stop the alignment when
# either side first reaches the minimum width for its edit budget. The
# truncated path still qualifies. Either side could now be the longer one.
_LIMITS = {24: 4, 25: 5, 30: 6, 32: 8}
_MAX = max(_LIMITS)
_TILE = 192


def _tiles(text):
    # The overlap contains every interval of width <=32 in at least one tile.
    for start in range(0, len(text) - 11, _TILE - _MAX + 1):
        yield start, text[start:start + _TILE]
        if start + _TILE >= len(text):
            break


def _triples(text):
    return Counter(text[i:i + 3] for i in range(len(text) - 2))


def _align(x, y):
    """Charge all of x, with free prefix and suffix on y only."""
    # A path that scores at most eight edits may skip no more than eight
    # letters of x. Fewer than 20 equal letters cannot pass any budget.
    if min(len(x), len(y)) < 20 or sum((Counter(x) & Counter(y)).values()) < 20:
        return
    prev = [0] * (len(y) + 1)
    starts = list(range(len(y) + 1))
    for length, a in enumerate(x, 1):
        row = [length]
        origins = [0]
        for j, b in enumerate(y):
            cost = prev[j] + (a != b)
            start = starts[j]
            if prev[j + 1] + 1 < cost:
                cost, start = prev[j + 1] + 1, starts[j + 1]
            if row[j] + 1 < cost:
                cost, start = row[j] + 1, origins[j]
            row.append(cost)
            origins.append(start)
        prev, starts = row, origins
        best = min(row)
        if best > 8:
            return
        if length in _LIMITS and best <= _LIMITS[length]:
            end = row.index(best)
            return length, starts[end], end, best


def _pivots(a, b):
    """Yield possible first matching trigrams in a qualifying alignment."""
    positions = defaultdict(list)
    for j in range(len(b) - 2):
        positions[b[j:j + 3]].append(j)
    pairs = [(i, j) for i in range(len(a) - 2)
             for j in positions.get(a[i:i + 3], ())]
    # w-e equal characters in at most e+1 runs give >=w-3e-2 matching
    # trigrams, at least six for every budget. Count occurrences, not types.
    # Later aligned positions advance on both sides and the diagonal can
    # drift by at most eight. These are necessary conditions only.
    for k, (i, j) in enumerate(pairs):
        count = 1
        for h in range(k + 1, len(pairs)):
            p, q = pairs[h]
            if p - i > _MAX - 3:
                break
            if i < p and 0 < q - j <= _MAX - 3 and abs((p - i) - (q - j)) <= 8:
                count += 1
                if count == 6:
                    yield i, j
                    break


def _compare(name, left, a, right, b):
    if min(len(a), len(b)) < 12:
        return
    runs = {a[i:i + 12]: i for i in range(len(a) - 11)}
    for j in range(len(b) - 11):
        i = runs.get(b[j:j + 12])
        if i is not None:
            return LocalHit(name, (left + i, left + i + 12), (right + j, right + j + 12),
                            0, "exact12")
    if min(len(a), len(b)) < 20 or max(len(a), len(b)) < 24:
        return
    tried = set()
    for i, j in _pivots(a, b):
        for flip, x, y, u, v in ((False, a, b, i, j), (True, b, a, j, i)):
            for start in range(max(0, u - _MAX + 3), min(u, len(x) - 24) + 1):
                # At the anchor the two prefix lengths differ by <=8.
                lo = max(0, start + v - u - 8)
                hi = min(len(y), start + v - u + _MAX + 8)
                key = (flip, start, lo, hi)
                if key in tried:
                    continue
                tried.add(key)
                result = _align(x[start:start + _MAX], y[lo:hi])
                if result is None:
                    continue
                width, p, q, edits = result
                s, t = (start, start + width), (lo + p, lo + q)
                if flip:
                    s, t = t, s
                return LocalHit(name, (left + s[0], left + s[1]),
                                (right + t[0], right + t[1]), edits, "local_edit")


class LocalMatchIndex:
    """Index a small set of passages and stream comparison records one at a time.

    Offsets refer to the exact strings passed in. Normalize both sides in the
    same way before matching. The first verified witness per pair suffices.
    This is a cross-record audit only. No in-record or semantic deduplication.
    """

    def __init__(self, passages: Mapping[str, str]):
        if not isinstance(passages, Mapping):
            raise TypeError("passages must map stable string IDs to text")
        self._tiles = []
        self._postings = defaultdict(list)
        for name, text in passages.items():
            if not isinstance(name, str) or not name.strip() or not isinstance(text, str):
                raise ValueError("expected nonempty string IDs and string texts")
            for start, block in _tiles(text):
                key = len(self._tiles)
                self._tiles.append((name, start, block))
                for word, n in _triples(block).items():
                    self._postings[word].append((key, n))

    def find(self, source: str) -> list[LocalHit]:
        """Return at most one valid witness per matching ID in input order."""
        if not isinstance(source, str):
            raise TypeError("source must be a single string")
        hits = {}
        for right, block in _tiles(source):
            shared = defaultdict(int)
            for word, n in _triples(block).items():
                for key, count in self._postings.get(word, ()):
                    shared[key] += min(n, count)
            for key, n in shared.items():
                if n < 6:
                    continue
                name, left, other = self._tiles[key]
                if name not in hits:
                    hit = _compare(name, left, other, right, block)
                    if hit is not None:
                        hits[name] = key, hit
        return [hit for _, hit in sorted(hits.values())]
