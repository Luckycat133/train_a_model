"""Count literal neighbours in the frozen training text. Never inspect answer keys."""

import hashlib
import sys
from array import array
from collections import Counter
from pathlib import Path

from .panels import han_only
from .protocol import POLICY


def concordance(path, contexts, size, expected_sha, *, block=262144):
    """Count occurrences of L?R, L? and ?R, including matches spanning read chunks.

    IDs 0..3 delimit words for this lookup. Neighbours are literal, so a newline,
    punctuation or an EOS prevents an accidental match to either Han neighbour.
    """
    contexts = frozenset(contexts)
    if not contexts or block < 1 or not 4 < size <= 65536:
        raise ValueError("missing contexts or invalid dimensions")
    wanted_l = {p for p, _ in contexts}
    wanted_r = {n for _, n in contexts}
    if not all(4 <= q < size for q in wanted_l | wanted_r):
        raise ValueError("invalid neighbour id")
    center, before, after, triple = Counter(), Counter(), Counter(), Counter()
    h = hashlib.sha256()
    left = middle = -1
    with Path(path).open("rb") as f:
        while raw := f.read(2 * block):
            h.update(raw)
            ids = array("H")
            ids.frombytes(raw)
            if sys.byteorder != "little":
                ids.byteswap()
            if max(ids) >= size:
                raise ValueError("training id outside vocabulary")
            center.update(ids)
            for right in ids:
                if middle >= 4:
                    if left in wanted_l:
                        before[left, middle] += 1
                        if (left, right) in contexts:
                            triple[left, middle, right] += 1
                    if right in wanted_r:
                        after[middle, right] += 1
                left, middle = middle, right
    if h.hexdigest() != expected_sha or not center:
        raise ValueError("empty stream or training digest mismatch")
    if middle >= 4 and left in wanted_l:
        before[left, middle] += 1
    return {"center": center, "before": before, "after": after, "triple": triple}


def rank(context, pool, counts):
    """Rank by exact matches, then by both one-sided counts, frequency and token ID."""
    left, right = context

    def key(token):
        return (
            -counts["triple"][left, token, right],
            -(counts["before"][left, token] + counts["after"][token, right]),
            -counts["center"][token],
            token,
        )

    return sorted(pool, key=key)[: POLICY["shortlist"]]


def context_of(r, vocab):
    return vocab[r["left"][-1]], vocab[r["right"][0]]


def with_baseline(questions, vocab, stats):
    tokens = {i: ch for ch, i in vocab.items() if len(ch) == 1 and han_only(ch)}
    out = {}
    for r in questions:
        if r["task"] == "continuation":
            continue
        pool = [vocab[c] for c in r["options"]] if r["task"] == "variant" else tokens
        order = rank(context_of(r, vocab), pool, stats)
        out[r["id"]] = [tokens[i] for i in order]
    return out
