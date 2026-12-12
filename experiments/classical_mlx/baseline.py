"""For identical target positions, compare frequency and a smoothed previous-character predictor."""

import json
from pathlib import Path

import numpy as np

from model import SEED, B, T, V, data


def main():
    a, b = data()
    order = np.random.default_rng(SEED).permutation((len(a) - 1) // T)
    prev = np.concatenate([np.array([3], dtype=np.int32), b[:-1].astype(np.int32)])
    prev[::T] = 3
    mask = np.arange(len(prev)) % T != 0

    def score(steps):
        z = a[order[: steps * B, None] * T + np.arange(T + 1)].astype(np.int32)
        x = z[:, :-1].ravel()
        y = z[:, 1:].ravel()
        freq = np.bincount(y, minlength=V) + 0.1
        freq = freq / freq.sum()
        rows = np.bincount(x, minlength=V)
        keys, ct = np.unique(x * V + y, return_counts=True)
        pair = prev * V + b
        ix = np.minimum(np.searchsorted(keys, pair), len(keys) - 1)
        counts = np.where(keys[ix] == pair, ct[ix], 0)
        prob = (counts + 32 * freq[b]) / (rows[prev] + 32)
        prob[~mask] = freq[b[~mask]]
        return {
            "train_tokens": len(y),
            "validation_n": len(b),
            "unigram": -np.log(freq[b]).mean(),
            "bigram": -np.log(prob).mean(),
            "punctuation_4_5": float(np.isin(y, [4, 5]).mean()),
            "adjacent_same_punct": int(((x == y) & np.isin(y, [4, 5])).sum()),
            "punctuation_run_4": sum(
                1
                for row in z
                for f in (4, 5)
                if np.any(
                    (row[:-3] == f)
                    & (row[1:-2] == f)
                    & (row[2:-1] == f)
                    & (row[3:] == f)
                )
            ),
        }

    stats = {i: score(i) for i in (64, 128)}
    Path("baseline.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    main()
