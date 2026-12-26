"""Compare the same targets using a held-out set of disjoint 256-token windows."""

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn

from model import SEED, B, T, V, batch, data, forward, load


def main():
    if not __debug__ or len(sys.argv) != 2 or not sys.argv[1].isdigit():
        raise SystemExit("Supply an integer checkpoint step, assertions enabled")
    step = int(sys.argv[1])
    a, b = data()
    mx.set_cache_limit(512 << 20)
    p, _ = load(step)
    for w in p.values():
        assert mx.isfinite(w).all().item()
    universe = np.arange((len(b) - 1) // T)
    excluded = np.random.default_rng(93).choice(len(universe), 16, replace=False)
    choice = np.random.default_rng(515).choice(
        np.setdiff1d(universe, excluded), 128, replace=False
    )
    order = np.random.default_rng(SEED).permutation((len(a) - 1) // T)[: step * B]

    def empirical(tokens):
        f = np.bincount(tokens.ravel(), minlength=V) + 0.1
        return -np.log(f / f.sum())

    seen = empirical(a[order[:, None] * T + np.arange(1, T + 1)])
    full = empirical(a)
    rows = []
    for idx in choice.reshape(-1, B):
        x, y, mask = batch(b, idx)
        diag = mx.array(np.broadcast_to(np.eye(T, dtype=bool), (B, 1, T, T)).copy())

        def score(m, x=x, y=y):
            return np.array(nn.losses.cross_entropy(forward(p, x, m), y).mean(axis=-1))

        rows.append(
            np.stack(
                [
                    score(mask),
                    score(diag),
                    seen[np.asarray(y)].mean(1),
                    full[np.asarray(y)].mean(1),
                ],
                axis=1,
            )
        )
    a = np.concatenate(rows, axis=0)
    scores = dict(
        zip(
            [
                "model",
                "only_last_token",
                "unigram_trained_tokens",
                "unigram_entire_train_split",
            ],
            a.mean(0).tolist(),
        )
    )
    r = {
        "step": step,
        "tokens": len(choice) * T,
        "windows": choice.tolist(),
        "nll": scores,
        "better_than_last_token_windows": int((a[:, 0] < a[:, 1]).sum()),
        "better_than_seen_freq_windows": int((a[:, 0] < a[:, 2]).sum()),
        "finite": True,
    }
    Path(f"context-{step}.json").write_text(json.dumps(r, indent=2))
    print(
        scores, r["better_than_last_token_windows"], r["better_than_seen_freq_windows"]
    )


if __name__ == "__main__":
    main()
