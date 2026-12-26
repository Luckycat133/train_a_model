"""Score every validation token once, with a synthetic initial EOS and masked right padding."""

import json
import math
import sys
import time
import unicodedata
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn

from model import SEED, B, D, T, V, batch, data, forward, initialize, load, out


def main():
    if not __debug__ or len(sys.argv) != 2 or not sys.argv[1].isdigit():
        raise SystemExit("Supply an integer checkpoint step, assertions enabled")
    step = int(sys.argv[1])
    mx.set_cache_limit(768 << 20)
    a, b = data()
    p, _opt = load(step) if step else (initialize(), {})
    for k in p:
        p[k] = p[k].astype(mx.bfloat16)
        mx.eval(p[k])
    v = json.loads((D / "tokenizer.json").read_text())["vocab"]
    cats = ["han", "punctuation", "eos", "other"]
    classes = np.full(V, 3, dtype=np.int8)
    for ch, i in v.items():
        if i == 3:
            classes[i] = 2
        elif len(ch) == 1:
            if unicodedata.name(ch, "").startswith(
                ("CJK UNIFIED IDEOGRAPH", "CJK COMPATIBILITY IDEOGRAPH")
            ):
                classes[i] = 0
            elif unicodedata.category(ch).startswith("P"):
                classes[i] = 1

    def empirical(tokens):
        f = np.bincount(tokens.ravel(), minlength=V) + 0.1
        return -np.log(f / f.sum())

    idx = np.random.default_rng(SEED).permutation((len(a) - 1) // T)[: step * B]
    seen = empirical(a[idx[:, None] * T + np.arange(1, T + 1)])
    allfreq = empirical(a)
    bs = 16
    n = len(b)
    data_buf = np.zeros(math.ceil(n / (T * bs)) * T * bs + 1, dtype="int32")
    data_buf[0] = 3
    data_buf[1 : n + 1] = b
    vectors = []
    preds = []
    start = time.perf_counter()
    for j in range(0, len(data_buf) - 1, bs * T):
        x, y, mask = batch(data_buf, np.arange(j // T, j // T + bs))
        z = forward(p, x, mask)
        l = nn.losses.cross_entropy(z, y)
        top = mx.argmax(z, axis=2)
        mx.eval(l, top)
        vectors.append(np.asarray(l).reshape(-1))
        preds.append(np.asarray(top).reshape(-1))
        if j % (32 * T * bs) == 0:
            out(done=min(n, j + T * bs), seconds=time.perf_counter() - start)
    pred = np.concatenate(preds)[:n]
    losses = np.concatenate(vectors)[:n]
    assert np.isfinite(losses).all() and len(losses) == n
    sc = {}
    for ci, name in enumerate(cats + ["all"]):
        mask = (classes[b] == ci) if name != "all" else np.ones(n, dtype=bool)
        target = b[mask]
        top = pred[mask]
        sc[name] = {
            "n": int(mask.sum()),
            "nll": float(losses[mask].astype(float).mean()),
            "unigram_seen": float(seen[target].mean()),
            "unigram_full": float(allfreq[target].mean()),
            "top1": float((top == target).mean()),
            "predicted_punctuation": float((classes[top] == 1).mean()),
        }
    chars = {i: ch for ch, i in v.items()}
    hits = np.bincount(pred, minlength=V)
    r = {
        "step": step,
        "validation_tokens": n,
        "context": T,
        "synthetic_first_input": 3,
        "break_context_every": T,
        "metrics": sc,
        "top_predictions": {
            chars[i]: int(hits[i]) for i in hits.argsort()[::-1][:12] if hits[i]
        },
    }
    Path(f"validation-{step}.json").write_text(
        json.dumps(r, ensure_ascii=False, indent=2)
    )
    print(sc)


if __name__ == "__main__":
    main()
