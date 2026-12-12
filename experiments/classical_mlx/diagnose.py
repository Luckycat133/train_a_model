"""Flag obvious failures without deciding subjective acceptance or interrupting a run."""

import json
import sys
import unicodedata
from pathlib import Path

import numpy as np

from model import SEED, B, D, T, V, data


def main():
    if not __debug__ or len(sys.argv) != 2 or not sys.argv[1].isdigit():
        raise SystemExit("Supply an integer checkpoint step, assertions enabled")
    step = int(sys.argv[1])

    def read(file):
        return json.loads(Path(file).read_text())

    val = read(f"validation-{step}.json")
    trial = read(f"probe-{step}.json")
    assert trial["step"] == val["step"] == step
    a, b = data()
    v = read(D / "tokenizer.json")["vocab"]
    han = np.zeros(V, dtype=bool)
    for ch, i in v.items():
        if len(ch) == 1:
            han[i] = unicodedata.name(ch, "").startswith(
                ("CJK UNIFIED IDEOGRAPH", "CJK COMPATIBILITY IDEOGRAPH")
            )
    order = np.random.default_rng(SEED).permutation((len(a) - 1) // T)[: step * B]
    counts = np.bincount(
        a[order[:, None] * T + np.arange(1, T + 1)].ravel(), minlength=V
    )
    seen_val = int((han[b] & (counts[b] > 0)).sum())
    scores = val["metrics"]
    assert scores["han"]["n"] == int(han[b].sum())
    delta = {
        k: (c["unigram_seen"] - c["nll"]) * c["n"] / len(b)
        for k, c in scores.items()
        if k != "all"
    }
    assert (
        abs(sum(delta.values()) - scores["all"]["unigram_seen"] + scores["all"]["nll"])
        < 1e-6
    )
    checks = {
        "no_correct_top1_han": scores["han"]["top1"] == 0,
        "han_not_better_than_seen_frequency": delta["han"] <= 0,
        "all_greedy_samples_lack_han": not any(
            han[v[x]] for s in trial["samples"] for x in s["greedy"] if x in v
        ),
    }
    r = {
        "step": step,
        "validation_targets": len(b),
        "han_targets": scores["han"]["n"],
        "han_targets_seen_in_training": seen_val,
        "han_types_in_training": int((han & (counts > 0)).sum()),
        "contributions_to_nll_improvement_over_seen_unigram": delta,
        "failures": [k for k, fail in checks.items() if fail],
        "quality": "failed" if any(checks.values()) else "requires_review",
    }
    Path(f"diagnosis-{step}.json").write_text(json.dumps(r, indent=2))
    print(r)


if __name__ == "__main__":
    main()
