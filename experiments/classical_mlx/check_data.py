import hashlib
import json
from pathlib import Path

import numpy as np

from model import SEED, B, T, data


def main():
    a, b = data()

    def docs(x):
        ends = np.flatnonzero(x == 3)
        assert ends[-1] == len(x) - 1
        seen = set()
        j = 0
        for i in ends:
            seen.add(hashlib.sha256(x[j:i]).digest())
            j = i + 1
        return seen, len(ends)

    u, n = docs(a)
    v, m = docs(b)
    order = np.random.default_rng(SEED).permutation((len(a) - 1) // T)[: 128 * B]
    test = a[order[:, None] * T + np.arange(T)]
    r = {
        "train_tokens": len(a),
        "train_docs": n,
        "train_unique": len(u),
        "val_tokens": len(b),
        "val_docs": m,
        "val_unique": len(v),
        "train_val_exact_token_doc_overlap": len(u & v),
        "train_unknown": int((a == 1).sum()),
        "windows": len(order),
        "unique_windows": len(set(order)),
        "windows_with_eos": int((test == 3).any(1).sum()),
        "eos": int((test == 3).sum()),
        "scope": "tokenized exact match only, validation, no test split",
    }
    Path("data-check.json").write_text(json.dumps(r, indent=2))
    print(r)


if __name__ == "__main__":
    main()
