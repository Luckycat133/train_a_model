import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from model import D, T, batch, data, forward, load


def main():
    if not __debug__ or len(sys.argv) != 2 or not sys.argv[1].isdigit():
        raise SystemExit("Supply an integer checkpoint step, assertions enabled")
    step = int(sys.argv[1])
    train, _val = data()
    p, _state = load(step)
    mx.set_cache_limit(512 << 20)

    def checks():
        # Shift characters before the boundary only, test the logits on BOTH sides.
        pos = next(
            i for i in range(100) if (train[i * T + 40 : i * T + 220] == 3).any()
        )
        orig = train[pos * T : pos * T + T + 1].copy()
        e = int(np.where(orig[40:220] == 3)[0][0]) + 40
        mod = orig.copy()
        mod[:e] = np.where(orig[:e] == 3, 3, 29)
        x, _y, m = batch(np.concatenate([orig[:T], mod]), np.array([0, 1]))
        d = mx.abs(mx.subtract(*forward(p, x, m)))
        before = d[:e].max().item()
        after = d[e:].max().item()
        unmasked = mx.abs(mx.subtract(*forward(p, x, "causal")))[e:].max().item()
        assert before > 0 and after == 0 and unmasked > 0
        mod = orig.copy()
        mod[129:] = 43
        x, _y, m = batch(np.concatenate([orig[:T], mod]), np.array([0, 1]))
        future = mx.abs(mx.subtract(*forward(p, x, m)))[:129].max().item()
        assert future == 0
        return {
            "train_window": pos,
            "eos_at": e,
            "changed_prefix_max_delta": before,
            "isolated_suffix_max_delta": after,
            "unmasked_suffix_max_delta": unmasked,
            "future_leakage_max_delta": future,
        }

    def samples():
        v = json.loads((D / "tokenizer.json").read_text())["vocab"]
        chars = {i: c for c, i in v.items()}
        prompts = ["子曰：", "昔者，", "太史公曰：", "天下之治，"]
        z = []
        for q in prompts:
            ids = [v[c] for c in q]
            generated = []
            start = time.perf_counter()
            for j in range(48):
                logits = forward(p, mx.array([ids]), "causal")[0, -1]
                top = mx.argmax(logits[3:]).item() + 3
                if j == 0:
                    first = time.perf_counter()
                if top == 3:
                    break
                generated.append(chars[top])
                ids.append(top)
            dur = time.perf_counter() - first
            text = "".join(generated)
            grams = [text[i : i + 4] for i in range(len(text) - 3)]
            z.append(
                {
                    "prompt": q,
                    "greedy": text,
                    "stopped_eos": top == 3,
                    "dup4": (1 - len(set(grams)) / len(grams)) if grams else None,
                    "prefill_ms": (first - start) * 1000,
                    "decode_tps": j / dur if j else None,
                }
            )
        return z

    r = {"step": step, "boundary": checks(), "samples": samples()}
    Path(f"probe-{step}.json").write_text(json.dumps(r, ensure_ascii=False, indent=2))
    print(r)


if __name__ == "__main__":
    main()
