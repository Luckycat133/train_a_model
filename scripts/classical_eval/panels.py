"""Audit fixed raw continuation panels. Flags are review cues, never quality verdicts."""

import argparse
import json
import re
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path

# Do not normalize the source. Han-only diagnostics deliberately ignore presentation.
HAN = re.compile(
    r"[〇\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    r"\U00020000-\U0002a6df\U0002a700-\U0002ee5f\U0002f800-\U0002fa1f"
    r"\U00030000-\U0003347f]"
)
BREAKS = re.compile(r"[，。！？、；：,.!?;:\r\n…]+")
TANDEM = re.compile(r"(.{2,12}?)\1{2,}")
R4_PROMPTS = (
    "天地玄黃，",
    "學而時習之，",
    "昔者莊周夢為胡蝶，",
    "山川異域，",
    "春江潮水連海平，",
)
SAMPLING = {
    "temperature": 0.8,
    "top_k": 40,
    "seed": "12345 + prompt index",
    "max_new_tokens": 120,
    "bos": False,
}


def han_only(text):
    return "".join(HAN.findall(text))


def repeated_ngrams(text, n):
    """Count excess Han windows within one continuation, never across prompts."""
    if type(n) is not int or n < 1:
        raise ValueError("invalid n-gram length")
    s = han_only(text)
    positions = max(0, len(s) - n + 1)
    excess = positions - len({s[i : i + n] for i in range(positions)})
    return {
        "positions": positions,
        "excess": excess,
        "rate": excess / positions if positions else 0.0,
    }


def _frames(clauses):
    """At least four short clauses within six with a shared beginning and varying tails."""
    seen = set()
    for start, first in enumerate(clauses):
        for width in (3, 2):
            prefix = first[:width]
            if len(first) <= width or prefix in seen:
                continue
            positions = [
                i
                for i in range(start, min(start + 6, len(clauses)))
                if width < len(clauses[i]) <= 12 and clauses[i].startswith(prefix)
            ]
            if len(positions) < 4 or len({clauses[i] for i in positions}) < 3:
                continue
            seen.update((prefix, prefix[:2]))
            yield {"prefix": prefix, "indices": positions}
            break


def diagnose(text):
    if not isinstance(text, str):
        raise TypeError("expected raw text")
    han = han_only(text)
    clauses = [s for c in BREAKS.split(text) if (s := han_only(c))]
    adjacent = []
    index = 0
    for clause, group in groupby(clauses):
        cnt = sum(1 for _ in group)
        if cnt >= 2 and len(clause) >= 2:
            adjacent.append({"clause": clause, "at": index, "count": cnt})
        index += cnt
    frames = list(_frames(clauses))
    run = max((sum(1 for _ in g) for _, g in groupby(han)), default=0)
    tandem = [
        {"unit": m.group(1), "start": m.start(), "count": len(m[0]) // len(m[1])}
        for m in TANDEM.finditer(han)
    ]
    grams = {str(k): repeated_ngrams(text, k) for k in (4, 8)}
    flags = [
        k
        for k, v in (
            ("no_han", not han),
            ("single_char_run", run >= 5),
            ("adjacent", adjacent),
            ("frames", frames),
            ("tandem", tandem),
            ("rep8", grams["8"]["rate"] >= 0.20),
        )
        if v
    ]
    # A single couplet or anaphora is not enough to call a severe loop.
    loop = (
        run >= 5
        or bool(tandem)
        or any(g["count"] >= 3 for g in adjacent)
        or "rep8" in flags
    )
    return {
        "priority": "loop" if loop else "inspect" if flags else "none",
        "longest_identical_run": run,
        "han": len(han),
        "grams": grams,
        "adjacent": adjacent,
        "frames": frames,
        "tandem": tandem,
        "flags": flags,
        "review_required": bool(flags),
    }


def _check(p):
    if (
        not isinstance(p, dict)
        or not isinstance(p.get("fingerprint"), str)
        or not re.fullmatch("[0-9a-f]{64}", p["fingerprint"])
        or type(p.get("updates")) is not int
        or p["updates"] < 1
        or type(p.get("tokens")) is not int
        or p["tokens"] < 1
        or type(p.get("review_required")) is not bool
        or p.get("sampling") != SAMPLING
        or p["sampling"]["bos"] is not False
        or not isinstance(p.get("rows"), list)
        or len(p["rows"]) != 5
    ):
        raise ValueError("invalid R4 panel")
    prompts = []
    for row in p["rows"]:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("prompt"), str)
            or not row["prompt"].strip()
            or row["prompt"] in prompts
            or not isinstance(row.get("continuation"), str)
        ):
            raise ValueError("invalid or duplicate prompt")
        prompts.append(row["prompt"])
        n = len(row["continuation"])
        if (
            n > 120
            or type(row.get("generated_tokens")) is not int
            or row["generated_tokens"] != n
            or row.get("ended_eos") is not (n < 120)
        ):
            raise ValueError("inconsistent sample length")
    old = p.get("flagged_prompts", [])
    if tuple(prompts) != R4_PROMPTS:
        raise ValueError("wrong R4 prompt sequence")
    if (
        not isinstance(old, list)
        or any(q not in prompts for q in old)
        or len(set(old)) != len(old)
        or (old and not p["review_required"])
    ):
        raise ValueError("inconsistent legacy flags")
    return p["fingerprint"], prompts


def audit(panels):
    panels = list(panels)
    if not panels:
        raise ValueError("no panels")
    identity = _check(panels[0])
    if any(_check(p) != identity for p in panels[1:]):
        raise ValueError("fingerprint, prompt order or sampling changed")
    prev_step = prev_tokens = 0
    results = []
    totals = defaultdict(Counter)
    for p in sorted(panels, key=lambda p: p["updates"]):
        if p["updates"] <= prev_step or p["tokens"] <= prev_tokens:
            raise ValueError("duplicate step or non-increasing tokens")
        prev_step, prev_tokens = p["updates"], p["tokens"]
        samples = []
        for r in p["rows"]:
            diag = diagnose(r["continuation"])
            diag["legacy_flagged"] = r["prompt"] in p.get("flagged_prompts", [])
            if diag["legacy_flagged"] and not diag["review_required"]:
                diag.update(priority="inspect", review_required=True)
            totals[r["prompt"]].update(diag["flags"])
            samples.append(dict(prompt=r["prompt"], **diag))
        results.append(
            {
                "updates": prev_step,
                "tokens": prev_tokens,
                "old_review": p["review_required"],
                "new_review": p["review_required"]
                or any(r["review_required"] for r in samples),
                "rows": samples,
            }
        )
    return {
        "format": "classical-panel-review-v1",
        "fingerprint": identity[0],
        "sampling": SAMPLING.copy(),
        "panels": results,
        "flags_by_prompt": dict(totals),
        "sample_count": 5 * len(results),
        "quality_passed": False,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("panels", type=Path, nargs="+")
    ap.add_argument("--fingerprint", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    result = audit(json.loads(p.read_text(encoding="utf-8")) for p in args.panels)
    if result["fingerprint"] != args.fingerprint:
        raise ValueError("unexpected panel fingerprint")
    from .protocol import write_once

    write_once(args.out, result)


if __name__ == "__main__":
    main()
