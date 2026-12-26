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

# Hard boundary between repetition runs: a blank line, any bracket/markup,
# digit, editorial sign or other character outside Han/space/tab/punctuation,
# or a lone CR.  A single newline is dropped inside a run and is not a
# boundary, so clauses separated only by newlines stay in one run.
_HAN_CHARS = HAN.pattern[1:-1]
_HARD = re.compile(
    r"(?:\r?\n)[ \t　，。；、,;]*(?:\r?\n)"
    r"|[^" + _HAN_CHARS + r" \t　，。；、,;\r\n]+"
    r"|\r(?!\n)"
)
_DROP_CHARS = set(" \t　，。；、,;\r\n")
_DROP = re.compile(r"[ \t　，。；、,;\r\n]+")
# Primitive unit of 2-12 Han characters repeated at least 3 times.  The
# lookahead exposes every position, so all phase rotations of a cycle are seen.
_REPEAT = re.compile(r"(?=(.{2,12}?)\1\1)")
_TITLE = re.compile(r"《([^》]{1,60})》")
# Title mentions separated by more than this many characters belong to
# different short continuation windows.
_TITLE_WINDOW_GAP = 80
_TRAILING_PARTICLES = "也矣乎哉焉耳耶歟兮"
_LEADING_DISCOURSE = frozenset("今夫且然故而乃則")
_FUNCTION_HAN = frozenset(
    "之乎者也矣焉哉耳耶歟兮其於以而則乃故夫今且然所為不無未非有可亦皆莫若如曰云此彼是"
)


def han_only(text):
    return "".join(HAN.findall(text))


def find_periodic_repeats(text):
    """Find primitive Han units of 2-12 chars repeated >= 3x in raw text.

    Runs are split at hard boundaries (blank lines, brackets/markup, digits,
    <eos>, editorial marks...) so a repeat never crosses one.  Every hit
    carries exact Unicode offsets into the original text.  Within a run all
    phase rotations of a primitive cycle are considered and the
    punctuation-aligned, maximally extended phase is reported.

    Returns a list of hits:
        unit   - the primitive Han unit (str)
        count  - repetitions of the unit (int, >= 3)
        start  - raw offset of the first Han char (int, inclusive)
        end    - raw offset after the last Han char (int, exclusive)
        han    - total Han characters in the run (int)
        level  - "review" when han >= 12 else "short"
        phases - all considered phase rotations (list of dicts)
    """
    if not isinstance(text, str):
        raise TypeError("expected raw text")
    hits = []
    start = 0
    for boundary in _HARD.finditer(text):
        block_end = boundary.start()
        if block_end - start >= 6:
            hits.extend(_periodic_block(text, start, block_end))
        start = boundary.end()
    if len(text) - start >= 6:
        hits.extend(_periodic_block(text, start, len(text)))
    return hits


def _periodic_block(raw, left, right):
    s = raw[left:right]
    t = _DROP.sub("", s)
    if len(t) < 6:
        return []
    # Raw offsets of every kept (Han) character inside this block.
    offsets = [n for n in range(left, right) if raw[n] not in _DROP_CHARS]
    hits = []
    for m in _REPEAT.finditer(t):
        i = m.start()
        unit = m[1]
        width = len(unit)
        if len(set(unit)) == 1:
            continue
        if i and t[i - 1] == unit[-1]:
            continue
        end = i + 3 * width
        while end < len(t) and t.startswith(unit, end):
            end += width
        limit = end
        while limit < len(t) and t[limit] == t[limit - width]:
            limit += 1
        phases = []
        for j in range(i, i + width):
            n = (limit - j) // width
            if n < 3:
                break
            k = j + n * width
            punct = sum(
                1
                for z in range(j + width, k, width)
                if any(
                    c in "，。；、,;"
                    for c in raw[offsets[z - 1] + 1 : offsets[z]]
                )
            )
            phases.append(
                {
                    "unit": t[j : j + width],
                    "count": n,
                    "start": offsets[j],
                    "end": offsets[k - 1] + 1,
                    "han": n * width,
                    "punctuation": punct,
                }
            )
        if not phases:
            continue
        best = max(phases, key=lambda p: (p["count"], p["punctuation"]))
        hits.append(
            {
                "unit": best["unit"],
                "count": best["count"],
                "start": best["start"],
                "end": best["end"],
                "han": best["han"],
                "level": "review" if best["han"] >= 12 else "short",
                "phases": phases,
            }
        )
    return hits


def find_book_title_repeats(text):
    """Dense repeated 《...》 book-title mentions in one continuation.

    A hit is reported when the same title appears at least 3 times in the
    text, or when a short continuation window holds at least 4 title
    mentions with at least one title repeated inside it.  Each hit carries
    exact Unicode offsets and the titles/counts involved.

    Returns a list of hits:
        title    - the repeated title driving the hit (str), or None when
                   the hit is a dense window without a single dominant title
        count    - mentions counted for the hit
        start    - raw offset of the first relevant 《 (int, inclusive)
        end      - raw offset after the last relevant 》 (int, exclusive)
        titles   - {title: count} for every title inside the reported span
        mentions - every title mention inside the span, each
                   {"title", "start", "end"}
    """
    if not isinstance(text, str):
        raise TypeError("expected raw text")
    mentions = [
        {"title": m.group(1), "start": m.start(), "end": m.end()}
        for m in _TITLE.finditer(text)
    ]
    if not mentions:
        return []

    hits = []
    used_spans = set()
    totals = Counter(m["title"] for m in mentions)

    def emit(title, count, span_start, span_end, span_mentions, span_titles):
        span = (span_start, span_end)
        if span in used_spans:
            return
        used_spans.add(span)
        hits.append(
            {
                "title": title,
                "count": count,
                "start": span_start,
                "end": span_end,
                "titles": dict(span_titles),
                "mentions": [
                    {"title": x["title"], "start": x["start"], "end": x["end"]}
                    for x in span_mentions
                ],
            }
        )

    # Same title repeated at least 3 times anywhere in the continuation.
    for title, count in totals.items():
        if count < 3:
            continue
        pos = [m for m in mentions if m["title"] == title]
        emit(title, count, pos[0]["start"], pos[-1]["end"], pos, {title: count})

    # Dense short window: >= 4 mentions with a repeated title inside it.
    cluster = [mentions[0]]
    for prev, cur in zip(mentions, mentions[1:]):
        if cur["start"] - prev["end"] <= _TITLE_WINDOW_GAP:
            cluster.append(cur)
        else:
            _emit_title_window(cluster, totals, emit)
            cluster = [cur]
    _emit_title_window(cluster, totals, emit)
    return hits


def _emit_title_window(cluster, totals, emit):
    if len(cluster) < 4:
        return
    window_counts = Counter(m["title"] for m in cluster)
    if max(window_counts.values()) < 2:
        return  # no repeated title inside the window
    title, count = window_counts.most_common(1)[0]
    pos = [m for m in cluster if m["title"] == title]
    emit(title, count, pos[0]["start"], pos[-1]["end"], pos, dict(window_counts))


def _clauses_with_offsets(text):
    """Split raw text into Han clauses like diagnose(), tracking raw offsets."""
    clauses = []
    cursor = 0
    for chunk in BREAKS.split(text):
        s = han_only(chunk)
        if not s:
            continue
        i = text.find(chunk, cursor)
        if i < 0:
            i = cursor
        clauses.append({"text": s, "start": i, "end": i + len(chunk)})
        cursor = i + len(chunk)
    return clauses


def _alternating_runs(clauses):
    """2-clause ABAB / ABABA runs of 2.5+ rounds (>= 5 clauses)."""
    runs = []
    n = len(clauses)
    i = 0
    while i <= n - 5:
        a = clauses[i]["text"]
        b = clauses[i + 1]["text"]
        if not a or not b or a == b:
            i += 1
            continue
        j = i + 2
        while j + 1 < n and clauses[j]["text"] == a and clauses[j + 1]["text"] == b:
            j += 2
        if j < n and clauses[j]["text"] == a:  # trailing A completes an ABABA ending
            j += 1
        if j - i >= 5:
            runs.append((list(range(i, j)), [c["text"] for c in clauses[i:j]]))
            i = j
            continue
        i += 1
    return runs


def _slotted_suffix_frames(clauses, covered):
    """>= 4 short clauses within 6 sharing a 2-3 Han suffix with slot variation.

    `covered` holds clause indices already explained by an alternating run;
    those groups are not reported again.
    """
    frames = []
    n = len(clauses)
    seen = set()
    for start in range(n):
        short_idx = [
            i
            for i in range(start, min(start + 6, n))
            if len(clauses[i]["text"]) <= 12
        ]
        if len(short_idx) < 4:
            continue
        chosen = None
        for width in (3, 2):
            groups = defaultdict(list)
            for i in short_idx:
                groups[clauses[i]["text"][-width:]].append(i)
            for suf, idxs in groups.items():
                if len(idxs) >= 4 and len({clauses[i]["text"] for i in idxs}) >= 2:
                    chosen = (suf, width, idxs)
                    break
            if chosen:
                break
        if not chosen:
            continue
        key = frozenset(chosen[2])
        if key in seen or covered.issuperset(key):
            continue
        seen.add(key)
        suf, width, idxs = chosen
        frames.append(
            {
                "kind": "slotted_suffix",
                "suffix": suf,
                "width": width,
                "indices": idxs,
                "clauses": [clauses[i]["text"] for i in idxs],
                "start": clauses[idxs[0]]["start"],
                "end": clauses[idxs[-1]]["end"],
            }
        )
    return frames


def find_alternating_templates(text):
    """Alternating / slotted clause-template loops across clauses.

    Detects (1) 2-clause ABAB/ABABA alternation of 2.5+ rounds and
    (2) >= 4 short clauses within 6 sharing a repeated 2-3 Han suffix/frame
    with slot variation.  Normal 2-clause parallelism, ordinary prose and
    pure prefix frames (already covered by _frames) are not flagged.

    Returns a list of hits:
        kind      - "alternating" or "slotted_suffix"
        indices   - clause indices involved
        clauses   - Han text of each involved clause
        start     - raw offset of the first involved clause (inclusive)
        end       - raw offset after the last involved clause (exclusive)
        unit      - [clause A, clause B] for alternating hits
        rounds    - repetition rounds (float) for alternating hits
        suffix    - shared Han suffix for slotted_suffix hits
        width     - suffix length (2 or 3) for slotted_suffix hits
    """
    if not isinstance(text, str):
        raise TypeError("expected raw text")
    clauses = _clauses_with_offsets(text)
    hits = []
    covered = set()
    for indices, texts in _alternating_runs(clauses):
        covered.update(indices)
        hits.append(
            {
                "kind": "alternating",
                "unit": [texts[0], texts[1]],
                "rounds": len(texts) / 2,
                "indices": indices,
                "clauses": texts,
                "start": clauses[indices[0]]["start"],
                "end": clauses[indices[-1]]["end"],
            }
        )
    hits.extend(_slotted_suffix_frames(clauses, covered))
    return hits


def _has_content_han(s):
    return any(ch not in _FUNCTION_HAN for ch in s)


def _clause_refrains(clauses):
    """Non-adjacent clause-ending refrains (3-6 Han) across >= 4 distinct clauses."""
    stripped = [c["text"].rstrip(_TRAILING_PARTICLES) for c in clauses]
    hits = []
    covered_sets = []
    for width in (6, 5, 4, 3):
        groups = defaultdict(list)
        for idx, s in enumerate(stripped):
            if len(s) >= width:
                suf = s[-width:]
                if (
                    len(set(suf)) >= 2
                    and not suf.endswith(("曰", "云"))
                    and _has_content_han(suf)
                ):
                    groups[suf].append(idx)
        for suf, idxs in groups.items():
            if len(idxs) < 4:
                continue
            if len({clauses[i]["text"] for i in idxs}) < 2:
                continue
            key = frozenset(idxs)
            if any(prev.issuperset(key) for prev in covered_sets):
                continue
            covered_sets.append(key)
            hits.append(
                {
                    "kind": "clause_refrain",
                    "phrase": suf,
                    "count": len(idxs),
                    "indices": idxs,
                    "clauses": [clauses[i]["text"] for i in idxs],
                    "start": clauses[idxs[0]]["start"],
                    "end": clauses[idxs[-1]]["end"],
                }
            )
    return hits


def _subject_frames(clauses, frame_covered):
    """Non-adjacent or particle-prefixed short subject frames across >= 4 clauses."""
    hits = []
    seen_topics = set()
    for width in (3, 2):
        groups = defaultdict(list)
        for idx, c in enumerate(clauses):
            s = c["text"]
            if len(s) > 8:
                continue
            body = s[1:] if len(s) > width + 1 and s[0] in _LEADING_DISCOURSE else s
            if len(body) <= width:
                continue
            topic = body[:width]
            if topic.endswith(("曰", "云")) or not _has_content_han(topic):
                continue
            groups[topic].append(idx)
        for topic, idxs in groups.items():
            if len(idxs) < 4 or topic in seen_topics or topic[:2] in seen_topics:
                continue
            if len({clauses[i]["text"] for i in idxs}) < 2:
                continue
            if frame_covered.issuperset(idxs):
                continue
            seen_topics.update((topic, topic[:2]))
            hits.append(
                {
                    "kind": "subject_frame",
                    "topic": topic,
                    "count": len(idxs),
                    "indices": idxs,
                    "clauses": [clauses[i]["text"] for i in idxs],
                    "start": clauses[idxs[0]]["start"],
                    "end": clauses[idxs[-1]]["end"],
                }
            )
    return hits


def find_refrain_repeats(text):
    """Detect non-adjacent clause-ending refrains and recurring short subject frames.

    Catches multi-clause refrain loops (e.g. a 3-6 Han clause ending recurring
    across >= 4 clauses even with intervening clauses) and recurring short topic
    frames (e.g. >= 4 short clauses sharing a 2-3 Han subject prefix, optionally
    preceded by a single discourse particle such as 今/夫/且/然). Dialogue tags
    ending in 曰/云 and purely function-word substrings are excluded.
    """
    if not isinstance(text, str):
        raise TypeError("expected raw text")
    clauses = _clauses_with_offsets(text)
    raw_texts = [c["text"] for c in clauses]
    frame_covered = set()
    for f in _frames(raw_texts):
        frame_covered.update(f["indices"])
    hits = _clause_refrains(clauses)
    hits.extend(_subject_frames(clauses, frame_covered))
    return hits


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
    periodic = find_periodic_repeats(text)
    titles = find_book_title_repeats(text)
    alternating = find_alternating_templates(text)
    refrains = find_refrain_repeats(text)
    flags = [
        k
        for k, v in (
            ("no_han", not han),
            ("single_char_run", run >= 5),
            ("adjacent", adjacent),
            ("frames", frames),
            ("tandem", tandem),
            ("rep8", grams["8"]["rate"] >= 0.20),
            ("periodic_review", any(h["level"] == "review" for h in periodic)),
            ("book_title_dense", bool(titles)),
            ("alternating_template", bool(alternating)),
            ("refrain_repeat", bool(refrains)),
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
        "periodic_repeats": periodic,
        "book_title_repeats": titles,
        "alternating_templates": alternating,
        "refrain_repeats": refrains,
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
