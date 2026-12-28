#!/usr/bin/env python3
"""Pure-stdlib Classical Chinese sample quality and repetition inspector.

Supports both Stage R5 diagnose JSON (`stats.rows`) and legacy/panels sample
JSON (`samples`, `items`, or top-level `rows`), computes deterministic character-
level repetition and lexical diversity metrics, marks repeated 4-gram/8-gram
character spans in terminal and zero-CDN HTML5 output, and aligns paired runs
for side-by-side comparison.

Note on `char_count`: exact character length of the stripped continuation text
(`len(continuation.strip())`) is reported so leading/trailing newlines in raw
model dumps do not distort display length.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA_VERSION_INSPECT = "classical-sample-inspection-v1"
SCHEMA_VERSION_COMPARE = "classical-sample-comparison-v1"

# Conservative invariant: automated repetition checks never certify literary quality.
QUALITY_PASSED_INVARIANT = False

_PUNCTUATION_CHARS = frozenset(
    "。，、；：？！…—·「」『』【】《》〈〉（）.,;:!?\"'()[]{}—-"
)

TRAD_SIMP_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("萬", "万"),
    ("為", "为"),
    ("學", "学"),
    ("書", "书"),
    ("國", "国"),
    ("來", "来"),
    ("無", "无"),
    ("時", "时"),
    ("與", "与"),
    ("說", "说"),
    ("東", "东"),
    ("長", "长"),
    ("風", "风"),
    ("雲", "云"),
    ("門", "门"),
    ("問", "问"),
    ("開", "开"),
    ("關", "关"),
    ("見", "见"),
    ("觀", "观"),
    ("聽", "听"),
    ("馬", "马"),
    ("鳥", "鸟"),
    ("魚", "鱼"),
    ("龍", "龙"),
    ("齊", "齐"),
    ("氣", "气"),
    ("義", "义"),
    ("禮", "礼"),
    ("樂", "乐"),
    ("實", "实"),
    ("當", "当"),
    ("對", "对"),
    ("將", "将"),
    ("從", "从"),
    ("後", "后"),
    ("復", "复"),
    ("發", "发"),
    ("會", "会"),
    ("體", "体"),
    ("華", "华"),
    ("漢", "汉"),
    ("語", "语"),
    ("詩", "诗"),
    ("詞", "词"),
    ("經", "经"),
    ("傳", "传"),
    ("論", "论"),
    ("聖", "圣"),
    ("賢", "贤"),
    ("師", "师"),
    ("遠", "远"),
    ("還", "还"),
    ("過", "过"),
    ("進", "进"),
    ("運", "运"),
    ("達", "达"),
    ("邊", "边"),
    ("陰", "阴"),
    ("陽", "阳"),
    ("黃", "黄"),
    ("夢", "梦"),
    ("歸", "归"),
    ("歲", "岁"),
    ("頭", "头"),
    ("飛", "飞"),
    ("餘", "余"),
    ("處", "处"),
    ("斷", "断"),
    ("難", "难"),
)

TRAD_DISTINCTIVE_CHARS: frozenset = frozenset(t for t, _ in TRAD_SIMP_PAIRS)
SIMP_DISTINCTIVE_CHARS: frozenset = frozenset(s for _, s in TRAD_SIMP_PAIRS)


def _classify_script_label(trad_hits: int, simp_hits: int, trad_ratio: Optional[float]) -> str:
    if (trad_hits + simp_hits) == 0 or trad_ratio is None:
        return "neutral"
    if trad_ratio >= 0.8:
        return "traditional"
    if trad_ratio <= 0.2:
        return "simplified"
    return "mixed"


def analyze_script_profile(text: str) -> Dict[str, Any]:
    """Analyze Traditional vs Simplified distinctive character hits and Han ratio."""
    trad_hits = 0
    simp_hits = 0
    han_chars = 0
    non_ws_chars = 0

    for ch in text:
        if not ch.isspace():
            non_ws_chars += 1
        if _is_han_char(ch):
            han_chars += 1
        if ch in TRAD_DISTINCTIVE_CHARS:
            trad_hits += 1
        elif ch in SIMP_DISTINCTIVE_CHARS:
            simp_hits += 1

    total_hits = trad_hits + simp_hits
    trad_ratio: Optional[float] = (
        round(trad_hits / float(total_hits), 4) if total_hits > 0 else None
    )
    script_label = _classify_script_label(trad_hits, simp_hits, trad_ratio)
    han_ratio = round(han_chars / float(non_ws_chars), 4) if non_ws_chars > 0 else 0.0

    return {
        "trad_hits": trad_hits,
        "simp_hits": simp_hits,
        "trad_ratio": trad_ratio,
        "script_label": script_label,
        "han_chars": han_chars,
        "non_ws_chars": non_ws_chars,
        "han_ratio": han_ratio,
    }


def _aggregate_script_profile(
    continuations: Sequence[str],
    fallback_han_ratio: float = 0.0,
) -> Dict[str, Any]:
    trad_hits = 0
    simp_hits = 0
    han_chars = 0
    non_ws_chars = 0

    for text in continuations:
        prof = analyze_script_profile(text)
        trad_hits += int(prof["trad_hits"])
        simp_hits += int(prof["simp_hits"])
        han_chars += int(prof["han_chars"])
        non_ws_chars += int(prof["non_ws_chars"])

    total_hits = trad_hits + simp_hits
    trad_ratio: Optional[float] = (
        round(trad_hits / float(total_hits), 4) if total_hits > 0 else None
    )
    script_label = _classify_script_label(trad_hits, simp_hits, trad_ratio)
    if non_ws_chars > 0:
        han_ratio = round(han_chars / float(non_ws_chars), 4)
    else:
        han_ratio = round(fallback_han_ratio, 4)

    return {
        "trad_hits": trad_hits,
        "simp_hits": simp_hits,
        "trad_ratio": trad_ratio,
        "script_label": script_label,
        "han_ratio": han_ratio,
    }


def _is_han_char(ch: str) -> bool:
    code = ord(ch)
    return (0x4E00 <= code <= 0x9FFF) or (0x3400 <= code <= 0x4DBF)


def _reject_non_finite_json(token: str) -> None:
    raise ValueError(f"Non-finite JSON constant not allowed: {token}")


def load_sample_payload(path: str) -> Dict[str, Any]:
    """Load a sample JSON file after rejecting symlinks and non-finite constants."""
    if os.path.islink(path):
        raise ValueError(f"Refusing to read symlink: {os.path.basename(path)}")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Sample file not found: {os.path.basename(path)}")

    with open(path, "r", encoding="utf-8") as fh:
        raw_text = fh.read()

    payload = json.loads(raw_text, parse_constant=_reject_non_finite_json)
    if not isinstance(payload, dict):
        raise ValueError("Sample JSON root must be an object.")
    return payload


def _extract_rows(payload: Dict[str, Any]) -> Tuple[Optional[int], List[Dict[str, Any]]]:
    updates_raw = payload.get("updates")
    updates = int(updates_raw) if isinstance(updates_raw, int) and not isinstance(updates_raw, bool) else None

    stats = payload.get("stats")
    if isinstance(stats, dict) and isinstance(stats.get("rows"), list):
        rows = [r for r in stats["rows"] if isinstance(r, dict)]
        return updates, rows

    for key in ("samples", "items", "rows"):
        candidate = payload.get(key)
        if isinstance(candidate, list):
            rows = [r for r in candidate if isinstance(r, dict)]
            return updates, rows

    raise ValueError("Sample JSON missing recognized rows container (stats.rows, samples, items, or rows).")


def _merge_spans(spans: List[List[int]]) -> List[List[int]]:
    if not spans:
        return []
    ordered = sorted((int(s), int(e)) for s, e in spans if int(e) > int(s))
    if not ordered:
        return []
    merged: List[List[int]] = [[ordered[0][0], ordered[0][1]]]
    for start, end in ordered[1:]:
        prev = merged[-1]
        if start <= prev[1]:
            if end > prev[1]:
                prev[1] = end
        else:
            merged.append([start, end])
    return merged


def _ngram_metrics_and_spans(
    text: str, n: int
) -> Tuple[float, float, List[List[int]]]:
    """Compute excess repetition rate, distinct-n, and merged [start, end) spans."""
    non_ws_indices: List[int] = []
    non_ws_chars: List[str] = []
    for idx, ch in enumerate(text):
        if not ch.isspace():
            non_ws_indices.append(idx)
            non_ws_chars.append(ch)

    total_chars = len(non_ws_chars)
    if total_chars < n or n <= 0:
        return 0.0, 0.0, []

    positions = total_chars - n + 1
    counts: Dict[str, int] = {}
    ngram_positions: Dict[str, List[int]] = {}

    for pos in range(positions):
        gram = "".join(non_ws_chars[pos : pos + n])
        counts[gram] = counts.get(gram, 0) + 1
        ngram_positions.setdefault(gram, []).append(pos)

    unique_ngrams = len(counts)
    excess = max(0, positions - unique_ngrams)
    rep_rate = excess / float(max(1, positions))
    distinct_rate = unique_ngrams / float(max(1, positions))

    repeated_spans: List[List[int]] = []
    for gram, cnt in counts.items():
        if cnt > 1:
            for pos in ngram_positions[gram]:
                start_orig = non_ws_indices[pos]
                end_orig = non_ws_indices[pos + n - 1] + 1
                repeated_spans.append([start_orig, end_orig])

    return rep_rate, distinct_rate, _merge_spans(repeated_spans)


def analyze_continuation(
    prompt: str,
    continuation: str,
    ended_eos: bool = False,
    generated_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute deterministic quality and repetition metrics for one sample."""
    stripped = continuation.strip()
    char_count = len(stripped)

    han_chars = sum(1 for ch in stripped if _is_han_char(ch))
    han_ratio = (han_chars / float(char_count)) if char_count > 0 else 0.0

    rep4, distinct_4, spans4 = _ngram_metrics_and_spans(continuation, 4)
    rep8, distinct_8, spans8 = _ngram_metrics_and_spans(continuation, 8)
    _, distinct_2, _ = _ngram_metrics_and_spans(continuation, 2)

    punctuation_count = sum(1 for ch in stripped if ch in _PUNCTUATION_CHARS)
    sentence_enders = sum(1 for ch in stripped if ch in "。！？.!?")
    sentence_count = max(1, sentence_enders) if stripped else 0

    eos_flag = bool(ended_eos)
    short_eos = bool(eos_flag and han_chars < 24)
    flagged = bool(rep4 >= 0.20 or rep8 >= 0.10 or short_eos)

    full_profile = analyze_script_profile(continuation)
    script_profile = {
        "trad_hits": full_profile["trad_hits"],
        "simp_hits": full_profile["simp_hits"],
        "trad_ratio": full_profile["trad_ratio"],
        "script_label": full_profile["script_label"],
        "han_ratio": full_profile["han_ratio"],
    }

    row: Dict[str, Any] = {
        "prompt": prompt,
        "continuation": continuation,
        "char_count": char_count,
        "han_char_count": han_chars,
        "han_ratio": round(han_ratio, 6),
        "rep4": round(rep4, 6),
        "rep8": round(rep8, 6),
        "repeated_4gram_spans": spans4,
        "repeated_8gram_spans": spans8,
        "distinct_2": round(distinct_2, 6),
        "distinct_4": round(distinct_4, 6),
        "ended_eos": eos_flag,
        "short_eos": short_eos,
        "punctuation_count": punctuation_count,
        "sentence_count": sentence_count,
        "flagged": flagged,
        "script_profile": script_profile,
    }
    if generated_tokens is not None:
        row["generated_tokens"] = int(generated_tokens)
    return row


def _mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / float(len(values))


def inspect_payload(payload: Dict[str, Any], source_name: str) -> Dict[str, Any]:
    """Build a schema-compliant inspection report from a parsed sample payload."""
    basename = os.path.basename(source_name)
    updates, raw_rows = _extract_rows(payload)

    rows: List[Dict[str, Any]] = []
    eos_bool_present = False
    ended_eos_count = 0
    for item in raw_rows:
        prompt = str(item.get("prompt", ""))
        cont_val = item.get("continuation")
        if cont_val is None:
            cont_val = item.get("text", "")
        continuation = str(cont_val or "")
        raw_eos = item.get("ended_eos")
        if isinstance(raw_eos, bool):
            eos_bool_present = True
            if raw_eos:
                ended_eos_count += 1
            ended_eos = raw_eos
        else:
            ended_eos = bool(raw_eos) if raw_eos is not None else False
        gen_tokens = item.get("generated_tokens")
        gen_int = (
            int(gen_tokens)
            if isinstance(gen_tokens, int) and not isinstance(gen_tokens, bool)
            else None
        )
        rows.append(analyze_continuation(prompt, continuation, ended_eos, gen_int))

    sample_count = len(rows)
    mean_han_ratio = round(_mean([r["han_ratio"] for r in rows]), 6)
    agg_profile = _aggregate_script_profile(
        [r["continuation"] for r in rows],
        fallback_han_ratio=mean_han_ratio,
    )
    eos_rate: Optional[float] = (
        round(ended_eos_count / float(sample_count), 4)
        if (eos_bool_present and sample_count > 0)
        else None
    )
    summary = {
        "sample_count": sample_count,
        "mean_rep4": round(_mean([r["rep4"] for r in rows]), 6),
        "mean_rep8": round(_mean([r["rep8"] for r in rows]), 6),
        "mean_distinct_2": round(_mean([r["distinct_2"] for r in rows]), 6),
        "mean_distinct_4": round(_mean([r["distinct_4"] for r in rows]), 6),
        "mean_han_ratio": mean_han_ratio,
        "short_eos_count": sum(1 for r in rows if r["short_eos"]),
        "flagged_count": sum(1 for r in rows if r["flagged"]),
        "script_profile": agg_profile,
        "eos_rate": eos_rate,
    }

    return {
        "schema_version": SCHEMA_VERSION_INSPECT,
        "quality_passed": QUALITY_PASSED_INVARIANT,
        "updates": updates,
        "source": basename,
        "summary": summary,
        "rows": rows,
    }


def compare_payloads(
    baseline_payload: Dict[str, Any],
    baseline_source: str,
    treatment_payload: Dict[str, Any],
    treatment_source: str,
    baseline_label: str = "baseline",
    treatment_label: str = "treatment",
) -> Dict[str, Any]:
    """Align prompts deterministically and compute paired repetition deltas."""
    base_report = inspect_payload(baseline_payload, baseline_source)
    treat_report = inspect_payload(treatment_payload, treatment_source)

    treat_by_prompt: Dict[str, List[Dict[str, Any]]] = {}
    for row in treat_report["rows"]:
        treat_by_prompt.setdefault(row["prompt"], []).append(row)

    used_treat_indices: Dict[str, int] = {}
    warnings: List[str] = []
    pairs: List[Dict[str, Any]] = []

    for base_row in base_report["rows"]:
        prompt = base_row["prompt"]
        candidates = treat_by_prompt.get(prompt, [])
        idx = used_treat_indices.get(prompt, 0)
        if idx < len(candidates):
            treat_row = candidates[idx]
            used_treat_indices[prompt] = idx + 1
            rep4_delta = round(treat_row["rep4"] - base_row["rep4"], 6)
            rep8_delta = round(treat_row["rep8"] - base_row["rep8"], 6)
            d4_delta = round(treat_row["distinct_4"] - base_row["distinct_4"], 6)
            pairs.append(
                {
                    "prompt": prompt,
                    "matched": True,
                    "baseline": base_row,
                    "treatment": treat_row,
                    "rep4_delta": rep4_delta,
                    "rep8_delta": rep8_delta,
                    "distinct_4_delta": d4_delta,
                }
            )
        else:
            warnings.append(f"Unmatched baseline prompt: {prompt}")
            pairs.append(
                {
                    "prompt": prompt,
                    "matched": False,
                    "baseline": base_row,
                    "treatment": None,
                    "rep4_delta": None,
                    "rep8_delta": None,
                    "distinct_4_delta": None,
                }
            )

    for prompt, candidates in treat_by_prompt.items():
        used = used_treat_indices.get(prompt, 0)
        if used < len(candidates):
            extra = len(candidates) - used
            warnings.append(f"Unmatched treatment prompt ({extra}x): {prompt}")

    matched_pairs = [p for p in pairs if p["matched"]]
    base_mean_rep4 = _mean([p["baseline"]["rep4"] for p in matched_pairs])
    treat_mean_rep4 = _mean([p["treatment"]["rep4"] for p in matched_pairs])
    base_mean_rep8 = _mean([p["baseline"]["rep8"] for p in matched_pairs])
    treat_mean_rep8 = _mean([p["treatment"]["rep8"] for p in matched_pairs])
    base_mean_d4 = _mean([p["baseline"]["distinct_4"] for p in matched_pairs])
    treat_mean_d4 = _mean([p["treatment"]["distinct_4"] for p in matched_pairs])

    mean_rep4_delta = treat_mean_rep4 - base_mean_rep4
    if base_mean_rep4 > 0.0:
        mean_rep4_rel_pct = ((treat_mean_rep4 - base_mean_rep4) / base_mean_rep4) * 100.0
    else:
        mean_rep4_rel_pct = 0.0

    improved = sum(1 for p in matched_pairs if p["treatment"]["rep4"] < p["baseline"]["rep4"])
    regressed = sum(1 for p in matched_pairs if p["treatment"]["rep4"] > p["baseline"]["rep4"])

    summary = {
        "pair_count": len(pairs),
        "matched_count": len(matched_pairs),
        "mean_rep4_delta": round(mean_rep4_delta, 6),
        "mean_rep4_rel_pct": round(mean_rep4_rel_pct, 2),
        "mean_rep8_delta": round(treat_mean_rep8 - base_mean_rep8, 6),
        "mean_distinct_4_delta": round(treat_mean_d4 - base_mean_d4, 6),
        "improved_rep4_prompts": improved,
        "regressed_rep4_prompts": regressed,
        "baseline_script_profile": base_report["summary"]["script_profile"],
        "treatment_script_profile": treat_report["summary"]["script_profile"],
        "baseline_eos_rate": base_report["summary"]["eos_rate"],
        "treatment_eos_rate": treat_report["summary"]["eos_rate"],
    }

    return {
        "schema_version": SCHEMA_VERSION_COMPARE,
        "quality_passed": QUALITY_PASSED_INVARIANT,
        "baseline_label": baseline_label,
        "treatment_label": treatment_label,
        "baseline_source": os.path.basename(baseline_source),
        "treatment_source": os.path.basename(treatment_source),
        "summary": summary,
        "warnings": warnings,
        "pairs": pairs,
    }


def _render_terminal_spans(text: str, spans4: List[List[int]], spans8: List[List[int]], use_color: bool) -> str:
    if not text:
        return ""
    merged = _merge_spans(spans4 + spans8)
    if not merged:
        return text

    spans8_merged = _merge_spans(spans8)
    parts: List[str] = []
    cursor = 0
    for start, end in merged:
        if start > cursor:
            parts.append(text[cursor:start])
        seg = text[start:end]
        if use_color:
            is_rep8 = any(max(start, s) < min(end, e) for s, e in spans8_merged)
            code = "\x1b[41;97m" if is_rep8 else "\x1b[43;30m"
            parts.append(f"{code}{seg}\x1b[0m")
        else:
            parts.append(f"[! {seg} !]")
        cursor = end
    if cursor < len(text):
        parts.append(text[cursor:])
    return "".join(parts)


def render_inspect_terminal(report: Dict[str, Any], title: Optional[str] = None, use_color: bool = False) -> str:
    heading = title or f"Sample Inspection: {report['source']}"
    summary = report["summary"]
    profile = summary.get("script_profile") or {}
    trad_ratio_str = (
        f"{profile['trad_ratio']:.4f}"
        if isinstance(profile.get("trad_ratio"), (int, float))
        else "n/a"
    )
    eos_rate_str = (
        f"{summary['eos_rate']:.4f}"
        if isinstance(summary.get("eos_rate"), (int, float))
        else "n/a"
    )
    lines = [
        f"=== {heading} ===",
        (
            f"quality_passed={str(report['quality_passed']).lower()} "
            f"updates={report['updates']} samples={summary['sample_count']} "
            f"mean_rep4={summary['mean_rep4']:.4f} mean_rep8={summary['mean_rep8']:.4f} "
            f"distinct_2={summary['mean_distinct_2']:.4f} distinct_4={summary['mean_distinct_4']:.4f} "
            f"han_ratio={summary['mean_han_ratio']:.4f} short_eos={summary['short_eos_count']} "
            f"flagged={summary['flagged_count']} "
            f"script={profile.get('script_label', 'neutral')} trad_ratio={trad_ratio_str} "
            f"eos_rate={eos_rate_str}"
        ),
    ]
    for idx, row in enumerate(report["rows"], start=1):
        marked = _render_terminal_spans(
            row["continuation"],
            row["repeated_4gram_spans"],
            row["repeated_8gram_spans"],
            use_color=use_color,
        )
        row_prof = row.get("script_profile") or {}
        lines.append(
            f"[{idx}] rep4={row['rep4']:.4f} rep8={row['rep8']:.4f} "
            f"d4={row['distinct_4']:.4f} han={row['han_ratio']:.2f} "
            f"script={row_prof.get('script_label', 'neutral')} "
            f"prompt={row['prompt']}"
        )
        lines.append(f"    {marked}")
    return "\n".join(lines)


def render_compare_terminal(report: Dict[str, Any], title: Optional[str] = None, use_color: bool = False) -> str:
    heading = title or f"Sample Comparison: {report['baseline_label']} vs {report['treatment_label']}"
    summary = report["summary"]
    base_prof = summary.get("baseline_script_profile") or {}
    treat_prof = summary.get("treatment_script_profile") or {}
    base_eos = (
        f"{summary['baseline_eos_rate']:.4f}"
        if isinstance(summary.get("baseline_eos_rate"), (int, float))
        else "n/a"
    )
    treat_eos = (
        f"{summary['treatment_eos_rate']:.4f}"
        if isinstance(summary.get("treatment_eos_rate"), (int, float))
        else "n/a"
    )
    lines = [
        f"=== {heading} ===",
        (
            f"quality_passed={str(report['quality_passed']).lower()} "
            f"pairs={summary['matched_count']}/{summary['pair_count']} "
            f"rep4_delta={summary['mean_rep4_delta']:+.4f} ({summary['mean_rep4_rel_pct']:+.2f}%) "
            f"rep8_delta={summary['mean_rep8_delta']:+.4f} d4_delta={summary['mean_distinct_4_delta']:+.4f} "
            f"improved={summary['improved_rep4_prompts']} regressed={summary['regressed_rep4_prompts']} "
            f"base_script={base_prof.get('script_label', 'neutral')} "
            f"treat_script={treat_prof.get('script_label', 'neutral')} "
            f"base_eos={base_eos} treat_eos={treat_eos}"
        ),
    ]
    for warn in report["warnings"]:
        lines.append(f"WARNING: {warn}")
    for idx, pair in enumerate(report["pairs"], start=1):
        base = pair["baseline"]
        treat = pair["treatment"]
        base_txt = _render_terminal_spans(
            base["continuation"], base["repeated_4gram_spans"], base["repeated_8gram_spans"], use_color
        )
        lines.append(f"[{idx}] prompt={pair['prompt']}")
        lines.append(f"    {report['baseline_label']} (rep4={base['rep4']:.4f}): {base_txt}")
        if treat is not None:
            treat_txt = _render_terminal_spans(
                treat["continuation"], treat["repeated_4gram_spans"], treat["repeated_8gram_spans"], use_color
            )
            lines.append(
                f"    {report['treatment_label']} (rep4={treat['rep4']:.4f}, delta={pair['rep4_delta']:+.4f}): {treat_txt}"
            )
        else:
            lines.append(f"    {report['treatment_label']}: <unmatched>")
    return "\n".join(lines)


def _render_html_spans(text: str, spans4: List[List[int]], spans8: List[List[int]]) -> str:
    if not text:
        return ""
    merged = _merge_spans(spans4 + spans8)
    if not merged:
        return html.escape(text)

    spans8_merged = _merge_spans(spans8)
    chunks: List[str] = []
    cursor = 0
    for start, end in merged:
        if start > cursor:
            chunks.append(html.escape(text[cursor:start]))
        seg = html.escape(text[start:end])
        is_rep8 = any(max(start, s) < min(end, e) for s, e in spans8_merged)
        cls = "rep8" if is_rep8 else "rep4"
        chunks.append(f'<mark class="{cls}">{seg}</mark>')
        cursor = end
    if cursor < len(text):
        chunks.append(html.escape(text[cursor:]))
    return "".join(chunks)


_HTML_STYLE = """
:root { color-scheme: dark light; }
body {
  font-family: "Songti SC", "Noto Serif CJK SC", "Source Han Serif SC", Georgia, serif;
  margin: 0;
  padding: 24px;
  line-height: 1.75;
}
.banner {
  border: 1px solid #d97706;
  border-radius: 6px;
  padding: 10px 14px;
  margin-bottom: 18px;
  font-family: ui-sans-serif, system-ui, sans-serif;
  font-size: 14px;
}
.kpis {
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  margin-bottom: 20px;
  font-family: ui-sans-serif, system-ui, sans-serif;
}
.kpi {
  border: 1px solid currentColor;
  border-radius: 6px;
  padding: 8px 12px;
  min-width: 120px;
}
.card {
  border: 1px solid rgba(128,128,128,0.4);
  border-radius: 8px;
  padding: 14px;
  margin-bottom: 14px;
}
.grid-2 {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
  gap: 14px;
}
.text-block { white-space: pre-wrap; margin: 6px 0 0; }
mark.rep4 { background: #fde68a; color: #111827; padding: 0 2px; border-radius: 2px; }
mark.rep8 { background: #fca5a5; color: #111827; padding: 0 2px; border-radius: 2px; }
.badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-family: ui-sans-serif, system-ui, sans-serif; }
.badge.good { background: #dcfce7; color: #14532d; }
.badge.warn { background: #fef3c7; color: #78350f; }
.badge.bad { background: #fee2e2; color: #7f1d1d; }
"""


def render_inspect_html(report: Dict[str, Any], title: Optional[str] = None) -> str:
    heading = html.escape(title or f"Sample Inspection: {report['source']}")
    summary = report["summary"]
    profile = summary.get("script_profile") or {}
    trad_ratio_str = (
        f"{profile['trad_ratio']:.4f}"
        if isinstance(profile.get("trad_ratio"), (int, float))
        else "n/a"
    )
    eos_rate_str = (
        f"{summary['eos_rate']:.4f}"
        if isinstance(summary.get("eos_rate"), (int, float))
        else "n/a"
    )
    kpi_items = [
        ("Samples", str(summary["sample_count"])),
        ("Mean rep4", f"{summary['mean_rep4']:.4f}"),
        ("Mean rep8", f"{summary['mean_rep8']:.4f}"),
        ("Distinct-2", f"{summary['mean_distinct_2']:.4f}"),
        ("Distinct-4", f"{summary['mean_distinct_4']:.4f}"),
        ("Han ratio", f"{summary['mean_han_ratio']:.4f}"),
        ("Script", str(profile.get("script_label", "neutral"))),
        ("Trad ratio", trad_ratio_str),
        ("EOS rate", eos_rate_str),
        ("Short EOS", str(summary["short_eos_count"])),
        ("Flagged", str(summary["flagged_count"])),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><strong>{html.escape(k)}</strong><div>{html.escape(v)}</div></div>'
        for k, v in kpi_items
    )
    cards = []
    for idx, row in enumerate(report["rows"], start=1):
        marked = _render_html_spans(
            row["continuation"], row["repeated_4gram_spans"], row["repeated_8gram_spans"]
        )
        row_prof = row.get("script_profile") or {}
        row_script = html.escape(str(row_prof.get("script_label", "neutral")))
        row_han = html.escape(f"{row_prof.get('han_ratio', row['han_ratio']):.4f}")
        cards.append(
            f'<article class="card">'
            f'<div><strong>#{idx}</strong> · rep4={row["rep4"]:.4f} · rep8={row["rep8"]:.4f} · d4={row["distinct_4"]:.4f} · script={row_script} · han={row_han}</div>'
            f'<div><em>Prompt:</em> {html.escape(row["prompt"])}</div>'
            f'<div class="text-block">{marked}</div>'
            f'</article>'
        )
    return (
        "<!doctype html>\n"
        '<html lang="zh-Hant">\n<head>\n<meta charset="utf-8">\n'
        f"<title>{heading}</title>\n<style>{_HTML_STYLE}</style>\n</head>\n<body>\n"
        f"<h1>{heading}</h1>\n"
        '<div class="banner">quality_passed: false — Human literary review required.</div>\n'
        f'<section class="kpis">{kpi_html}</section>\n'
        f'{ "".join(cards) }\n'
        "</body>\n</html>\n"
    )


def render_compare_html(report: Dict[str, Any], title: Optional[str] = None) -> str:
    heading = html.escape(
        title or f"Sample Comparison: {report['baseline_label']} vs {report['treatment_label']}"
    )
    summary = report["summary"]
    delta_val = summary["mean_rep4_delta"]
    badge_cls = "good" if delta_val < 0 else ("bad" if delta_val > 0 else "warn")

    warnings_html = ""
    if report["warnings"]:
        items = "".join(f"<li>{html.escape(w)}</li>" for w in report["warnings"])
        warnings_html = f'<section class="card"><strong>Warnings</strong><ul>{items}</ul></section>'

    cards = []
    for idx, pair in enumerate(report["pairs"], start=1):
        base = pair["baseline"]
        base_html = _render_html_spans(
            base["continuation"], base["repeated_4gram_spans"], base["repeated_8gram_spans"]
        )
        treat = pair["treatment"]
        if treat is not None:
            treat_html = _render_html_spans(
                treat["continuation"], treat["repeated_4gram_spans"], treat["repeated_8gram_spans"]
            )
            p_delta = pair["rep4_delta"]
            p_cls = "good" if p_delta < 0 else ("bad" if p_delta > 0 else "warn")
            treat_meta = f'rep4={treat["rep4"]:.4f} <span class="badge {p_cls}">{p_delta:+.4f}</span>'
        else:
            treat_html = "<em>Unmatched prompt</em>"
            treat_meta = '<span class="badge warn">unmatched</span>'

        cards.append(
            f'<article class="card">'
            f'<div><strong>#{idx}</strong> · {html.escape(pair["prompt"])}</div>'
            f'<div class="grid-2">'
            f'<div><div><strong>{html.escape(report["baseline_label"])}</strong> · rep4={base["rep4"]:.4f}</div>'
            f'<div class="text-block">{base_html}</div></div>'
            f'<div><div><strong>{html.escape(report["treatment_label"])}</strong> · {treat_meta}</div>'
            f'<div class="text-block">{treat_html}</div></div>'
            f'</div></article>'
        )

    base_prof = summary.get("baseline_script_profile") or {}
    treat_prof = summary.get("treatment_script_profile") or {}
    base_eos_str = (
        f"{summary['baseline_eos_rate']:.4f}"
        if isinstance(summary.get("baseline_eos_rate"), (int, float))
        else "n/a"
    )
    treat_eos_str = (
        f"{summary['treatment_eos_rate']:.4f}"
        if isinstance(summary.get("treatment_eos_rate"), (int, float))
        else "n/a"
    )

    return (
        "<!doctype html>\n"
        '<html lang="zh-Hant">\n<head>\n<meta charset="utf-8">\n'
        f"<title>{heading}</title>\n<style>{_HTML_STYLE}</style>\n</head>\n<body>\n"
        f"<h1>{heading}</h1>\n"
        '<div class="banner">quality_passed: false — Human literary review required.</div>\n'
        f'<section class="kpis">'
        f'<div class="kpi"><strong>Matched</strong><div>{summary["matched_count"]}/{summary["pair_count"]}</div></div>'
        f'<div class="kpi"><strong>rep4 delta</strong><div><span class="badge {badge_cls}">{delta_val:+.4f} ({summary["mean_rep4_rel_pct"]:+.2f}%)</span></div></div>'
        f'<div class="kpi"><strong>Improved</strong><div>{summary["improved_rep4_prompts"]}</div></div>'
        f'<div class="kpi"><strong>Regressed</strong><div>{summary["regressed_rep4_prompts"]}</div></div>'
        f'<div class="kpi"><strong>Baseline script</strong><div>{html.escape(str(base_prof.get("script_label", "neutral")))}</div></div>'
        f'<div class="kpi"><strong>Treatment script</strong><div>{html.escape(str(treat_prof.get("script_label", "neutral")))}</div></div>'
        f'<div class="kpi"><strong>EOS rate</strong><div>{html.escape(base_eos_str)} → {html.escape(treat_eos_str)}</div></div>'
        f'</section>\n'
        f"{warnings_html}\n"
        f'{ "".join(cards) }\n'
        "</body>\n</html>\n"
    )


def _atomic_write_text(dest_path: str, content: str) -> None:
    dest_dir = os.path.dirname(os.path.abspath(dest_path))
    os.makedirs(dest_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".sample_inspector_", suffix=".tmp", dir=dest_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, dest_path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sample_inspector.py",
        description="Classical Chinese sample quality and repetition inspector.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Inspect a single sample JSON file.")
    p_inspect.add_argument("sample_json")
    p_inspect.add_argument("--title", default=None)
    p_inspect.add_argument("--json-out", default=None)
    p_inspect.add_argument("--html-out", default=None)
    p_inspect.add_argument("--no-color", action="store_true")
    p_inspect.add_argument("--json", action="store_true", dest="as_json")

    p_compare = sub.add_parser("compare", help="Compare baseline and treatment sample JSON files.")
    p_compare.add_argument("baseline_json")
    p_compare.add_argument("treatment_json")
    p_compare.add_argument("--baseline-label", default="baseline")
    p_compare.add_argument("--treatment-label", default="treatment")
    p_compare.add_argument("--title", default=None)
    p_compare.add_argument("--json-out", default=None)
    p_compare.add_argument("--html-out", default=None)
    p_compare.add_argument("--no-color", action="store_true")
    p_compare.add_argument("--json", action="store_true", dest="as_json")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.command == "inspect":
            payload = load_sample_payload(args.sample_json)
            report = inspect_payload(payload, args.sample_json)
            if args.json_out:
                _atomic_write_text(args.json_out, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
            if args.html_out:
                _atomic_write_text(args.html_out, render_inspect_html(report, title=args.title))
            if args.as_json:
                sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
            else:
                use_color = (not args.no_color) and hasattr(sys.stdout, "isatty") and sys.stdout.isatty()
                sys.stdout.write(render_inspect_terminal(report, title=args.title, use_color=use_color) + "\n")
            return 0

        if args.command == "compare":
            base_payload = load_sample_payload(args.baseline_json)
            treat_payload = load_sample_payload(args.treatment_json)
            report = compare_payloads(
                base_payload,
                args.baseline_json,
                treat_payload,
                args.treatment_json,
                baseline_label=args.baseline_label,
                treatment_label=args.treatment_label,
            )
            if args.json_out:
                _atomic_write_text(args.json_out, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
            if args.html_out:
                _atomic_write_text(args.html_out, render_compare_html(report, title=args.title))
            if args.as_json:
                sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
            else:
                use_color = (not args.no_color) and hasattr(sys.stdout, "isatty") and sys.stdout.isatty()
                sys.stdout.write(render_compare_terminal(report, title=args.title, use_color=use_color) + "\n")
            return 0
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
