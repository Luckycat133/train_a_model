"""Panel regression, paired comparison, and multi-checkpoint trend analysis.

Pure Python 3.9+ stdlib implementation with zero PyTorch/NumPy/third-party
imports. Flags are review cues, never quality verdicts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.classical_eval import panels  # noqa: E402

SNAPSHOT_FORMAT = "classical-panel-snapshot-v1"
COMPARISON_FORMAT = "classical-panel-comparison-v1"
TREND_FORMAT = "classical-panel-trend-v1"

TRACKED_CUES: Tuple[str, ...] = (
    "loop",
    "short_eos",
    "periodic_review",
    "book_title_dense",
    "alternating_template",
    "refrain_repeat",
)

_HEX64 = re.compile(r"[0-9a-f]{64}\Z")


class PanelRegressionError(ValueError):
    """Structured error raised during panel snapshot, comparison, or trend checks."""

    def __init__(self, code: str, message: str, *, details: Optional[Dict[str, Any]] = None) -> None:
        self.code = code
        self.details = details or {}
        super().__init__(f"{code}: {message}")


def _is_strict_pos_int(value: Any) -> bool:
    return type(value) is int and value > 0


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64.fullmatch(value))


def _canonical_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _compute_digest(payload: Dict[str, Any], digest_key: str) -> str:
    body = {k: v for k, v in payload.items() if k != digest_key}
    return hashlib.sha256(_canonical_bytes(body)).hexdigest()


def _median(values: List[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        raise PanelRegressionError("empty-values", "cannot compute median of empty list")
    mid = n // 2
    if n % 2 == 1:
        return float(ordered[mid])
    return float((ordered[mid - 1] + ordered[mid]) / 2.0)


def _summarize_rep4(rates: List[float]) -> Dict[str, float]:
    if not rates:
        raise PanelRegressionError("empty-rep4", "cannot summarize empty rep4 rates")
    finite = [float(r) for r in rates]
    for r in finite:
        if not math.isfinite(r):
            raise PanelRegressionError("non-finite-rep4", "rep4 rate must be finite")
    return {
        "mean": sum(finite) / len(finite),
        "median": _median(finite),
        "min": min(finite),
        "max": max(finite),
    }


def _normalize_seed(raw_seed: Any) -> Any:
    if raw_seed is None:
        return None
    if isinstance(raw_seed, bool):
        raise PanelRegressionError("invalid-seed", "seed must not be a boolean")
    if isinstance(raw_seed, (int, str)):
        return raw_seed
    raise PanelRegressionError("invalid-seed", f"unsupported seed type: {type(raw_seed).__name__}")


def _sample_key(prompt: str, seed: Any) -> Tuple[str, str]:
    seed_repr = "null" if seed is None else f"{type(seed).__name__}:{seed}"
    return (prompt, seed_repr)


def _diagnose_sample(
    continuation: str,
    ended_eos: Any,
    short_han_threshold: int,
) -> Dict[str, Any]:
    diag = panels.diagnose(continuation)
    han = int(diag["han"])
    flags = list(diag["flags"])
    priority = str(diag["priority"])
    grams = diag.get("grams")
    if not isinstance(grams, dict) or not isinstance(grams.get("4"), dict) or "rate" not in grams["4"]:
        raise PanelRegressionError("invalid-diagnose-output", "panels.diagnose output missing grams['4']['rate']")
    raw_rep4 = grams["4"]["rate"]
    if isinstance(raw_rep4, bool) or not isinstance(raw_rep4, (int, float)) or not math.isfinite(raw_rep4):
        raise PanelRegressionError("non-finite-rep4", "panels.diagnose returned non-finite 4-gram rate")
    rep4_rate = float(raw_rep4)

    if isinstance(ended_eos, bool):
        short_eos = ended_eos
    elif ended_eos is None:
        short_eos = han < short_han_threshold
    else:
        raise PanelRegressionError("invalid-ended-eos", "ended_eos must be a boolean when provided")

    cues = {
        "loop": priority == "loop",
        "short_eos": bool(short_eos),
        "periodic_review": "periodic_review" in flags,
        "book_title_dense": "book_title_dense" in flags,
        "alternating_template": "alternating_template" in flags,
        "refrain_repeat": "refrain_repeat" in flags,
    }
    return {
        "han": han,
        "priority": priority,
        "flags": flags,
        "cues": cues,
        "rep4_rate": rep4_rate,
    }


def _extract_raw_rows(panel_samples: Any) -> List[Dict[str, Any]]:
    if isinstance(panel_samples, dict):
        rows = panel_samples.get("rows")
        if not isinstance(rows, list) or not rows:
            raise PanelRegressionError("invalid-samples", "panel dict must contain a non-empty 'rows' list")
        return rows
    if isinstance(panel_samples, (list, tuple)):
        if not panel_samples:
            raise PanelRegressionError("empty-samples", "panel_samples must be non-empty")
        return list(panel_samples)
    raise PanelRegressionError("invalid-samples", "panel_samples must be a list/tuple of dicts or a dict with 'rows'")


def analyze_panel_snapshot(
    panel_samples: Any,
    *,
    checkpoint_id: str,
    updates: int,
    prompts: Optional[Sequence[str]] = None,
    short_han_threshold: int = 120,
) -> Dict[str, Any]:
    """Analyze a panel of continuations into a canonical snapshot artifact."""
    if not isinstance(checkpoint_id, str) or not checkpoint_id.strip():
        raise PanelRegressionError("invalid-checkpoint-id", "checkpoint_id must be a non-empty string")
    if not _is_strict_pos_int(updates):
        raise PanelRegressionError("invalid-updates", "updates must be a strict positive int")
    if not _is_strict_pos_int(short_han_threshold):
        raise PanelRegressionError("invalid-threshold", "short_han_threshold must be a strict positive int")

    expected_prompts: Optional[List[str]] = None
    if prompts is not None:
        if isinstance(prompts, (str, bytes)) or not isinstance(prompts, Sequence):
            raise PanelRegressionError("invalid-prompts", "prompts must be a sequence of non-empty strings")
        expected_prompts = []
        seen_expected = set()
        for p in prompts:
            if not isinstance(p, str) or not p.strip():
                raise PanelRegressionError("invalid-prompts", "each expected prompt must be a non-empty string")
            if p in seen_expected:
                raise PanelRegressionError("duplicate-expected-prompt", f"duplicate expected prompt: {p!r}")
            seen_expected.add(p)
            expected_prompts.append(p)
        if not expected_prompts:
            raise PanelRegressionError("empty-prompts", "prompts sequence must not be empty")

    raw_rows = _extract_raw_rows(panel_samples)

    normalized: List[Dict[str, Any]] = []
    seen_keys = set()
    observed_prompts = set()

    for idx, row in enumerate(raw_rows):
        if not isinstance(row, dict):
            raise PanelRegressionError("invalid-sample", f"sample at index {idx} must be a dict")
        prompt = row.get("prompt")
        continuation = row.get("continuation")
        if not isinstance(prompt, str) or not prompt.strip():
            raise PanelRegressionError("invalid-prompt", f"sample at index {idx} missing non-empty prompt")
        if not isinstance(continuation, str):
            raise PanelRegressionError("invalid-continuation", f"sample at index {idx} missing string continuation")
        seed = _normalize_seed(row.get("seed"))
        key = _sample_key(prompt, seed)
        if key in seen_keys:
            raise PanelRegressionError(
                "duplicate-sample-key",
                f"duplicate (prompt, seed) key at index {idx}: {key!r}",
            )
        seen_keys.add(key)
        observed_prompts.add(prompt)

        diag = _diagnose_sample(continuation, row.get("ended_eos"), short_han_threshold)
        normalized.append(
            {
                "prompt": prompt,
                "seed": seed,
                "han": diag["han"],
                "priority": diag["priority"],
                "flags": diag["flags"],
                "cues": diag["cues"],
                "rep4_rate": diag["rep4_rate"],
            }
        )

    if expected_prompts is not None:
        expected_set = set(expected_prompts)
        missing = sorted(expected_set - observed_prompts)
        extra = sorted(observed_prompts - expected_set)
        if missing or extra:
            raise PanelRegressionError(
                "prompt-coverage-mismatch",
                "observed prompts do not match expected prompts",
                details={"missing": missing, "extra": extra},
            )
        order_map = {p: i for i, p in enumerate(expected_prompts)}
        normalized.sort(key=lambda item: (order_map[item["prompt"]], _sample_key(item["prompt"], item["seed"])[1]))
        ordered_prompts = list(expected_prompts)
    else:
        normalized.sort(key=lambda item: _sample_key(item["prompt"], item["seed"]))
        ordered_prompts = sorted(observed_prompts)

    sample_count = len(normalized)
    cue_counts = {
        cue: sum(1 for s in normalized if s["cues"][cue])
        for cue in TRACKED_CUES
    }
    cue_rates = {
        cue: cue_counts[cue] / sample_count
        for cue in TRACKED_CUES
    }
    rep4_summary = _summarize_rep4([s["rep4_rate"] for s in normalized])

    snapshot: Dict[str, Any] = {
        "format": SNAPSHOT_FORMAT,
        "quality_passed": False,
        "checkpoint_id": checkpoint_id,
        "updates": updates,
        "short_han_threshold": short_han_threshold,
        "prompt_count": len(ordered_prompts),
        "prompts": ordered_prompts,
        "sample_count": sample_count,
        "cue_counts": cue_counts,
        "cue_rates": cue_rates,
        "rep4": rep4_summary,
        "samples": normalized,
    }
    snapshot["snapshot_sha256"] = _compute_digest(snapshot, "snapshot_sha256")
    return snapshot


def _validate_snapshot(snapshot: Any, label: str) -> Dict[str, Any]:
    if not isinstance(snapshot, dict):
        raise PanelRegressionError("invalid-snapshot", f"{label} must be a dict")
    if snapshot.get("format") != SNAPSHOT_FORMAT:
        raise PanelRegressionError(
            "invalid-snapshot-format",
            f"{label} has unexpected format: {snapshot.get('format')!r}",
        )
    if snapshot.get("quality_passed") is not False:
        raise PanelRegressionError(
            "invalid-quality-flag",
            f"{label} quality_passed must be False",
        )
    checkpoint_id = snapshot.get("checkpoint_id")
    if not isinstance(checkpoint_id, str) or not checkpoint_id.strip():
        raise PanelRegressionError("invalid-checkpoint-id", f"{label} missing valid checkpoint_id")
    updates = snapshot.get("updates")
    if not _is_strict_pos_int(updates):
        raise PanelRegressionError("invalid-updates", f"{label} missing valid positive int updates")

    samples = snapshot.get("samples")
    if not isinstance(samples, list) or not samples:
        raise PanelRegressionError("invalid-samples", f"{label} samples must be a non-empty list")

    sample_count = snapshot.get("sample_count")
    if type(sample_count) is not int or sample_count != len(samples):
        raise PanelRegressionError("sample-count-mismatch", f"{label} sample_count does not match samples length")

    seen_keys = set()
    for idx, sample in enumerate(samples):
        if not isinstance(sample, dict):
            raise PanelRegressionError("invalid-sample", f"{label} sample {idx} must be a dict")
        prompt = sample.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise PanelRegressionError("invalid-prompt", f"{label} sample {idx} missing prompt")
        seed = _normalize_seed(sample.get("seed"))
        key = _sample_key(prompt, seed)
        if key in seen_keys:
            raise PanelRegressionError("duplicate-sample-key", f"{label} duplicate key {key!r}")
        seen_keys.add(key)
        cues = sample.get("cues")
        if not isinstance(cues, dict):
            raise PanelRegressionError("invalid-cues", f"{label} sample {idx} missing cues dict")
        for cue in TRACKED_CUES:
            if type(cues.get(cue)) is not bool:
                raise PanelRegressionError("invalid-cue-value", f"{label} sample {idx} cue {cue!r} must be bool")
        rep4_rate = sample.get("rep4_rate")
        if not isinstance(rep4_rate, (int, float)) or isinstance(rep4_rate, bool) or not math.isfinite(rep4_rate):
            raise PanelRegressionError("invalid-rep4-rate", f"{label} sample {idx} invalid rep4_rate")

    digest = snapshot.get("snapshot_sha256")
    if digest is not None:
        if not _is_hex64(digest):
            raise PanelRegressionError("tampered-snapshot", f"{label} has malformed snapshot_sha256")
        expected = _compute_digest(snapshot, "snapshot_sha256")
        if digest != expected:
            raise PanelRegressionError("tampered-snapshot", f"{label} snapshot_sha256 mismatch")

    cue_counts = snapshot.get("cue_counts")
    cue_rates = snapshot.get("cue_rates")
    rep4 = snapshot.get("rep4")
    if not isinstance(cue_counts, dict) or not isinstance(cue_rates, dict) or not isinstance(rep4, dict):
        raise PanelRegressionError("invalid-snapshot-summary", f"{label} missing cue_counts, cue_rates, or rep4")

    for cue in TRACKED_CUES:
        expected_cnt = sum(1 for s in samples if s["cues"][cue])
        got_cnt = cue_counts.get(cue)
        if type(got_cnt) is not int or got_cnt != expected_cnt:
            raise PanelRegressionError(
                "inconsistent-snapshot",
                f"{label} cue_counts[{cue!r}]={got_cnt!r} != recomputed {expected_cnt}",
            )
        expected_rate = expected_cnt / sample_count
        got_rate = cue_rates.get(cue)
        if isinstance(got_rate, bool) or not isinstance(got_rate, (int, float)) or not math.isfinite(got_rate):
            raise PanelRegressionError("inconsistent-snapshot", f"{label} cue_rates[{cue!r}] must be finite")
        if not math.isclose(float(got_rate), expected_rate, rel_tol=1e-9, abs_tol=1e-12):
            raise PanelRegressionError(
                "inconsistent-snapshot",
                f"{label} cue_rates[{cue!r}]={got_rate!r} != recomputed {expected_rate}",
            )

    expected_rep4 = _summarize_rep4([float(s["rep4_rate"]) for s in samples])
    for stat_key in ("mean", "median", "min", "max"):
        got_val = rep4.get(stat_key)
        if isinstance(got_val, bool) or not isinstance(got_val, (int, float)) or not math.isfinite(got_val):
            raise PanelRegressionError("inconsistent-snapshot", f"{label} rep4[{stat_key!r}] must be finite")
        if not math.isclose(float(got_val), expected_rep4[stat_key], rel_tol=1e-9, abs_tol=1e-12):
            raise PanelRegressionError(
                "inconsistent-snapshot",
                f"{label} rep4[{stat_key!r}]={got_val!r} != recomputed {expected_rep4[stat_key]}",
            )

    return snapshot


def compare_panel_snapshots(
    baseline_snapshot: Dict[str, Any],
    candidate_snapshot: Dict[str, Any],
) -> Dict[str, Any]:
    """Compare two panel snapshots with paired per-sample and per-prompt deltas."""
    base = _validate_snapshot(baseline_snapshot, "baseline_snapshot")
    cand = _validate_snapshot(candidate_snapshot, "candidate_snapshot")

    base_by_key = {_sample_key(s["prompt"], s["seed"]): s for s in base["samples"]}
    cand_by_key = {_sample_key(s["prompt"], s["seed"]): s for s in cand["samples"]}

    if set(base_by_key.keys()) != set(cand_by_key.keys()):
        missing = sorted(set(base_by_key.keys()) - set(cand_by_key.keys()))
        extra = sorted(set(cand_by_key.keys()) - set(base_by_key.keys()))
        raise PanelRegressionError(
            "sample-key-mismatch",
            "baseline and candidate snapshots have mismatched (prompt, seed) keys",
            details={"missing_in_candidate": [list(k) for k in missing], "extra_in_candidate": [list(k) for k in extra]},
        )

    keys = sorted(base_by_key.keys())
    n_pairs = len(keys)

    cue_acc: Dict[str, Dict[str, int]] = {
        cue: {
            "baseline": 0,
            "candidate": 0,
            "resolved": 0,
            "added": 0,
            "unchanged": 0,
            "unchanged_flagged": 0,
            "unchanged_clean": 0,
        }
        for cue in TRACKED_CUES
    }

    prompt_keys: Dict[str, List[Tuple[str, str]]] = {}
    for key in keys:
        prompt_keys.setdefault(base_by_key[key]["prompt"], []).append(key)
        for cue in TRACKED_CUES:
            b_flag = base_by_key[key]["cues"][cue]
            c_flag = cand_by_key[key]["cues"][cue]
            acc = cue_acc[cue]
            acc["baseline"] += int(b_flag)
            acc["candidate"] += int(c_flag)
            if b_flag and not c_flag:
                acc["resolved"] += 1
            elif c_flag and not b_flag:
                acc["added"] += 1
            else:
                acc["unchanged"] += 1
                if b_flag and c_flag:
                    acc["unchanged_flagged"] += 1
                else:
                    acc["unchanged_clean"] += 1

    cues_out: Dict[str, Dict[str, Any]] = {}
    regressed_cues: List[str] = []
    improved_cues: List[str] = []
    unchanged_cues: List[str] = []

    for cue in TRACKED_CUES:
        acc = cue_acc[cue]
        b_cnt = acc["baseline"]
        c_cnt = acc["candidate"]
        b_rate = b_cnt / n_pairs
        c_rate = c_cnt / n_pairs
        net_delta = c_cnt - b_cnt
        cues_out[cue] = {
            "baseline": b_cnt,
            "candidate": c_cnt,
            "baseline_rate": b_rate,
            "candidate_rate": c_rate,
            "rate_delta": c_rate - b_rate,
            "resolved": acc["resolved"],
            "added": acc["added"],
            "unchanged": acc["unchanged"],
            "unchanged_flagged": acc["unchanged_flagged"],
            "unchanged_clean": acc["unchanged_clean"],
            "net_delta": net_delta,
        }
        if net_delta > 0:
            regressed_cues.append(cue)
        elif net_delta < 0:
            improved_cues.append(cue)
        else:
            unchanged_cues.append(cue)

    by_prompt: Dict[str, Dict[str, Any]] = {}
    for prompt in sorted(prompt_keys.keys()):
        p_keys = prompt_keys[prompt]
        p_cues: Dict[str, Dict[str, int]] = {}
        for cue in TRACKED_CUES:
            resolved = sum(1 for k in p_keys if base_by_key[k]["cues"][cue] and not cand_by_key[k]["cues"][cue])
            added = sum(1 for k in p_keys if cand_by_key[k]["cues"][cue] and not base_by_key[k]["cues"][cue])
            unchanged = len(p_keys) - resolved - added
            p_cues[cue] = {
                "resolved": resolved,
                "added": added,
                "unchanged": unchanged,
            }
        base_mean = sum(float(base_by_key[k]["rep4_rate"]) for k in p_keys) / len(p_keys)
        cand_mean = sum(float(cand_by_key[k]["rep4_rate"]) for k in p_keys) / len(p_keys)
        by_prompt[prompt] = {
            "sample_count": len(p_keys),
            "cues": p_cues,
            "rep4_mean_delta": cand_mean - base_mean,
        }

    base_rep4 = _summarize_rep4([float(s["rep4_rate"]) for s in base["samples"]])
    cand_rep4 = _summarize_rep4([float(s["rep4_rate"]) for s in cand["samples"]])
    rep4_out = {
        "baseline_mean": base_rep4["mean"],
        "candidate_mean": cand_rep4["mean"],
        "mean_delta": cand_rep4["mean"] - base_rep4["mean"],
        "baseline_median": base_rep4["median"],
        "candidate_median": cand_rep4["median"],
        "median_delta": cand_rep4["median"] - base_rep4["median"],
        "baseline_max": base_rep4["max"],
        "candidate_max": cand_rep4["max"],
        "max_delta": cand_rep4["max"] - base_rep4["max"],
    }

    comparison: Dict[str, Any] = {
        "format": COMPARISON_FORMAT,
        "quality_passed": False,
        "baseline_checkpoint_id": base["checkpoint_id"],
        "candidate_checkpoint_id": cand["checkpoint_id"],
        "baseline_updates": base["updates"],
        "candidate_updates": cand["updates"],
        "pair_count": n_pairs,
        "cues": cues_out,
        "by_prompt": by_prompt,
        "rep4": rep4_out,
        "regressed_cues": sorted(regressed_cues),
        "improved_cues": sorted(improved_cues),
        "unchanged_cues": sorted(unchanged_cues),
    }
    comparison["comparison_sha256"] = _compute_digest(comparison, "comparison_sha256")
    return comparison


def _classify_trajectory(rates: List[float]) -> Tuple[bool, bool, str]:
    monotonic_improving = all(rates[i] <= rates[i - 1] for i in range(1, len(rates))) and rates[-1] < rates[0]
    monotonic_regressing = all(rates[i] >= rates[i - 1] for i in range(1, len(rates))) and rates[-1] > rates[0]
    if monotonic_improving:
        trend = "improving"
    elif monotonic_regressing:
        trend = "regressing"
    elif rates[-1] == rates[0] and all(r == rates[0] for r in rates):
        trend = "flat"
    else:
        trend = "mixed"
    return monotonic_improving, monotonic_regressing, trend


def summarize_panel_trend(snapshots: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize cue and 4-gram repetition trajectories across >= 2 snapshots."""
    if isinstance(snapshots, (str, bytes)) or not isinstance(snapshots, Sequence):
        raise PanelRegressionError("invalid-snapshots", "snapshots must be a sequence of snapshot dicts")
    if len(snapshots) < 2:
        raise PanelRegressionError("insufficient-snapshots", "summarize_panel_trend requires at least 2 snapshots")

    validated = [_validate_snapshot(snap, f"snapshots[{i}]") for i, snap in enumerate(snapshots)]

    reference_keys = {_sample_key(s["prompt"], s["seed"]) for s in validated[0]["samples"]}
    for i in range(1, len(validated)):
        prev_updates = validated[i - 1]["updates"]
        cur_updates = validated[i]["updates"]
        if cur_updates <= prev_updates:
            raise PanelRegressionError(
                "non-monotonic-updates",
                f"updates must be strictly increasing: snapshots[{i - 1}]={prev_updates}, snapshots[{i}]={cur_updates}",
            )
        cur_keys = {_sample_key(s["prompt"], s["seed"]) for s in validated[i]["samples"]}
        if cur_keys != reference_keys:
            raise PanelRegressionError(
                "sample-key-mismatch",
                f"snapshots[{i}] sample keys do not match snapshots[0]",
            )

    checkpoint_count = len(validated)
    updates_sequence = [s["updates"] for s in validated]
    checkpoint_ids = [s["checkpoint_id"] for s in validated]

    cue_trajectory: Dict[str, Dict[str, Any]] = {}
    for cue in TRACKED_CUES:
        series = [
            {
                "checkpoint_id": s["checkpoint_id"],
                "updates": s["updates"],
                "count": int(s["cue_counts"][cue]),
                "rate": float(s["cue_rates"][cue]),
            }
            for s in validated
        ]
        rates = [pt["rate"] for pt in series]
        counts = [pt["count"] for pt in series]
        mono_imp, mono_reg, trend = _classify_trajectory(rates)
        cue_trajectory[cue] = {
            "series": series,
            "first_rate": rates[0],
            "last_rate": rates[-1],
            "net_rate_delta": rates[-1] - rates[0],
            "net_count_delta": counts[-1] - counts[0],
            "monotonic_improving": mono_imp,
            "monotonic_regressing": mono_reg,
            "trend": trend,
        }

    rep4_series = [
        {
            "checkpoint_id": s["checkpoint_id"],
            "updates": s["updates"],
            "mean": float(s["rep4"]["mean"]),
            "median": float(s["rep4"]["median"]),
            "max": float(s["rep4"]["max"]),
        }
        for s in validated
    ]
    rep4_means = [pt["mean"] for pt in rep4_series]
    rep4_mono_imp, rep4_mono_reg, _ = _classify_trajectory(rep4_means)
    rep4_trajectory = {
        "series": rep4_series,
        "net_mean_delta": rep4_means[-1] - rep4_means[0],
        "monotonic_improving": rep4_mono_imp,
        "monotonic_regressing": rep4_mono_reg,
    }

    step_comparisons: List[Dict[str, Any]] = []
    worst_regression: Optional[Dict[str, Any]] = None
    worst_rank: Optional[Tuple[int, int, float, int]] = None

    for i in range(1, len(validated)):
        comp = compare_panel_snapshots(validated[i - 1], validated[i])
        regressed = list(comp["regressed_cues"])
        improved = list(comp["improved_cues"])
        net_regression_events = sum(
            max(0, comp["cues"][cue]["added"] - comp["cues"][cue]["resolved"])
            for cue in regressed
        )
        rep4_delta = float(comp["rep4"]["mean_delta"])
        step_entry = {
            "baseline_checkpoint_id": comp["baseline_checkpoint_id"],
            "candidate_checkpoint_id": comp["candidate_checkpoint_id"],
            "from_updates": comp["baseline_updates"],
            "to_updates": comp["candidate_updates"],
            "regressed_cues": regressed,
            "improved_cues": improved,
            "net_cue_regression_events": net_regression_events,
            "rep4_mean_delta": rep4_delta,
            "comparison_sha256": comp["comparison_sha256"],
        }
        step_comparisons.append(step_entry)

        if regressed:
            rank = (net_regression_events, len(regressed), rep4_delta, int(comp["candidate_updates"]))
            if worst_rank is None or rank > worst_rank:
                worst_rank = rank
                worst_regression = dict(step_entry)

    overall_comparison = compare_panel_snapshots(validated[0], validated[-1])

    trend_report: Dict[str, Any] = {
        "format": TREND_FORMAT,
        "quality_passed": False,
        "checkpoint_count": checkpoint_count,
        "updates_sequence": updates_sequence,
        "checkpoint_ids": checkpoint_ids,
        "cue_trajectory": cue_trajectory,
        "rep4_trajectory": rep4_trajectory,
        "step_comparisons": step_comparisons,
        "overall_comparison": overall_comparison,
        "worst_regression": worst_regression,
    }
    trend_report["trend_sha256"] = _compute_digest(trend_report, "trend_sha256")
    return trend_report


def _load_json_object(path: Path, label: str) -> Dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise PanelRegressionError("invalid-json", f"failed to read {label} from {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise PanelRegressionError("invalid-json", f"{label} at {path} must be a JSON object")
    return data


def _resolve_snapshot_input(path: Path, label: str, short_han_threshold: int) -> Dict[str, Any]:
    data = _load_json_object(path, label)
    if data.get("format") == SNAPSHOT_FORMAT:
        return _validate_snapshot(data, label)
    checkpoint_id = (
        data.get("checkpoint_id")
        if isinstance(data.get("checkpoint_id"), str) and data["checkpoint_id"].strip()
        else data.get("checkpoint_sha256")
        if isinstance(data.get("checkpoint_sha256"), str) and data["checkpoint_sha256"].strip()
        else data.get("fingerprint")
    )
    updates = data.get("updates")
    rows = data.get("rows") if "rows" in data else data.get("samples")
    if not isinstance(checkpoint_id, str) or not checkpoint_id.strip() or not _is_strict_pos_int(updates) or not isinstance(rows, list):
        raise PanelRegressionError(
            "invalid-raw-panel",
            f"{label} at {path} is neither a {SNAPSHOT_FORMAT} nor a raw panel with checkpoint_id/fingerprint, updates, and rows/samples",
        )
    prompts = data.get("prompts")
    return analyze_panel_snapshot(
        rows,
        checkpoint_id=checkpoint_id,
        updates=updates,
        prompts=prompts,
        short_han_threshold=short_han_threshold,
    )


def _write_exclusive(out_path: Path, content: str) -> None:
    if out_path.exists():
        raise PanelRegressionError("output-exists", f"refusing to overwrite existing file: {out_path}")
    parent = out_path.parent
    if not parent.exists() or not parent.is_dir():
        raise PanelRegressionError("output-error", f"output directory does not exist: {parent}")
    payload = content.encode("utf-8")
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(dir=str(parent), prefix=".panel-reg-", delete=False) as fh:
            tmp_path = Path(fh.name)
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.link(str(tmp_path), str(out_path))
    except FileExistsError as exc:
        raise PanelRegressionError("output-exists", f"refusing to overwrite existing file: {out_path}") from exc
    except OSError as exc:
        raise PanelRegressionError("output-error", f"failed to create output file {out_path}: {exc}") from exc
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare or summarize classical-eval panel regression snapshots.",
        allow_abbrev=False,
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--compare",
        nargs=2,
        metavar=("BASELINE", "CANDIDATE"),
        type=Path,
        help="Compare two panel snapshots or raw panel JSON files.",
    )
    mode_group.add_argument(
        "--trend",
        nargs="+",
        metavar="SNAP",
        type=Path,
        help="Summarize trajectory across two or more panel snapshots or raw panel JSON files.",
    )
    parser.add_argument("--out", type=Path, default=None, help="Exclusive output JSON path (no overwrite).")
    parser.add_argument(
        "--short-han-threshold",
        type=int,
        default=120,
        help="Han character threshold for short_eos when auto-analyzing raw panels (default: 120).",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if not _is_strict_pos_int(args.short_han_threshold):
            raise PanelRegressionError("invalid-threshold", "short_han_threshold must be a positive integer")

        if args.compare is not None:
            base_snap = _resolve_snapshot_input(args.compare[0], "baseline", args.short_han_threshold)
            cand_snap = _resolve_snapshot_input(args.compare[1], "candidate", args.short_han_threshold)
            result = compare_panel_snapshots(base_snap, cand_snap)
        else:
            if len(args.trend) < 2:
                raise PanelRegressionError("insufficient-snapshots", "--trend requires at least 2 input files")
            snaps = [
                _resolve_snapshot_input(p, f"snapshot[{i}]", args.short_han_threshold)
                for i, p in enumerate(args.trend)
            ]
            result = summarize_panel_trend(snaps)

        rendered = json.dumps(result, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
        if args.out is not None:
            _write_exclusive(args.out, rendered)

        sys.stdout.write(rendered)
        return 0
    except PanelRegressionError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
