"""Zero-dependency, pure-stdlib interactive HTML training & evaluation dashboard.

Builds a deterministic summary model from cross-stage dual-domain milestone
comparisons (and optional quota ledger / ablation summaries) and renders a
self-contained HTML5 report with inline SVG charts, dark/light color-scheme
support, and strict HTML escaping.
"""
from __future__ import annotations


import hashlib
import json
import math
from typing import Any, Dict, List, Optional, Tuple

from scripts.classical_eval.milestone_comparator import (
    SCHEMA_VERSION as COMPARISON_SCHEMA_VERSION,
)

class DashboardError(ValueError):
    """Raised when dashboard model construction, rendering, or I/O fails."""
SCHEMA_VERSION = "classical-dashboard-v1"




def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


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


def _escape_json_for_script(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _extract_series(comparison: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Optional[float], Optional[float]]:
    milestones = comparison.get("milestones")
    deltas = comparison.get("deltas")
    if not isinstance(milestones, list) or not milestones:
        raise DashboardError("comparison missing non-empty 'milestones' list")

    delta_by_step: Dict[int, Dict[str, Any]] = {}
    if isinstance(deltas, list):
        for row in deltas:
            if isinstance(row, dict) and isinstance(row.get("step"), int):
                delta_by_step[row["step"]] = row

    series: List[Dict[str, Any]] = []
    for idx, m in enumerate(milestones):
        if not isinstance(m, dict):
            raise DashboardError(f"milestones[{idx}] must be an object")
        step = m.get("step")
        if type(step) is not int or step < 0:
            raise DashboardError(f"milestones[{idx}].step must be a non-negative int")
        run_id = str(m.get("run_id") or "")
        splits = m.get("splits")
        if not isinstance(splits, dict):
            raise DashboardError(f"milestones[{idx}] missing 'splits'")
        old_split = splits.get("old")
        new_split = splits.get("new")
        if not isinstance(old_split, dict) or not isinstance(new_split, dict):
            raise DashboardError(f"milestones[{idx}] missing 'splits.old' or 'splits.new'")
        old_ppl = old_split.get("ppl")
        new_ppl = new_split.get("ppl")
        if not _is_finite_number(old_ppl) or not _is_finite_number(new_ppl):
            raise DashboardError(f"milestones[{idx}] split ppl must be finite numbers")

        row_delta = delta_by_step.get(step, {})
        vs_parent = row_delta.get("vs_parent") if isinstance(row_delta.get("vs_parent"), dict) else {}
        vs_first = row_delta.get("vs_first") if isinstance(row_delta.get("vs_first"), dict) else {}

        series.append(
            {
                "step": step,
                "run_id": run_id,
                "old_ppl": float(old_ppl),
                "new_ppl": float(new_ppl),
                "old_nll": float(old_split["nll"]) if _is_finite_number(old_split.get("nll")) else None,
                "new_nll": float(new_split["nll"]) if _is_finite_number(new_split.get("nll")) else None,
                "divergence_pct": (
                    float(vs_first["domain_divergence_pct"])
                    if _is_finite_number(vs_first.get("domain_divergence_pct"))
                    else 0.0
                ),
                "beats_parent_both": vs_parent.get("beats_parent_both"),
            }
        )

    parent_old_ppl: Optional[float] = None
    parent_new_ppl: Optional[float] = None
    if comparison.get("parent_step") is not None and isinstance(deltas, list):
        first_row = deltas[0] if deltas and isinstance(deltas[0], dict) else {}
        vp = first_row.get("vs_parent") if isinstance(first_row.get("vs_parent"), dict) else {}
        if _is_finite_number(vp.get("old_ppl_delta")) and series:
            parent_old_ppl = series[0]["old_ppl"] - float(vp["old_ppl_delta"])
        if _is_finite_number(vp.get("new_ppl_delta")) and series:
            parent_new_ppl = series[0]["new_ppl"] - float(vp["new_ppl_delta"])

    return series, parent_old_ppl, parent_new_ppl


def _normalize_ablation(ablation_summary: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if ablation_summary is None:
        return None
    if not isinstance(ablation_summary, dict):
        raise DashboardError("ablation_summary must be a dict when provided")

    raw_arms = ablation_summary.get("arms")
    arms: List[Dict[str, Any]] = []
    if isinstance(raw_arms, list):
        for arm in raw_arms:
            if not isinstance(arm, dict):
                continue
            name = str(arm.get("name") or arm.get("arm") or "arm")
            rep4 = arm.get("rep4_mean")
            if rep4 is None:
                rep4 = arm.get("mean_rep4")
            if not _is_finite_number(rep4):
                continue
            arms.append({"name": name, "rep4_mean": float(rep4)})

    if not arms:
        control_rep4 = ablation_summary.get("control_rep4")
        if control_rep4 is None:
            control_rep4 = ablation_summary.get("control_rep4_pct")
        treatment_rep4 = ablation_summary.get("treatment_rep4")
        if treatment_rep4 is None:
            treatment_rep4 = ablation_summary.get("treatment_rep4_pct")
        if _is_finite_number(control_rep4):
            arms.append({"name": str(ablation_summary.get("control_name") or "control"), "rep4_mean": float(control_rep4)})
        if _is_finite_number(treatment_rep4):
            arms.append(
                {
                    "name": str(ablation_summary.get("treatment_name") or "han_local"),
                    "rep4_mean": float(treatment_rep4),
                }
            )

    reduction_pct = ablation_summary.get("rep4_reduction_pct")
    if not _is_finite_number(reduction_pct) and len(arms) >= 2 and arms[0]["rep4_mean"] > 0:
        reduction_pct = ((arms[0]["rep4_mean"] - arms[-1]["rep4_mean"]) / arms[0]["rep4_mean"]) * 100.0

    return {
        "label": str(ablation_summary.get("label") or "Ablation Summary"),
        "arms": arms,
        "rep4_reduction_pct": float(reduction_pct) if _is_finite_number(reduction_pct) else None,
        "note": str(ablation_summary.get("note") or ""),
    }


def _normalize_quota(quota_summary: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if quota_summary is None:
        return None
    if not isinstance(quota_summary, dict):
        raise DashboardError("quota_summary must be a dict when provided")

    counts_raw = quota_summary.get("counts")
    counts: Dict[str, int] = {}
    if isinstance(counts_raw, dict):
        for k in sorted(counts_raw.keys()):
            v = counts_raw[k]
            if type(v) is int and v >= 0:
                counts[str(k)] = int(v)

    intervals_raw = quota_summary.get("closed_observation_intervals")
    intervals: List[Dict[str, Any]] = []
    if isinstance(intervals_raw, list):
        for item in intervals_raw:
            if not isinstance(item, dict):
                continue
            intervals.append(
                {
                    "last_explicit_limit": str(item.get("last_explicit_limit") or ""),
                    "first_positive_evidence": str(item.get("first_positive_evidence") or ""),
                    "gap_minutes": float(item["gap_minutes"]) if _is_finite_number(item.get("gap_minutes")) else 0.0,
                    "basis": str(item.get("basis") or ""),
                }
            )

    open_neg = quota_summary.get("open_negative_observations")
    open_list = [str(x) for x in open_neg] if isinstance(open_neg, list) else []

    return {
        "schema_version": str(quota_summary.get("schema_version") or "t4-quota-summary-v1"),
        "timezone": str(quota_summary.get("timezone") or "UTC"),
        "event_count": int(quota_summary["event_count"]) if type(quota_summary.get("event_count")) is int else sum(counts.values()),
        "counts": counts,
        "closed_observation_intervals": intervals,
        "closed_interval_count": len(intervals),
        "open_negative_observations": open_list,
        "non_limit_disconnect_streak": (
            int(quota_summary["non_limit_disconnect_streak"])
            if type(quota_summary.get("non_limit_disconnect_streak")) is int
            else 0
        ),
        "fixed_reset_time_known": False,
        "valid": bool(quota_summary.get("valid", False)),
    }


def build_dashboard_model(
    comparison: Dict[str, Any],
    *,
    quota_summary: Optional[Dict[str, Any]] = None,
    ablation_summary: Optional[Dict[str, Any]] = None,
    title: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a deterministic JSON summary model for the dashboard."""
    if not isinstance(comparison, dict):
        raise DashboardError("comparison must be a dict")
    if comparison.get("schema_version") != COMPARISON_SCHEMA_VERSION:
        raise DashboardError(
            f"comparison schema_version must be {COMPARISON_SCHEMA_VERSION!r}, got {comparison.get('schema_version')!r}"
        )

    series, parent_old_ppl, parent_new_ppl = _extract_series(comparison)
    best_old_raw = comparison.get("best_old_ppl")
    best_new_raw = comparison.get("best_new_ppl")
    if not isinstance(best_old_raw, dict) or not isinstance(best_new_raw, dict):
        raise DashboardError("comparison missing best_old_ppl or best_new_ppl")

    best_old = {
        "step": int(best_old_raw["step"]),
        "run_id": str(best_old_raw.get("run_id") or ""),
        "ppl": float(best_old_raw["ppl"]),
    }
    best_new = {
        "step": int(best_new_raw["step"]),
        "run_id": str(best_new_raw.get("run_id") or ""),
        "ppl": float(best_new_raw["ppl"]),
    }

    cross_runtime = bool(comparison.get("cross_runtime_reference", False))
    raw_alerts = comparison.get("alerts")
    alerts: List[Dict[str, Any]] = []
    if isinstance(raw_alerts, list):
        for a in raw_alerts:
            if isinstance(a, dict):
                alerts.append(
                    {
                        "code": str(a.get("code") or "alert"),
                        "scope": str(a.get("scope") or ""),
                        "step": a.get("step"),
                    }
                )

    advisory_note = comparison.get("advisory_note")
    if advisory_note is not None:
        advisory_note = str(advisory_note)

    quota_norm = _normalize_quota(quota_summary)
    ablation_norm = _normalize_ablation(ablation_summary)

    latest = series[-1]
    dashboard_title = (title or "").strip() or "Classical Eval Training Dashboard"

    model: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "comparison_schema_version": COMPARISON_SCHEMA_VERSION,
        "comparison_sha256": str(comparison.get("comparison_sha256") or ""),
        "title": dashboard_title,
        "quality_passed": False,
        "cross_runtime_reference": cross_runtime,
        "runtime_differences": comparison.get("runtime_differences") if isinstance(comparison.get("runtime_differences"), list) else [],
        "advisory_note": advisory_note,
        "parent_step": comparison.get("parent_step"),
        "parent_run_id": comparison.get("parent_run_id"),
        "divergence_threshold_pct": float(comparison.get("divergence_threshold_pct", 0.5)),
        "kpis": {
            "milestone_count": len(series),
            "latest_step": latest["step"],
            "latest_run_id": latest["run_id"],
            "latest_old_ppl": latest["old_ppl"],
            "latest_new_ppl": latest["new_ppl"],
            "best_old_ppl": best_old,
            "best_new_ppl": best_new,
            "alert_count": len(alerts),
        },
        "chart_series": {
            "steps": [row["step"] for row in series],
            "old_ppl": [row["old_ppl"] for row in series],
            "new_ppl": [row["new_ppl"] for row in series],
            "parent_old_ppl": parent_old_ppl,
            "parent_new_ppl": parent_new_ppl,
            "best_old_step": best_old["step"],
            "best_new_step": best_new["step"],
            "rows": series,
        },
        "alerts": alerts,
        "quota_summary": quota_norm,
        "ablation_summary": ablation_norm,
    }
    model["dashboard_sha256"] = _compute_digest(model, "dashboard_sha256")
    return model
