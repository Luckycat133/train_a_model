"""Pure-stdlib atomic stage / epoch closeout bundler and verifier.

Reuses existing pure-stdlib modules (`stage_trajectory`, `milestone_comparator`,
`dashboard`, `quota_ledger`, and `checkpoint_inventory`) to produce deterministic,
tamper-evident closeout bundles (`closeout-report.json`, `closeout-summary.md`,
optional `dashboard.html`, and `SHA256SUMS`) and verify them.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.classical_eval.dashboard import (  # noqa: E402
    DashboardError,
    build_dashboard_model,
    render_dashboard_html,
    write_dashboard,
)
from scripts.classical_eval.milestone_comparator import (  # noqa: E402
    MilestoneComparatorError,
    compare_milestones,
    load_receipt_file,
)
from scripts.classical_eval.sample_inspector import (  # noqa: E402
    compare_payloads,
    inspect_payload,
    load_sample_payload,
    render_compare_html,
    render_inspect_html,
)
from scripts.classical_eval.stage_trajectory import (  # noqa: E402
    StageTrajectoryError,
    compare_stage_trajectory,
    normalize_milestone,
)
from scripts.colab_r4.checkpoint_inventory import (  # noqa: E402
    INVENTORY_REPORT_FORMAT,
    CheckpointInventoryError,
    audit_checkpoint_inventory,
    verify_inventory_report,
)
from scripts.colab_r4.quota_ledger import (  # noqa: E402
    SUMMARY_SCHEMA_VERSION as QUOTA_SUMMARY_SCHEMA_VERSION,
    load_ledger,
    summarize_ledger,
)

from scripts.classical_eval.epoch_closeout_helpers import (  # noqa: E402
    CloseoutError as CloseoutError,
    EpochCloseoutError as EpochCloseoutError,
    _is_finite_number,
    _is_strict_int,
    _strict_int,
    _loads_strict_json,
    _sha256_file,
    _atomic_write_bytes,
    _load_json_object,
)

CLOSEOUT_SCHEMA_VERSION = "classical-epoch-closeout-v1"
VERIFY_SCHEMA_VERSION = "classical-epoch-closeout-verify-v1"
_SHA256_LINE_RE = re.compile(r"^([0-9a-f]{64})  (.+)$")
_CHUNK_SIZE = 65536


def _discover_milestone_paths(entries: Sequence[str]) -> List[Path]:
    paths: List[Path] = []
    for raw_entry in entries:
        p = Path(raw_entry)
        if p.is_symlink():
            raise EpochCloseoutError("unsafe-symlink", f"symlink milestone path rejected: {p}")
        if not p.exists():
            raise EpochCloseoutError("missing-input", f"milestone path does not exist: {p}")
        if p.is_dir():
            found = sorted(
                child
                for child in p.iterdir()
                if not child.is_symlink() and child.is_file() and child.suffix == ".json"
            )
            paths.extend(found)
        elif p.is_file():
            paths.append(p)
        else:
            raise EpochCloseoutError("invalid-input", f"unsupported milestone path: {p}")
    return paths


def _compute_epoch_metrics(
    current_step: Optional[int],
    target_epoch_step: Optional[int],
) -> Tuple[Optional[float], Optional[bool], Optional[int]]:
    if target_epoch_step is None:
        return None, None, None
    if target_epoch_step <= 0:
        raise EpochCloseoutError("invalid-target", "target_epoch_step must be a positive integer")
    effective_step = current_step if current_step is not None else 0
    raw_pct = (effective_step / float(target_epoch_step)) * 100.0
    clamped_pct = round(max(0.0, min(100.0, raw_pct)), 2)
    completed = effective_step >= target_epoch_step
    remaining = max(0, target_epoch_step - effective_step)
    return clamped_pct, completed, remaining


def _load_quota_summary(quota_path: Path, alerts: List[str]) -> Dict[str, Any]:
    if not quota_path.exists():
        raise EpochCloseoutError("missing-input", f"quota ledger does not exist: {quota_path}")
    if quota_path.suffix == ".jsonl":
        loaded = load_ledger(quota_path, require_device_evidence=True)
        summary = summarize_ledger(loaded["records"], require_device_evidence=True)
        all_errors = list(loaded.get("errors", [])) + list(summary.get("errors", []))
        counts = dict(summary.get("counts", {}))
        open_neg = list(summary.get("open_negative_observations", []))
        if all_errors:
            alerts.append(f"quota-audit-errors:{len(all_errors)}")
        if open_neg:
            alerts.append(f"quota-open-negative-observations:{len(open_neg)}")
        return {
            "schema_version": summary.get("schema_version", QUOTA_SUMMARY_SCHEMA_VERSION),
            "source": quota_path.name,
            "valid": len(all_errors) == 0,
            "event_count": _strict_int(summary.get("event_count"), len(loaded.get("records", []))),
            "counts": counts,
            "t4_grants": _strict_int(counts.get("t4_granted"), 0),
            "t4_observed": _strict_int(counts.get("t4_observed"), 0),
            "disconnects": _strict_int(counts.get("disconnected"), 0),
            "limits": _strict_int(counts.get("limit"), 0),
            "error_count": len(all_errors),
            "open_negative_observations_count": len(open_neg),
            "open_negative_observations": open_neg,
            "closed_observation_intervals": list(summary.get("closed_observation_intervals", [])),
            "non_limit_disconnect_streak": _strict_int(summary.get("non_limit_disconnect_streak"), 0),
            "fixed_reset_time_known": False,
        }

    data = _load_json_object(quota_path, "quota_summary")
    counts = dict(data.get("counts", {})) if isinstance(data.get("counts"), dict) else {}
    raw_errors = data.get("errors") if isinstance(data.get("errors"), list) else []
    open_neg = (
        [str(x) for x in data["open_negative_observations"]]
        if isinstance(data.get("open_negative_observations"), list)
        else []
    )
    error_count = _strict_int(data.get("error_count"), len(raw_errors))
    if error_count > 0:
        alerts.append(f"quota-audit-errors:{error_count}")
    if open_neg:
        alerts.append(f"quota-open-negative-observations:{len(open_neg)}")
    return {
        "schema_version": str(data.get("schema_version") or QUOTA_SUMMARY_SCHEMA_VERSION),
        "source": quota_path.name,
        "valid": bool(data.get("valid", error_count == 0)),
        "event_count": _strict_int(data.get("event_count"), sum(v for v in counts.values() if _is_strict_int(v))),
        "counts": counts,
        "t4_grants": _strict_int(counts.get("t4_granted"), 0),
        "t4_observed": _strict_int(counts.get("t4_observed"), 0),
        "disconnects": _strict_int(counts.get("disconnected"), 0),
        "limits": _strict_int(counts.get("limit"), 0),
        "error_count": error_count,
        "open_negative_observations_count": len(open_neg),
        "open_negative_observations": open_neg,
        "closed_observation_intervals": list(data.get("closed_observation_intervals", [])),
        "non_limit_disconnect_streak": _strict_int(data.get("non_limit_disconnect_streak"), 0),
        "fixed_reset_time_known": False,
    }


def _load_checkpoint_summary(ckpt_path: Path, alerts: List[str]) -> Dict[str, Any]:
    if not ckpt_path.exists():
        raise EpochCloseoutError("missing-input", f"checkpoint inventory does not exist: {ckpt_path}")

    if ckpt_path.is_dir():
        receipts: List[Dict[str, Any]] = []
        pt_steps: List[int] = []
        for child in sorted(ckpt_path.iterdir()):
            if not child.is_file():
                continue
            if child.suffix == ".json":
                obj = _load_json_object(child, "checkpoint_receipt")
                if isinstance(obj.get("receipts"), list):
                    for item in obj["receipts"]:
                        if isinstance(item, dict):
                            receipts.append(item)
                else:
                    receipts.append(obj)
            elif child.suffix == ".pt":
                match = (
                    re.search(r"step[_-]?(\d+)", child.stem, flags=re.IGNORECASE)
                    or re.search(r"(\d+)$", child.stem)
                    or re.search(r"(\d+)", child.stem)
                )
                if match:
                    pt_steps.append(int(match.group(1)))
        if receipts:
            report = audit_checkpoint_inventory(receipts)
            complete_count = int(report.get("complete_count", 0))
            total_count = int(report.get("receipt_count", len(receipts)))
            incomplete_count = max(0, total_count - complete_count)
            warnings = [str(w.get("code") or w) if isinstance(w, dict) else str(w) for w in report.get("warnings", [])]
            errors = [str(e.get("code") or e) if isinstance(e, dict) else str(e) for e in report.get("errors", [])]
            if incomplete_count > 0:
                alerts.append(f"checkpoint-incomplete:{incomplete_count}")
            if errors:
                alerts.append(f"checkpoint-audit-errors:{len(errors)}")
            return {
                "format": report.get("format", INVENTORY_REPORT_FORMAT),
                "source": ckpt_path.name,
                "total_count": total_count,
                "complete_count": complete_count,
                "incomplete_count": incomplete_count,
                "latest_complete_step": report.get("latest_complete_step"),
                "warnings": warnings,
                "errors": errors,
                "ok": bool(report.get("ok", False)),
            }
        latest_pt = max(pt_steps) if pt_steps else None
        return {
            "format": "directory-pt-scan",
            "source": ckpt_path.name,
            "total_count": len(pt_steps),
            "complete_count": len(pt_steps),
            "incomplete_count": 0,
            "latest_complete_step": latest_pt,
            "warnings": [],
            "errors": [],
            "ok": True,
        }

    data = _load_json_object(ckpt_path, "checkpoint_inventory")
    if isinstance(data.get("receipts"), list):
        receipts = [item for item in data["receipts"] if isinstance(item, dict)]
        report = audit_checkpoint_inventory(receipts)
        complete_count = int(report.get("complete_count", 0))
        total_count = int(report.get("receipt_count", len(receipts)))
        incomplete_count = max(0, total_count - complete_count)
        warnings = [str(w.get("code") or w) if isinstance(w, dict) else str(w) for w in report.get("warnings", [])]
        errors = [str(e.get("code") or e) if isinstance(e, dict) else str(e) for e in report.get("errors", [])]
        if incomplete_count > 0:
            alerts.append(f"checkpoint-incomplete:{incomplete_count}")
        if errors:
            alerts.append(f"checkpoint-audit-errors:{len(errors)}")
        return {
            "format": report.get("format", INVENTORY_REPORT_FORMAT),
            "source": ckpt_path.name,
            "total_count": total_count,
            "complete_count": complete_count,
            "incomplete_count": incomplete_count,
            "latest_complete_step": report.get("latest_complete_step"),
            "warnings": warnings,
            "errors": errors,
            "ok": bool(report.get("ok", False)),
        }

    if data.get("format") == INVENTORY_REPORT_FORMAT:
        verified = verify_inventory_report(data)
        total_count = int(data.get("receipt_count", 0))
        complete_count = int(data.get("complete_count", 0))
        incomplete_count = max(0, total_count - complete_count)
        warnings = [str(w.get("code") or w) if isinstance(w, dict) else str(w) for w in data.get("warnings", [])]
        errors = [str(e.get("code") or e) if isinstance(e, dict) else str(e) for e in data.get("errors", [])]
        if not verified.get("ok", False):
            alerts.append("checkpoint-report-verification-failed")
        if incomplete_count > 0:
            alerts.append(f"checkpoint-incomplete:{incomplete_count}")
        if errors:
            alerts.append(f"checkpoint-audit-errors:{len(errors)}")
        return {
            "format": INVENTORY_REPORT_FORMAT,
            "source": ckpt_path.name,
            "total_count": total_count,
            "complete_count": complete_count,
            "incomplete_count": incomplete_count,
            "latest_complete_step": data.get("latest_complete_step"),
            "warnings": warnings,
            "errors": errors,
            "ok": bool(data.get("ok", False)) and bool(verified.get("ok", False)),
        }

    raise EpochCloseoutError("invalid-checkpoint-inventory", f"unrecognized checkpoint inventory format in {ckpt_path}")


def _normalize_ablation_summary(ablation_path: Path) -> Dict[str, Any]:
    data = _load_json_object(ablation_path, "ablation")
    normalized: Dict[str, Any] = {"source": ablation_path.name}
    for key in sorted(data.keys()):
        normalized[key] = data[key]
    return normalized


def _load_sample_summary_and_html(
    samples_path: str,
    baseline_samples_path: Optional[str],
    title: str,
    no_sample_html: bool,
) -> Tuple[Dict[str, Any], Optional[str]]:
    try:
        treatment_payload = load_sample_payload(samples_path)
        treatment_source = os.path.basename(samples_path)
        if baseline_samples_path is not None:
            baseline_payload = load_sample_payload(baseline_samples_path)
            baseline_source = os.path.basename(baseline_samples_path)
            cmp_report = compare_payloads(
                baseline_payload,
                baseline_source,
                treatment_payload,
                treatment_source,
            )
            cmp_summary = cmp_report.get("summary", {})
            warnings = [str(w) for w in cmp_report.get("warnings", [])]
            raw_rel_pct = cmp_summary.get("mean_rep4_rel_pct")
            if raw_rel_pct is None:
                mean_rep4_rel_pct: Optional[float] = None
            else:
                if not _is_finite_number(raw_rel_pct):
                    raise EpochCloseoutError("samples-failed", "non-finite sample comparison relative delta")
                mean_rep4_rel_pct = float(raw_rel_pct)
            mean_rep4_delta = float(cmp_summary.get("mean_rep4_delta", 0.0))
            mean_rep8_delta = float(cmp_summary.get("mean_rep8_delta", 0.0))
            mean_distinct_4_delta = float(cmp_summary.get("mean_distinct_4_delta", 0.0))
            if not (math.isfinite(mean_rep4_delta) and math.isfinite(mean_rep8_delta) and math.isfinite(mean_distinct_4_delta)):
                raise EpochCloseoutError("samples-failed", "non-finite sample comparison delta")
            for eos_key in ("baseline_eos_rate", "treatment_eos_rate"):
                raw_eos = cmp_summary.get(eos_key)
                if raw_eos is not None and not _is_finite_number(raw_eos):
                    raise EpochCloseoutError("samples-failed", f"non-finite {eos_key}")
            sample_summary: Dict[str, Any] = {
                "mode": "compare",
                "baseline_source": os.path.basename(cmp_report.get("baseline_source", baseline_source)),
                "treatment_source": os.path.basename(cmp_report.get("treatment_source", treatment_source)),
                "pair_count": _strict_int(cmp_summary.get("pair_count"), 0),
                "matched_count": _strict_int(cmp_summary.get("matched_count"), 0),
                "mean_rep4_delta": mean_rep4_delta,
                "mean_rep4_rel_pct": mean_rep4_rel_pct,
                "mean_rep8_delta": mean_rep8_delta,
                "mean_distinct_4_delta": mean_distinct_4_delta,
                "improved_rep4_prompts": _strict_int(cmp_summary.get("improved_rep4_prompts"), 0),
                "regressed_rep4_prompts": _strict_int(cmp_summary.get("regressed_rep4_prompts"), 0),
                "warnings": warnings,
                "quality_passed": False,
            }
            for prof_key in ("baseline_script_profile", "treatment_script_profile"):
                if prof_key in cmp_summary:
                    sample_summary[prof_key] = cmp_summary[prof_key]
            for eos_key in ("baseline_eos_rate", "treatment_eos_rate"):
                if eos_key in cmp_summary:
                    raw_eos = cmp_summary[eos_key]
                    sample_summary[eos_key] = None if raw_eos is None else float(raw_eos)
            html_text = None if no_sample_html else render_compare_html(cmp_report, title=f"{title} - Samples")
            return sample_summary, html_text

        insp_report = inspect_payload(treatment_payload, treatment_source)
        insp_summary = insp_report.get("summary", {})
        raw_insp_eos = insp_summary.get("eos_rate")
        if raw_insp_eos is not None and not _is_finite_number(raw_insp_eos):
            raise EpochCloseoutError("samples-failed", "non-finite eos_rate")
        sample_summary = {
            "mode": "inspect",
            "source": os.path.basename(insp_report.get("source", treatment_source)),
            "updates": insp_report.get("updates"),
            "sample_count": _strict_int(insp_summary.get("sample_count"), 0),
            "mean_rep4": float(insp_summary.get("mean_rep4", 0.0)),
            "mean_rep8": float(insp_summary.get("mean_rep8", 0.0)),
            "mean_distinct_2": float(insp_summary.get("mean_distinct_2", 0.0)),
            "mean_distinct_4": float(insp_summary.get("mean_distinct_4", 0.0)),
            "mean_han_ratio": float(insp_summary.get("mean_han_ratio", 0.0)),
            "short_eos_count": _strict_int(insp_summary.get("short_eos_count"), 0),
            "flagged_count": _strict_int(insp_summary.get("flagged_count"), 0),
            "quality_passed": False,
        }
        if "script_profile" in insp_summary:
            sample_summary["script_profile"] = insp_summary["script_profile"]
        if "eos_rate" in insp_summary:
            sample_summary["eos_rate"] = None if raw_insp_eos is None else float(raw_insp_eos)
        if not all(math.isfinite(sample_summary[k]) for k in ("mean_rep4", "mean_rep8", "mean_distinct_2", "mean_distinct_4", "mean_han_ratio")):
            raise EpochCloseoutError("samples-failed", "non-finite sample inspection metric")
        html_text = None if no_sample_html else render_inspect_html(insp_report, title=f"{title} - Samples")
        return sample_summary, html_text
    except EpochCloseoutError:
        raise
    except (OSError, ValueError) as exc:
        raise EpochCloseoutError("samples-failed", str(exc)) from exc


def _sanitize_markdown_inline(value: Any) -> str:
    text = str(value)
    text = text.replace("`", "").replace("\r", " ").replace("\n", " ")
    return " ".join(text.split())


def _format_script_profile(val: Any) -> str:
    if isinstance(val, dict):
        label = _sanitize_markdown_inline(val.get("script_label") or "neutral")
        trad_ratio = val.get("trad_ratio")
        han_ratio = val.get("han_ratio")
        trad_pct = (
            f"{float(trad_ratio) * 100:.1f}%"
            if isinstance(trad_ratio, (int, float)) and not isinstance(trad_ratio, bool) and math.isfinite(trad_ratio)
            else "n/a"
        )
        han_pct = (
            f"{float(han_ratio) * 100:.1f}%"
            if isinstance(han_ratio, (int, float)) and not isinstance(han_ratio, bool) and math.isfinite(han_ratio)
            else "n/a"
        )
        return f"{label} (trad={trad_pct}, han={han_pct})"
    return _sanitize_markdown_inline(val)


def _format_eos_rate(val: Any) -> Optional[str]:
    if val is None:
        return None
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
        return f"{float(val):.4f}"
    return _sanitize_markdown_inline(val)


def _render_summary_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = [
        f"# {report['title']}",
        "",
        f"- Schema: `{report['schema_version']}`",
        f"- Stage: `{report['stage_name']}`",
        "- `quality_passed`: `false` (automated closeout bundling never certifies human literary quality)",
        f"- `ready_for_epoch_closeout`: `{str(report['ready_for_epoch_closeout']).lower()}`",
        f"- Current step: `{report['current_step']}`",
    ]
    if report["target_epoch_step"] is not None:
        lines.extend(
            [
                f"- Target epoch step: `{report['target_epoch_step']}`",
                f"- Epoch progress: `{report['epoch_progress_pct']}%`",
                f"- Epoch completed: `{str(report['epoch_completed']).lower()}`",
                f"- Steps remaining: `{report['steps_remaining']}`",
            ]
        )

    ms = report["milestones_summary"]
    lines.extend(
        [
            "",
            "## Milestones Summary",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Count | {ms['count']} |",
            f"| Latest Step | {ms['latest_step']} |",
        ]
    )
    best_old = ms.get("best_old_ppl")
    best_new = ms.get("best_new_ppl")
    if isinstance(best_old, dict):
        lines.append(f"| Best Old PPL | {best_old['ppl']:.4f} (step {best_old['step']}) |")
    if isinstance(best_new, dict):
        lines.append(f"| Best New PPL | {best_new['ppl']:.4f} (step {best_new['step']}) |")
    parent_cmp = ms.get("parent_comparison")
    if isinstance(parent_cmp, dict):
        lines.append(f"| Old PPL Delta vs Parent | {parent_cmp['old_ppl_delta']:+.4f} |")
        lines.append(f"| New PPL Delta vs Parent | {parent_cmp['new_ppl_delta']:+.4f} |")
        lines.append(f"| Surpassed Dual Domain | {parent_cmp['parent_surpassed_dual_domain']} |")
        lines.append(f"| Cross-Runtime Reference | {parent_cmp['cross_runtime_reference']} |")

    ckpt = report.get("checkpoint_summary")
    lines.extend(["", "## Checkpoint Health", ""])
    if isinstance(ckpt, dict):
        lines.append(
            f"- Total: `{ckpt['total_count']}`, Complete: `{ckpt['complete_count']}`, "
            f"Incomplete: `{ckpt['incomplete_count']}`, Latest complete step: `{ckpt['latest_complete_step']}`"
        )
    else:
        lines.append("- Not supplied.")

    quota = report.get("quota_summary")
    lines.extend(["", "## Quota Health", ""])
    if isinstance(quota, dict):
        lines.append(
            f"- Events: `{quota['event_count']}`, Grants: `{quota['t4_grants']}`, "
            f"Disconnects: `{quota['disconnects']}`, Limits: `{quota['limits']}`, "
            f"Errors: `{quota['error_count']}`, Open negative obs: `{quota['open_negative_observations_count']}`"
        )
    else:
        lines.append("- Not supplied.")

    if report.get("ablation_summary") is not None:
        lines.extend(["", "## Ablation Summary", "", "```json", json.dumps(report["ablation_summary"], sort_keys=True, indent=2), "```"])

    sample_summary = report.get("sample_summary")
    lines.extend(["", "## Sample Quality Inspection", ""])
    if isinstance(sample_summary, dict):
        mode = sample_summary.get("mode")
        if mode == "compare":
            rel_pct = sample_summary.get("mean_rep4_rel_pct")
            rel_str = "N/A" if rel_pct is None else f"{float(rel_pct):+.2f}%"
            lines.extend(
                [
                    f"- Mode: `compare` (`{sample_summary['baseline_source']}` vs `{sample_summary['treatment_source']}`)",
                    f"- Matched pairs: `{sample_summary['matched_count']}/{sample_summary['pair_count']}`",
                    f"- Mean rep4 delta: `{sample_summary['mean_rep4_delta']:+.4f}` (`{rel_str}`)",
                    f"- Mean rep8 delta: `{sample_summary['mean_rep8_delta']:+.4f}`, Distinct-4 delta: `{sample_summary['mean_distinct_4_delta']:+.4f}`",
                    f"- Improved / Regressed prompts: `{sample_summary['improved_rep4_prompts']}` / `{sample_summary['regressed_rep4_prompts']}`",
                    f"- Warnings: `{len(sample_summary.get('warnings', []))}`",
                ]
            )
            if sample_summary.get("baseline_script_profile") is not None:
                lines.append(
                    f"- Baseline script profile: `{_format_script_profile(sample_summary['baseline_script_profile'])}`"
                )
            if sample_summary.get("treatment_script_profile") is not None:
                lines.append(
                    f"- Treatment script profile: `{_format_script_profile(sample_summary['treatment_script_profile'])}`"
                )
            base_eos = _format_eos_rate(sample_summary.get("baseline_eos_rate"))
            treat_eos = _format_eos_rate(sample_summary.get("treatment_eos_rate"))
            if base_eos is not None or treat_eos is not None:
                lines.append(f"- EOS rate: `{base_eos or 'n/a'}` -> `{treat_eos or 'n/a'}`")
        else:
            lines.extend(
                [
                    f"- Mode: `inspect` (`{sample_summary['source']}`, updates: `{sample_summary['updates']}`)",
                    f"- Samples: `{sample_summary['sample_count']}`, Flagged: `{sample_summary['flagged_count']}`, Short EOS: `{sample_summary['short_eos_count']}`",
                    f"- Mean rep4: `{sample_summary['mean_rep4']:.4f}`, Mean rep8: `{sample_summary['mean_rep8']:.4f}`",
                    f"- Distinct-2: `{sample_summary['mean_distinct_2']:.4f}`, Distinct-4: `{sample_summary['mean_distinct_4']:.4f}`, Han ratio: `{sample_summary['mean_han_ratio']:.4f}`",
                ]
            )
            if sample_summary.get("script_profile") is not None:
                lines.append(f"- Script profile: `{_format_script_profile(sample_summary['script_profile'])}`")
            eos_str = _format_eos_rate(sample_summary.get("eos_rate"))
            if eos_str is not None:
                lines.append(f"- EOS rate: `{eos_str}`")
    else:
        lines.append("- Not supplied.")

    alerts = report.get("alerts", [])
    lines.extend(["", "## Alerts", ""])
    if alerts:
        for alert in alerts:
            lines.append(f"- `{alert}`")
    else:
        lines.append("- None.")

    return "\n".join(lines) + "\n"


def _write_sha256sums(out_dir: Path) -> Path:
    entries: List[str] = []
    for child in sorted(out_dir.iterdir(), key=lambda p: p.name):
        if child.is_symlink():
            raise EpochCloseoutError("unsafe-symlink", f"symlink rejected in bundle output: {child.name}")
        if not child.is_file() or child.name == "SHA256SUMS":
            continue
        digest = _sha256_file(child)
        entries.append(f"{digest}  {child.name}\n")
    sums_path = out_dir / "SHA256SUMS"
    _atomic_write_bytes(sums_path, "".join(entries).encode("utf-8"))
    return sums_path


def build_closeout_bundle(
    *,
    stage_name: str = "Stage",
    target_epoch_step: Optional[int] = None,
    current_step: Optional[int] = None,
    milestone_paths: Sequence[str] = (),
    parent_path: Optional[str] = None,
    checkpoint_inventory_path: Optional[str] = None,
    quota_ledger_path: Optional[str] = None,
    ablation_path: Optional[str] = None,
    samples_path: Optional[str] = None,
    baseline_samples_path: Optional[str] = None,
    no_sample_html: bool = False,
    title: Optional[str] = None,
    out_dir: Path,
    no_dashboard: bool = False,
) -> Dict[str, Any]:
    """Build an atomic, tamper-evident stage/epoch closeout bundle in ``out_dir``."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    alerts: List[str] = []
    discovered_milestones = _discover_milestone_paths(milestone_paths) if milestone_paths else []

    normalized_milestones: List[Dict[str, Any]] = []
    for idx, m_path in enumerate(discovered_milestones):
        try:
            receipt = load_receipt_file(m_path, label=f"milestones[{idx}]")
        except MilestoneComparatorError as exc:
            raise EpochCloseoutError("invalid-milestone", str(exc)) from exc
        normalized_milestones.append(receipt)
    normalized_milestones.sort(key=lambda m: (m["step"], m["run_id"]))
    unique_steps = {m["step"] for m in normalized_milestones}
    duplicate_step_count = len(normalized_milestones) - len(unique_steps)
    if duplicate_step_count > 0:
        alerts.append(f"duplicate-milestone-steps:{duplicate_step_count}")

    parent_receipt: Optional[Dict[str, Any]] = None
    if parent_path is not None:
        p_file = Path(parent_path)
        if p_file.is_symlink():
            raise EpochCloseoutError("unsafe-symlink", f"symlink parent path rejected: {p_file.name}")
        if not p_file.exists():
            raise EpochCloseoutError("missing-input", f"parent receipt does not exist: {p_file}")
        try:
            parent_receipt = load_receipt_file(p_file, label="parent")
        except MilestoneComparatorError as exc:
            raise EpochCloseoutError("invalid-parent", str(exc)) from exc

    checkpoint_summary: Optional[Dict[str, Any]] = None
    if checkpoint_inventory_path is not None:
        ckpt_file = Path(checkpoint_inventory_path)
        if ckpt_file.is_symlink():
            raise EpochCloseoutError("unsafe-symlink", f"symlink checkpoint_inventory path rejected: {ckpt_file.name}")
        checkpoint_summary = _load_checkpoint_summary(ckpt_file, alerts)

    quota_summary: Optional[Dict[str, Any]] = None
    if quota_ledger_path is not None:
        quota_file = Path(quota_ledger_path)
        if quota_file.is_symlink():
            raise EpochCloseoutError("unsafe-symlink", f"symlink quota_ledger path rejected: {quota_file.name}")
        quota_summary = _load_quota_summary(quota_file, alerts)

    ablation_summary: Optional[Dict[str, Any]] = None
    if ablation_path is not None:
        ablation_file = Path(ablation_path)
        if ablation_file.is_symlink():
            raise EpochCloseoutError("unsafe-symlink", f"symlink ablation path rejected: {ablation_file.name}")
        ablation_summary = _normalize_ablation_summary(ablation_file)

    if baseline_samples_path is not None and samples_path is None:
        raise EpochCloseoutError(
            "invalid-samples",
            "--baseline-samples requires --samples",
        )

    report_title = (title or "").strip() or f"{stage_name} Epoch Closeout Report"

    sample_summary: Optional[Dict[str, Any]] = None
    sample_html_text: Optional[str] = None
    if samples_path is not None:
        sample_summary, sample_html_text = _load_sample_summary_and_html(
            samples_path=samples_path,
            baseline_samples_path=baseline_samples_path,
            title=report_title,
            no_sample_html=no_sample_html,
        )

    # Infer current_step if omitted
    inferred_steps: List[int] = [m["step"] for m in normalized_milestones]
    if checkpoint_summary is not None and _is_strict_int(checkpoint_summary.get("latest_complete_step")):
        inferred_steps.append(int(checkpoint_summary["latest_complete_step"]))
    if current_step is not None:
        if not _is_strict_int(current_step) or current_step < 0:
            raise EpochCloseoutError("invalid-current-step", "current_step must be a non-negative integer")
        effective_step: Optional[int] = current_step
    else:
        effective_step = max(inferred_steps) if inferred_steps else None

    epoch_progress_pct, epoch_completed, steps_remaining = _compute_epoch_metrics(
        effective_step, target_epoch_step
    )
    if target_epoch_step is not None and epoch_completed is False:
        alerts.append(f"epoch-incomplete:{effective_step}/{target_epoch_step}")

    comparison_report: Optional[Dict[str, Any]] = None
    trajectory_report: Optional[Dict[str, Any]] = None
    parent_comparison: Optional[Dict[str, Any]] = None

    if normalized_milestones:
        try:
            comparison_report = compare_milestones(normalized_milestones, parent=parent_receipt)
        except MilestoneComparatorError as exc:
            raise EpochCloseoutError("comparison-failed", str(exc)) from exc

        for cmp_alert in comparison_report.get("alerts", []):
            code = cmp_alert.get("code", "alert") if isinstance(cmp_alert, dict) else str(cmp_alert)
            alerts.append(f"comparator:{code}")

        if len(normalized_milestones) >= 2:
            try:
                traj_points = [normalize_milestone(m, i) for i, m in enumerate(normalized_milestones)]
                trajectory_report = compare_stage_trajectory(traj_points)
            except StageTrajectoryError as exc:
                raise EpochCloseoutError("trajectory-failed", str(exc)) from exc
            for tr_alert in trajectory_report.get("alerts", []):
                code = tr_alert.get("code", "alert") if isinstance(tr_alert, dict) else str(tr_alert)
                alerts.append(f"trajectory:{code}")

        if parent_receipt is not None and comparison_report.get("deltas"):
            latest_delta = comparison_report["deltas"][-1]
            vp = latest_delta.get("vs_parent") if isinstance(latest_delta, dict) else None
            if isinstance(vp, dict):
                old_delta = float(vp["old_ppl_delta"])
                new_delta = float(vp["new_ppl_delta"])
                if not (math.isfinite(old_delta) and math.isfinite(new_delta)):
                    raise EpochCloseoutError("non-finite-delta", "parent comparison deltas must be finite")
                parent_comparison = {
                    "parent_step": parent_receipt["step"],
                    "parent_run_id": parent_receipt["run_id"],
                    "old_ppl_delta": old_delta,
                    "new_ppl_delta": new_delta,
                    "parent_surpassed_dual_domain": bool(vp["beats_parent_both"]),
                    "cross_runtime_reference": bool(comparison_report.get("cross_runtime_reference", False)),
                }

        best_old_ppl = comparison_report["best_old_ppl"]
        best_new_ppl = comparison_report["best_new_ppl"]
        latest_step = normalized_milestones[-1]["step"]
    else:
        alerts.append("missing-milestones")
        best_old_ppl = None
        best_new_ppl = None
        latest_step = None

    milestones_summary: Dict[str, Any] = {
        "count": len(normalized_milestones),
        "latest_step": latest_step,
        "best_old_ppl": best_old_ppl,
        "best_new_ppl": best_new_ppl,
        "parent_comparison": parent_comparison,
    }

    critical_alerts = [a for a in alerts if not a.startswith("epoch-incomplete:")]
    epoch_ok = True if target_epoch_step is None else (epoch_completed is True)
    ready_for_epoch_closeout = bool(
        len(normalized_milestones) > 0 and epoch_ok and len(critical_alerts) == 0
    )

    report_title = (title or "").strip() or f"{stage_name} Epoch Closeout Report"
    alerts_sorted = sorted(set(alerts))

    report: Dict[str, Any] = {
        "schema_version": CLOSEOUT_SCHEMA_VERSION,
        "title": report_title,
        "stage_name": stage_name,
        "quality_passed": False,
        "current_step": effective_step,
        "target_epoch_step": target_epoch_step,
        "epoch_progress_pct": epoch_progress_pct,
        "epoch_completed": epoch_completed,
        "steps_remaining": steps_remaining,
        "milestones_summary": milestones_summary,
        "checkpoint_summary": checkpoint_summary,
        "quota_summary": quota_summary,
        "ablation_summary": ablation_summary,
        "sample_summary": sample_summary,
        "alerts": alerts_sorted,
        "ready_for_epoch_closeout": ready_for_epoch_closeout,
    }

    report_json_bytes = (
        json.dumps(report, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode("utf-8")
    _atomic_write_bytes(out_path / "closeout-report.json", report_json_bytes)

    summary_md = _render_summary_markdown(report)
    _atomic_write_bytes(out_path / "closeout-summary.md", summary_md.encode("utf-8"))

    sample_report_generated = False
    if sample_html_text is not None:
        _atomic_write_bytes(out_path / "sample-report.html", sample_html_text.encode("utf-8"))
        sample_report_generated = True

    dashboard_generated = False
    if comparison_report is not None and not no_dashboard:
        try:
            dash_quota = None
            if quota_summary is not None:
                dash_quota = {
                    "schema_version": quota_summary["schema_version"],
                    "event_count": quota_summary["event_count"],
                    "counts": quota_summary["counts"],
                    "closed_observation_intervals": quota_summary["closed_observation_intervals"],
                    "open_negative_observations": quota_summary["open_negative_observations"],
                    "non_limit_disconnect_streak": quota_summary["non_limit_disconnect_streak"],
                    "valid": quota_summary["valid"],
                }
            model = build_dashboard_model(
                comparison_report,
                quota_summary=dash_quota,
                ablation_summary=ablation_summary,
                title=report_title,
            )
            html_text = render_dashboard_html(model)
            write_dashboard(html_text, out_path / "dashboard.html", overwrite=True)
            dashboard_generated = True
        except DashboardError as exc:
            raise EpochCloseoutError("dashboard-failed", str(exc)) from exc

    sums_path = _write_sha256sums(out_path)

    return {
        "schema_version": CLOSEOUT_SCHEMA_VERSION,
        "out_dir": str(out_path),
        "quality_passed": False,
        "ready_for_epoch_closeout": ready_for_epoch_closeout,
        "epoch_completed": epoch_completed,
        "alerts": alerts_sorted,
        "dashboard_generated": dashboard_generated,
        "artifacts": {
            "report": str(out_path / "closeout-report.json"),
            "summary": str(out_path / "closeout-summary.md"),
            "dashboard": str(out_path / "dashboard.html") if dashboard_generated else None,
            "sample_report": str(out_path / "sample-report.html") if sample_report_generated else None,
            "sha256sums": str(sums_path),
        },
    }


def verify_closeout_bundle(bundle_dir: Path) -> Dict[str, Any]:
    """Verify SHA256SUMS integrity and closeout-report.json invariants."""
    bdir = Path(bundle_dir)
    checked_files: List[str] = []
    missing_files: List[str] = []
    mismatched_files: List[str] = []
    untracked_files: List[str] = []
    errors: List[str] = []

    sums_path = bdir / "SHA256SUMS"
    if sums_path.is_symlink():
        errors.append("unsafe symlink: SHA256SUMS")
        return {
            "schema_version": VERIFY_SCHEMA_VERSION,
            "ok": False,
            "quality_passed": False,
            "checked_files": checked_files,
            "missing_files": missing_files,
            "mismatched_files": mismatched_files,
            "untracked_files": untracked_files,
            "errors": errors,
        }
    if not sums_path.exists() or not sums_path.is_file():
        errors.append("missing SHA256SUMS")
        return {
            "schema_version": VERIFY_SCHEMA_VERSION,
            "ok": False,
            "quality_passed": False,
            "checked_files": checked_files,
            "missing_files": missing_files,
            "mismatched_files": mismatched_files,
            "untracked_files": untracked_files,
            "errors": errors,
        }

    seen_names: set = set()
    raw_lines = sums_path.read_text(encoding="utf-8").splitlines()
    for line_no, line in enumerate(raw_lines, start=1):
        if not line.strip():
            continue
        match = _SHA256_LINE_RE.match(line)
        if not match:
            errors.append(f"malformed SHA256SUMS line {line_no}")
            continue
        expected_digest, rel_name = match.group(1), match.group(2)
        rel_path = Path(rel_name)
        if rel_path.is_absolute() or ".." in rel_path.parts or "/" in rel_name or "\\" in rel_name:
            errors.append(f"unsafe path in SHA256SUMS: {rel_name}")
            continue
        if rel_name in seen_names:
            errors.append(f"duplicate SHA256SUMS entry: {rel_name}")
            continue
        seen_names.add(rel_name)
        target = bdir / rel_name
        checked_files.append(rel_name)
        if target.is_symlink():
            errors.append(f"unsafe symlink artifact: {rel_name}")
            continue
        if not target.exists() or not target.is_file():
            missing_files.append(rel_name)
            errors.append(f"missing artifact: {rel_name}")
            continue
        actual_digest = _sha256_file(target)
        if actual_digest != expected_digest:
            mismatched_files.append(rel_name)
            errors.append(f"sha256 mismatch: {rel_name}")

    for required_name in ("closeout-report.json", "closeout-summary.md"):
        if required_name not in seen_names:
            errors.append(f"required artifact not attested in SHA256SUMS: {required_name}")

    for child in sorted(bdir.iterdir(), key=lambda p: p.name):
        if child.name == "SHA256SUMS":
            continue
        if child.is_symlink():
            errors.append(f"unsafe symlink in bundle directory: {child.name}")
        elif child.is_file() and child.name not in seen_names:
            untracked_files.append(child.name)
            errors.append(f"untracked file in bundle directory: {child.name}")

    report_path = bdir / "closeout-report.json"
    if report_path.is_symlink():
        errors.append("unsafe symlink: closeout-report.json")
    elif not report_path.exists() or not report_path.is_file():
        errors.append("missing closeout-report.json")
    else:
        try:
            report_obj = _loads_strict_json(report_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"malformed closeout-report.json: {exc}")
        else:
            if not isinstance(report_obj, dict):
                errors.append("closeout-report.json must be a JSON object")
            else:
                if report_obj.get("schema_version") != CLOSEOUT_SCHEMA_VERSION:
                    errors.append(
                        f"unexpected schema_version: {report_obj.get('schema_version')!r}"
                    )
                if report_obj.get("quality_passed") is not False:
                    errors.append("quality_passed invariant violated (must be False)")
                if type(report_obj.get("ready_for_epoch_closeout")) is not bool:
                    errors.append("ready_for_epoch_closeout must be a boolean")

    ok = len(errors) == 0
    return {
        "schema_version": VERIFY_SCHEMA_VERSION,
        "ok": ok,
        "quality_passed": False,
        "checked_files": checked_files,
        "missing_files": missing_files,
        "mismatched_files": mismatched_files,
        "untracked_files": untracked_files,
        "errors": errors,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="epoch_closeout.py",
        description="Build and verify atomic stage/epoch closeout bundles.",
        allow_abbrev=False,
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_build = sub.add_parser("build", help="Build an atomic closeout bundle.")
    p_build.add_argument("--stage-name", default="Stage", help="Stage label.")
    p_build.add_argument("--target-epoch-step", type=int, default=None, help="Target epoch step.")
    p_build.add_argument("--current-step", type=int, default=None, help="Current step override.")
    p_build.add_argument("--milestones", nargs="*", default=(), help="Milestone JSON files or directories.")
    p_build.add_argument("--parent", default=None, help="Parent baseline validation JSON.")
    p_build.add_argument("--checkpoint-inventory", default=None, help="Checkpoint inventory JSON or directory.")
    p_build.add_argument("--quota-ledger", default=None, help="Quota JSONL or summary JSON.")
    p_build.add_argument("--ablation", default=None, help="Ablation summary JSON.")
    p_build.add_argument("--samples", default=None, help="Treatment or latest sample diagnose JSON.")
    p_build.add_argument("--baseline-samples", default=None, help="Baseline sample diagnose JSON.")
    p_build.add_argument("--no-sample-html", action="store_true", help="Skip sample-report.html generation.")
    p_build.add_argument("--title", default=None, help="Custom report & dashboard title.")
    p_build.add_argument("--out-dir", type=Path, required=True, help="Output bundle directory.")
    p_build.add_argument("--no-dashboard", action="store_true", help="Skip dashboard.html generation.")
    p_build.add_argument("--strict", action="store_true", help="Exit 2 if incomplete or alerts present.")
    p_build.add_argument("--json", action="store_true", help="Emit compact JSON summary to stdout.")

    p_verify = sub.add_parser("verify", help="Verify a closeout bundle directory.")
    p_verify.add_argument("--bundle-dir", type=Path, required=True, help="Bundle directory.")
    p_verify.add_argument("--json", action="store_true", help="Emit JSON verification report.")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return 2 if exc.code != 0 else 0

    try:
        if args.subcommand == "build":
            result = build_closeout_bundle(
                stage_name=args.stage_name,
                target_epoch_step=args.target_epoch_step,
                current_step=args.current_step,
                milestone_paths=args.milestones,
                parent_path=args.parent,
                checkpoint_inventory_path=args.checkpoint_inventory,
                quota_ledger_path=args.quota_ledger,
                ablation_path=args.ablation,
                samples_path=args.samples,
                baseline_samples_path=args.baseline_samples,
                no_sample_html=args.no_sample_html,
                title=args.title,
                out_dir=args.out_dir,
                no_dashboard=args.no_dashboard,
            )
            if args.json:
                sys.stdout.write(json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n")
            if args.strict and (result["alerts"] or result["epoch_completed"] is False):
                return 2
            return 0

        if args.subcommand == "verify":
            verification = verify_closeout_bundle(args.bundle_dir)
            if args.json:
                sys.stdout.write(json.dumps(verification, sort_keys=True, indent=2) + "\n")
            return 0 if verification["ok"] else 2

        raise EpochCloseoutError("usage-error", f"unknown subcommand: {args.subcommand}")
    except (EpochCloseoutError, CheckpointInventoryError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
