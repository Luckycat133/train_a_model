"""Cross-stage dual-domain milestone and parent-baseline comparator.

Pure Python 3.9+ standard library implementation with zero PyTorch/NumPy/GPU
imports. Flags are review cues and regression alerts, never quality verdicts.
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

SCHEMA_VERSION = "classical-milestone-comparison-v1"
PANEL_SNAPSHOT_FORMAT = "classical-panel-snapshot-v1"

DEFAULT_DIVERGENCE_THRESHOLD_PCT = 0.5
RUNTIME_PROVENANCE_KEYS = (
    "cudnn_version",
    "torch_version",
    "cuda_runtime",
    "device_name",
)

_HEX64 = re.compile(r"[0-9a-f]{64}\Z")


class MilestoneComparatorError(ValueError):
    """Structured error raised during milestone receipt loading or comparison."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.code = code
        self.details = details or {}
        super().__init__(f"{code}: {message}")


def _is_strict_int_ge_zero(value: Any) -> bool:
    return type(value) is int and value >= 0


def _is_finite_positive_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and float(value) > 0.0
    )


def _is_finite_non_negative_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and float(value) >= 0.0
    )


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


def _parse_split(raw: Any, label: str, split_name: str) -> Dict[str, Any]:
    if not isinstance(raw, dict):
        raise MilestoneComparatorError("invalid-split", f"{label} missing '{split_name}' split object")
    nll = raw.get("nll")
    ppl = raw.get("ppl")
    targets = raw.get("targets")
    if not _is_finite_positive_number(nll):
        raise MilestoneComparatorError("invalid-nll", f"{label} '{split_name}.nll' must be a finite positive number")
    if not _is_finite_positive_number(ppl):
        raise MilestoneComparatorError("invalid-ppl", f"{label} '{split_name}.ppl' must be a finite positive number")
    if type(targets) is not int or targets <= 0:
        raise MilestoneComparatorError("invalid-targets", f"{label} '{split_name}.targets' must be a positive int")

    split_sha = raw.get("sha256")
    if split_sha is None:
        split_sha = raw.get("split_sha256")
    if split_sha is not None and not isinstance(split_sha, str):
        raise MilestoneComparatorError("invalid-split-sha", f"{label} '{split_name}' sha256 must be a string")

    out: Dict[str, Any] = {
        "nll": float(nll),
        "ppl": float(ppl),
        "targets": int(targets),
    }
    if split_sha is not None:
        out["sha256"] = split_sha.strip()
    return out


def _extract_runtime_provenance(raw: Dict[str, Any], label: str) -> Dict[str, Optional[str]]:
    runtime = raw.get("runtime")
    receipt_dict = raw.get("receipt") if isinstance(raw.get("receipt"), dict) else None
    if runtime is None and receipt_dict is not None:
        runtime = receipt_dict.get("runtime")
    if runtime is None:
        runtime = raw.get("runtime_policy")
    if runtime is None and receipt_dict is not None:
        runtime = receipt_dict.get("runtime_policy")
    if runtime is None:
        runtime = raw.get("environment")
    if runtime is None:
        runtime = {}
    if not isinstance(runtime, dict):
        raise MilestoneComparatorError("invalid-runtime", f"{label} 'runtime' must be a dict when provided")

    prov: Dict[str, Optional[str]] = {}
    for key in RUNTIME_PROVENANCE_KEYS:
        val = raw.get(key) if key in raw else runtime.get(key)
        if val is None:
            prov[key] = None
        elif type(val) is int:
            prov[key] = str(val)
        elif isinstance(val, str):
            prov[key] = val.strip() or None
        else:
            raise MilestoneComparatorError("invalid-runtime", f"{label} runtime '{key}' must be a string, int, or null")
    return prov


def _parse_panel_metrics(raw: Dict[str, Any], label: str) -> Optional[Dict[str, Any]]:
    panel_snap = raw.get("panel_snapshot")
    if isinstance(panel_snap, dict) and panel_snap.get("format") == PANEL_SNAPSHOT_FORMAT:
        rep4 = panel_snap.get("rep4")
        cue_counts = panel_snap.get("cue_counts")
        if not isinstance(rep4, dict) or not _is_finite_non_negative_number(rep4.get("mean")):
            raise MilestoneComparatorError("invalid-panel-snapshot", f"{label} panel_snapshot missing finite rep4.mean")
        mean_rep4 = float(rep4["mean"])
        mean_rep8: Optional[float] = None
        if panel_snap.get("mean_rep8") is not None:
            if not _is_finite_non_negative_number(panel_snap.get("mean_rep8")):
                raise MilestoneComparatorError("invalid-panel-snapshot", f"{label} panel_snapshot 'mean_rep8' invalid")
            mean_rep8 = float(panel_snap["mean_rep8"])
        flagged_count: Optional[int] = None
        if isinstance(cue_counts, dict):
            flagged_count = sum(int(v) for v in cue_counts.values() if type(v) is int and v >= 0)
        return {
            "mean_rep4": mean_rep4,
            "mean_rep8": mean_rep8,
            "flagged_count": flagged_count,
            "source": PANEL_SNAPSHOT_FORMAT,
        }

    panel = raw.get("panel")
    if panel is None:
        return None
    if not isinstance(panel, dict):
        raise MilestoneComparatorError("invalid-panel", f"{label} 'panel' must be a dict when provided")
    mean_rep4_raw = panel.get("mean_rep4")
    if not _is_finite_non_negative_number(mean_rep4_raw):
        raise MilestoneComparatorError("invalid-panel", f"{label} 'panel.mean_rep4' must be a finite non-negative number")
    mean_rep8_raw = panel.get("mean_rep8")
    mean_rep8: Optional[float] = None
    if mean_rep8_raw is not None:
        if not _is_finite_non_negative_number(mean_rep8_raw):
            raise MilestoneComparatorError("invalid-panel", f"{label} 'panel.mean_rep8' must be a finite non-negative number")
        mean_rep8 = float(mean_rep8_raw)
    flagged_count_raw = panel.get("flagged_count")
    if flagged_count_raw is not None and not _is_strict_int_ge_zero(flagged_count_raw):
        raise MilestoneComparatorError("invalid-panel", f"{label} 'panel.flagged_count' must be a non-negative int")
    return {
        "mean_rep4": float(mean_rep4_raw),
        "mean_rep8": mean_rep8,
        "flagged_count": int(flagged_count_raw) if flagged_count_raw is not None else None,
        "source": "inline",
    }


def load_receipt(raw: Any, *, label: str = "receipt") -> Dict[str, Any]:
    """Validate and normalize a single dual-domain validation milestone receipt."""
    if not isinstance(raw, dict):
        raise MilestoneComparatorError("invalid-receipt", f"{label} must be a JSON object")

    receipt = raw.get("receipt")
    receipt_dict = receipt if isinstance(receipt, dict) else {}

    step = raw.get("step")
    if step is None and "updates" in receipt_dict:
        step = receipt_dict.get("updates")
    if not _is_strict_int_ge_zero(step):
        raise MilestoneComparatorError("invalid-step", f"{label} 'step' must be a strict int >= 0")

    run_id = raw.get("run_id")
    if run_id is None and isinstance(receipt_dict.get("run_id"), str):
        run_id = receipt_dict.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        raise MilestoneComparatorError("invalid-run-id", f"{label} 'run_id' must be a non-empty string")

    ckpt_sha = raw.get("checkpoint_sha256")
    if ckpt_sha is None and "sha256" in receipt_dict:
        ckpt_sha = receipt_dict.get("sha256")
    if ckpt_sha is not None and not _is_hex64(ckpt_sha):
        raise MilestoneComparatorError("invalid-checkpoint-sha", f"{label} 'checkpoint_sha256' must be lowercase 64-hex")

    splits = raw.get("splits")
    if not isinstance(splits, dict):
        raise MilestoneComparatorError("invalid-splits", f"{label} missing 'splits' dict")

    old_split = _parse_split(splits.get("old"), label, "old")
    new_split = _parse_split(splits.get("new"), label, "new")
    runtime = _extract_runtime_provenance(raw, label)
    panel = _parse_panel_metrics(raw, label)

    normalized: Dict[str, Any] = {
        "step": int(step),
        "run_id": run_id.strip(),
        "checkpoint_sha256": ckpt_sha,
        "splits": {"old": old_split, "new": new_split},
        "runtime": runtime,
    }
    if panel is not None:
        normalized["panel"] = panel
    return normalized


def load_receipt_file(path: Path, *, label: str = "receipt") -> Dict[str, Any]:
    """Load and validate a receipt JSON file from disk."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise MilestoneComparatorError("invalid-json", f"failed to read {label} from {path}: {exc}") from exc
    return load_receipt(data, label=label)


def _rel_pct(baseline: float, current: float) -> float:
    return ((current - baseline) / baseline) * 100.0


def _diff_runtime(
    parent_rt: Dict[str, Optional[str]],
    target_rt: Dict[str, Optional[str]],
) -> List[Dict[str, Optional[str]]]:
    diffs: List[Dict[str, Optional[str]]] = []
    for key in RUNTIME_PROVENANCE_KEYS:
        p_val = parent_rt.get(key)
        t_val = target_rt.get(key)
        if p_val != t_val:
            diffs.append({"field": key, "parent": p_val, "target": t_val})
    return diffs


def compare_milestones(
    milestones: Sequence[Dict[str, Any]],
    *,
    parent: Optional[Dict[str, Any]] = None,
    divergence_threshold_pct: float = DEFAULT_DIVERGENCE_THRESHOLD_PCT,
) -> Dict[str, Any]:
    """Compare chronologically sorted target milestones against an optional parent receipt."""
    if isinstance(milestones, (str, bytes)) or not isinstance(milestones, Sequence):
        raise MilestoneComparatorError("invalid-milestones", "milestones must be a sequence of receipts")
    if len(milestones) == 0:
        raise MilestoneComparatorError("insufficient-milestones", "at least 1 milestone receipt is required")
    if not _is_finite_non_negative_number(divergence_threshold_pct):
        raise MilestoneComparatorError("invalid-threshold", "divergence_threshold_pct must be a finite non-negative number")

    normalized = [load_receipt(m, label=f"milestones[{i}]") for i, m in enumerate(milestones)]
    seen_steps = set()
    for pt in normalized:
        step_val = pt["step"]
        if step_val in seen_steps:
            raise MilestoneComparatorError("duplicate-step", f"duplicate milestone step: {step_val}")
        seen_steps.add(step_val)
    points = sorted(normalized, key=lambda p: (p["step"], p["run_id"]))

    parent_norm = load_receipt(parent, label="parent") if parent is not None else None
    threshold = float(divergence_threshold_pct)

    alerts: List[Dict[str, Any]] = []
    runtime_differences: List[Dict[str, Any]] = []
    cross_runtime_reference = False

    if parent_norm is not None:
        parent_rt = parent_norm["runtime"]
        for pt in points:
            diffs = _diff_runtime(parent_rt, pt["runtime"])
            if diffs:
                cross_runtime_reference = True
                runtime_differences.append({"step": pt["step"], "run_id": pt["run_id"], "differences": diffs})

        parent_old_sha = parent_norm["splits"]["old"].get("sha256")
        parent_new_sha = parent_norm["splits"]["new"].get("sha256")
        for pt in points:
            old_sha = pt["splits"]["old"].get("sha256")
            new_sha = pt["splits"]["new"].get("sha256")
            if (parent_old_sha and old_sha and parent_old_sha != old_sha) or (
                parent_new_sha and new_sha and parent_new_sha != new_sha
            ):
                alerts.append(
                    {
                        "code": "split-sha-mismatch",
                        "scope": "parent",
                        "step": pt["step"],
                        "old_sha": [parent_old_sha, old_sha],
                        "new_sha": [parent_new_sha, new_sha],
                    }
                )

    first = points[0]
    first_old = first["splits"]["old"]
    first_new = first["splits"]["new"]

    deltas: List[Dict[str, Any]] = []
    for pt in points:
        old = pt["splits"]["old"]
        new = pt["splits"]["new"]

        if (first_old.get("sha256") and old.get("sha256") and first_old["sha256"] != old["sha256"]) or (
            first_new.get("sha256") and new.get("sha256") and first_new["sha256"] != new["sha256"]
        ):
            alerts.append(
                {
                    "code": "split-sha-mismatch",
                    "scope": "first-milestone",
                    "step": pt["step"],
                    "old_sha": [first_old.get("sha256"), old.get("sha256")],
                    "new_sha": [first_new.get("sha256"), new.get("sha256")],
                }
            )

        old_ppl_pct = _rel_pct(first_old["ppl"], old["ppl"])
        new_ppl_pct = _rel_pct(first_new["ppl"], new["ppl"])
        divergence_pct = abs(new_ppl_pct - old_ppl_pct)
        if divergence_pct > threshold:
            alerts.append(
                {
                    "code": "domain-divergence",
                    "step": pt["step"],
                    "divergence_pct": divergence_pct,
                    "threshold_pct": threshold,
                }
            )

        row: Dict[str, Any] = {
            "step": pt["step"],
            "run_id": pt["run_id"],
            "vs_first": {
                "old_ppl_delta": old["ppl"] - first_old["ppl"],
                "new_ppl_delta": new["ppl"] - first_new["ppl"],
                "old_ppl_pct": old_ppl_pct,
                "new_ppl_pct": new_ppl_pct,
                "old_nll_delta": old["nll"] - first_old["nll"],
                "new_nll_delta": new["nll"] - first_new["nll"],
                "domain_divergence_pct": divergence_pct,
            },
        }

        if parent_norm is not None:
            p_old = parent_norm["splits"]["old"]
            p_new = parent_norm["splits"]["new"]
            beats_old = old["ppl"] < p_old["ppl"]
            beats_new = new["ppl"] < p_new["ppl"]
            row["vs_parent"] = {
                "old_ppl_delta": old["ppl"] - p_old["ppl"],
                "new_ppl_delta": new["ppl"] - p_new["ppl"],
                "old_ppl_pct": _rel_pct(p_old["ppl"], old["ppl"]),
                "new_ppl_pct": _rel_pct(p_new["ppl"], new["ppl"]),
                "old_nll_delta": old["nll"] - p_old["nll"],
                "new_nll_delta": new["nll"] - p_new["nll"],
                "beats_parent_old": beats_old,
                "beats_parent_new": beats_new,
                "beats_parent_both": beats_old and beats_new,
            }

        deltas.append(row)

    best_old = min(points, key=lambda p: (p["splits"]["old"]["ppl"], p["step"]))
    best_new = min(points, key=lambda p: (p["splits"]["new"]["ppl"], p["step"]))

    step_span = points[-1]["step"] - points[0]["step"]
    if step_span > 0:
        old_slope_overall = ((points[-1]["splits"]["old"]["ppl"] - first_old["ppl"]) / step_span) * 1000.0
        new_slope_overall = ((points[-1]["splits"]["new"]["ppl"] - first_new["ppl"]) / step_span) * 1000.0
    else:
        old_slope_overall = 0.0
        new_slope_overall = 0.0

    if len(points) >= 2 and (points[-1]["step"] - points[-2]["step"]) > 0:
        last_span = points[-1]["step"] - points[-2]["step"]
        old_slope_last = ((points[-1]["splits"]["old"]["ppl"] - points[-2]["splits"]["old"]["ppl"]) / last_span) * 1000.0
        new_slope_last = ((points[-1]["splits"]["new"]["ppl"] - points[-2]["splits"]["new"]["ppl"]) / last_span) * 1000.0
    else:
        old_slope_last = 0.0
        new_slope_last = 0.0

    advisory_note = (
        "Cross-runtime reference detected: parent and target receipts differ in runtime provenance "
        "(e.g., cuDNN/CUDA/Torch/device); treat baseline deltas as advisory, not exact same-runtime equivalence."
        if cross_runtime_reference
        else None
    )

    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "quality_passed": False,
        "milestone_count": len(points),
        "steps": [p["step"] for p in points],
        "run_ids": [p["run_id"] for p in points],
        "parent_step": parent_norm["step"] if parent_norm is not None else None,
        "parent_run_id": parent_norm["run_id"] if parent_norm is not None else None,
        "divergence_threshold_pct": threshold,
        "cross_runtime_reference": cross_runtime_reference,
        "runtime_differences": runtime_differences,
        "advisory_note": advisory_note,
        "best_old_ppl": {"step": best_old["step"], "run_id": best_old["run_id"], "ppl": best_old["splits"]["old"]["ppl"]},
        "best_new_ppl": {"step": best_new["step"], "run_id": best_new["run_id"], "ppl": best_new["splits"]["new"]["ppl"]},
        "slopes_per_1k_steps": {
            "overall": {"old_ppl_per_1k_steps": old_slope_overall, "new_ppl_per_1k_steps": new_slope_overall},
            "last_interval": {"old_ppl_per_1k_steps": old_slope_last, "new_ppl_per_1k_steps": new_slope_last},
        },
        "deltas": deltas,
        "alerts": alerts,
        "alert_detected": bool(alerts),
        "milestones": points,
    }
    report["comparison_sha256"] = _compute_digest(report, "comparison_sha256")
    return report


def render_comparison_markdown(report: Dict[str, Any]) -> str:
    """Render a deterministic Markdown summary table for a milestone comparison report."""
    if not isinstance(report, dict) or report.get("schema_version") != SCHEMA_VERSION:
        raise MilestoneComparatorError("invalid-report", f"report must be a {SCHEMA_VERSION} dict")
    deltas = report.get("deltas")
    if not isinstance(deltas, list) or not deltas:
        raise MilestoneComparatorError("invalid-report", "report missing deltas list")

    lines = [
        "# Milestone Comparison Report",
        "",
        f"- Schema: `{SCHEMA_VERSION}`",
        f"- Quality passed: `{report.get('quality_passed')}`",
        f"- Cross-runtime reference: `{report.get('cross_runtime_reference')}`",
        f"- Alerts: `{len(report.get('alerts', []))}`",
    ]
    if report.get("advisory_note"):
        lines.append(f"- Advisory: {report['advisory_note']}")
    lines.extend(
        [
            "",
            "| Step | Run ID | Old PPL Δ (1st) | New PPL Δ (1st) | Divergence % | Beats Parent Both |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in deltas:
        vf = row["vs_first"]
        vp = row.get("vs_parent")
        beats_str = str(vp["beats_parent_both"]) if isinstance(vp, dict) else "-"
        lines.append(
            f"| {row['step']} | {row['run_id']} | {vf['old_ppl_delta']:+.4f} | "
            f"{vf['new_ppl_delta']:+.4f} | {vf['domain_divergence_pct']:.4f} | {beats_str} |"
        )
    return "\n".join(lines) + "\n"


def _write_exclusive(out_path: Path, content: str) -> None:
    if out_path.exists():
        raise MilestoneComparatorError("output-exists", f"refusing to overwrite existing file: {out_path}")
    parent = out_path.parent
    if not parent.exists() or not parent.is_dir():
        raise MilestoneComparatorError("output-error", f"output directory does not exist: {parent}")
    payload = content.encode("utf-8")
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(dir=str(parent), prefix=".milestone-cmp-", delete=False) as fh:
            tmp_path = Path(fh.name)
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.link(str(tmp_path), str(out_path))
    except FileExistsError as exc:
        raise MilestoneComparatorError("output-exists", f"refusing to overwrite existing file: {out_path}") from exc
    except OSError as exc:
        raise MilestoneComparatorError("output-error", f"failed to create output file {out_path}: {exc}") from exc
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare cross-stage dual-domain milestones against an optional parent receipt.",
        allow_abbrev=False,
    )
    parser.add_argument("--milestones", nargs="+", type=Path, default=None, help="Receipt JSON files.")
    parser.add_argument("--milestones-dir", type=Path, default=None, help="Directory containing *.json receipts.")
    parser.add_argument("--parent", type=Path, default=None, help="Optional parent baseline receipt JSON.")
    parser.add_argument(
        "--divergence-threshold-pct",
        type=float,
        default=DEFAULT_DIVERGENCE_THRESHOLD_PCT,
        help=f"Domain divergence threshold in pct (default: {DEFAULT_DIVERGENCE_THRESHOLD_PCT}).",
    )
    parser.add_argument("--output", type=Path, default=None, help="Exclusive atomic JSON output path.")
    parser.add_argument("--markdown", type=Path, default=None, help="Exclusive atomic Markdown output path.")
    parser.add_argument("--fail-on-alert", action="store_true", help="Exit 1 when any alert is raised.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code != 0 else 0

    try:
        paths: List[Path] = list(args.milestones or [])
        if args.milestones_dir is not None:
            m_dir = Path(args.milestones_dir)
            if not m_dir.exists() or not m_dir.is_dir():
                raise MilestoneComparatorError("invalid-dir", f"milestones directory does not exist: {m_dir}")
            paths.extend(sorted(p for p in m_dir.iterdir() if p.is_file() and p.suffix == ".json"))
        if not paths:
            raise MilestoneComparatorError("insufficient-milestones", "provide --milestones or --milestones-dir")

        loaded = [load_receipt_file(p, label=f"milestones[{i}]") for i, p in enumerate(paths)]
        parent_receipt = load_receipt_file(args.parent, label="parent") if args.parent is not None else None
        report = compare_milestones(
            loaded,
            parent=parent_receipt,
            divergence_threshold_pct=args.divergence_threshold_pct,
        )
        rendered_json = json.dumps(report, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
        rendered_md = render_comparison_markdown(report)

        if args.output is not None:
            _write_exclusive(args.output, rendered_json)
        if args.markdown is not None:
            _write_exclusive(args.markdown, rendered_md)

        sys.stdout.write(rendered_json)
        if args.fail_on_alert and report["alert_detected"]:
            return 1
        return 0
    except MilestoneComparatorError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())
