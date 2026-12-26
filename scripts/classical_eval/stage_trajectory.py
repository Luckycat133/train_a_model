"""Dual-domain validation and panel stage trajectory comparator.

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

TRAJECTORY_FORMAT = "classical-stage-trajectory-v1"
PANEL_SNAPSHOT_FORMAT = "classical-panel-snapshot-v1"

DEFAULT_MAX_OLD_PPL_REL_PCT = 0.5
DEFAULT_MAX_NEW_PPL_REL_PCT = 1.0
DEFAULT_MAX_REP4_ABS_INCREASE = 0.01

_HEX64 = re.compile(r"[0-9a-f]{64}\Z")


class StageTrajectoryError(ValueError):
    """Structured error raised during stage trajectory validation or CLI execution."""

    def __init__(self, code: str, message: str, *, details: Optional[Dict[str, Any]] = None) -> None:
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
        raise StageTrajectoryError("invalid-split", f"{label} missing '{split_name}' split object")
    nll = raw.get("nll")
    ppl = raw.get("ppl")
    targets = raw.get("targets")
    if not _is_finite_positive_number(nll):
        raise StageTrajectoryError("invalid-nll", f"{label} '{split_name}.nll' must be a finite positive number")
    if not _is_finite_positive_number(ppl):
        raise StageTrajectoryError("invalid-ppl", f"{label} '{split_name}.ppl' must be a finite positive number")
    if type(targets) is not int or targets <= 0:
        raise StageTrajectoryError("invalid-targets", f"{label} '{split_name}.targets' must be a positive int")
    return {
        "nll": float(nll),
        "ppl": float(ppl),
        "targets": int(targets),
    }


def _parse_panel_metrics(raw: Dict[str, Any], label: str) -> Optional[Dict[str, Any]]:
    panel_snap = raw.get("panel_snapshot")
    if isinstance(panel_snap, dict) and panel_snap.get("format") == PANEL_SNAPSHOT_FORMAT:
        rep4 = panel_snap.get("rep4")
        cue_counts = panel_snap.get("cue_counts")
        if not isinstance(rep4, dict) or not _is_finite_non_negative_number(rep4.get("mean")):
            raise StageTrajectoryError("invalid-panel-snapshot", f"{label} panel_snapshot missing finite rep4.mean")
        mean_rep4 = float(rep4["mean"])
        mean_rep8: Optional[float] = None
        if "mean_rep8" in panel_snap and panel_snap.get("mean_rep8") is not None:
            if not _is_finite_non_negative_number(panel_snap.get("mean_rep8")):
                raise StageTrajectoryError(
                    "invalid-panel-snapshot",
                    f"{label} panel_snapshot 'mean_rep8' must be a finite non-negative number",
                )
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
        raise StageTrajectoryError("invalid-panel", f"{label} 'panel' must be a dict when provided")

    mean_rep4_raw = panel.get("mean_rep4")
    if not _is_finite_non_negative_number(mean_rep4_raw):
        raise StageTrajectoryError("invalid-panel", f"{label} 'panel.mean_rep4' must be a finite non-negative number")

    mean_rep8: Optional[float] = None
    if "mean_rep8" in panel and panel.get("mean_rep8") is not None:
        if not _is_finite_non_negative_number(panel.get("mean_rep8")):
            raise StageTrajectoryError("invalid-panel", f"{label} 'panel.mean_rep8' must be a finite non-negative number")
        mean_rep8 = float(panel["mean_rep8"])

    flagged_count: Optional[int] = None
    if "flagged_count" in panel and panel.get("flagged_count") is not None:
        fc = panel.get("flagged_count")
        if not _is_strict_int_ge_zero(fc):
            raise StageTrajectoryError("invalid-panel", f"{label} 'panel.flagged_count' must be a non-negative int")
        flagged_count = int(fc)

    return {
        "mean_rep4": float(mean_rep4_raw),
        "mean_rep8": mean_rep8,
        "flagged_count": flagged_count,
        "source": "inline",
    }


def normalize_milestone(milestone: Any, index: int = 0) -> Dict[str, Any]:
    """Validate and normalize a single milestone snapshot."""
    label = f"milestones[{index}]"
    if not isinstance(milestone, dict):
        raise StageTrajectoryError("invalid-milestone", f"{label} must be a JSON object")

    receipt = milestone.get("receipt")
    receipt_dict = receipt if isinstance(receipt, dict) else {}

    step = milestone.get("step")
    if step is None and "updates" in receipt_dict:
        step = receipt_dict.get("updates")
    if not _is_strict_int_ge_zero(step):
        raise StageTrajectoryError("invalid-step", f"{label} 'step' must be a strict int >= 0")

    run_id = milestone.get("run_id")
    if run_id is None and isinstance(receipt_dict.get("run_id"), str):
        run_id = receipt_dict.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        raise StageTrajectoryError("invalid-run-id", f"{label} 'run_id' must be a non-empty string")

    ckpt_sha = milestone.get("checkpoint_sha256")
    if ckpt_sha is None and "sha256" in receipt_dict:
        ckpt_sha = receipt_dict.get("sha256")
    if ckpt_sha is not None and not _is_hex64(ckpt_sha):
        raise StageTrajectoryError("invalid-checkpoint-sha", f"{label} 'checkpoint_sha256' must be lowercase 64-hex")

    splits = milestone.get("splits")
    if not isinstance(splits, dict):
        raise StageTrajectoryError("invalid-splits", f"{label} missing 'splits' dict")

    old_split = _parse_split(splits.get("old"), label, "old")
    new_split = _parse_split(splits.get("new"), label, "new")
    panel = _parse_panel_metrics(milestone, label)

    normalized: Dict[str, Any] = {
        "step": int(step),
        "run_id": run_id.strip(),
        "checkpoint_sha256": ckpt_sha,
        "splits": {
            "old": old_split,
            "new": new_split,
        },
    }
    if panel is not None:
        normalized["panel"] = panel
    return normalized


def _rel_pct(baseline: float, current: float) -> float:
    return ((current - baseline) / baseline) * 100.0


def compare_stage_trajectory(
    milestones: Sequence[Dict[str, Any]],
    *,
    max_old_ppl_rel_pct: float = DEFAULT_MAX_OLD_PPL_REL_PCT,
    max_new_ppl_rel_pct: float = DEFAULT_MAX_NEW_PPL_REL_PCT,
    max_rep4_abs_increase: float = DEFAULT_MAX_REP4_ABS_INCREASE,
) -> Dict[str, Any]:
    """Compare dual-domain validation and panel metrics across >= 2 milestones."""
    if isinstance(milestones, (str, bytes)) or not isinstance(milestones, Sequence):
        raise StageTrajectoryError("invalid-milestones", "milestones must be a sequence of milestone dicts")
    if len(milestones) < 2:
        raise StageTrajectoryError("insufficient-milestones", "at least 2 milestones are required")

    for threshold_name, val in (
        ("max_old_ppl_rel_pct", max_old_ppl_rel_pct),
        ("max_new_ppl_rel_pct", max_new_ppl_rel_pct),
        ("max_rep4_abs_increase", max_rep4_abs_increase),
    ):
        if not _is_finite_non_negative_number(val):
            raise StageTrajectoryError("invalid-threshold", f"{threshold_name} must be a finite non-negative number")

    points = [normalize_milestone(m, i) for i, m in enumerate(milestones)]

    for i in range(1, len(points)):
        prev_step = points[i - 1]["step"]
        cur_step = points[i]["step"]
        if cur_step <= prev_step:
            raise StageTrajectoryError(
                "non-monotonic-step",
                f"steps must be strictly increasing: milestones[{i - 1}]={prev_step}, milestones[{i}]={cur_step}",
            )

    alerts: List[Dict[str, Any]] = []
    transitions: List[Dict[str, Any]] = []

    for i in range(1, len(points)):
        prev = points[i - 1]
        cur = points[i]

        prev_old = prev["splits"]["old"]
        cur_old = cur["splits"]["old"]
        prev_new = prev["splits"]["new"]
        cur_new = cur["splits"]["new"]

        old_ppl_delta = cur_old["ppl"] - prev_old["ppl"]
        old_ppl_rel_pct = _rel_pct(prev_old["ppl"], cur_old["ppl"])
        new_ppl_delta = cur_new["ppl"] - prev_new["ppl"]
        new_ppl_rel_pct = _rel_pct(prev_new["ppl"], cur_new["ppl"])
        old_nll_delta = cur_old["nll"] - prev_old["nll"]
        new_nll_delta = cur_new["nll"] - prev_new["nll"]

        entry: Dict[str, Any] = {
            "from_step": prev["step"],
            "to_step": cur["step"],
            "from_run_id": prev["run_id"],
            "to_run_id": cur["run_id"],
            "old_ppl_delta": old_ppl_delta,
            "old_ppl_rel_pct": old_ppl_rel_pct,
            "new_ppl_delta": new_ppl_delta,
            "new_ppl_rel_pct": new_ppl_rel_pct,
            "old_nll_delta": old_nll_delta,
            "new_nll_delta": new_nll_delta,
        }

        if prev_old["targets"] != cur_old["targets"] or prev_new["targets"] != cur_new["targets"]:
            alerts.append(
                {
                    "code": "split-targets-changed",
                    "from_step": prev["step"],
                    "to_step": cur["step"],
                    "old_targets": [prev_old["targets"], cur_old["targets"]],
                    "new_targets": [prev_new["targets"], cur_new["targets"]],
                }
            )

        if old_ppl_rel_pct > float(max_old_ppl_rel_pct):
            alerts.append(
                {
                    "code": "old-ppl-regression",
                    "from_step": prev["step"],
                    "to_step": cur["step"],
                    "rel_pct": old_ppl_rel_pct,
                    "threshold_pct": float(max_old_ppl_rel_pct),
                }
            )

        if new_ppl_rel_pct > float(max_new_ppl_rel_pct):
            alerts.append(
                {
                    "code": "new-ppl-regression",
                    "from_step": prev["step"],
                    "to_step": cur["step"],
                    "rel_pct": new_ppl_rel_pct,
                    "threshold_pct": float(max_new_ppl_rel_pct),
                }
            )

        prev_panel = prev.get("panel")
        cur_panel = cur.get("panel")
        if prev_panel is not None and cur_panel is not None:
            rep4_delta = cur_panel["mean_rep4"] - prev_panel["mean_rep4"]
            rep4_rel_pct = (
                _rel_pct(prev_panel["mean_rep4"], cur_panel["mean_rep4"])
                if prev_panel["mean_rep4"] > 0.0
                else None
            )
            flagged_delta: Optional[int] = None
            if prev_panel.get("flagged_count") is not None and cur_panel.get("flagged_count") is not None:
                flagged_delta = int(cur_panel["flagged_count"]) - int(prev_panel["flagged_count"])
            entry["rep4_delta"] = rep4_delta
            entry["rep4_rel_pct"] = rep4_rel_pct
            entry["flagged_delta"] = flagged_delta

            if rep4_delta > float(max_rep4_abs_increase):
                alerts.append(
                    {
                        "code": "rep4-regression",
                        "from_step": prev["step"],
                        "to_step": cur["step"],
                        "abs_delta": rep4_delta,
                        "threshold_abs": float(max_rep4_abs_increase),
                    }
                )

        transitions.append(entry)

    first = points[0]
    last = points[-1]
    cumulative = {
        "from_step": first["step"],
        "to_step": last["step"],
        "old_ppl_delta": last["splits"]["old"]["ppl"] - first["splits"]["old"]["ppl"],
        "old_ppl_rel_pct": _rel_pct(first["splits"]["old"]["ppl"], last["splits"]["old"]["ppl"]),
        "new_ppl_delta": last["splits"]["new"]["ppl"] - first["splits"]["new"]["ppl"],
        "new_ppl_rel_pct": _rel_pct(first["splits"]["new"]["ppl"], last["splits"]["new"]["ppl"]),
        "old_nll_delta": last["splits"]["old"]["nll"] - first["splits"]["old"]["nll"],
        "new_nll_delta": last["splits"]["new"]["nll"] - first["splits"]["new"]["nll"],
    }
    if first.get("panel") is not None and last.get("panel") is not None:
        cumulative["rep4_delta"] = last["panel"]["mean_rep4"] - first["panel"]["mean_rep4"]

    if len(points) >= 3:
        cum_old_rel = float(cumulative["old_ppl_rel_pct"])
        cum_new_rel = float(cumulative["new_ppl_rel_pct"])
        if cum_old_rel > float(max_old_ppl_rel_pct):
            alerts.append(
                {
                    "code": "cumulative-old-ppl-regression",
                    "from_step": first["step"],
                    "to_step": last["step"],
                    "rel_pct": cum_old_rel,
                    "threshold_pct": float(max_old_ppl_rel_pct),
                }
            )
        if cum_new_rel > float(max_new_ppl_rel_pct):
            alerts.append(
                {
                    "code": "cumulative-new-ppl-regression",
                    "from_step": first["step"],
                    "to_step": last["step"],
                    "rel_pct": cum_new_rel,
                    "threshold_pct": float(max_new_ppl_rel_pct),
                }
            )
        if "rep4_delta" in cumulative and float(cumulative["rep4_delta"]) > float(max_rep4_abs_increase):
            alerts.append(
                {
                    "code": "cumulative-rep4-regression",
                    "from_step": first["step"],
                    "to_step": last["step"],
                    "abs_delta": float(cumulative["rep4_delta"]),
                    "threshold_abs": float(max_rep4_abs_increase),
                }
            )

    best_old_point = min(points, key=lambda p: (p["splits"]["old"]["ppl"], p["step"]))
    best_new_point = min(points, key=lambda p: (p["splits"]["new"]["ppl"], p["step"]))
    panel_points = [p for p in points if p.get("panel") is not None]
    lowest_rep4_step: Optional[int] = None
    if panel_points:
        lowest_rep4_step = min(panel_points, key=lambda p: (p["panel"]["mean_rep4"], p["step"]))["step"]

    report: Dict[str, Any] = {
        "format": TRAJECTORY_FORMAT,
        "quality_passed": False,
        "milestone_count": len(points),
        "steps": [p["step"] for p in points],
        "run_ids": [p["run_id"] for p in points],
        "thresholds": {
            "max_old_ppl_rel_pct": float(max_old_ppl_rel_pct),
            "max_new_ppl_rel_pct": float(max_new_ppl_rel_pct),
            "max_rep4_abs_increase": float(max_rep4_abs_increase),
        },
        "best_old_ppl_step": best_old_point["step"],
        "best_new_ppl_step": best_new_point["step"],
        "lowest_rep4_step": lowest_rep4_step,
        "cumulative": cumulative,
        "transitions": transitions,
        "alerts": alerts,
        "regression_detected": bool(alerts),
        "milestones": points,
    }
    report["trajectory_sha256"] = _compute_digest(report, "trajectory_sha256")
    return report


def render_trajectory_markdown(report: Dict[str, Any]) -> str:
    """Render a deterministic Markdown summary table for a stage trajectory report."""
    if not isinstance(report, dict) or report.get("format") != TRAJECTORY_FORMAT:
        raise StageTrajectoryError("invalid-report", "report must be a classical-stage-trajectory-v1 dict")

    milestones = report.get("milestones")
    if not isinstance(milestones, list) or not milestones:
        raise StageTrajectoryError("invalid-report", "report missing milestones list")

    lines = [
        "# Stage Trajectory Report",
        "",
        f"- Format: `{TRAJECTORY_FORMAT}`",
        f"- Quality passed: `{report.get('quality_passed')}`",
        f"- Milestones: `{report.get('milestone_count')}`",
        f"- Best old PPL step: `{report.get('best_old_ppl_step')}`",
        f"- Best new PPL step: `{report.get('best_new_ppl_step')}`",
        f"- Lowest rep4 step: `{report.get('lowest_rep4_step')}`",
        f"- Alerts: `{len(report.get('alerts', []))}`",
        "",
        "| Step | Run ID | Old PPL | Old Targets | New PPL | New Targets | Rep4 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for m in milestones:
        old = m["splits"]["old"]
        new = m["splits"]["new"]
        panel = m.get("panel")
        rep4_str = f"{panel['mean_rep4']:.4f}" if isinstance(panel, dict) else "-"
        lines.append(
            f"| {m['step']} | {m['run_id']} | {old['ppl']:.4f} | {old['targets']} "
            f"| {new['ppl']:.4f} | {new['targets']} | {rep4_str} |"
        )
    return "\n".join(lines) + "\n"


def verify_stage_trajectory(report: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Verify tamper-evident digest and quality_passed invariant on a report."""
    errors: List[str] = []
    if not isinstance(report, dict):
        return False, ["report must be a JSON object"]
    if report.get("format") != TRAJECTORY_FORMAT:
        errors.append(f"unexpected format: {report.get('format')!r}")
    if report.get("quality_passed") is not False:
        errors.append("quality_passed must be False")
    milestones = report.get("milestones")
    milestone_count = report.get("milestone_count")
    if not isinstance(milestones, list):
        errors.append("milestones must be a list")
    elif type(milestone_count) is not int or milestone_count != len(milestones):
        errors.append("milestone_count does not match milestones length")

    alerts = report.get("alerts")
    regression_detected = report.get("regression_detected")
    if not isinstance(alerts, list):
        errors.append("alerts must be a list")
    elif type(regression_detected) is not bool or regression_detected != bool(alerts):
        errors.append("regression_detected does not match bool(alerts)")

    digest = report.get("trajectory_sha256")
    if not _is_hex64(digest):
        errors.append("trajectory_sha256 must be lowercase 64-hex")
    else:
        expected = _compute_digest(report, "trajectory_sha256")
        if digest != expected:
            errors.append("trajectory_sha256 mismatch")
    return len(errors) == 0, errors


def _load_json_object(path: Path, label: str) -> Dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise StageTrajectoryError("invalid-json", f"failed to read {label} from {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise StageTrajectoryError("invalid-json", f"{label} at {path} must be a JSON object")
    return data


def _write_exclusive(out_path: Path, content: str) -> None:
    if out_path.exists():
        raise StageTrajectoryError("output-exists", f"refusing to overwrite existing file: {out_path}")
    parent = out_path.parent
    if not parent.exists() or not parent.is_dir():
        raise StageTrajectoryError("output-error", f"output directory does not exist: {parent}")
    payload = content.encode("utf-8")
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(dir=str(parent), prefix=".stage-traj-", delete=False) as fh:
            tmp_path = Path(fh.name)
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.link(str(tmp_path), str(out_path))
    except FileExistsError as exc:
        raise StageTrajectoryError("output-exists", f"refusing to overwrite existing file: {out_path}") from exc
    except OSError as exc:
        raise StageTrajectoryError("output-error", f"failed to create output file {out_path}: {exc}") from exc
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare dual-domain validation and panel stage trajectories.",
        allow_abbrev=False,
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--compare-trajectory",
        action="store_true",
        help="Compare milestone snapshots provided via --milestones.",
    )
    mode_group.add_argument(
        "--verify",
        type=Path,
        default=None,
        help="Verify tamper-evident digest and invariants of a trajectory report JSON.",
    )
    parser.add_argument(
        "--milestones",
        nargs="+",
        type=Path,
        default=None,
        help="Ordered milestone JSON files (at least 2).",
    )
    parser.add_argument(
        "--max-old-ppl-rel-pct",
        type=float,
        default=DEFAULT_MAX_OLD_PPL_REL_PCT,
        help=f"Max allowed relative %% increase for old PPL (default: {DEFAULT_MAX_OLD_PPL_REL_PCT}).",
    )
    parser.add_argument(
        "--max-new-ppl-rel-pct",
        type=float,
        default=DEFAULT_MAX_NEW_PPL_REL_PCT,
        help=f"Max allowed relative %% increase for new PPL (default: {DEFAULT_MAX_NEW_PPL_REL_PCT}).",
    )
    parser.add_argument(
        "--max-rep4-abs-increase",
        type=float,
        default=DEFAULT_MAX_REP4_ABS_INCREASE,
        help=f"Max allowed absolute increase for panel rep4 mean (default: {DEFAULT_MAX_REP4_ABS_INCREASE}).",
    )
    parser.add_argument("--json-out", type=Path, default=None, help="Exclusive atomic JSON output path.")
    parser.add_argument("--md-out", type=Path, default=None, help="Exclusive atomic Markdown output path.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code != 0 else 0

    try:
        if args.verify is not None:
            report = _load_json_object(args.verify, "trajectory_report")
            ok, errors = verify_stage_trajectory(report)
            out_obj = {"valid": ok, "errors": errors, "trajectory_sha256": report.get("trajectory_sha256")}
            sys.stdout.write(json.dumps(out_obj, sort_keys=True, ensure_ascii=False, indent=2) + "\n")
            return 0 if ok else 1

        if not args.milestones or len(args.milestones) < 2:
            raise StageTrajectoryError("insufficient-milestones", "--compare-trajectory requires at least 2 --milestones")

        loaded = [_load_json_object(p, f"milestone[{i}]") for i, p in enumerate(args.milestones)]
        report = compare_stage_trajectory(
            loaded,
            max_old_ppl_rel_pct=args.max_old_ppl_rel_pct,
            max_new_ppl_rel_pct=args.max_new_ppl_rel_pct,
            max_rep4_abs_increase=args.max_rep4_abs_increase,
        )
        rendered_json = json.dumps(report, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
        rendered_md = render_trajectory_markdown(report)

        if args.json_out is not None:
            _write_exclusive(args.json_out, rendered_json)
        if args.md_out is not None:
            _write_exclusive(args.md_out, rendered_md)

        sys.stdout.write(rendered_json)
        return 1 if report["regression_detected"] else 0
    except StageTrajectoryError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())
