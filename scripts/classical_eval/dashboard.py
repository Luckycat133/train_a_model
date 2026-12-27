"""Zero-dependency, pure-stdlib interactive HTML training & evaluation dashboard.

Builds a deterministic summary model from cross-stage dual-domain milestone
comparisons (and optional quota ledger / ablation summaries) and renders a
self-contained HTML5 report with inline SVG charts, dark/light color-scheme
support, and strict HTML escaping.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from scripts.classical_eval.milestone_comparator import (
    MilestoneComparatorError,
    compare_milestones,
    load_receipt_file,
)

SCHEMA_VERSION = "classical-dashboard-v1"

_DARK_PALETTE = {
    "bg": "#0b1018",
    "surface": "#121a26",
    "surface_alt": "#182232",
    "text": "#e6edf7",
    "muted": "#9fb0c7",
    "border": "#263449",
    "jade": "#10b981",
    "gold": "#f59e0b",
    "rose": "#f43f5e",
    "cyan": "#38bdf8",
}

_LIGHT_PALETTE = {
    "bg": "#f4f7fb",
    "surface": "#ffffff",
    "surface_alt": "#eef3f9",
    "text": "#0f172a",
    "muted": "#475569",
    "border": "#cbd5e1",
    "jade": "#059669",
    "gold": "#d97706",
    "rose": "#e11d48",
    "cyan": "#0284c7",
}


class DashboardError(ValueError):
    """Raised when dashboard model construction, rendering, or I/O fails."""

from scripts.classical_eval.dashboard_model import (
    build_dashboard_model,
)
from scripts.classical_eval.dashboard_render import (
    render_dashboard_html,
)

def write_dashboard(html_text: str, out_path: Path | str, *, overwrite: bool = False) -> Path:
    """Atomically write rendered HTML to ``out_path`` using a temp file."""
    target = Path(out_path)
    if target.exists() and not overwrite:
        raise DashboardError(f"refusing to overwrite existing file: {target}")
    parent = target.parent
    if not parent.exists() or not parent.is_dir():
        raise DashboardError(f"output directory does not exist: {parent}")

    payload = html_text.encode("utf-8")
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(dir=str(parent), prefix=".dashboard-", delete=False) as fh:
            tmp_path = Path(fh.name)
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        if overwrite:
            os.replace(str(tmp_path), str(target))
        else:
            os.link(str(tmp_path), str(target))
    except FileExistsError as exc:
        raise DashboardError(f"refusing to overwrite existing file: {target}") from exc
    except OSError as exc:
        raise DashboardError(f"failed to write dashboard {target}: {exc}") from exc
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return target


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a zero-dependency interactive HTML training & evaluation dashboard.",
        allow_abbrev=False,
    )
    parser.add_argument("--comparison", type=Path, default=None, help="Precomputed comparison JSON path.")
    parser.add_argument("--milestones", nargs="+", type=Path, default=None, help="Milestone receipt JSON paths.")
    parser.add_argument("--parent", type=Path, default=None, help="Optional parent baseline receipt JSON path.")
    parser.add_argument("--quota", type=Path, default=None, help="Optional quota summary JSON path.")
    parser.add_argument("--ablation", type=Path, default=None, help="Optional ablation summary JSON path.")
    parser.add_argument("--title", type=str, default=None, help="Optional dashboard title.")
    parser.add_argument("--out", type=Path, required=True, help="Output HTML file path.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing output files.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional output path for dashboard model JSON.")
    return parser


def _load_json_obj(path: Path, label: str) -> Dict[str, Any]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        raise DashboardError(f"failed to read {label} from {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise DashboardError(f"{label} must be a JSON object")
    return data


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
    except SystemExit as exc:
        return 2 if exc.code != 0 else 0

    try:
        if args.comparison is not None:
            comparison = _load_json_obj(args.comparison, "comparison")
        elif args.milestones:
            loaded = [load_receipt_file(p, label=f"milestones[{i}]") for i, p in enumerate(args.milestones)]
            parent = load_receipt_file(args.parent, label="parent") if args.parent is not None else None
            comparison = compare_milestones(loaded, parent=parent)
        else:
            raise DashboardError("provide either --comparison or --milestones")

        quota_summary = _load_json_obj(args.quota, "quota") if args.quota is not None else None
        ablation_summary = _load_json_obj(args.ablation, "ablation") if args.ablation is not None else None

        model = build_dashboard_model(
            comparison,
            quota_summary=quota_summary,
            ablation_summary=ablation_summary,
            title=args.title,
        )
        html_text = render_dashboard_html(model)
        write_dashboard(html_text, args.out, overwrite=bool(args.overwrite))

        if args.json_out is not None:
            json_text = json.dumps(model, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
            write_dashboard(json_text, args.json_out, overwrite=bool(args.overwrite))
        return 0
    except (DashboardError, MilestoneComparatorError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())
