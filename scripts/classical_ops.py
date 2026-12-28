"""Unified pure-stdlib CLI for Lingmao Moyun ops, evaluation, and demo workflows.

Zero third-party dependencies (Python 3.9+ stdlib only).
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.classical_eval import milestone_comparator, stage_trajectory  # noqa: E402
from scripts.colab_r4 import checkpoint_inventory, quota_ledger  # noqa: E402

CLI_VERSION = "0.10.38"

PASSTHROUGH_TARGETS: Dict[str, str] = {
    "trajectory": "scripts.classical_eval.stage_trajectory:main",
    "compare": "scripts.classical_eval.milestone_comparator:main",
    "dashboard": "scripts.classical_eval.dashboard:main",
    "closeout": "scripts.classical_eval.epoch_closeout:main",
    "samples": "scripts.classical_eval.sample_inspector:main",
    "cadence": "scripts.classical_eval.eval_cadence_planner:main",
    "panels": "scripts.classical_eval.panels:main",
    "panel-regression": "scripts.classical_eval.panel_regression:main",
    "ablation-bridge": "scripts.classical_eval.ablation_bridge:main",
    "protocol": "scripts.classical_eval.protocol:main",
    "quota": "scripts.colab_r4.quota_ledger:main",
    "inventory": "scripts.colab_r4.checkpoint_inventory:main",
    "validate": "scripts.colab_r4.receipt_validator:main",
    "readiness": "scripts.colab_r4.readiness_check:main",
    "migration": "scripts.colab_r4.migration_provenance:main",
    "ablation-plan": "scripts.colab_r4.ablation_plan:main",
    "ablation-run": "scripts.colab_r4.ablation_runner:main",
    "ablation-orchestrate": "scripts.colab_r4.ablation_orchestrator:main",
    "ablation-dry-run": "scripts.colab_r4.ablation_dry_run_report:main",
    "ablation-archive": "scripts.colab_r4.ablation_archive:main",
    "curate": "scripts.classical_eval.literary_corpus_curator:main",
}

COMMAND_CATALOG: Dict[str, Tuple[str, str]] = {
    "doctor": ("builtin", "Check pure-stdlib environment and module availability."),
    "demo": ("builtin", "Run offline synthetic end-to-end showcase."),
    "list": ("builtin", "List available lingmao CLI commands by category."),
    "trajectory": ("eval", "Compare and inspect stage evaluation trajectories."),
    "compare": ("eval", "Compare milestone receipts against parent baselines."),
    "dashboard": ("eval", "Generate interactive HTML evaluation dashboard."),
    "closeout": ("eval", "Build and verify atomic stage/epoch closeout bundles."),
    "samples": ("eval", "Inspect and compare Classical Chinese sample quality and repetition."),
    "cadence": ("eval", "Plan evaluation cadence across training steps."),
    "panels": ("eval", "Inspect classical evaluation panels."),
    "panel-regression": ("eval", "Check panel regression gates."),
    "ablation-bridge": ("eval", "Bridge ablation summaries into evaluation reports."),
    "protocol": ("eval", "Validate evaluation protocol specifications."),
    "quota": ("ops", "Validate and summarize Colab GPU quota ledgers."),
    "inventory": ("ops", "Audit checkpoint receipts and plan conservative retention."),
    "validate": ("ops", "Validate receipts and scan for leaks."),
    "readiness": ("ops", "Check environment and artifact readiness."),
    "migration": ("ops", "Verify checkpoint migration provenance."),
    "ablation-plan": ("ops", "Generate ablation experiment plans."),
    "ablation-run": ("ops", "Run ablation experiments."),
    "ablation-orchestrate": ("ops", "Orchestrate multi-stage ablation workflows."),
    "ablation-dry-run": ("ops", "Produce ablation dry-run reports."),
    "ablation-archive": ("ops", "Archive completed ablation artifacts."),
    "curate": ("eval", "Curate Classical Chinese literary corpora and build SFT seeds."),
}

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def strip_ansi(text: str) -> str:
    """Remove ANSI SGR escape sequences from terminal text."""
    return _ANSI_RE.sub("", text)


def _should_use_color(*, no_color: bool = False, force_color: bool = False) -> bool:
    if no_color:
        return False
    if force_color:
        return True
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    return bool(getattr(sys.stdout, "isatty", lambda: False)())


def _style(text: str, code: str, *, color: bool) -> str:
    if not color:
        return text
    return f"\x1b[{code}m{text}\x1b[0m"


def _atomic_write_json(target: Path, payload: Dict[str, Any]) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    rendered = (
        json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def _module_available(module_name: str) -> bool:
    try:
        importlib.import_module(module_name)
        return True
    except Exception:
        return False


def _doctor_modules() -> Tuple[List[str], List[str]]:
    ops_eval_modules: List[str] = []
    seen = set()
    for target in PASSTHROUGH_TARGETS.values():
        mod_name = target.split(":", 1)[0]
        if mod_name not in seen:
            seen.add(mod_name)
            ops_eval_modules.append(mod_name)
    optional_modules = [
        "torch",
        "numpy",
        "yaml",
        "tqdm",
    ]
    return ops_eval_modules, optional_modules


def run_doctor(*, as_json: bool = False) -> Tuple[int, str]:
    """Run a fast (<50ms) pure-stdlib environment and module availability check."""
    t0 = time.perf_counter()
    ops_eval_modules, optional_modules = _doctor_modules()
    availability = {mod: _module_available(mod) for mod in ops_eval_modules + optional_modules}
    available_ops_eval_count = sum(1 for mod in ops_eval_modules if availability[mod])
    torch_available = availability["torch"]
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    payload: Dict[str, Any] = {
        "schema_version": "lingmao-doctor-v1",
        "cli_version": CLI_VERSION,
        "ok": available_ops_eval_count == len(ops_eval_modules),
        "quality_passed": False,
        "python_version": sys.version.split()[0],
        "python_gte_39": sys.version_info >= (3, 9),
        "ops_eval_tools_available": available_ops_eval_count,
        "ops_eval_tools_total": len(ops_eval_modules),
        "torch_available": torch_available,
        "modules": availability,
        "elapsed_ms": elapsed_ms,
    }

    if as_json:
        return 0, json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=2) + "\n"

    lines = [
        f"lingmao doctor v{CLI_VERSION} (python {payload['python_version']}, {elapsed_ms:.2f} ms)",
        f"ops/eval stdlib tools: {available_ops_eval_count}/{len(ops_eval_modules)} available",
        f"optional torch: {'installed' if torch_available else 'not installed (stdlib ops ready)'}",
        f"optional dashboard: {'available' if availability['scripts.classical_eval.dashboard'] else 'not merged'}",
    ]
    return 0, "\n".join(lines) + "\n"


def run_list(*, category: Optional[str] = None, as_json: bool = False) -> Tuple[int, str]:
    """List CLI commands filtered by optional category."""
    if category is not None and category not in ("builtin", "eval", "ops"):
        return 2, ""
    entries = [
        {
            "name": name,
            "category": cat,
            "description": desc,
            "target": PASSTHROUGH_TARGETS.get(name, "builtin"),
        }
        for name, (cat, desc) in COMMAND_CATALOG.items()
        if category is None or cat == category
    ]
    payload: Dict[str, Any] = {
        "schema_version": "lingmao-command-list-v1",
        "cli_version": CLI_VERSION,
        "quality_passed": False,
        "category": category,
        "total_commands": len(entries),
        "commands": entries,
    }
    if as_json:
        return 0, json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    lines = [f"[{entry['category']}] {entry['name']} - {entry['description']}" for entry in entries]
    return 0, "\n".join(lines) + ("\n" if lines else "")


def _build_synthetic_fixtures() -> Dict[str, Any]:
    """Return 100% synthetic, public-safe fixtures for offline demo execution."""
    quota_events: List[Dict[str, Any]] = [
        {
            "at": "2026-12-01T00:00:00+00:00",
            "kind": "t4_granted",
            "source": "synthetic-session-01",
            "evidence": "synthetic runtime reports T4 GPU allocated",
            "explicit_limit": False,
        },
        {
            "at": "2026-12-01T02:00:00+00:00",
            "kind": "disconnected",
            "source": "synthetic-session-01",
            "evidence": "synthetic lease rotation disconnect",
            "explicit_limit": False,
        },
        {
            "at": "2026-12-01T02:15:00+00:00",
            "kind": "limit",
            "source": "synthetic-session-02",
            "evidence": "synthetic usage cap notice",
            "explicit_limit": True,
        },
        {
            "at": "2026-12-01T03:05:00+00:00",
            "kind": "t4_observed",
            "source": "synthetic-session-03",
            "evidence": "synthetic re-acquired T4 GPU after cooldown",
            "explicit_limit": False,
        },
    ]

    steps = [200, 1600, 3800, 6400, 9600, 13056]
    old_ppls = [28.4, 21.6, 17.8, 15.4, 13.9, 12.8]
    new_ppls = [34.2, 25.1, 20.4, 17.2, 15.1, 13.7]
    rep4_vals = [0.142, 0.128, 0.119, 0.112, 0.108, 0.105]
    sha_base = "a" * 64

    milestones: List[Dict[str, Any]] = []
    for idx, step in enumerate(steps):
        old_ppl = old_ppls[idx]
        new_ppl = new_ppls[idx]
        milestones.append(
            {
                "step": step,
                "run_id": f"synth-r4-{step}",
                "checkpoint_sha256": sha_base,
                "splits": {
                    "old": {"nll": 3.34 - idx * 0.14, "ppl": old_ppl, "targets": 50000},
                    "new": {"nll": 3.53 - idx * 0.17, "ppl": new_ppl, "targets": 50000},
                },
                "panel": {
                    "mean_rep4": rep4_vals[idx],
                    "mean_rep8": round(rep4_vals[idx] * 0.6, 4),
                    "flagged_count": max(0, 6 - idx),
                },
                "runtime": {
                    "torch_version": "2.13.0+cu128",
                    "cuda_runtime": "12.8",
                    "cudnn_version": "90800",
                    "device_name": "Tesla T4",
                },
            }
        )

    parent_receipt: Dict[str, Any] = {
        "step": 13056,
        "run_id": "synth-parent-baseline",
        "checkpoint_sha256": "b" * 64,
        "splits": {
            "old": {"nll": 2.95, "ppl": 19.1, "targets": 50000},
            "new": {"nll": 3.12, "ppl": 22.6, "targets": 50000},
        },
        "runtime": {
            "torch_version": "2.10.0+cu124",
            "cuda_runtime": "12.4",
            "cudnn_version": "90100",
            "device_name": "Tesla T4",
        },
    }

    inventory_receipts: List[Dict[str, Any]] = []
    for step in (0, 1000, 2000, 3000, 4000, 5000, 6000):
        inventory_receipts.append(
            {
                "updates": step,
                "attempts": step,
                "complete": True,
                "sha256": ("c" * 63) + hex(step % 16)[2:],
                "bytes": 500_000_000,
                "run_id": "synth-r4-inv",
                "fingerprint": "synth-fp-126m",
            }
        )

    sample_baseline: Dict[str, Any] = {
        "updates": 13056,
        "samples": [
            {
                "prompt": "春山晚望",
                "continuation": "春山晚望，煙嵐四起，煙嵐四起，孤帆遠影沒青冥。",
                "ended_eos": True,
            },
            {
                "prompt": "秋江夜泊",
                "continuation": "秋江夜泊，霜風吹竹，霜風吹竹，寒鐘遙度古渡頭。",
                "ended_eos": True,
            },
        ],
    }

    sample_treatment: Dict[str, Any] = {
        "updates": 13056,
        "samples": [
            {
                "prompt": "春山晚望",
                "continuation": "春山晚望，煙嵐四起，歸鳥穿林入暮雲，孤帆遠影沒青冥。",
                "ended_eos": True,
            },
            {
                "prompt": "秋江夜泊",
                "continuation": "秋江夜泊，霜風吹竹，漁火明滅映沙洲，寒鐘遙度古渡頭。",
                "ended_eos": True,
            },
        ],
    }

    return {
        "quota_events": quota_events,
        "milestones": milestones,
        "parent_receipt": parent_receipt,
        "inventory_receipts": inventory_receipts,
        "sample_baseline": sample_baseline,
        "sample_treatment": sample_treatment,
    }


def _render_demo_table(stages: List[Dict[str, Any]], total_ms: float, *, color: bool) -> str:
    header = f"{'Stage':<24} {'Status':<10} {'Elapsed ms':>11}  {'Summary'}"
    sep = "-" * 78
    rows = [
        _style(f"lingmao demo v{CLI_VERSION} (offline synthetic showcase)", "1;36", color=color),
        _style(header, "1", color=color),
        sep,
    ]
    for st in stages:
        status_raw = "OK" if st["ok"] else "WARN"
        status_code = "32" if st["ok"] else "33"
        status_str = _style(f"{status_raw:<10}", status_code, color=color)
        rows.append(
            f"{st['name']:<24} {status_str} {st['elapsed_ms']:>10.2f}  {st['detail']}"
        )
    rows.append(sep)
    rows.append(f"Total elapsed: {total_ms:.2f} ms | quality_passed: false (advisory showcase)")
    return "\n".join(rows) + "\n"


def run_demo(
    *,
    out_dir: Optional[Path] = None,
    as_json: bool = False,
    no_color: bool = False,
    force_color: bool = False,
) -> Tuple[int, str]:
    """Run the fast (<0.3s) end-to-end offline demo using synthetic fixtures."""
    total_t0 = time.perf_counter()
    fixtures = _build_synthetic_fixtures()
    color = _should_use_color(no_color=no_color, force_color=force_color)

    stages: List[Dict[str, Any]] = []
    artifacts: Dict[str, str] = {}

    # 1. Quota ledger summary
    t0 = time.perf_counter()
    quota_summary = quota_ledger.summarize_ledger(fixtures["quota_events"])
    stages.append(
        {
            "stage": "quota_ledger",
            "name": "1. quota_ledger",
            "ok": bool(quota_summary.get("valid")),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "detail": f"events={quota_summary.get('event_count')} intervals={len(quota_summary.get('closed_observation_intervals', []))}",
        }
    )

    # 2. Stage trajectory comparison
    t0 = time.perf_counter()
    traj_report = stage_trajectory.compare_stage_trajectory(
        fixtures["milestones"],
        max_old_ppl_rel_pct=100.0,
        max_new_ppl_rel_pct=100.0,
        max_rep4_abs_increase=1.0,
    )
    stages.append(
        {
            "stage": "stage_trajectory",
            "name": "2. stage_trajectory",
            "ok": traj_report.get("quality_passed") is False,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "detail": f"steps={traj_report['steps'][0]}->{traj_report['steps'][-1]} alerts={len(traj_report['alerts'])}",
        }
    )

    # 3. Milestone comparator with cross-runtime provenance guard
    t0 = time.perf_counter()
    cmp_report = milestone_comparator.compare_milestones(
        fixtures["milestones"],
        parent=fixtures["parent_receipt"],
    )
    beats_both = bool(cmp_report["deltas"][-1].get("vs_parent", {}).get("beats_parent_both"))
    stages.append(
        {
            "stage": "milestone_comparator",
            "name": "3. milestone_cmp",
            "ok": bool(cmp_report.get("cross_runtime_reference")),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "detail": f"cross_runtime={cmp_report['cross_runtime_reference']} beats_parent_both={beats_both}",
        }
    )

    # 4. Checkpoint inventory audit + conservative retention plan (dry_run=True)
    t0 = time.perf_counter()
    inv_report = checkpoint_inventory.audit_checkpoint_inventory(
        fixtures["inventory_receipts"],
        expected_step_cadence=1000,
        expected_run_id="synth-r4-inv",
        expected_fingerprint="synth-fp-126m",
        max_size_deviation_pct=100.0,
    )
    retention_plan = checkpoint_inventory.plan_conservative_retention(
        fixtures["inventory_receipts"],
        keep_latest=2,
        milestone_every=1000,
    )
    stages.append(
        {
            "stage": "checkpoint_inventory",
            "name": "4. ckpt_inventory",
            "ok": bool(inv_report.get("ok")) and retention_plan.get("dry_run") is True,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "detail": f"receipts={inv_report['receipt_count']} keep={retention_plan['keep_count']} dry_run={retention_plan['dry_run']}",
        }
    )

    # 5. Interactive HTML dashboard generation (optional module with graceful fallback)
    t0 = time.perf_counter()
    dashboard_status = "not_available"
    dashboard_html: Optional[str] = None
    try:
        dash_mod = importlib.import_module("scripts.classical_eval.dashboard")
        if hasattr(dash_mod, "build_dashboard_model") and hasattr(dash_mod, "render_dashboard_html"):
            demo_ablation = {
                "label": "Controlled Repetition Ablation (200 steps)",
                "control_name": "control (rep_w=0.0)",
                "treatment_name": "han_local (rep_w=0.1)",
                "control_rep4": 1.183,
                "treatment_rep4": 0.610,
                "rep4_reduction_pct": 48.5,
            }
            dash_model = dash_mod.build_dashboard_model(
                cmp_report,
                quota_summary=quota_summary,
                ablation_summary=demo_ablation,
                title="Lingmao Moyun · Offline Demo Dashboard",
            )
            dashboard_html = dash_mod.render_dashboard_html(dash_model)
            dashboard_status = f"rendered ({len(dashboard_html.encode('utf-8'))} bytes)"
        elif hasattr(dash_mod, "main"):
            dashboard_status = "available"
    except Exception:
        dashboard_status = "not_available"
    stages.append(
        {
            "stage": "dashboard_optional",
            "name": "5. html_dashboard",
            "ok": True,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "detail": f"status={dashboard_status}",
        }
    )

    # 6. Classical Chinese sample repetition comparison & HTML report (optional fallback)
    t0 = time.perf_counter()
    sample_cmp: Optional[Dict[str, Any]] = None
    sample_html: Optional[str] = None
    sample_inspector_mod: Optional[Any] = None
    sample_ok = False
    sample_detail = "status=not_available"
    try:
        sample_inspector_mod = importlib.import_module("scripts.classical_eval.sample_inspector")
        if hasattr(sample_inspector_mod, "compare_payloads") and hasattr(
            sample_inspector_mod, "render_compare_html"
        ):
            sample_cmp = sample_inspector_mod.compare_payloads(
                fixtures["sample_baseline"],
                "synth_baseline.json",
                fixtures["sample_treatment"],
                "synth_treatment.json",
                baseline_label="synth-baseline",
                treatment_label="synth-treatment",
            )
            sample_html = sample_inspector_mod.render_compare_html(
                sample_cmp,
                title="Lingmao Moyun · Synthetic Sample Comparison",
            )
            rep4_delta = sample_cmp["summary"]["mean_rep4_delta"]
            html_bytes = len(sample_html.encode("utf-8"))
            sample_ok = sample_cmp.get("quality_passed") is False and html_bytes > 0
            sample_detail = f"rep4_delta={rep4_delta:+.4f} html_bytes={html_bytes}"
    except Exception:
        sample_ok = False
        sample_detail = "status=not_available"
    stages.append(
        {
            "stage": "sample_inspector",
            "name": "6. sample_inspector",
            "ok": sample_ok,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "detail": sample_detail,
        }
    )

    if out_dir is not None:
        out_path = Path(out_dir)
        artifacts["quota_summary"] = str(_atomic_write_json(out_path / "quota_summary.json", quota_summary))
        artifacts["stage_trajectory"] = str(_atomic_write_json(out_path / "stage_trajectory.json", traj_report))
        artifacts["milestone_comparison"] = str(
            _atomic_write_json(out_path / "milestone_comparison.json", cmp_report)
        )
        artifacts["checkpoint_inventory"] = str(
            _atomic_write_json(out_path / "checkpoint_inventory.json", inv_report)
        )
        artifacts["retention_plan"] = str(_atomic_write_json(out_path / "retention_plan.json", retention_plan))
        if dashboard_html is not None:
            dash_path = out_path / "dashboard.html"
            dash_mod.write_dashboard(dashboard_html, dash_path, overwrite=True)
            artifacts["dashboard_html"] = str(dash_path)
        if sample_cmp is not None:
            artifacts["sample_comparison"] = str(
                _atomic_write_json(out_path / "sample_comparison.json", sample_cmp)
            )
        if sample_html is not None:
            report_path = out_path / "sample_report.html"
            if sample_inspector_mod is not None and hasattr(sample_inspector_mod, "_atomic_write_text"):
                sample_inspector_mod._atomic_write_text(str(report_path), sample_html)
            else:
                fd, tmp_name = tempfile.mkstemp(
                    prefix=".sample_report.", suffix=".tmp", dir=str(out_path)
                )
                tmp_path = Path(tmp_name)
                try:
                    with os.fdopen(fd, "w", encoding="utf-8") as handle:
                        handle.write(sample_html)
                        handle.flush()
                        os.fsync(handle.fileno())
                    os.replace(tmp_path, report_path)
                except Exception:
                    try:
                        tmp_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise
            artifacts["sample_report_html"] = str(report_path)

    total_ms = round((time.perf_counter() - total_t0) * 1000.0, 2)
    all_ok = all(bool(s.get("ok")) for s in stages)

    payload: Dict[str, Any] = {
        "schema_version": "lingmao-demo-summary-v1",
        "cli_version": CLI_VERSION,
        "ok": all_ok,
        "quality_passed": False,
        "scientific_note": "Synthetic offline fixtures only; quality_passed is always false.",
        "stages": stages,
        "total_elapsed_ms": total_ms,
        "elapsed_ms": total_ms,
        "out_dir": str(out_dir) if out_dir is not None else None,
        "dashboard_path": artifacts.get("dashboard_html"),
        "sample_report_path": artifacts.get("sample_report_html"),
        "artifacts": artifacts,
        "cross_runtime_reference": cmp_report["cross_runtime_reference"],
        "beats_parent_both": beats_both,
        "retention_dry_run": retention_plan["dry_run"],
    }

    exit_code = 0 if all_ok else 1
    if as_json:
        return exit_code, json.dumps(payload, sort_keys=True, ensure_ascii=False, indent=2) + "\n"

    table = _render_demo_table(stages, total_ms, color=color)
    if artifacts:
        art_lines = ["Artifacts:"] + [f"  - {k}: {v}" for k, v in sorted(artifacts.items())]
        table += "\n".join(art_lines) + "\n"
    return exit_code, table


def _load_passthrough_main(target: str) -> Optional[Callable[[Optional[Sequence[str]]], int]]:
    module_name, func_name = target.split(":", 1)
    try:
        mod = importlib.import_module(module_name)
    except Exception:
        return None
    fn = getattr(mod, func_name, None)
    return fn if callable(fn) else None


def _build_top_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lingmao",
        description="Unified pure-stdlib CLI for Lingmao Moyun ops and evaluation.",
        allow_abbrev=False,
    )
    parser.add_argument("-V", "--version", action="version", version=f"%(prog)s {CLI_VERSION}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Check pure-stdlib environment and module availability.")
    p_doc.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    p_list = sub.add_parser("list", help="List available lingmao CLI commands.")
    p_list.add_argument("--category", choices=("builtin", "eval", "ops"), default=None)
    p_list.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")

    p_demo = sub.add_parser("demo", help="Run offline synthetic end-to-end showcase.")
    p_demo.add_argument("--out-dir", type=Path, default=None, help="Directory to write JSON and HTML artifacts.")
    p_demo.add_argument("--open", action="store_true", dest="open_browser", help="Open generated dashboard.html in default browser.")
    p_demo.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output.")
    color_group = p_demo.add_mutually_exclusive_group()
    color_group.add_argument("--no-color", action="store_true", help="Disable ANSI colors.")
    color_group.add_argument("--force-color", action="store_true", help="Force ANSI colors.")

    for cmd_name in PASSTHROUGH_TARGETS:
        p_sub = sub.add_parser(cmd_name, help=f"Forward arguments to {cmd_name} module.")
        p_sub.add_argument("args", nargs=argparse.REMAINDER)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Unified CLI entrypoint returning 0 on success and 2 on usage/module errors."""
    args_list = list(argv) if argv is not None else sys.argv[1:]
    if not args_list:
        parser = _build_top_parser()
        parser.print_help(sys.stderr)
        return 2

    if args_list[0] in ("-h", "--help"):
        _build_top_parser().print_help(sys.stdout)
        return 0

    if args_list[0] in ("-V", "--version"):
        sys.stdout.write(f"lingmao {CLI_VERSION}\n")
        return 0

    cmd = args_list[0]
    rest = args_list[1:]

    if cmd == "doctor":
        doc_parser = argparse.ArgumentParser(prog="lingmao doctor", allow_abbrev=False)
        doc_parser.add_argument("--json", action="store_true", dest="as_json")
        try:
            doc_args = doc_parser.parse_args(rest)
        except SystemExit as exc:
            return 2 if exc.code != 0 else 0
        code, out = run_doctor(as_json=doc_args.as_json)
        sys.stdout.write(out)
        return code

    if cmd == "list":
        list_parser = argparse.ArgumentParser(prog="lingmao list", allow_abbrev=False)
        list_parser.add_argument("--category", choices=("builtin", "eval", "ops"), default=None)
        list_parser.add_argument("--json", action="store_true", dest="as_json")
        try:
            list_args = list_parser.parse_args(rest)
        except SystemExit as exc:
            return 2 if exc.code != 0 else 0
        code, out = run_list(category=list_args.category, as_json=list_args.as_json)
        sys.stdout.write(out)
        return code

    if cmd == "demo":
        demo_parser = argparse.ArgumentParser(prog="lingmao demo", allow_abbrev=False)
        demo_parser.add_argument("--out-dir", type=Path, default=None)
        demo_parser.add_argument("--open", action="store_true", dest="open_browser")
        demo_parser.add_argument("--json", action="store_true", dest="as_json")
        grp = demo_parser.add_mutually_exclusive_group()
        grp.add_argument("--no-color", action="store_true")
        grp.add_argument("--force-color", action="store_true")
        try:
            demo_args = demo_parser.parse_args(rest)
        except SystemExit as exc:
            return 2 if exc.code != 0 else 0
        code, out = run_demo(
            out_dir=demo_args.out_dir,
            as_json=demo_args.as_json,
            no_color=demo_args.no_color,
            force_color=demo_args.force_color,
        )
        if demo_args.open_browser and demo_args.out_dir is not None and not os.environ.get("CI"):
            dash_file = Path(demo_args.out_dir) / "dashboard.html"
            if dash_file.is_file():
                try:
                    import webbrowser

                    webbrowser.open(dash_file.resolve().as_uri())
                except Exception:
                    pass
        sys.stdout.write(out)
        return code

    if cmd in PASSTHROUGH_TARGETS:
        target = PASSTHROUGH_TARGETS[cmd]
        fn = _load_passthrough_main(target)
        if fn is None:
            sys.stderr.write(f"error: optional module for '{cmd}' ({target}) is not available\n")
            return 2
        forwarded = list(rest)
        if forwarded and forwarded[0] == "--":
            forwarded = forwarded[1:]
        try:
            rc = fn(forwarded)
        except SystemExit as exc:
            if exc.code is None:
                return 0
            if type(exc.code) is int:
                return exc.code
            return 1
        return rc if type(rc) is int else 0

    sys.stderr.write(f"error: unknown command '{cmd}'\n")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
