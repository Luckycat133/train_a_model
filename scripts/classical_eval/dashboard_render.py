"""Zero-dependency, pure-stdlib interactive HTML training & evaluation dashboard.

Builds a deterministic summary model from cross-stage dual-domain milestone
comparisons (and optional quota ledger / ablation summaries) and renders a
self-contained HTML5 report with inline SVG charts, dark/light color-scheme
support, and strict HTML escaping.
"""

from __future__ import annotations

import html
import math
from typing import Any, Dict, List, Optional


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
    _escape_json_for_script,
    _is_finite_number,
)

def _build_line_svg(
    *,
    svg_id: str,
    aria_label: str,
    steps: List[int],
    values: List[float],
    stroke_color: str,
    best_step: int,
    parent_value: Optional[float],
    unit_label: str,
) -> str:
    width = 520
    height = 220
    pad_left = 54
    pad_right = 18
    pad_top = 18
    pad_bottom = 36
    plot_w = width - pad_left - pad_right
    plot_h = height - pad_top - pad_bottom

    y_vals = list(values)
    if parent_value is not None:
        y_vals.append(parent_value)
    y_min = min(y_vals)
    y_max = max(y_vals)
    if math.isclose(y_min, y_max):
        pad = max(0.5, abs(y_min) * 0.05)
        y_min -= pad
        y_max += pad
    else:
        margin = (y_max - y_min) * 0.1
        y_min -= margin
        y_max += margin

    n = len(steps)

    def x_pos(idx: int) -> float:
        if n <= 1:
            return pad_left + plot_w / 2.0
        return pad_left + (idx / (n - 1)) * plot_w

    def y_pos(val: float) -> float:
        ratio = (val - y_min) / (y_max - y_min)
        return pad_top + (1.0 - ratio) * plot_h

    parts: List[str] = [
        f'<svg id="{html.escape(svg_id, quote=True)}" class="ppl-chart" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(aria_label, quote=True)}">'
    ]

    for i in range(5):
        frac = i / 4.0
        tick_val = y_max - frac * (y_max - y_min)
        ty = pad_top + frac * plot_h
        parts.append(
            f'<line x1="{pad_left}" y1="{ty:.1f}" x2="{width - pad_right}" y2="{ty:.1f}" '
            f'stroke="var(--border)" stroke-dasharray="2 3" stroke-width="1" />'
        )
        parts.append(
            f'<text x="{pad_left - 8}" y="{ty + 4:.1f}" text-anchor="end" '
            f'class="axis-text">{tick_val:.2f}</text>'
        )

    if parent_value is not None:
        py = y_pos(parent_value)
        label_txt = f"Parent {parent_value:.2f}"
        label_w = max(72.0, len(label_txt) * 6.8 + 12.0)
        rx = width - pad_right - label_w
        ry = max(4.0, py - 18.0)
        parts.append(
            f'<line x1="{pad_left}" y1="{py:.1f}" x2="{width - pad_right}" y2="{py:.1f}" '
            f'stroke="var(--gold)" stroke-width="1.75" stroke-dasharray="6 4" />'
        )
        parts.append(
            f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{label_w:.1f}" height="16" rx="4" '
            f'fill="var(--surface)" fill-opacity="0.88" stroke="var(--gold)" stroke-opacity="0.35" stroke-width="0.8" />'
        )
        parts.append(
            f'<text x="{width - pad_right - 6:.1f}" y="{ry + 11.5:.1f}" text-anchor="end" '
            f'class="baseline-text">{label_txt}</text>'
        )

    poly_pts = " ".join(f"{x_pos(i):.1f},{y_pos(v):.1f}" for i, v in enumerate(values))
    parts.append(
        f'<polyline fill="none" stroke="{stroke_color}" stroke-width="2.5" points="{poly_pts}" />'
    )

    last_x = x_pos(n - 1) if n > 0 else 0.0
    placed_tick_xs: List[float] = []
    min_tick_gap = 56.0
    for i, (step, val) in enumerate(zip(steps, values)):
        cx = x_pos(i)
        cy = y_pos(val)
        is_best = step == best_step
        r = "6" if is_best else "4"
        fill = "var(--gold)" if is_best else stroke_color
        cls = "data-point best-point" if is_best else "data-point"
        aria_pt = html.escape(f"Step {step}: {val:.4f} {unit_label}", quote=True)
        parts.append(
            f'<circle class="{cls}" cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{fill}" '
            f'data-step="{step}" data-value="{val:.4f}" data-unit="{html.escape(unit_label, quote=True)}" '
            f'role="img" aria-label="{aria_pt}" tabindex="0"><title>{aria_pt}</title></circle>'
        )
        is_candidate = i == 0 or i == n - 1 or n <= 6 or i % max(1, n // 4) == 0
        if is_candidate:
            too_close_prev = bool(placed_tick_xs) and abs(cx - placed_tick_xs[-1]) < min_tick_gap
            too_close_last = i != n - 1 and n > 1 and abs(last_x - cx) < min_tick_gap
            if i == n - 1 or (not too_close_prev and not too_close_last):
                placed_tick_xs.append(cx)
                parts.append(
                    f'<text x="{cx:.1f}" y="{height - 10}" text-anchor="middle" '
                    f'class="axis-text x-tick">{step}</text>'
                )

    parts.append("</svg>")
    return "\n".join(parts)


def render_dashboard_html(model: Dict[str, Any]) -> str:
    """Render a self-contained HTML5 dashboard from a dashboard model dict."""
    if not isinstance(model, dict) or model.get("schema_version") != SCHEMA_VERSION:
        raise DashboardError(f"model must be a {SCHEMA_VERSION} dict")

    title = html.escape(str(model.get("title") or "Classical Eval Training Dashboard"), quote=True)
    quality_passed = bool(model.get("quality_passed", False))
    cross_runtime = bool(model.get("cross_runtime_reference", False))
    digest = html.escape(str(model.get("dashboard_sha256") or ""), quote=True)
    advisory_note = model.get("advisory_note")

    kpis = model.get("kpis") if isinstance(model.get("kpis"), dict) else {}
    chart = model.get("chart_series") if isinstance(model.get("chart_series"), dict) else {}
    steps = [int(s) for s in chart.get("steps", [])]
    old_ppl = [float(v) for v in chart.get("old_ppl", [])]
    new_ppl = [float(v) for v in chart.get("new_ppl", [])]
    rows = chart.get("rows") if isinstance(chart.get("rows"), list) else []

    parent_old = chart.get("parent_old_ppl") if _is_finite_number(chart.get("parent_old_ppl")) else None
    parent_new = chart.get("parent_new_ppl") if _is_finite_number(chart.get("parent_new_ppl")) else None
    best_old_step = int(chart.get("best_old_step", steps[0] if steps else 0))
    best_new_step = int(chart.get("best_new_step", steps[0] if steps else 0))

    old_svg = _build_line_svg(
        svg_id="chart-old-ppl",
        aria_label="Old domain perplexity across training steps",
        steps=steps,
        values=old_ppl,
        stroke_color="var(--jade)",
        best_step=best_old_step,
        parent_value=parent_old,
        unit_label="Old PPL",
    )
    new_svg = _build_line_svg(
        svg_id="chart-new-ppl",
        aria_label="New domain perplexity across training steps",
        steps=steps,
        values=new_ppl,
        stroke_color="var(--cyan)",
        best_step=best_new_step,
        parent_value=parent_new,
        unit_label="New PPL",
    )

    badges: List[str] = [
        f'<span class="badge badge-warn">quality_passed: {str(quality_passed).lower()}</span>'
    ]
    if cross_runtime:
        badges.append('<span class="badge badge-alert">cross_runtime_reference: true</span>')

    advisory_html = ""
    if advisory_note:
        advisory_html = (
            f'<div class="notice notice-warn" role="note">'
            f"<strong>Advisory:</strong> {html.escape(str(advisory_note), quote=True)}</div>"
        )

    best_old_info = kpis.get("best_old_ppl") if isinstance(kpis.get("best_old_ppl"), dict) else {}
    best_new_info = kpis.get("best_new_ppl") if isinstance(kpis.get("best_new_ppl"), dict) else {}

    kpi_cards = [
        ("Latest Step", str(kpis.get("latest_step", "-")), html.escape(str(kpis.get("latest_run_id", "")), quote=True)),
        ("Best Old PPL", f"{float(best_old_info.get('ppl', 0.0)):.4f}", f"step {int(best_old_info.get('step', 0))}"),
        ("Best New PPL", f"{float(best_new_info.get('ppl', 0.0)):.4f}", f"step {int(best_new_info.get('step', 0))}"),
        ("Alerts", str(int(kpis.get("alert_count", 0))), f"{int(kpis.get('milestone_count', 0))} milestones"),
    ]
    kpi_html = "\n".join(
        f'<article class="kpi-card"><div class="kpi-label">{html.escape(label, quote=True)}</div>'
        f'<div class="kpi-value">{html.escape(val, quote=True)}</div>'
        f'<div class="kpi-sub">{sub}</div></article>'
        for label, val, sub in kpi_cards
    )

    ablation_html = ""
    ablation = model.get("ablation_summary")
    if isinstance(ablation, dict) and ablation.get("arms"):
        arms = ablation["arms"]
        max_rep4 = max(float(a["rep4_mean"]) for a in arms) or 1.0
        bars = []
        for arm in arms:
            val = float(arm["rep4_mean"])
            pct = max(2.0, min(100.0, (val / max_rep4) * 100.0))
            bars.append(
                f'<div class="bar-row"><span class="bar-name">{html.escape(str(arm["name"]), quote=True)}</span>'
                f'<div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%"></div></div>'
                f'<span class="bar-val">{val:.4f}</span></div>'
            )
        red_pct = ablation.get("rep4_reduction_pct")
        red_str = f" ({float(red_pct):.2f}% reduction)" if _is_finite_number(red_pct) else ""
        ablation_html = (
            '<section class="card" aria-labelledby="ablation-heading">'
            f'<h2 id="ablation-heading">{html.escape(str(ablation.get("label") or "Ablation"), quote=True)}{html.escape(red_str, quote=True)}</h2>'
            f'{ "".join(bars) }</section>'
        )

    quota_html = ""
    quota = model.get("quota_summary")
    if isinstance(quota, dict):
        q_counts = quota.get("counts") if isinstance(quota.get("counts"), dict) else {}
        count_items = " ".join(
            f'<span class="chip">{html.escape(str(k), quote=True)}: {int(v)}</span>'
            for k, v in sorted(q_counts.items())
        )
        quota_html = (
            '<section class="card" aria-labelledby="quota-heading">'
            '<h2 id="quota-heading">Quota Ledger Summary</h2>'
            f'<p class="meta-line">Events: <strong>{int(quota.get("event_count", 0))}</strong> · '
            f'Closed intervals: <strong>{int(quota.get("closed_interval_count", 0))}</strong> · '
            f'Disconnect streak: <strong>{int(quota.get("non_limit_disconnect_streak", 0))}</strong> · '
            f'fixed_reset_time_known: <code>false</code></p>'
            f'<div class="chips">{count_items}</div></section>'
        )

    table_rows: List[str] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        r_step = int(row.get("step", 0))
        r_run = html.escape(str(row.get("run_id") or ""), quote=True)
        r_old = f"{float(row.get('old_ppl', 0.0)):.4f}"
        r_new = f"{float(row.get('new_ppl', 0.0)):.4f}"
        r_div = f"{float(row.get('divergence_pct', 0.0)):.2f}%"
        beats = row.get("beats_parent_both")
        r_beats = "-" if beats is None else ("yes" if beats else "no")
        table_rows.append(
            f"<tr>"
            f'<th scope="row" data-label="Step">{r_step}</th>'
            f'<td data-label="Run ID">{r_run}</td>'
            f'<td data-label="Old PPL">{r_old}</td>'
            f'<td data-label="New PPL">{r_new}</td>'
            f'<td data-label="Divergence">{r_div}</td>'
            f'<td data-label="Beats Parent">{r_beats}</td>'
            f"</tr>"
        )
    table_body = "\n".join(table_rows)

    json_payload = _escape_json_for_script(model)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark light">
<title>{title}</title>
<style>
:root {{
  color-scheme: dark light;
  --bg: {_DARK_PALETTE["bg"]};
  --surface: {_DARK_PALETTE["surface"]};
  --surface-alt: {_DARK_PALETTE["surface_alt"]};
  --text: {_DARK_PALETTE["text"]};
  --muted: {_DARK_PALETTE["muted"]};
  --border: {_DARK_PALETTE["border"]};
  --jade: {_DARK_PALETTE["jade"]};
  --gold: {_DARK_PALETTE["gold"]};
  --rose: {_DARK_PALETTE["rose"]};
  --cyan: {_DARK_PALETTE["cyan"]};
}}

@media (prefers-color-scheme: light) {{
  :root {{
    --bg: {_LIGHT_PALETTE["bg"]};
    --surface: {_LIGHT_PALETTE["surface"]};
    --surface-alt: {_LIGHT_PALETTE["surface_alt"]};
    --text: {_LIGHT_PALETTE["text"]};
    --muted: {_LIGHT_PALETTE["muted"]};
    --border: {_LIGHT_PALETTE["border"]};
    --jade: {_LIGHT_PALETTE["jade"]};
    --gold: {_LIGHT_PALETTE["gold"]};
    --rose: {_LIGHT_PALETTE["rose"]};
    --cyan: {_LIGHT_PALETTE["cyan"]};
  }}
}}

@supports (color: light-dark(white, black)) {{
  :root {{
    --bg: light-dark({_LIGHT_PALETTE["bg"]}, {_DARK_PALETTE["bg"]});
    --surface: light-dark({_LIGHT_PALETTE["surface"]}, {_DARK_PALETTE["surface"]});
    --surface-alt: light-dark({_LIGHT_PALETTE["surface_alt"]}, {_DARK_PALETTE["surface_alt"]});
    --text: light-dark({_LIGHT_PALETTE["text"]}, {_DARK_PALETTE["text"]});
    --muted: light-dark({_LIGHT_PALETTE["muted"]}, {_DARK_PALETTE["muted"]});
    --border: light-dark({_LIGHT_PALETTE["border"]}, {_DARK_PALETTE["border"]});
    --jade: light-dark({_LIGHT_PALETTE["jade"]}, {_DARK_PALETTE["jade"]});
    --gold: light-dark({_LIGHT_PALETTE["gold"]}, {_DARK_PALETTE["gold"]});
    --rose: light-dark({_LIGHT_PALETTE["rose"]}, {_DARK_PALETTE["rose"]});
    --cyan: light-dark({_LIGHT_PALETTE["cyan"]}, {_DARK_PALETTE["cyan"]});
  }}
}}

*, *::before, *::after {{ box-sizing: border-box; }}
body {{
  margin: 0;
  padding: 1.5rem;
  background: var(--bg);
  color: var(--text);
  font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  line-height: 1.5;
}}
.container {{ max-width: 1160px; margin: 0 auto; display: grid; gap: 1.25rem; }}
.hero {{
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 0.75rem;
  background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 1.25rem 1.5rem;
}}
.hero h1 {{ margin: 0; font-size: 1.4rem; }}
.badges {{ display: flex; flex-wrap: wrap; gap: 0.5rem; }}
.badge {{ padding: 0.25rem 0.65rem; border-radius: 999px; font-size: 0.8rem; font-weight: 600; border: 1px solid var(--border); }}
.badge-warn {{ color: var(--gold); background: color-mix(in srgb, var(--gold) 14%, transparent); }}
.badge-alert {{ color: var(--rose); background: color-mix(in srgb, var(--rose) 14%, transparent); }}
.kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 0.9rem; }}
.kpi-card, .card {{
  background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 1.1rem 1.25rem;
}}
.kpi-label {{ color: var(--muted); font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.04em; }}
.kpi-value {{ font-size: 1.5rem; font-weight: 700; margin-top: 0.25rem; }}
.kpi-sub {{ color: var(--muted); font-size: 0.85rem; }}
.charts-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 1rem; }}
.ppl-chart {{ width: 100%; height: auto; display: block; }}
.axis-text {{ fill: var(--muted); font-size: 11px; }}
.baseline-text {{ fill: var(--gold); font-size: 11px; font-weight: 600; }}
.data-point {{ cursor: pointer; }}
.notice {{ padding: 0.85rem 1rem; border-radius: 10px; border: 1px solid var(--border); }}
.notice-warn {{ background: color-mix(in srgb, var(--gold) 12%, var(--surface)); }}
.bar-row {{ display: grid; grid-template-columns: 110px 1fr 72px; gap: 0.65rem; align-items: center; margin: 0.55rem 0; }}
.bar-track {{ height: 12px; background: var(--surface-alt); border-radius: 999px; overflow: hidden; }}
.bar-fill {{ height: 100%; background: var(--jade); }}
.chips {{ display: flex; flex-wrap: wrap; gap: 0.45rem; }}
.chip {{ background: var(--surface-alt); border: 1px solid var(--border); border-radius: 6px; padding: 0.2rem 0.55rem; font-size: 0.82rem; }}
.table-wrapper {{
  container-type: inline-size;
  overflow: auto;
  max-height: 420px;
  border: 1px solid var(--border);
  border-radius: 10px;
}}
table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
caption {{ text-align: left; font-weight: 600; padding: 0.65rem 0.85rem; color: var(--muted); }}
thead th {{ position: sticky; top: 0; background: var(--surface-alt); text-align: left; padding: 0.6rem 0.85rem; border-bottom: 1px solid var(--border); }}
tbody th {{ position: sticky; left: 0; background: var(--surface); text-align: left; padding: 0.55rem 0.85rem; border-bottom: 1px solid var(--border); }}
td {{ padding: 0.55rem 0.85rem; border-bottom: 1px solid var(--border); }}
@container (width < 600px) {{
  table, thead, tbody, tr, th, td {{ display: block; width: 100%; }}
  thead {{ display: none; }}
  tbody th, td {{ position: static; display: flex; justify-content: space-between; gap: 0.5rem; }}
  tbody th::before, td::before {{ content: attr(data-label); color: var(--muted); font-weight: 600; }}
}}
.tooltip {{
  position: fixed; pointer-events: none; display: none; z-index: 50;
  background: var(--surface-alt); color: var(--text); border: 1px solid var(--border);
  border-radius: 8px; padding: 0.4rem 0.65rem; font-size: 0.82rem;
}}
@media (prefers-reduced-motion: reduce) {{
  * {{ transition: none !important; animation: none !important; }}
}}
footer {{ color: var(--muted); font-size: 0.8rem; text-align: right; }}
</style>
</head>
<body>
<main class="container">
  <header class="hero">
    <div>
      <h1>{title}</h1>
      <div class="kpi-sub">Schema: {SCHEMA_VERSION}</div>
    </div>
    <div class="badges">{ "".join(badges) }</div>
  </header>
  {advisory_html}
  <section class="kpi-grid" aria-label="Key metrics">{kpi_html}</section>
  <section class="charts-grid" aria-label="Perplexity charts">
    <article class="card"><h2>Old Domain PPL</h2>{old_svg}</article>
    <article class="card"><h2>New Domain PPL</h2>{new_svg}</article>
  </section>
  {ablation_html}
  {quota_html}
  <section class="card" aria-labelledby="milestones-caption">
    <div tabindex="0" role="region" aria-labelledby="milestones-caption" class="table-wrapper">
      <table>
        <caption id="milestones-caption">Dual-Domain Milestones</caption>
        <thead>
          <tr><th>Step</th><th>Run ID</th><th>Old PPL</th><th>New PPL</th><th>Divergence</th><th>Beats Parent</th></tr>
        </thead>
        <tbody>{table_body}</tbody>
      </table>
    </div>
  </section>
  <footer>sha256: <code>{digest}</code></footer>
</main>
<div id="chart-tooltip" class="tooltip" role="status" aria-live="polite"></div>
<script type="application/json" id="dashboard-model">{json_payload}</script>
<script>
(() => {{
  const tip = document.getElementById("chart-tooltip");
  if (!tip) return;
  const show = (el, x, y) => {{
    tip.textContent = "Step " + el.dataset.step + " · " + el.dataset.unit + ": " + el.dataset.value;
    tip.style.left = (x + 12) + "px";
    tip.style.top = (y + 12) + "px";
    tip.style.display = "block";
  }};
  const hide = () => {{ tip.style.display = "none"; }};
  document.querySelectorAll(".data-point").forEach((el) => {{
    el.addEventListener("pointerenter", (ev) => show(el, ev.clientX, ev.clientY));
    el.addEventListener("pointermove", (ev) => show(el, ev.clientX, ev.clientY));
    el.addEventListener("pointerleave", hide);
    el.addEventListener("focus", () => {{
      const r = el.getBoundingClientRect();
      show(el, r.left + r.width / 2, r.top);
    }});
    el.addEventListener("blur", hide);
  }});
}})();
</script>
</body>
</html>
"""
