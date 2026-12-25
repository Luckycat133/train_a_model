"""Tests for the zero-dependency classical_eval HTML dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.classical_eval.dashboard import (
    SCHEMA_VERSION,
    DashboardError,
    build_dashboard_model,
    main,
    render_dashboard_html,
    write_dashboard,
)
from scripts.classical_eval.milestone_comparator import compare_milestones


def _receipt(step: int, run_id: str, old_ppl: float, new_ppl: float, *, runtime: dict | None = None) -> dict:
    rec: dict = {
        "step": step,
        "run_id": run_id,
        "splits": {
            "old": {"nll": 1.2, "ppl": old_ppl, "targets": 1000, "sha256": "a" * 64},
            "new": {"nll": 1.4, "ppl": new_ppl, "targets": 1000, "sha256": "b" * 64},
        },
    }
    if runtime is not None:
        rec["runtime"] = runtime
    return rec


def _sample_comparison(*, cross_runtime: bool = False, with_parent: bool = True) -> dict:
    parent = (
        _receipt(0, "parent-run", 10.0, 12.0, runtime={"torch_version": "2.4.0", "device_name": "CPU"})
        if with_parent
        else None
    )
    target_rt = {"torch_version": "2.5.0", "device_name": "T4"} if cross_runtime else ({"torch_version": "2.4.0", "device_name": "CPU"} if with_parent else None)
    milestones = [
        _receipt(100, "run-100", 9.5, 11.4, runtime=target_rt),
        _receipt(200, "run-200", 8.8, 10.6, runtime=target_rt),
        _receipt(300, "run-300", 8.5, 10.2, runtime=target_rt),
    ]
    return compare_milestones(milestones, parent=parent)


def test_schema_and_determinism() -> None:
    cmp_data = _sample_comparison()
    m1 = build_dashboard_model(cmp_data, title="Test Dash")
    m2 = build_dashboard_model(cmp_data, title="Test Dash")
    assert m1["schema_version"] == SCHEMA_VERSION
    assert m1 == m2
    assert m1["dashboard_sha256"] == m2["dashboard_sha256"]
    assert len(m1["dashboard_sha256"]) == 64


def test_quality_passed_always_false() -> None:
    cmp_data = _sample_comparison()
    cmp_data["quality_passed"] = True
    model = build_dashboard_model(cmp_data)
    assert model["quality_passed"] is False
    html_out = render_dashboard_html(model)
    assert "quality_passed: false" in html_out


def test_cross_runtime_badge_and_advisory() -> None:
    cmp_data = _sample_comparison(cross_runtime=True, with_parent=True)
    model = build_dashboard_model(cmp_data)
    assert model["cross_runtime_reference"] is True
    html_out = render_dashboard_html(model)
    assert "cross_runtime_reference: true" in html_out
    assert "Cross-runtime reference detected" in html_out


def test_svg_charts_with_and_without_parent() -> None:
    with_parent = render_dashboard_html(build_dashboard_model(_sample_comparison(with_parent=True)))
    assert 'id="chart-old-ppl"' in with_parent
    assert 'id="chart-new-ppl"' in with_parent
    assert 'role="img"' in with_parent
    assert "Parent 10.00" in with_parent
    assert "best-point" in with_parent

    without_parent = render_dashboard_html(build_dashboard_model(_sample_comparison(with_parent=False)))
    assert 'id="chart-old-ppl"' in without_parent
    assert "Parent " not in without_parent


def test_zero_external_links_and_color_scheme() -> None:
    html_out = render_dashboard_html(build_dashboard_model(_sample_comparison()))
    lower = html_out.lower()
    assert "https://" not in lower
    assert "http://" not in lower
    assert '<meta name="color-scheme" content="dark light">' in html_out
    assert "color-scheme: dark light;" in html_out
    assert "@media (prefers-color-scheme: light)" in html_out
    assert "@supports (color: light-dark(white, black))" in html_out
    assert "#0b1018" in html_out
    assert "#121a26" in html_out
    assert "#10b981" in html_out
    assert "#f59e0b" in html_out
    assert "#f43f5e" in html_out


def test_xss_escaping_in_title_run_id_and_script() -> None:
    cmp_data = _sample_comparison()
    cmp_data["milestones"][-1]["run_id"] = '<img src=x onerror="alert(1)">'
    model = build_dashboard_model(cmp_data, title='<script>alert("xss")</script>')
    html_out = render_dashboard_html(model)
    assert "<script>alert" not in html_out
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_out
    assert '&lt;img src=x onerror=&quot;alert(1)&quot;&gt;' in html_out
    assert "</script><script>" not in html_out


def test_responsive_table_semantics() -> None:
    html_out = render_dashboard_html(build_dashboard_model(_sample_comparison()))
    assert '<div tabindex="0" role="region" aria-labelledby="milestones-caption" class="table-wrapper">' in html_out
    assert "container-type: inline-size;" in html_out
    assert "@container (width < 600px)" in html_out
    assert "position: sticky; top: 0;" in html_out
    assert "position: sticky; left: 0;" in html_out


def test_optional_ablation_and_quota_sections() -> None:
    quota = {
        "schema_version": "t4-quota-summary-v1",
        "timezone": "UTC",
        "event_count": 3,
        "counts": {"limit": 1, "t4_granted": 2},
        "closed_observation_intervals": [{"gap_minutes": 45.0, "basis": "observed_ledger_pair"}],
        "non_limit_disconnect_streak": 0,
        "fixed_reset_time_known": False,
        "valid": True,
    }
    ablation = {
        "label": "HAN Local Ablation",
        "arms": [
            {"name": "control", "rep4_mean": 12.0},
            {"name": "han_local", "rep4_mean": 9.0},
        ],
    }
    model = build_dashboard_model(_sample_comparison(), quota_summary=quota, ablation_summary=ablation)
    html_out = render_dashboard_html(model)
    assert "HAN Local Ablation" in html_out
    assert "control" in html_out
    assert "han_local" in html_out
    assert "Quota Ledger Summary" in html_out
    assert "fixed_reset_time_known" in html_out


def test_write_dashboard_atomic_and_overwrite_refusal(tmp_path: Path) -> None:
    out = tmp_path / "dash.html"
    html_out = render_dashboard_html(build_dashboard_model(_sample_comparison()))
    write_dashboard(html_out, out, overwrite=False)
    assert out.read_text(encoding="utf-8") == html_out

    with pytest.raises(DashboardError, match="refusing to overwrite"):
        write_dashboard(html_out, out, overwrite=False)

    write_dashboard(html_out + "\n", out, overwrite=True)
    assert out.read_text(encoding="utf-8").endswith("\n")


def test_model_validation_errors() -> None:
    with pytest.raises(DashboardError):
        build_dashboard_model({"schema_version": "wrong"})
    with pytest.raises(DashboardError):
        render_dashboard_html({"schema_version": "wrong"})


def test_cli_with_comparison_and_json_out(tmp_path: Path) -> None:
    cmp_path = tmp_path / "cmp.json"
    cmp_path.write_text(json.dumps(_sample_comparison()), encoding="utf-8")
    out_html = tmp_path / "out.html"
    out_json = tmp_path / "model.json"

    rc = main(["--comparison", str(cmp_path), "--out", str(out_html), "--json-out", str(out_json)])
    assert rc == 0
    assert out_html.exists()
    assert out_json.exists()
    loaded_model = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded_model["schema_version"] == SCHEMA_VERSION


def test_cli_with_milestones_and_parent(tmp_path: Path) -> None:
    parent_path = tmp_path / "parent.json"
    m1_path = tmp_path / "m1.json"
    m2_path = tmp_path / "m2.json"
    parent_path.write_text(json.dumps(_receipt(0, "p", 10.0, 12.0)), encoding="utf-8")
    m1_path.write_text(json.dumps(_receipt(100, "r1", 9.2, 11.0)), encoding="utf-8")
    m2_path.write_text(json.dumps(_receipt(200, "r2", 8.5, 10.1)), encoding="utf-8")
    out_html = tmp_path / "dash.html"

    rc = main(["--milestones", str(m1_path), str(m2_path), "--parent", str(parent_path), "--out", str(out_html)])
    assert rc == 0
    assert "Parent 10.00" in out_html.read_text(encoding="utf-8")


def test_cli_error_exit_code_2(tmp_path: Path) -> None:
    out_html = tmp_path / "dash.html"
    rc = main(["--out", str(out_html)])
    assert rc == 2


def test_cli_overwrite_flag(tmp_path: Path) -> None:
    cmp_path = tmp_path / "cmp.json"
    cmp_path.write_text(json.dumps(_sample_comparison()), encoding="utf-8")
    out_html = tmp_path / "out.html"
    assert main(["--comparison", str(cmp_path), "--out", str(out_html)]) == 0
    assert main(["--comparison", str(cmp_path), "--out", str(out_html)]) == 2
    assert main(["--comparison", str(cmp_path), "--out", str(out_html), "--overwrite"]) == 0


def test_quota_and_ablation_type_errors() -> None:
    cmp_data = _sample_comparison()
    with pytest.raises(DashboardError):
        build_dashboard_model(cmp_data, quota_summary="bad")  # type: ignore[arg-type]
    with pytest.raises(DashboardError):
        build_dashboard_model(cmp_data, ablation_summary="bad")  # type: ignore[arg-type]


def test_ablation_legacy_control_treatment_keys() -> None:
    ablation = {"control_rep4": 10.0, "treatment_rep4": 7.5}
    model = build_dashboard_model(_sample_comparison(), ablation_summary=ablation)
    assert model["ablation_summary"]["rep4_reduction_pct"] == 25.0


def test_kpi_values_and_best_steps() -> None:
    model = build_dashboard_model(_sample_comparison())
    assert model["kpis"]["latest_step"] == 300
    assert model["kpis"]["best_old_ppl"]["step"] == 300
    assert model["kpis"]["best_new_ppl"]["step"] == 300
    assert model["kpis"]["milestone_count"] == 3


def test_single_milestone_svg_rendering() -> None:
    cmp_data = compare_milestones([_receipt(50, "only", 9.0, 11.0)])
    html_out = render_dashboard_html(build_dashboard_model(cmp_data))
    assert 'id="chart-old-ppl"' in html_out
    assert 'id="chart-new-ppl"' in html_out


def test_svg_x_tick_spacing_avoids_overlap_on_14_milestones() -> None:
    import re as _re

    steps = [200, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10056, 11056, 12056, 13056]
    milestones = [_receipt(s, "r5-syn", 47.0 - i * 0.08, 253.0 - i * 0.25) for i, s in enumerate(steps)]
    parent = _receipt(16056, "r4-parent", 46.9, 250.9)
    html_out = render_dashboard_html(build_dashboard_model(compare_milestones(milestones, parent=parent)))
    chart_block = html_out.split('id="chart-old-ppl"')[1].split("</svg>")[0]
    xs = [float(x) for x in _re.findall(r'<text x="([0-9.]+)"[^>]*class="axis-text x-tick">', chart_block)]
    assert len(xs) >= 2
    for a, b in zip(xs, xs[1:]):
        assert b - a >= 55.9
    assert '<rect x=' in chart_block


def test_ablation_pct_alias_fields() -> None:
    ablation = {
        "control_name": "control (rep_w=0.0)",
        "treatment_name": "han_local (rep_w=0.1)",
        "control_rep4_pct": 1.183,
        "treatment_rep4_pct": 0.610,
        "rep4_reduction_pct": 48.5,
    }
    model = build_dashboard_model(_sample_comparison(), ablation_summary=ablation)
    assert len(model["ablation_summary"]["arms"]) == 2
    assert model["ablation_summary"]["rep4_reduction_pct"] == 48.5
    html_out = render_dashboard_html(model)
    assert "han_local (rep_w=0.1)" in html_out
    assert "48.5" in html_out
