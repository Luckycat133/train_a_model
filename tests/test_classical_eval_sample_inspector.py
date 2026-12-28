"""Tests for pure-stdlib Classical Chinese sample quality & repetition inspector."""

from __future__ import annotations

import ast
import json
import os
import re
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "classical_eval" / "sample_inspector.py"

if str(REPO_ROOT / "scripts" / "classical_eval") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "classical_eval"))

import sample_inspector as si  # noqa: E402


def _write_json(path: Path, data: object) -> Path:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def test_inspect_r5_diagnose_shape(tmp_path: Path) -> None:
    sample_file = _write_json(
        tmp_path / "r5-treatment-diagnose-200.json",
        {
            "updates": 200,
            "sampling": {"temperature": 0.8},
            "stats": {
                "mean_rep4": 0.1,
                "rows": [
                    {
                        "prompt": "子曰：",
                        "continuation": "學而時習之，不亦說乎？",
                        "generated_tokens": 12,
                        "ended_eos": True,
                    }
                ],
            },
        },
    )
    json_out = tmp_path / "out.json"
    rc = si.main(["inspect", str(sample_file), "--json-out", str(json_out), "--json"])
    assert rc == 0
    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["schema_version"] == "classical-sample-inspection-v1"
    assert report["quality_passed"] is False
    assert report["updates"] == 200
    assert report["source"] == "r5-treatment-diagnose-200.json"
    assert report["summary"]["sample_count"] == 1


def test_inspect_legacy_samples_shape(tmp_path: Path) -> None:
    sample_file = _write_json(
        tmp_path / "shared-panel-samples-16500.json",
        {
            "updates": 16500,
            "samples": [
                {"prompt": "春眠", "text": "不覺曉，處處聞啼鳥。"},
                {"prompt": "秋風", "continuation": "蕭瑟起，木葉下。"},
            ],
        },
    )
    payload = si.load_sample_payload(str(sample_file))
    report = si.inspect_payload(payload, str(sample_file))
    assert report["updates"] == 16500
    assert report["summary"]["sample_count"] == 2


def test_inspect_items_and_rows_shapes(tmp_path: Path) -> None:
    items_file = _write_json(tmp_path / "items.json", {"items": [{"prompt": "p1", "text": "天地玄黃"}]})
    rows_file = _write_json(tmp_path / "rows.json", {"rows": [{"prompt": "p2", "text": "宇宙洪荒"}]})
    assert si.inspect_payload(si.load_sample_payload(str(items_file)), str(items_file))["summary"]["sample_count"] == 1
    assert si.inspect_payload(si.load_sample_payload(str(rows_file)), str(rows_file))["summary"]["sample_count"] == 1


def test_exact_rep4_and_rep8_math() -> None:
    # 8 non-whitespace chars: "ABCDABCD" -> 5 4-grams: ABCD, BCDA, CDAB, DABC, ABCD (excess=1, pos=5)
    row = si.analyze_continuation("p", "ABCDABCD")
    assert row["rep4"] == pytest.approx(1.0 / 5.0)
    assert row["distinct_4"] == pytest.approx(4.0 / 5.0)
    assert row["rep8"] == 0.0


def test_distinct_2_and_distinct_4() -> None:
    row = si.analyze_continuation("p", "ABAB")
    # 2-grams: AB, BA, AB (3 pos, 2 unique)
    assert row["distinct_2"] == pytest.approx(2.0 / 3.0)
    # 4-grams: ABAB (1 pos, 1 unique)
    assert row["distinct_4"] == pytest.approx(1.0)


def test_han_ratio_and_ext_a() -> None:
    # Extension A char \u3400 + \u4e00 + ASCII 'a' + '1'
    row = si.analyze_continuation("p", "\u3400\u4e00a1")
    assert row["han_char_count"] == 2
    assert row["char_count"] == 4
    assert row["han_ratio"] == pytest.approx(0.5)


def test_repeated_spans_across_newlines_and_punctuation() -> None:
    text = "天地玄黃\n，天地玄黃"
    row = si.analyze_continuation("p", text)
    assert len(row["repeated_4gram_spans"]) >= 2
    for start, end in row["repeated_4gram_spans"]:
        assert 0 <= start < end <= len(text)


def test_short_eos_detection() -> None:
    short_row = si.analyze_continuation("p", "道可道。", ended_eos=True)
    long_row = si.analyze_continuation("p", "道可道非常道名可名非常名天地萬物皆備於我矣子曰學而時習之不亦說乎。", ended_eos=True)
    assert short_row["short_eos"] is True
    assert short_row["flagged"] is True
    assert long_row["short_eos"] is False


def test_punctuation_and_sentence_count() -> None:
    row = si.analyze_continuation("p", "子曰：學而時習之。不亦說乎？")
    assert row["punctuation_count"] >= 2
    assert row["sentence_count"] == 2


def test_compare_alignment_and_relative_rep4_pct() -> None:
    base = {"updates": 100, "stats": {"rows": [{"prompt": "p1", "continuation": "ABCDABCDABCD"}]}}
    # Treatment has lower rep4
    treat = {"updates": 200, "stats": {"rows": [{"prompt": "p1", "continuation": "ABCDWXYZ"}]}}
    report = si.compare_payloads(base, "/tmp/base.json", treat, "/tmp/treat.json")
    assert report["schema_version"] == "classical-sample-comparison-v1"
    assert report["quality_passed"] is False
    assert report["summary"]["matched_count"] == 1
    assert report["summary"]["improved_rep4_prompts"] == 1
    assert report["summary"]["mean_rep4_delta"] < 0
    assert report["summary"]["mean_rep4_rel_pct"] < 0


def test_compare_unmatched_prompt_warning() -> None:
    base = {"stats": {"rows": [{"prompt": "p1", "continuation": "甲乙丙丁"}, {"prompt": "p2", "continuation": "戊己庚辛"}]}}
    treat = {"stats": {"rows": [{"prompt": "p1", "continuation": "甲乙丙丁"}]}}
    report = si.compare_payloads(base, "b.json", treat, "t.json")
    assert report["summary"]["matched_count"] == 1
    assert report["summary"]["pair_count"] == 2
    assert any("Unmatched baseline prompt: p2" in w for w in report["warnings"])


def test_compare_regressed_counter() -> None:
    base = {"stats": {"rows": [{"prompt": "p1", "continuation": "甲乙丙丁戊己庚辛"}]}}
    treat = {"stats": {"rows": [{"prompt": "p1", "continuation": "甲乙丙丁甲乙丙丁"}]}}
    report = si.compare_payloads(base, "b.json", treat, "t.json")
    assert report["summary"]["regressed_rep4_prompts"] == 1


def test_html_inspect_zero_cdn_and_color_scheme(tmp_path: Path) -> None:
    sample_file = _write_json(
        tmp_path / "s.json",
        {"stats": {"rows": [{"prompt": "p", "continuation": "天地玄黃天地玄黃"}]}},
    )
    html_out = tmp_path / "report.html"
    rc = si.main(["inspect", str(sample_file), "--html-out", str(html_out), "--no-color"])
    assert rc == 0
    content = html_out.read_text(encoding="utf-8")
    assert "color-scheme: dark light" in content
    assert "<mark" in content
    assert "quality_passed: false" in content
    assert re.search(r'<(?:script|link)[^>]+(?:src|href)=["\']https?://', content, re.I) is None


def test_html_xss_escaping(tmp_path: Path) -> None:
    payload = "<script>alert(1)</script>"
    sample_file = _write_json(
        tmp_path / "xss.json",
        {"stats": {"rows": [{"prompt": payload, "continuation": payload}]}},
    )
    html_out = tmp_path / "xss.html"
    rc = si.main(["inspect", str(sample_file), "--html-out", str(html_out), "--no-color"])
    assert rc == 0
    content = html_out.read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in content
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in content


def test_html_compare_two_column(tmp_path: Path) -> None:
    b = _write_json(tmp_path / "b.json", {"stats": {"rows": [{"prompt": "p", "continuation": "甲乙丙丁甲乙丙丁"}]}})
    t = _write_json(tmp_path / "t.json", {"stats": {"rows": [{"prompt": "p", "continuation": "甲乙丙丁戊己庚辛"}]}})
    html_out = tmp_path / "cmp.html"
    rc = si.main(["compare", str(b), str(t), "--html-out", str(html_out), "--no-color"])
    assert rc == 0
    content = html_out.read_text(encoding="utf-8")
    assert "grid-2" in content
    assert "quality_passed: false" in content


def test_basename_only_privacy_in_json_and_html(tmp_path: Path) -> None:
    secret_dir = tmp_path / "private_run_dir"
    secret_dir.mkdir()
    sample_file = _write_json(secret_dir / "samples.json", {"stats": {"rows": [{"prompt": "p", "continuation": "道可道"}]}})
    json_out = tmp_path / "rep.json"
    html_out = tmp_path / "rep.html"
    rc = si.main(["inspect", str(sample_file), "--json-out", str(json_out), "--html-out", str(html_out), "--no-color"])
    assert rc == 0
    assert str(secret_dir) not in json_out.read_text(encoding="utf-8")
    assert str(secret_dir) not in html_out.read_text(encoding="utf-8")


def test_reject_non_finite_json(tmp_path: Path) -> None:
    bad = tmp_path / "nan.json"
    bad.write_text('{"stats": {"rows": [{"prompt": "p", "continuation": NaN}]}}', encoding="utf-8")
    with pytest.raises(ValueError, match="Non-finite JSON"):
        si.load_sample_payload(str(bad))


def test_reject_symlink(tmp_path: Path) -> None:
    target = _write_json(tmp_path / "real.json", {"stats": {"rows": []}})
    link = tmp_path / "link.json"
    os.symlink(target, link)
    with pytest.raises(ValueError, match="symlink"):
        si.load_sample_payload(str(link))


def test_terminal_no_color_brackets() -> None:
    report = si.inspect_payload({"stats": {"rows": [{"prompt": "p", "continuation": "天地玄黃天地玄黃"}]}}, "s.json")
    rendered = si.render_inspect_terminal(report, use_color=False)
    assert "[!" in rendered and "!]" in rendered
    assert "quality_passed=false" in rendered


def test_terminal_color_ansi() -> None:
    report = si.inspect_payload({"stats": {"rows": [{"prompt": "p", "continuation": "天地玄黃天地玄黃"}]}}, "s.json")
    rendered = si.render_inspect_terminal(report, use_color=True)
    assert "\x1b[" in rendered


def test_quality_passed_invariant_across_outputs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    f = _write_json(tmp_path / "s.json", {"stats": {"rows": [{"prompt": "p", "continuation": "道可道"}]}})
    rc = si.main(["inspect", str(f), "--no-color"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "quality_passed=false" in out


def test_pure_stdlib_and_py39_compatibility() -> None:
    tree = ast.parse(SCRIPT_PATH.read_text(encoding="utf-8"))
    forbidden_imports = {"torch", "numpy", "scipy", "pandas", "requests"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top not in forbidden_imports
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            assert top not in forbidden_imports
            if node.module == "hashlib":
                assert all(a.name != "file_digest" for a in node.names)
            if node.module == "itertools":
                assert all(a.name != "pairwise" for a in node.names)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "zip":
            assert not any(kw.arg == "strict" for kw in node.keywords)


def test_merged_rep8_spans_preserve_rep8_classification() -> None:
    text = "天地玄黃宇宙洪荒日月盈昃天地玄黃宇宙洪荒日月盈昃"
    report = si.inspect_payload({"stats": {"rows": [{"prompt": "p", "continuation": text}]}}, "rep8.json")
    row = report["rows"][0]
    assert row["rep8"] > 0.0
    html_out = si.render_inspect_html(report)
    assert '<mark class="rep8">' in html_out
    ansi_out = si.render_inspect_terminal(report, use_color=True)
    assert "\x1b[41;97m" in ansi_out


def test_empty_sample_list_and_bool_int_guards() -> None:
    empty_report = si.inspect_payload({"updates": True, "stats": {"rows": []}}, "empty.json")
    assert empty_report["updates"] is None
    assert empty_report["summary"]["sample_count"] == 0
    assert empty_report["quality_passed"] is False

    bool_row_report = si.inspect_payload(
        {"updates": False, "stats": {"rows": [{"prompt": "p", "continuation": "道可道", "generated_tokens": True}]}},
        "bools.json",
    )
    assert bool_row_report["updates"] is None
    assert bool_row_report["rows"][0]["char_count"] == 3


def test_compare_duplicate_prompts_fifo_alignment() -> None:
    base = {"stats": {"rows": [{"prompt": "同題", "continuation": "甲乙丙丁甲乙丙丁"}, {"prompt": "同題", "continuation": "子丑寅卯辰巳午未"}]}}
    treat = {"stats": {"rows": [{"prompt": "同題", "continuation": "一二三四五六七八"}, {"prompt": "同題", "continuation": "天地玄黃宇宙洪荒"}]}}
    cmp_rep = si.compare_payloads(base, "base.json", treat, "treat.json")
    assert cmp_rep["summary"]["pair_count"] == 2
    assert cmp_rep["summary"]["matched_count"] == 2
    assert cmp_rep["warnings"] == []
    assert cmp_rep["pairs"][0]["baseline"]["continuation"] == "甲乙丙丁甲乙丙丁"
    assert cmp_rep["pairs"][0]["treatment"]["continuation"] == "一二三四五六七八"


def test_trad_simp_pairs_disjoint_and_size() -> None:
    assert len(si.TRAD_SIMP_PAIRS) >= 60
    assert len(si.TRAD_DISTINCTIVE_CHARS) == len(si.TRAD_SIMP_PAIRS)
    assert len(si.SIMP_DISTINCTIVE_CHARS) == len(si.TRAD_SIMP_PAIRS)
    assert si.TRAD_DISTINCTIVE_CHARS.isdisjoint(si.SIMP_DISTINCTIVE_CHARS)


def test_analyze_script_profile_cases() -> None:
    trad = si.analyze_script_profile("學而時習之，書說萬國來朝。")
    assert trad["trad_hits"] > 0
    assert trad["simp_hits"] == 0
    assert trad["trad_ratio"] == 1.0
    assert trad["script_label"] == "traditional"
    assert trad["han_ratio"] > 0.5

    simp = si.analyze_script_profile("学而时习之，书说万国来朝。")
    assert simp["simp_hits"] > 0
    assert simp["trad_hits"] == 0
    assert simp["trad_ratio"] == 0.0
    assert simp["script_label"] == "simplified"

    mixed = si.analyze_script_profile("學而时习之，書说万國")
    assert mixed["script_label"] == "mixed"
    assert mixed["trad_ratio"] is not None
    assert 0.2 < mixed["trad_ratio"] < 0.8

    neutral = si.analyze_script_profile("abc 123 !!")
    assert neutral["trad_hits"] == 0
    assert neutral["simp_hits"] == 0
    assert neutral["trad_ratio"] is None
    assert neutral["script_label"] == "neutral"
    assert neutral["han_chars"] == 0
    assert neutral["han_ratio"] == 0.0

    empty = si.analyze_script_profile("   ")
    assert empty["non_ws_chars"] == 0
    assert empty["han_ratio"] == 0.0
    assert empty["script_label"] == "neutral"


def test_inspect_and_compare_orthography_and_eos_rate(tmp_path: Path) -> None:
    base = {"stats": {"rows": [{"prompt": "p1", "continuation": "學而時習之，書說萬國。", "ended_eos": True}]}}
    treat = {"stats": {"rows": [{"prompt": "p1", "continuation": "学而时习之，书说万国。", "ended_eos": False}]}}
    base_rep = si.inspect_payload(base, "b.json")
    assert base_rep["quality_passed"] is False
    assert base_rep["rows"][0]["script_profile"]["script_label"] == "traditional"
    assert base_rep["summary"]["script_profile"]["script_label"] == "traditional"
    assert base_rep["summary"]["eos_rate"] == 1.0

    no_eos_rep = si.inspect_payload({"stats": {"rows": [{"prompt": "p1", "continuation": "道可道"}]}}, "n.json")
    assert no_eos_rep["summary"]["eos_rate"] is None

    cmp_rep = si.compare_payloads(base, "b.json", treat, "t.json")
    assert cmp_rep["quality_passed"] is False
    assert cmp_rep["summary"]["baseline_script_profile"]["script_label"] == "traditional"
    assert cmp_rep["summary"]["treatment_script_profile"]["script_label"] == "simplified"
    assert cmp_rep["summary"]["baseline_eos_rate"] == 1.0
    assert cmp_rep["summary"]["treatment_eos_rate"] == 0.0

    term_inspect = si.render_inspect_terminal(base_rep, use_color=False)
    assert "script=traditional" in term_inspect
    assert "eos_rate=1.0000" in term_inspect

    html_inspect = si.render_inspect_html(base_rep)
    assert "traditional" in html_inspect
    assert "1.0000" in html_inspect

    term_cmp = si.render_compare_terminal(cmp_rep, use_color=False)
    assert "base_script=traditional" in term_cmp
    assert "treat_script=simplified" in term_cmp

    html_cmp = si.render_compare_html(cmp_rep)
    assert "traditional" in html_cmp
    assert "simplified" in html_cmp


def test_eos_rate_partial_bool_and_non_bool_values() -> None:
    partial = si.inspect_payload(
        {
            "stats": {
                "rows": [
                    {"prompt": "p1", "continuation": "道可道", "ended_eos": True},
                    {"prompt": "p2", "continuation": "仁義"},
                ]
            }
        },
        "partial.json",
    )
    assert partial["rows"][0]["ended_eos"] is True
    assert partial["rows"][1]["ended_eos"] is False
    assert partial["summary"]["eos_rate"] == 1.0

    non_bool = si.inspect_payload(
        {
            "stats": {
                "rows": [
                    {"prompt": "p1", "continuation": "道可道", "ended_eos": "false"},
                    {"prompt": "p2", "continuation": "仁義", "ended_eos": 1},
                ]
            }
        },
        "non_bool.json",
    )
    assert non_bool["rows"][0]["ended_eos"] is False
    assert non_bool["rows"][1]["ended_eos"] is False
    assert non_bool["summary"]["eos_rate"] is None

