"""Pure-stdlib unit and CLI tests for scripts.classical_eval.panel_regression."""

from __future__ import annotations

import ast
import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import pytest

from scripts.classical_eval import panel_regression, panels

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "scripts" / "classical_eval" / "panel_regression.py"

STDLIB_TOP_LEVEL = {
    "__future__",
    "argparse",
    "hashlib",
    "json",
    "math",
    "os",
    "pathlib",
    "re",
    "sys",
    "tempfile",
    "typing",
}

LONG_CLEAN_TEXT = (
    "天地玄黃，宇宙洪荒。日月盈昃，辰宿列張。寒來暑往，秋收冬藏。"
    "閏餘成歲，律呂調陽。雲騰致雨，露結為霜。金生麗水，玉出崑岡。"
    "劍號巨闕，珠稱夜光。果珍李柰，菜重芥薑。海鹹河淡，鱗潛羽翔。"
    "龍師火帝，鳥官人皇。始制文字，乃服衣裳。推位讓國，有虞陶唐。"
    "弔民伐罪，周發殷湯。坐朝問道，垂拱平章。愛育黎首，臣伏戎羌。"
    "遐邇一體，率賓歸王。鳴鳳在竹，白駒食場。化被草木，賴及萬方。"
)
LOOP_TEXT = "子曰學而時習之子曰學而時習之子曰學而時習之子曰學而時習之。"
SHORT_TEXT = "學而時習之。"
PERIODIC_TEXT = "道可道非常道，道可道非常道，道可道非常道，道可道非常道。"
BOOK_TITLE_TEXT = "《論語》與《論語》及《論語》皆言《論語》之義。"
ALT_TEMPLATE_TEXT = "甲為仁者，乙為義者，甲為仁者，乙為義者，甲為仁者。"
REFRAIN_TEXT = (
    "春風拂柳皆安樂也，夏雨潤荷皆安樂矣，"
    "秋月映松皆安樂乎，冬雪覆梅皆安樂哉。"
)


def _make_sample(
    prompt: str,
    continuation: str,
    *,
    seed: Optional[int] = 0,
    ended_eos: Optional[bool] = None,
) -> Dict[str, Any]:
    row: Dict[str, Any] = {"prompt": prompt, "continuation": continuation}
    if seed is not None:
        row["seed"] = seed
    if ended_eos is not None:
        row["ended_eos"] = ended_eos
    return row


def test_pure_stdlib_ast_imports() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    top_level: set = set()
    scripts_imports: set = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_level.add(alias.name.split(".")[0])
                if alias.name.startswith("scripts"):
                    scripts_imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level.add(node.module.split(".")[0])
            if node.module.startswith("scripts"):
                for alias in node.names:
                    scripts_imports.add(f"{node.module}.{alias.name}")

    forbidden = {"torch", "numpy", "scipy", "src"}
    assert not (top_level & forbidden), f"forbidden imports found: {top_level & forbidden}"
    assert top_level.issubset(STDLIB_TOP_LEVEL | {"scripts"}), f"unexpected imports: {top_level}"
    assert scripts_imports == {"scripts.classical_eval.panels"}


def test_real_panels_diagnose_triggers_all_six_cues_without_mocks() -> None:
    # Sanity-check each synthetic continuation directly against real panels.diagnose()
    assert panels.diagnose(LONG_CLEAN_TEXT)["flags"] == []
    assert panels.diagnose(LOOP_TEXT)["priority"] == "loop"
    assert "periodic_review" in panels.diagnose(PERIODIC_TEXT)["flags"]
    assert "book_title_dense" in panels.diagnose(BOOK_TITLE_TEXT)["flags"]
    assert "alternating_template" in panels.diagnose(ALT_TEMPLATE_TEXT)["flags"]
    assert "refrain_repeat" in panels.diagnose(REFRAIN_TEXT)["flags"]

    samples = [
        _make_sample("p_clean", LONG_CLEAN_TEXT, seed=1, ended_eos=False),
        _make_sample("p_loop", LOOP_TEXT, seed=2, ended_eos=False),
        _make_sample("p_short", SHORT_TEXT, seed=3),
        _make_sample("p_periodic", PERIODIC_TEXT, seed=4, ended_eos=False),
        _make_sample("p_title", BOOK_TITLE_TEXT, seed=5, ended_eos=False),
        _make_sample("p_alt", ALT_TEMPLATE_TEXT, seed=6, ended_eos=False),
        _make_sample("p_refrain", REFRAIN_TEXT, seed=7, ended_eos=False),
    ]

    snap = panel_regression.analyze_panel_snapshot(
        samples,
        checkpoint_id="ckpt-0100",
        updates=100,
    )

    assert snap["format"] == "classical-panel-snapshot-v1"
    assert snap["quality_passed"] is False
    assert snap["sample_count"] == 7
    assert snap["prompt_count"] == 7
    assert set(snap["cue_counts"].keys()) == set(panel_regression.TRACKED_CUES)
    assert set(snap["cue_rates"].keys()) == set(panel_regression.TRACKED_CUES)

    for cue in panel_regression.TRACKED_CUES:
        assert snap["cue_counts"][cue] >= 1, f"expected cue {cue!r} to trigger via real panels.diagnose()"
        assert snap["cue_rates"][cue] == pytest.approx(snap["cue_counts"][cue] / 7.0)

    by_prompt = {row["prompt"]: row for row in snap["samples"]}
    assert not any(by_prompt["p_clean"]["cues"].values())
    assert by_prompt["p_short"]["cues"]["short_eos"] is True
    assert by_prompt["p_refrain"]["cues"]["refrain_repeat"] is True
    assert by_prompt["p_alt"]["cues"]["alternating_template"] is True
    assert by_prompt["p_title"]["cues"]["book_title_dense"] is True
    assert by_prompt["p_periodic"]["cues"]["periodic_review"] is True
    assert by_prompt["p_loop"]["cues"]["loop"] is True

    assert set(snap["rep4"].keys()) == {"mean", "median", "min", "max"}
    assert snap["rep4"]["min"] == pytest.approx(0.0)
    assert snap["rep4"]["max"] == pytest.approx(panels.diagnose(LOOP_TEXT)["grams"]["4"]["rate"])


def test_snapshot_order_independence_and_explicit_prompt_order() -> None:
    s_a = _make_sample("p2", SHORT_TEXT, seed=1, ended_eos=True)
    s_b = _make_sample("p1", LONG_CLEAN_TEXT, seed=1, ended_eos=False)

    snap_ab = panel_regression.analyze_panel_snapshot([s_a, s_b], checkpoint_id="ckpt-1", updates=50)
    snap_ba = panel_regression.analyze_panel_snapshot([s_b, s_a], checkpoint_id="ckpt-1", updates=50)
    assert snap_ab["snapshot_sha256"] == snap_ba["snapshot_sha256"]
    assert snap_ab["prompts"] == ["p1", "p2"]

    snap_ordered = panel_regression.analyze_panel_snapshot(
        {"rows": [s_b, s_a]},
        checkpoint_id="ckpt-1",
        updates=50,
        prompts=["p2", "p1"],
    )
    assert [s["prompt"] for s in snap_ordered["samples"]] == ["p2", "p1"]
    assert snap_ordered["prompts"] == ["p2", "p1"]


def test_short_eos_explicit_flag_vs_han_threshold() -> None:
    short_no_flag = _make_sample("p1", SHORT_TEXT, seed=1)
    short_false_flag = _make_sample("p2", SHORT_TEXT, seed=1, ended_eos=False)
    long_true_flag = _make_sample("p3", LONG_CLEAN_TEXT, seed=1, ended_eos=True)

    snap = panel_regression.analyze_panel_snapshot(
        [short_no_flag, short_false_flag, long_true_flag],
        checkpoint_id="ckpt-eos",
        updates=10,
        short_han_threshold=50,
    )
    by_p = {s["prompt"]: s for s in snap["samples"]}
    assert by_p["p1"]["cues"]["short_eos"] is True
    assert by_p["p2"]["cues"]["short_eos"] is False
    assert by_p["p3"]["cues"]["short_eos"] is True
    assert snap["cue_counts"]["short_eos"] == 2


def test_analyze_panel_snapshot_strict_validation() -> None:
    rows = [_make_sample("p1", LONG_CLEAN_TEXT, seed=1)]

    with pytest.raises(panel_regression.PanelRegressionError) as exc:
        panel_regression.analyze_panel_snapshot(rows, checkpoint_id="ckpt", updates=True)
    assert exc.value.code == "invalid-updates"

    with pytest.raises(panel_regression.PanelRegressionError) as exc:
        panel_regression.analyze_panel_snapshot(rows, checkpoint_id="ckpt", updates=0)
    assert exc.value.code == "invalid-updates"

    with pytest.raises(panel_regression.PanelRegressionError) as exc:
        panel_regression.analyze_panel_snapshot(rows, checkpoint_id="ckpt", updates=10, short_han_threshold=False)
    assert exc.value.code == "invalid-threshold"

    with pytest.raises(panel_regression.PanelRegressionError) as exc:
        panel_regression.analyze_panel_snapshot(rows, checkpoint_id="   ", updates=10)
    assert exc.value.code == "invalid-checkpoint-id"

    with pytest.raises(panel_regression.PanelRegressionError) as exc:
        panel_regression.analyze_panel_snapshot([], checkpoint_id="ckpt", updates=10)
    assert exc.value.code == "empty-samples"

    with pytest.raises(panel_regression.PanelRegressionError) as exc:
        panel_regression.analyze_panel_snapshot([rows[0], copy.deepcopy(rows[0])], checkpoint_id="ckpt", updates=10)
    assert exc.value.code == "duplicate-sample-key"

    with pytest.raises(panel_regression.PanelRegressionError) as exc:
        panel_regression.analyze_panel_snapshot(rows, checkpoint_id="ckpt", updates=10, prompts=["p1", "p2"])
    assert exc.value.code == "prompt-coverage-mismatch"

    with pytest.raises(panel_regression.PanelRegressionError) as exc:
        panel_regression.analyze_panel_snapshot(
            [{"prompt": "p1", "continuation": LONG_CLEAN_TEXT, "ended_eos": "yes"}],
            checkpoint_id="ckpt",
            updates=10,
        )
    assert exc.value.code == "invalid-ended-eos"

    with pytest.raises(panel_regression.PanelRegressionError) as exc:
        panel_regression.analyze_panel_snapshot(
            [{"prompt": "p1", "continuation": LONG_CLEAN_TEXT, "seed": True}],
            checkpoint_id="ckpt",
            updates=10,
        )
    assert exc.value.code == "invalid-seed"


def test_compare_panel_snapshots_paired_multi_seed_and_same_updates() -> None:
    base_samples = [
        _make_sample("p1", LOOP_TEXT, seed=1, ended_eos=False),
        _make_sample("p1", LONG_CLEAN_TEXT, seed=2, ended_eos=False),
        _make_sample("p2", LONG_CLEAN_TEXT, seed=1, ended_eos=False),
        _make_sample("p2", REFRAIN_TEXT, seed=2, ended_eos=False),
    ]
    cand_samples = [
        _make_sample("p1", LONG_CLEAN_TEXT, seed=1, ended_eos=False),
        _make_sample("p1", LONG_CLEAN_TEXT, seed=2, ended_eos=False),
        _make_sample("p2", BOOK_TITLE_TEXT, seed=1, ended_eos=False),
        _make_sample("p2", REFRAIN_TEXT, seed=2, ended_eos=False),
    ]

    # Same updates allowed for paired arm comparison (e.g. control vs treatment)
    base_snap = panel_regression.analyze_panel_snapshot(base_samples, checkpoint_id="arm-control", updates=500)
    cand_snap = panel_regression.analyze_panel_snapshot(cand_samples, checkpoint_id="arm-treatment", updates=500)

    comp = panel_regression.compare_panel_snapshots(base_snap, cand_snap)
    assert comp["format"] == "classical-panel-comparison-v1"
    assert comp["quality_passed"] is False
    assert comp["pair_count"] == 4
    assert len(comp["comparison_sha256"]) == 64

    loop_cue = comp["cues"]["loop"]
    assert loop_cue["baseline"] == 1
    assert loop_cue["candidate"] == 0
    assert loop_cue["resolved"] == 1
    assert loop_cue["added"] == 0
    assert loop_cue["unchanged"] == 3
    assert loop_cue["unchanged_flagged"] == 0
    assert loop_cue["unchanged_clean"] == 3
    assert loop_cue["net_delta"] == -1
    assert "loop" in comp["improved_cues"]

    title_cue = comp["cues"]["book_title_dense"]
    assert title_cue["baseline"] == 0
    assert title_cue["candidate"] == 1
    assert title_cue["added"] == 1
    assert title_cue["net_delta"] == 1
    assert "book_title_dense" in comp["regressed_cues"]

    refrain_cue = comp["cues"]["refrain_repeat"]
    assert refrain_cue["unchanged"] == 4
    assert refrain_cue["unchanged_flagged"] == 1
    assert refrain_cue["unchanged_clean"] == 3
    assert "refrain_repeat" in comp["unchanged_cues"]

    assert comp["by_prompt"]["p1"]["sample_count"] == 2
    assert comp["by_prompt"]["p1"]["cues"]["loop"] == {"resolved": 1, "added": 0, "unchanged": 1}
    assert comp["by_prompt"]["p1"]["rep4_mean_delta"] < 0.0
    assert comp["by_prompt"]["p2"]["cues"]["book_title_dense"] == {"resolved": 0, "added": 1, "unchanged": 1}
    assert comp["rep4"]["mean_delta"] < 0.0


def test_compare_panel_snapshots_tamper_inconsistency_and_mismatch_guards() -> None:
    base_snap = panel_regression.analyze_panel_snapshot(
        [_make_sample("p1", LONG_CLEAN_TEXT, seed=1, ended_eos=False)],
        checkpoint_id="base",
        updates=100,
    )
    cand_snap = panel_regression.analyze_panel_snapshot(
        [_make_sample("p1", LOOP_TEXT, seed=1, ended_eos=False)],
        checkpoint_id="cand",
        updates=200,
    )

    tampered = copy.deepcopy(cand_snap)
    tampered["cue_counts"]["loop"] = 99
    with pytest.raises(panel_regression.PanelRegressionError) as exc:
        panel_regression.compare_panel_snapshots(base_snap, tampered)
    assert exc.value.code == "tampered-snapshot"

    # Even if snapshot_sha256 is stripped, spoofed aggregate counts must be rejected
    unsigned_spoof = copy.deepcopy(cand_snap)
    unsigned_spoof.pop("snapshot_sha256")
    unsigned_spoof["cue_counts"]["loop"] = 0
    with pytest.raises(panel_regression.PanelRegressionError) as exc:
        panel_regression.compare_panel_snapshots(base_snap, unsigned_spoof)
    assert exc.value.code == "inconsistent-snapshot"

    bad_quality = copy.deepcopy(cand_snap)
    bad_quality["quality_passed"] = True
    with pytest.raises(panel_regression.PanelRegressionError) as exc:
        panel_regression.compare_panel_snapshots(base_snap, bad_quality)
    assert exc.value.code == "invalid-quality-flag"

    other_cand = panel_regression.analyze_panel_snapshot(
        [_make_sample("p99", LONG_CLEAN_TEXT, seed=1, ended_eos=False)],
        checkpoint_id="cand-other",
        updates=200,
    )
    with pytest.raises(panel_regression.PanelRegressionError) as exc:
        panel_regression.compare_panel_snapshots(base_snap, other_cand)
    assert exc.value.code == "sample-key-mismatch"


def test_summarize_panel_trend_trajectories_and_worst_regression() -> None:
    # Step 100 -> 200: loop improves (1 -> 0); Step 200 -> 300: book_title + refrain regress (2 events)
    # Step 300 -> 400: book_title improves (1 -> 0) -> mixed trajectory for book_title_dense
    s1 = panel_regression.analyze_panel_snapshot(
        [
            _make_sample("p1", LOOP_TEXT, seed=1, ended_eos=False),
            _make_sample("p2", LONG_CLEAN_TEXT, seed=1, ended_eos=False),
        ],
        checkpoint_id="c1",
        updates=100,
    )
    s2 = panel_regression.analyze_panel_snapshot(
        [
            _make_sample("p1", LONG_CLEAN_TEXT, seed=1, ended_eos=False),
            _make_sample("p2", LONG_CLEAN_TEXT, seed=1, ended_eos=False),
        ],
        checkpoint_id="c2",
        updates=200,
    )
    s3 = panel_regression.analyze_panel_snapshot(
        [
            _make_sample("p1", REFRAIN_TEXT, seed=1, ended_eos=False),
            _make_sample("p2", BOOK_TITLE_TEXT, seed=1, ended_eos=False),
        ],
        checkpoint_id="c3",
        updates=300,
    )
    s4 = panel_regression.analyze_panel_snapshot(
        [
            _make_sample("p1", REFRAIN_TEXT, seed=1, ended_eos=False),
            _make_sample("p2", LONG_CLEAN_TEXT, seed=1, ended_eos=False),
        ],
        checkpoint_id="c4",
        updates=400,
    )

    trend = panel_regression.summarize_panel_trend([s1, s2, s3, s4])
    assert trend["format"] == "classical-panel-trend-v1"
    assert trend["quality_passed"] is False
    assert trend["checkpoint_count"] == 4
    assert trend["updates_sequence"] == [100, 200, 300, 400]
    assert trend["checkpoint_ids"] == ["c1", "c2", "c3", "c4"]
    assert len(trend["step_comparisons"]) == 3
    assert len(trend["trend_sha256"]) == 64

    assert trend["cue_trajectory"]["loop"]["trend"] == "improving"
    assert trend["cue_trajectory"]["loop"]["monotonic_improving"] is True
    assert trend["cue_trajectory"]["refrain_repeat"]["trend"] == "regressing"
    assert trend["cue_trajectory"]["refrain_repeat"]["monotonic_regressing"] is True
    assert trend["cue_trajectory"]["book_title_dense"]["trend"] == "mixed"
    assert trend["cue_trajectory"]["alternating_template"]["trend"] == "flat"

    assert trend["worst_regression"] is not None
    assert trend["worst_regression"]["from_updates"] == 200
    assert trend["worst_regression"]["to_updates"] == 300
    assert trend["worst_regression"]["net_cue_regression_events"] == 2
    assert set(trend["worst_regression"]["regressed_cues"]) == {"book_title_dense", "refrain_repeat"}

    # Determinism check
    trend_again = panel_regression.summarize_panel_trend([s1, s2, s3, s4])
    assert trend["trend_sha256"] == trend_again["trend_sha256"]

    # Zero-regression trend sets worst_regression to None
    improving_only = panel_regression.summarize_panel_trend([s1, s2])
    assert improving_only["worst_regression"] is None
    assert improving_only["rep4_trajectory"]["monotonic_improving"] is True


def test_summarize_panel_trend_rejects_invalid_sequences() -> None:
    s1 = panel_regression.analyze_panel_snapshot(
        [_make_sample("p1", LONG_CLEAN_TEXT, seed=1, ended_eos=False)],
        checkpoint_id="c1",
        updates=100,
    )
    s1_dup = panel_regression.analyze_panel_snapshot(
        [_make_sample("p1", LONG_CLEAN_TEXT, seed=1, ended_eos=False)],
        checkpoint_id="c1b",
        updates=100,
    )
    s2 = panel_regression.analyze_panel_snapshot(
        [_make_sample("p1", LONG_CLEAN_TEXT, seed=1, ended_eos=False)],
        checkpoint_id="c2",
        updates=200,
    )
    s2_diff = panel_regression.analyze_panel_snapshot(
        [_make_sample("p_other", LONG_CLEAN_TEXT, seed=1, ended_eos=False)],
        checkpoint_id="c2-diff",
        updates=200,
    )

    with pytest.raises(panel_regression.PanelRegressionError) as exc:
        panel_regression.summarize_panel_trend([s1])
    assert exc.value.code == "insufficient-snapshots"

    with pytest.raises(panel_regression.PanelRegressionError) as exc:
        panel_regression.summarize_panel_trend([s1, s1_dup])
    assert exc.value.code == "non-monotonic-updates"

    with pytest.raises(panel_regression.PanelRegressionError) as exc:
        panel_regression.summarize_panel_trend([s2, s1])
    assert exc.value.code == "non-monotonic-updates"

    with pytest.raises(panel_regression.PanelRegressionError) as exc:
        panel_regression.summarize_panel_trend([s1, s2_diff])
    assert exc.value.code == "sample-key-mismatch"


def test_cli_compare_trend_r4_fallback_and_exclusive_out(tmp_path: Path) -> None:
    # Raw R4-style panel using fingerprint fallback (no checkpoint_id field)
    raw_base = {
        "fingerprint": "a" * 64,
        "updates": 100,
        "rows": [
            _make_sample("p1", LOOP_TEXT, seed=1, ended_eos=False),
            _make_sample("p2", LONG_CLEAN_TEXT, seed=1, ended_eos=False),
        ],
    }
    raw_mid = {
        "checkpoint_id": "ckpt-200",
        "updates": 200,
        "rows": [
            _make_sample("p1", LONG_CLEAN_TEXT, seed=1, ended_eos=False),
            _make_sample("p2", LONG_CLEAN_TEXT, seed=1, ended_eos=False),
        ],
    }
    snap_late = panel_regression.analyze_panel_snapshot(
        [
            _make_sample("p1", LONG_CLEAN_TEXT, seed=1, ended_eos=False),
            _make_sample("p2", BOOK_TITLE_TEXT, seed=1, ended_eos=False),
        ],
        checkpoint_id="ckpt-300",
        updates=300,
    )

    p1 = tmp_path / "p1.json"
    p2 = tmp_path / "p2.json"
    p3 = tmp_path / "p3.json"
    p1.write_text(json.dumps(raw_base, ensure_ascii=False), encoding="utf-8")
    p2.write_text(json.dumps(raw_mid, ensure_ascii=False), encoding="utf-8")
    p3.write_text(json.dumps(snap_late, ensure_ascii=False), encoding="utf-8")

    out_cmp = tmp_path / "cmp.json"
    proc = subprocess.run(
        [sys.executable, str(MODULE_PATH), "--compare", str(p1), str(p2), "--out", str(out_cmp)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    cmp_data = json.loads(out_cmp.read_text(encoding="utf-8"))
    assert cmp_data["format"] == "classical-panel-comparison-v1"
    assert cmp_data["quality_passed"] is False
    assert cmp_data["baseline_checkpoint_id"] == "a" * 64
    assert "loop" in cmp_data["improved_cues"]

    # Exclusive --out must refuse overwrite
    proc_dup = subprocess.run(
        [sys.executable, str(MODULE_PATH), "--compare", str(p1), str(p2), "--out", str(out_cmp)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_dup.returncode != 0
    assert "output-exists" in proc_dup.stderr

    # Mixed raw + precomputed snapshot inputs in --trend
    out_trend = tmp_path / "trend.json"
    proc_trend = subprocess.run(
        [sys.executable, str(MODULE_PATH), "--trend", str(p1), str(p2), str(p3), "--out", str(out_trend)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_trend.returncode == 0, proc_trend.stderr
    trend_data = json.loads(out_trend.read_text(encoding="utf-8"))
    assert trend_data["format"] == "classical-panel-trend-v1"
    assert trend_data["quality_passed"] is False
    assert trend_data["updates_sequence"] == [100, 200, 300]
    assert trend_data["worst_regression"]["to_updates"] == 300

    # --trend with <2 inputs must fail cleanly
    proc_bad = subprocess.run(
        [sys.executable, str(MODULE_PATH), "--trend", str(p1)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode != 0
    assert "insufficient-snapshots" in proc_bad.stderr
