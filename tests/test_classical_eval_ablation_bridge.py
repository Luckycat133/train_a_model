"""Unit tests for scripts.classical_eval.ablation_bridge."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.classical_eval.ablation_bridge import (
    BridgeError,
    build_ablation_verdict,
    compare_paired_continuations,
    extract_arm_metrics,
    main as bridge_main,
)
from scripts.colab_r4.ablation_plan import build_ablation_spec

SHA_PARENT = "a" * 64
SHA_CTRL = "b" * 64
SHA_TREAT = "c" * 64
SHA_INPUT = "d" * 64
FP_PARENT = "1111222233334444"
FP_CTRL = "5555666677778888"
FP_TREAT = "9999aaaabbbbcccc"


def _make_spec() -> dict:
    return build_ablation_spec(
        file_id="synthetic-parent-file",
        sha256=SHA_PARENT,
        fingerprint=FP_PARENT,
        updates=1000,
        tokens=500000,
        source_run_id="run-parent",
        source_folder_id="folder-parent",
        control_run_id="run-ctrl",
        control_folder_id="folder-ctrl",
        treatment_run_id="run-treat",
        treatment_folder_id="folder-treat",
        budget_updates=200,
        han_local=True,
        unlikelihood_weight=0.5,
        epoch_window_shifts=[0, 1],
        allow_extra_window=True,
        data_identity="corpus-v1",
    )


def _make_receipt(
    sha: str,
    fp: str,
    updates: int,
    *,
    old_ppl: float = 20.0,
    new_ppl: float = 18.0,
    complete: bool = True,
) -> dict:
    return {
        "receipt": {
            "sha256": sha,
            "fingerprint": fp,
            "updates": updates,
            "complete": complete,
        },
        "splits": {
            "old": {"nll": 3.0, "ppl": old_ppl, "targets": 1000},
            "new": {"nll": 2.9, "ppl": new_ppl, "targets": 500},
        },
        "quality_passed": False,
    }


def _make_report(
    sha: str,
    fp: str,
    updates: int,
    *,
    cloze_top1: float = 0.4,
    var_a: float = 0.5,
    var_b: float = 0.7,
    count_a: int = 10,
    count_b: int = 30,
    split: str = "dev",
    input_sha256: str = SHA_INPUT,
    loop_rate: float = 0.25,
    length_ge_120_rate: float = 0.75,
    no_han_rate: float = 0.0,
) -> dict:
    return {
        "format": "classical-eval-report-v1",
        "quality_passed": False,
        "split": split,
        "input_sha256": input_sha256,
        "checkpoint_sha256": sha,
        "fingerprint": fp,
        "updates": updates,
        "fill": {"items": 40, "works": 10, "joint": {"top1": cloze_top1}},
        "variant": {
            "reading_contrast": {"items": count_a, "joint": {"top1": var_a}},
            "context_dependent": {"items": count_b, "joint": {"top1": var_b}},
        },
        "continuation": {
            "prompts": 2,
            "seeds_per_prompt": 2,
            "loop_rate": loop_rate,
            "length_ge_120_rate": length_ge_120_rate,
            "no_han_rate": no_han_rate,
        },
    }


def _make_predictions(sha: str, fp: str, updates: int, texts_by_item: dict) -> dict:
    items = []
    for item_id, seed_texts in texts_by_item.items():
        items.append(
            {
                "id": item_id,
                "samples": [
                    {"seed": seed, "continuation": text}
                    for seed, text in seed_texts
                ],
            }
        )
    return {
        "format": "classical-eval-output-v1",
        "checkpoint_sha256": sha,
        "fingerprint": fp,
        "updates": updates,
        "items": items,
    }


def test_extract_arm_metrics_without_predictions():
    report = _make_report(
        SHA_CTRL,
        FP_CTRL,
        1200,
        cloze_top1=0.35,
        var_a=0.4,
        var_b=0.8,
        count_a=10,
        count_b=30,
        loop_rate=0.25,
        length_ge_120_rate=0.75,
        no_han_rate=0.25,
    )
    receipt = _make_receipt(SHA_CTRL, FP_CTRL, 1200, old_ppl=22.0, new_ppl=21.0)
    metrics = extract_arm_metrics(report, receipt)

    assert metrics["checkpoint_sha256"] == SHA_CTRL
    assert metrics["fingerprint"] == FP_CTRL
    assert metrics["updates"] == 1200
    assert metrics["old_ppl"] == pytest.approx(22.0)
    assert metrics["new_ppl"] == pytest.approx(21.0)
    assert metrics["metrics_source"] == "report"
    assert metrics["continuation_samples"] == 4
    assert metrics["loop_count"] == 1
    assert metrics["short_eos_count"] == 1
    assert metrics["empty_count"] == 1
    assert metrics["variant_acc"] == pytest.approx((0.4 * 10 + 0.8 * 30) / 40.0)


def test_extract_arm_metrics_with_predictions_diagnoses_samples():
    loop_text = "子曰學而時習之。子曰學而時習之。子曰學而時習之。"
    normal_text = (
        "天地玄黃，宇宙洪荒。日月盈昃，辰宿列張。寒來暑往，秋收冬藏。閏餘成歲，律呂調陽。"
        "雲騰致雨，露結為霜。金生麗水，玉出崑岡。劍號巨闕，珠稱夜光。果珍李柰，菜重芥薑。"
        "海鹹河淡，鱗潛羽翔。龍師火帝，鳥官人皇。始制文字，乃服衣裳。推位讓國，有虞陶唐。"
        "弔民伐罪，周發殷湯。坐朝問道，垂拱平章。愛育黎首，臣伏戎羌。遐邇一體，率賓歸王。"
    )
    preds = _make_predictions(
        SHA_CTRL,
        FP_CTRL,
        1200,
        {
            "c1": [(1733, loop_text), (2309, "")],
            "c2": [(1733, normal_text), (2309, "短句")],
        },
    )
    report = _make_report(SHA_CTRL, FP_CTRL, 1200)
    receipt = _make_receipt(SHA_CTRL, FP_CTRL, 1200)

    metrics = extract_arm_metrics(report, receipt, predictions=preds)
    assert metrics["metrics_source"] == "predictions"
    assert metrics["continuation_samples"] == 4
    assert metrics["loop_count"] == 1
    assert metrics["empty_count"] == 1
    assert metrics["short_eos_count"] == 3


@pytest.mark.parametrize(
    ("mutator", "expected_code"),
    [
        (lambda r, c, p: c.update({"sha256": "f" * 64}), "checkpoint-mismatch"),
        (lambda r, c, p: c.update({"fingerprint": "0000"}), "fingerprint-mismatch"),
        (lambda r, c, p: c.update({"updates": 999}), "updates-mismatch"),
        (lambda r, c, p: c.update({"complete": False}), "incomplete-receipt"),
    ],
)
def test_extract_arm_metrics_rejects_identity_and_receipt_mismatches(mutator, expected_code):
    report = _make_report(SHA_CTRL, FP_CTRL, 1200)
    receipt = _make_receipt(SHA_CTRL, FP_CTRL, 1200)
    preds = _make_predictions(SHA_CTRL, FP_CTRL, 1200, {"c1": [(1733, "文")]})
    mutator(report, receipt["receipt"], preds)

    with pytest.raises(BridgeError) as exc_info:
        extract_arm_metrics(report, receipt, predictions=preds)
    assert exc_info.value.code == expected_code


def test_compare_paired_continuations_and_by_seed():
    loop_text = "子曰學而時習之。子曰學而時習之。子曰學而時習之。"
    clean_text = "山水清音，松風入弦。"
    ctrl = _make_predictions(
        SHA_CTRL,
        FP_CTRL,
        1200,
        {
            "c1": [(1733, loop_text), (2309, "")],
            "c2": [(1733, clean_text), (2309, clean_text)],
        },
    )
    treat = _make_predictions(
        SHA_TREAT,
        FP_TREAT,
        1200,
        {
            "c1": [(1733, clean_text), (2309, clean_text)],
            "c2": [(1733, clean_text), (2309, loop_text)],
        },
    )

    diff = compare_paired_continuations(ctrl, treat, short_han_threshold=10)
    assert diff["items"] == 2
    assert diff["pairs"] == 4
    assert diff["flags"]["loop"] == {"total": 4, "control": 1, "treatment": 1, "resolved": 1, "added": 1}
    assert diff["flags"]["empty"] == {"total": 4, "control": 1, "treatment": 0, "resolved": 1, "added": 0}
    assert diff["by_seed"]["1733"]["loop"]["resolved"] == 1
    assert diff["by_seed"]["2309"]["loop"]["added"] == 1


def test_build_ablation_verdict_deterministic_and_policy_exit():
    spec = _make_spec()
    ctrl_report = _make_report(
        SHA_CTRL, FP_CTRL, 1200, cloze_top1=0.3, var_a=0.4, var_b=0.4,
        loop_rate=0.5, length_ge_120_rate=0.5, no_han_rate=0.0,
    )
    treat_report = _make_report(
        SHA_TREAT, FP_TREAT, 1200, cloze_top1=0.5, var_a=0.6, var_b=0.6,
        loop_rate=0.0, length_ge_120_rate=1.0, no_han_rate=0.0,
    )
    ctrl_receipt = _make_receipt(SHA_CTRL, FP_CTRL, 1200, old_ppl=20.0, new_ppl=20.0)
    treat_receipt = _make_receipt(SHA_TREAT, FP_TREAT, 1200, old_ppl=20.0, new_ppl=16.0)

    v1 = build_ablation_verdict(spec, ctrl_report, ctrl_receipt, treat_report, treat_receipt)
    v2 = build_ablation_verdict(spec, ctrl_report, ctrl_receipt, treat_report, treat_receipt)

    assert v1["format"] == "t4-ablation-verdict-v1"
    assert v1["quality_passed"] is False
    assert v1["verdict_sha256"] == v2["verdict_sha256"]
    assert v1["gate"]["promote"] is True


def test_build_ablation_verdict_rejects_self_comparison_and_mismatches():
    spec = _make_spec()
    ctrl_report = _make_report(SHA_CTRL, FP_CTRL, 1200)
    treat_report = _make_report(SHA_TREAT, FP_TREAT, 1200)
    ctrl_receipt = _make_receipt(SHA_CTRL, FP_CTRL, 1200)
    treat_receipt = _make_receipt(SHA_TREAT, FP_TREAT, 1200)

    same_report = _make_report(SHA_CTRL, FP_CTRL, 1200)
    with pytest.raises(BridgeError) as exc_info:
        build_ablation_verdict(spec, ctrl_report, ctrl_receipt, same_report, ctrl_receipt)
    assert exc_info.value.code == "self-comparison"

    split_report = _make_report(SHA_TREAT, FP_TREAT, 1200, split="test")
    with pytest.raises(BridgeError) as exc_info:
        build_ablation_verdict(spec, ctrl_report, ctrl_receipt, split_report, treat_receipt)
    assert exc_info.value.code == "split-mismatch"

    input_report = _make_report(SHA_TREAT, FP_TREAT, 1200, input_sha256="e" * 64)
    with pytest.raises(BridgeError) as exc_info:
        build_ablation_verdict(spec, ctrl_report, ctrl_receipt, input_report, treat_receipt)
    assert exc_info.value.code == "input-sha-mismatch"


def test_cli_smoke_and_overwrite_guard(tmp_path: Path, capsys):
    spec = _make_spec()
    ctrl_report = _make_report(SHA_CTRL, FP_CTRL, 1200, cloze_top1=0.3)
    treat_report = _make_report(SHA_TREAT, FP_TREAT, 1200, cloze_top1=0.6)
    ctrl_receipt = _make_receipt(SHA_CTRL, FP_CTRL, 1200, old_ppl=20.0, new_ppl=20.0)
    treat_receipt = _make_receipt(SHA_TREAT, FP_TREAT, 1200, old_ppl=20.0, new_ppl=15.0)

    paths = {}
    for name, payload in (
        ("spec", spec),
        ("ctrl_report", ctrl_report),
        ("ctrl_val", ctrl_receipt),
        ("treat_report", treat_report),
        ("treat_val", treat_receipt),
    ):
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(payload), encoding="utf-8")
        paths[name] = p

    out = tmp_path / "verdict.json"
    rc = bridge_main(
        [
            "--spec", str(paths["spec"]),
            "--control-report", str(paths["ctrl_report"]),
            "--control-validation", str(paths["ctrl_val"]),
            "--treatment-report", str(paths["treat_report"]),
            "--treatment-validation", str(paths["treat_val"]),
            "--out", str(out),
        ]
    )
    assert rc == 0
    assert out.exists()
    captured = capsys.readouterr()
    assert json.loads(captured.out)["gate"]["promote"] is True

    with pytest.raises(BridgeError) as exc_info:
        bridge_main(
            [
                "--spec", str(paths["spec"]),
                "--control-report", str(paths["ctrl_report"]),
                "--control-validation", str(paths["ctrl_val"]),
                "--treatment-report", str(paths["treat_report"]),
                "--treatment-validation", str(paths["treat_val"]),
                "--out", str(out),
            ]
        )
    assert exc_info.value.code == "output-exists"


def test_bridge_rejects_missing_validation_splits_partial_preds_and_seed_mismatch():
    spec = _make_spec()
    ctrl_report = _make_report(SHA_CTRL, FP_CTRL, 1200)
    treat_report = _make_report(SHA_TREAT, FP_TREAT, 1200)
    ctrl_receipt = _make_receipt(SHA_CTRL, FP_CTRL, 1200)
    treat_receipt = _make_receipt(SHA_TREAT, FP_TREAT, 1200)
    bad_receipt = {"receipt": ctrl_receipt["receipt"]}
    with pytest.raises(BridgeError) as exc_info:
        extract_arm_metrics(ctrl_report, bad_receipt)
    assert exc_info.value.code == "missing-splits"

    ctrl_preds = _make_predictions(SHA_CTRL, FP_CTRL, 1200, {"c1": [(1733, "甲乙"), (2309, "丙丁")]})
    with pytest.raises(BridgeError) as exc_info:
        build_ablation_verdict(
            spec, ctrl_report, ctrl_receipt, treat_report, treat_receipt,
            control_predictions=ctrl_preds,
        )
    assert exc_info.value.code == "paired-predictions-required"

    treat_preds_bad_seed = _make_predictions(SHA_TREAT, FP_TREAT, 1200, {"c1": [(1733, "甲乙"), (9999, "丙丁")]})
    with pytest.raises(BridgeError) as exc_info:
        compare_paired_continuations(ctrl_preds, treat_preds_bad_seed)
    assert exc_info.value.code == "seed-mismatch"
