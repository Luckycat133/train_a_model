"""Model-free score and identity tests for the separate Classical Chinese tasks."""

import copy
import hashlib
import json
import math

import pytest

from scripts.classical_eval.protocol import (
    POLICY,
    digest,
    read_inputs,
    summarize,
    validate_answers,
    verify_inputs,
    write_once,
)


def fixtures():
    h = "7" * 64
    x = {
        "format": "classical-eval-input-v1",
        "split": "dev",
        "tokenizer_sha256": h,
        "screen_sha256": "a" * 64,
        "work_splits": {"dev": ["T1", "T2"], "test": ["T3"]},
        "training_approved": False,
        "items": [
            {
                "id": "f",
                "work": "T1",
                "task": "fill",
                "left": "世" * 32,
                "right": "人" * 16,
            },
            {
                "id": "v",
                "work": "T1",
                "task": "variant",
                "left": "此" * 16,
                "right": "日" * 16,
                "options": ["書", "畫"],
            },
            {"id": "g", "work": "T2", "task": "continuation", "prompt": "東" * 64},
        ],
    }
    k = {
        "input_sha256": h,
        "format": "classical-eval-label-v1",
        "items": [
            {"id": "f", "answer": "月", "baseline": ["鄉", "月"]},
            {
                "id": "v",
                "answer": "畫",
                "baseline": ["書", "畫"],
                "group": "reading_contrast",
            },
            {"id": "g", "reference": "南" * 256},
        ],
    }
    y = {
        "format": "classical-eval-output-v1",
        "input_sha256": h,
        "checkpoint_sha256": "f" * 64,
        "fingerprint": "b" * 64,
        "updates": 5168,
        "policy": copy.deepcopy(POLICY),
        "items": [
            {
                "id": "f",
                "left_rank": ["人", "山", "月"],
                "joint_rank": ["月", "人", "山"],
                "raw_next": "，",
            },
            {
                "id": "v",
                "left_rank": ["書", "畫"],
                "joint_rank": ["畫", "書"],
                "raw_next": "子",
            },
            {
                "id": "g",
                "samples": [
                    {"seed": s, "continuation": "日月光，日月光。", "ended_eos": True}
                    for s in POLICY["seeds"]
                ],
            },
        ],
    }
    suffix = [chr(0x5400 + i) for i in range(29)]
    f = y["items"][0]
    f["left_rank"].extend(suffix)
    f["joint_rank"].extend(suffix)
    k["items"][0]["baseline"].extend([*suffix, "風"])
    for r in y["items"][:2]:
        pool = r["left_rank"].copy()
        r.update(
            pool=pool,
            left_logp=[-i - 1 for i in range(len(pool))],
            joint_logp=[-40 - r["joint_rank"].index(c) for c in pool],
        )
    return x, k, y


def reversal_fixture():
    x, k, y = fixtures()
    other = copy.deepcopy(y["items"][1])
    for field in ("pool", "left_logp", "joint_logp"):
        other[field].reverse()
    y["variant_reversal"] = {
        "format": "classical-variant-reversal-v1",
        "items": [other],
        "seconds": 0.5,
    }
    return x, k, y, other


def test_repeat_distinguishes_ties_flips_and_score_changes():
    x, k, y, other = reversal_fixture()
    v = y["items"][1]

    def report():
        return summarize(x, k, y, "7" * 64)["variant_order"]

    same = report()
    assert same["strict_order_consistent"] and same["items"] == 1
    assert (
        same["joint"]["agreement_when_strict"] == 1
        and same["joint"]["strict_pairs"] == 1
    )
    assert not same["left"]["score_changes"] and not same["joint"]["score_changes"]
    other["joint_logp"][0] -= 0.125
    drift = report()
    assert drift["strict_order_consistent"]
    assert drift["joint"]["max_abs_logp_delta"] == 0.125
    assert drift["joint"]["score_changes"] == ["v"]
    other["joint_logp"] = [-42, -41]
    other["joint_rank"] = other["pool"][::-1]
    assert report()["joint"]["strict_flips"] == ["v"]
    assert report()["joint"]["agreement_when_strict"] == 0
    assert not report()["strict_order_consistent"]
    other["joint_logp"] = [-41, -41]
    other["joint_rank"] = other["pool"].copy()
    assert report()["joint"]["tie_changes"] == ["v"]
    v["joint_logp"] = [-41, -41]
    v["joint_rank"] = v["pool"].copy()
    both = report()
    assert both["strict_order_consistent"] and both["joint"]["both_tied"] == ["v"]
    assert not both["joint"]["strict_flips"]
    assert (
        both["joint"]["agreement_when_strict"] is None
        and both["joint"]["strict_pairs"] == 0
    )
    other["raw_next"] = "天"
    assert report()["raw_next_changes"] == ["v"]
    assert not report()["strict_order_consistent"]


@pytest.mark.parametrize(
    "case",
    ["missing", "duplicate", "extra", "unswapped", "rank", "identity", "time", "nan"],
)
def test_bad_second_pass_is_never_ignored(case):
    x, k, y, other = reversal_fixture()
    r = y["variant_reversal"]
    if case == "missing":
        r["items"].clear()
    if case == "duplicate":
        r["items"].append(other)
    if case == "extra":
        r["items"].append(y["items"][0])
    if case == "unswapped":
        r["items"] = [y["items"][1]]
    if case == "rank":
        other["joint_rank"].reverse()
    if case == "identity":
        other["id"] = "wrong"
    if case == "time":
        r["seconds"] = True
    if case == "nan":
        other["joint_logp"][0] = math.nan
    with pytest.raises(ValueError):
        validate_answers(x, k, y, "7" * 64)


def test_accept_separate_labels(tmp_path):
    x, k, y = fixtures()
    verify_inputs(x)
    validate_answers(x, k, y, "7" * 64)
    r = summarize(x, k, y, "7" * 64)
    assert "variant_order" not in r
    assert r["fill"]["joint"]["top1"] == 1 and r["fill"]["left"]["top1"] == 0
    assert r["fill"]["baseline"]["top1"] == 0
    assert r["fill"]["joint"]["mrr"] == 1 and r["fill"]["left"]["mrr"] == pytest.approx(
        1 / 3
    )
    assert r["fill"]["non_han_raw_next_rate"] == 1
    assert r["variant"]["reading_contrast"]["joint"]["top1"] == 1
    assert r["continuation"]["adjacent_rate"] == 1
    assert r["continuation"]["seeds_per_prompt"] == 2
    assert r["continuation"]["length_ge_120_rate"] == 0
    assert r["quality_passed"] is False and "overall_score" not in r
    p = tmp_path / "in.json"
    write_once(p, x)
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    assert digest(p) == h and read_inputs(p, h) == x
    with pytest.raises(FileExistsError):
        write_once(p, x)
    with pytest.raises(ValueError):
        read_inputs(p, "a" * 64)
    with pytest.raises(ValueError):
        write_once(tmp_path / "fail", {"not_a_number": math.nan})
    assert not (tmp_path / "fail").exists()


def test_hit_outside_shortlist_counts_as_miss():
    x, k, y = fixtures()
    k["items"][0]["answer"] = "海"
    assert summarize(x, k, y, "7" * 64)["fill"]["joint"]["mrr"] == 0


def test_echo_and_identical_seeds_are_separate_from_internal_loops():
    x, k, y = fixtures()
    sentence = "".join(chr(0x4E00 + i) for i in range(256))
    x["items"][2]["prompt"] = sentence[:64]
    responses = y["items"][2]["samples"]
    for row in responses:
        row.update(continuation=sentence, ended_eos=False)
    r = summarize(x, k, y, "7" * 64)["continuation"]
    assert r["loop_rate"] == 0 and r["prompt_echo16_rate"] == 1
    assert r["same_han_across_seeds_rate"] == 1 and r["no_han_rate"] == 0
    for row in responses:
        row.update(continuation="！", ended_eos=True)
    r = summarize(x, k, y, "7" * 64)["continuation"]
    assert r["no_han_rate"] == 1 and r["same_han_across_seeds_rate"] == 0


@pytest.mark.parametrize(
    "alter",
    [
        lambda x, k, y: x["items"][0].update(answer="月"),
        lambda x, k, y: x["items"][2].update(prompt="東" * 63),
        lambda x, k, y: x["items"][0].update(right="書" * 15 + "！"),
        lambda x, k, y: x["work_splits"].update(test=["T1"]),
        lambda x, k, y: x["items"][1].update(options=["書", "書"]),
        lambda x, k, y: x.update(training_approved=True),
        lambda x, k, y: x["items"].pop(),
        lambda x, k, y: k["items"][1].update(answer="一"),
        lambda x, k, y: k["items"][1].update(group="unknown"),
        lambda x, k, y: y["items"][0].update(left_rank=["人", "人", "月"]),
        lambda x, k, y: y["items"][0].update(joint_rank=["人", "山", "日"]),
        lambda x, k, y: y["items"][2]["samples"][0].update(ended_eos=False),
        lambda x, k, y: y["items"][2]["samples"].pop(),
        lambda x, k, y: y["items"][1].update(joint_rank=["書", "人"]),
        lambda x, k, y: y["items"][0].update(id="v"),
        lambda x, k, y: y["items"][0].update(left_rank=["月"], joint_rank=["月"]),
        lambda x, k, y: y["items"][0].update(joint_logp=[-1] * 32),
        lambda x, k, y: y["items"][0].update(left_logp=[float("nan")] * 32),
        lambda x, k, y: y["items"][1].update(pool=["畫", "書"]),
        lambda x, k, y: y["items"][1].pop("pool"),
        lambda x, k, y: y["items"][0]["joint_rank"].reverse(),
        lambda x, k, y: y["items"][0].update(raw_next="水"),
        lambda x, k, y: k["items"][0].update(baseline=["空"]),
        lambda x, k, y: y.update(input_sha256="a" * 64),
        lambda x, k, y: y["policy"].update(top_k=15),
    ],
)
def test_reject_label_leaks_identity_drift_and_missing_results(alter):
    x, k, y = fixtures()
    alter(x, k, y)
    with pytest.raises(ValueError):
        summarize(x, k, y, "7" * 64)


def test_command_binds_external_receipts(tmp_path):
    from scripts.classical_eval.protocol import main

    x, k, y = fixtures()
    queries = tmp_path / "eval.json"
    labels = tmp_path / "labels.json"
    output = tmp_path / "output.json"
    write_once(queries, x)
    y["input_sha256"] = k["input_sha256"] = digest(queries)
    write_once(labels, k)
    write_once(output, y)
    args = [
        "--inputs",
        str(queries),
        "--inputs-sha256",
        digest(queries),
        "--labels",
        str(labels),
        "--labels-sha256",
        digest(labels),
        "--predictions",
        str(output),
        "--predictions-sha256",
        digest(output),
        "--updates",
        "5168",
        "--checkpoint-sha256",
        "f" * 64,
        "--fingerprint",
        "b" * 64,
        "--out",
        str(tmp_path / "result"),
    ]
    for option, wrong in [
        ("--updates", "168"),
        ("--fingerprint", "0" * 64),
        ("--checkpoint-sha256", "1" * 64),
        ("--predictions-sha256", "b" * 64),
        ("--labels-sha256", "a" * 64),
    ]:
        bad = args.copy()
        bad[bad.index(option) + 1] = wrong
        with pytest.raises(ValueError):
            main(bad)
        assert not (tmp_path / "result").exists()
    main(args)
    assert json.loads((tmp_path / "result").read_text())[
        "predictions_sha256"
    ] == digest(output)


def test_impossible_probability_and_partial_write(tmp_path, monkeypatch):
    x, k, y = fixtures()
    y["items"][0]["left_logp"] = [0.0] * 32
    with pytest.raises(ValueError, match="probability mass"):
        summarize(x, k, y, "7" * 64)
    import os

    def interrupt(*args):
        raise OSError("interrupted")

    monkeypatch.setattr(os, "fsync", interrupt)
    with pytest.raises(OSError, match="interrupted"):
        write_once(tmp_path / "result", x)
    assert not list(tmp_path.iterdir())
