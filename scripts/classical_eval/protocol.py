"""Separate evaluation inputs, private reference keys and immutable predictions.

A fill task may only rerank a shortlist obtained from the left context. Variant
ranking instead compares two explicitly supplied single-character readings.
There is no joint success score or automatic semantic judgement.
"""

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from .panels import diagnose, han_only

POLICY = {
    "version": 1,
    "temperature": 0.8,
    "top_k": 40,
    "seeds": [1733, 2309],
    "max_new_tokens": 256,
    "shortlist": 32,
    "decode": "incremental-kv-v1",
    "right_context": 16,
    "bos": False,
}
TASKS = {"fill", "variant", "continuation"}
VARIANT_GROUPS = {"reading_contrast", "context_dependent", "dictionary_or_form_related"}
HEX = re.compile("[0-9a-f]{64}")
NAME = re.compile("[a-zA-Z0-9_-]{1,96}")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as src:
        while True:
            chunk = src.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_once(path, data):
    payload = (
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
        + "\n"
    ).encode()
    # Publish a fully synced file in one exclusive operation on a local filesystem.
    # Upload the resulting artifact separately, after computing its digest.
    target = Path(path)
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".eval-") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, target)


def _need(ok, msg):
    if not ok:
        raise ValueError(msg)


def _han(text, n=1):
    return isinstance(text, str) and len(text) == n and han_only(text) == text


def _ranking(chars):
    return (
        isinstance(chars, list)
        and 0 < len(chars) <= POLICY["shortlist"]
        and all(_han(c) for c in chars)
        and len(chars) == len(set(chars))
    )


def _by_id(obj, fmt):
    _need(isinstance(obj, dict) and obj.get("format") == fmt, "unknown format")
    rows = obj.get("items")
    _need(isinstance(rows, list) and rows, "empty items")
    result = {}
    for r in rows:
        _need(
            isinstance(r, dict)
            and isinstance(r.get("id"), str)
            and NAME.fullmatch(r["id"])
            and r["id"] not in result,
            "missing or duplicate id",
        )
        result[r["id"]] = r
    return result


def _hex(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def verify_inputs(x):
    rows = _by_id(x, "classical-eval-input-v1")
    _need(
        set(x)
        == {
            "format",
            "split",
            "work_splits",
            "tokenizer_sha256",
            "screen_sha256",
            "items",
            "training_approved",
        }
        and x["training_approved"] is False
        and _hex(x["screen_sha256"])
        and _hex(x["tokenizer_sha256"]),
        "untrusted evaluation manifest",
    )
    splits = x["work_splits"]
    _need(
        isinstance(splits, dict)
        and set(splits) == {"dev", "test"}
        and x["split"] in splits,
        "bad split",
    )
    for works in splits.values():
        _need(
            isinstance(works, list)
            and works
            and all(isinstance(w, str) and NAME.fullmatch(w) for w in works)
            and len(works) == len(set(works)),
            "missing or duplicate works",
        )
    _need(set(splits["dev"]).isdisjoint(splits["test"]), "work leakage")
    seen = set()
    found = set()
    for row in rows.values():
        t = row.get("task")
        _need(
            t in TASKS and row.get("work") in splits[x["split"]],
            "unassigned work or task",
        )
        found.add(t)
        fields = {"task", "work", "id"}
        if t == "continuation":
            _need(
                set(row) == fields | {"prompt"} and _han(row["prompt"], 64),
                "bad continuation",
            )
            signature = (row["prompt"],)
        else:
            fields.update({"left", "right"})
            if t == "variant":
                fields.add("options")
                opts = row.get("options")
                _need(
                    _ranking(opts) and len(opts) == 2 and opts == sorted(opts),
                    "two sorted distinct readings required",
                )
            _need(
                set(row) == fields
                and _han(row["left"], 32 if t == "fill" else 16)
                and _han(row["right"], POLICY["right_context"]),
                "bad cloze item or possible key leakage",
            )
            signature = (row["left"][-16:], row["right"])
        _need(signature not in seen, "duplicate context")
        seen.add(signature)
    _need(found == TASKS, "evaluation must cover each task")
    return rows


def read_inputs(path, expected):
    raw = Path(path).read_bytes()
    _need(
        hashlib.sha256(raw).hexdigest() == expected,
        "evaluation input checksum mismatch",
    )
    inputs = json.loads(raw)
    verify_inputs(inputs)
    return inputs


def _check_scores(item, p):
    fill = item["task"] == "fill"
    expected_pool = p["left_rank"] if fill else item["options"]
    _need(
        p.get("pool") == expected_pool
        and len(expected_pool) == (POLICY["shortlist"] if fill else 2),
        "unexpected candidate pool",
    )
    for kind in ("left", "joint"):
        values = p.get(kind + "_logp")
        _need(
            isinstance(values, list)
            and len(values) == len(expected_pool)
            and all(
                type(v) in (int, float) and math.isfinite(v) and v <= 0 for v in values
            ),
            "invalid log probability",
        )
        positions = sorted(range(len(values)), key=values.__getitem__, reverse=True)
        _need(
            p[kind + "_rank"] == [expected_pool[i] for i in positions],
            "ranking inconsistent with log probabilities",
        )
    _need(
        all(j <= l for j, l in zip(p["joint_logp"], p["left_logp"])),
        "joint likelihood exceeds prefix likelihood",
    )
    _need(
        math.fsum(math.exp(v) for v in p["left_logp"]) <= 1.00001,
        "impossible candidate probability mass",
    )
    if fill and _han(p["raw_next"]):
        _need(p["raw_next"] == expected_pool[0], "raw next character mismatch")


def variant_order_report(rows, predictions, repeat):
    """Match probabilities by character. A stable tie can change positions without a flip."""
    second = _by_id(repeat, "classical-variant-reversal-v1")
    keys = [key for key, row in rows.items() if row["task"] == "variant"]
    _need(list(second) == keys, "missing or reordered reversed variants")
    seconds = repeat.get("seconds")
    _need(
        type(seconds) in (int, float) and math.isfinite(seconds) and seconds > 0,
        "invalid second pass duration",
    )
    groups = {
        name: {
            "max_abs_logp_delta": 0,
            "score_changes": [],
            "both_tied": [],
            "tie_changes": [],
            "strict_flips": [],
        }
        for name in ("left", "joint")
    }
    raw_changes = []
    for key in keys:
        item, normal, swapped = rows[key], predictions[key], second[key]
        _need(
            set(swapped)
            == {
                "pool",
                "id",
                "raw_next",
                "joint_rank",
                "joint_logp",
                "left_rank",
                "left_logp",
            },
            "unexpected reversed fields",
        )
        _need(
            isinstance(swapped["raw_next"], str)
            and (
                len(swapped["raw_next"]) == 1
                or swapped["raw_next"] in ("<eos>", "<pad>", "<unk>", "<bos>")
            ),
            "invalid reversed raw prediction",
        )
        _check_scores({**item, "options": item["options"][::-1]}, swapped)
        if normal["raw_next"] != swapped["raw_next"]:
            raw_changes.append(key)
        for name, group in groups.items():
            a = normal[name + "_logp"]
            b = swapped[name + "_logp"][::-1]
            delta = max(abs(i - j) for i, j in zip(a, b))
            if delta:
                group["score_changes"].append(key)
                group["max_abs_logp_delta"] = max(group["max_abs_logp_delta"], delta)
            tied_a, tied_b = a[0] == a[1], b[0] == b[1]
            if tied_a and tied_b:
                group["both_tied"].append(key)
            elif tied_a != tied_b:
                group["tie_changes"].append(key)
            elif (a[0] > a[1]) != (b[0] > b[1]):
                group["strict_flips"].append(key)
    for group in groups.values():
        n = len(keys) - len(group["both_tied"]) - len(group["tie_changes"])
        group["strict_pairs"] = n
        group["agreement_when_strict"] = (
            (n - len(group["strict_flips"])) / n if n else None
        )
    return {
        "items": len(keys),
        "seconds": seconds,
        "raw_next_changes": raw_changes,
        "strict_order_consistent": not raw_changes
        and all(
            not g["tie_changes"] and not g["strict_flips"] for g in groups.values()
        ),
        **groups,
    }


def validate_answers(x, k, y, input_sha):
    rows = verify_inputs(x)
    labels = _by_id(k, "classical-eval-label-v1")
    predictions = _by_id(y, "classical-eval-output-v1")
    _need(rows.keys() == labels.keys() == predictions.keys(), "missing or extra item")
    _need(
        _hex(input_sha)
        and k.get("input_sha256") == y.get("input_sha256") == input_sha
        and _hex(y.get("checkpoint_sha256"))
        and _hex(y.get("fingerprint"))
        and type(y.get("updates")) is int
        and y["updates"] > 0,
        "identity mismatch",
    )
    _need(y.get("policy") == POLICY and y["policy"]["bos"] is False, "policy changed")
    for key, item in rows.items():
        a, p = labels[key], predictions[key]
        if item["task"] == "continuation":
            _need(_han(a.get("reference"), 256), "invalid reference length")
            samples = p.get("samples")
            _need(
                isinstance(samples, list)
                and all(isinstance(s, dict) for s in samples)
                and [s.get("seed") for s in samples] == POLICY["seeds"],
                "wrong seeds",
            )
            for s in samples:
                text = s.get("continuation")
                _need(
                    isinstance(text, str)
                    and len(text) <= POLICY["max_new_tokens"]
                    and s.get("ended_eos") is (len(text) < POLICY["max_new_tokens"]),
                    "invalid completion or length",
                )
            continue
        _need(
            _han(a.get("answer")) and _ranking(a.get("baseline")),
            "invalid answer or baseline",
        )
        _need(
            isinstance(p.get("raw_next"), str)
            and len(p["raw_next"]) == 1
            or p.get("raw_next") in ("<eos>", "<pad>", "<unk>", "<bos>"),
            "missing raw prediction",
        )
        _need(
            _ranking(p.get("left_rank"))
            and _ranking(p.get("joint_rank"))
            and set(p["left_rank"]) == set(p["joint_rank"]),
            "shortlist mismatch",
        )
        _check_scores(item, p)
        if item["task"] == "fill":
            _need(len(a["baseline"]) == POLICY["shortlist"], "incomplete baseline")
        else:
            _need(
                set(item["options"]) == set(p["joint_rank"]) == set(a["baseline"])
                and a["answer"] in item["options"]
                and a.get("group") in VARIANT_GROUPS,
                "invalid reading pair",
            )
    if "variant_reversal" in y:
        variant_order_report(rows, predictions, y["variant_reversal"])
    return rows, labels, predictions


def _ranks(triples):
    result = {"items": len(triples), "works": len({x["work"] for x, _, _ in triples})}
    for label, key in [
        ("baseline", "baseline"),
        ("left", "left_rank"),
        ("joint", "joint_rank"),
    ]:
        by_work = defaultdict(list)
        ranks = []
        for x, a, p in triples:
            order = (a if key == "baseline" else p)[key]
            gold = a["answer"]
            rank = order.index(gold) + 1 if gold in order else math.inf
            ranks.append(rank)
            by_work[x["work"]].append(rank)
        result[label] = {
            "top1": mean(int(i == 1) for i in ranks),
            "macro_top1": mean(
                mean(int(i == 1) for i in group) for group in by_work.values()
            ),
            "mrr": mean(1 / i for i in ranks),
        }
        if triples[0][0]["task"] == "fill":
            result[label].update(
                top5=mean(int(i <= 5) for i in ranks),
                in_list=mean(int(math.isfinite(i)) for i in ranks),
            )
    return result


def _continuation(triples):
    diagnostics = []
    exact = []
    repeated_seeds = []
    prompt_echo = []
    for item, a, p in triples:
        prompt_parts = {
            item["prompt"][i : i + 16] for i in range(len(item["prompt"]) - 15)
        }
        pair = []
        for s in p["samples"]:
            diagnostics.append(diagnose(s["continuation"]))
            han = han_only(s["continuation"])
            pair.append(han)
            exact.append(han[:32] == a["reference"][:32])
            prompt_echo.append(
                any(han[i : i + 16] in prompt_parts for i in range(len(han) - 15))
            )
        repeated_seeds.append(bool(pair[0]) and len(set(pair)) == 1)

    def rate(pred):
        return mean(int(pred(d)) for d in diagnostics)

    return {
        "prompts": len(triples),
        "works": len({x["work"] for x, _, _ in triples}),
        "seeds_per_prompt": len(POLICY["seeds"]),
        "length_ge_120_rate": rate(lambda d: d["han"] >= 120),
        "median_han": median(d["han"] for d in diagnostics),
        "no_han_rate": rate(lambda d: d["han"] == 0),
        "prompt_echo16_rate": mean(prompt_echo),
        "same_han_across_seeds_rate": mean(repeated_seeds),
        "loop_rate": rate(lambda d: d["priority"] == "loop"),
        "frame_rate": rate(lambda d: bool(d["frames"])),
        "adjacent_rate": rate(lambda d: bool(d["adjacent"])),
        "mean_rep8": mean(d["grams"]["8"]["rate"] for d in diagnostics),
        "reference_first32_match_rate": mean(exact),
        "semantic_review": "required",
    }


def summarize(x, k, y, input_sha):
    items, labels, predictions = validate_answers(x, k, y, input_sha)
    tasks = defaultdict(list)
    variants = defaultdict(list)
    for key, item in items.items():
        t = item["task"]
        triple = item, labels[key], predictions[key]
        tasks[t].append(triple)
        if t == "variant":
            variants[labels[key]["group"]].append(triple)
    fill = _ranks(tasks["fill"])
    fill["non_han_raw_next_rate"] = mean(
        int(not _han(p["raw_next"])) for _, _, p in tasks["fill"]
    )
    result = {
        "format": "classical-eval-report-v1",
        "quality_passed": False,
        "split": x["split"],
        "input_sha256": input_sha,
        "checkpoint_sha256": y["checkpoint_sha256"],
        "updates": y["updates"],
        "fingerprint": y["fingerprint"],
        "fill": fill,
        "variant": {g: _ranks(v) for g, v in variants.items()},
        "continuation": _continuation(tasks["continuation"]),
    }
    if "variant_reversal" in y:
        result["variant_order"] = variant_order_report(
            items, predictions, y["variant_reversal"]
        )
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "labels", "predictions", "out"):
        ap.add_argument("--" + key, type=Path, required=True)
    ap.add_argument("--inputs-sha256", required=True)
    ap.add_argument("--labels-sha256", required=True)
    ap.add_argument("--predictions-sha256", required=True)
    ap.add_argument("--checkpoint-sha256", required=True)
    ap.add_argument("--fingerprint", required=True)
    ap.add_argument("--updates", type=int, required=True)
    args = ap.parse_args(argv)
    x = read_inputs(args.inputs, args.inputs_sha256)
    key = args.labels.read_bytes()
    _need(
        hashlib.sha256(key).hexdigest() == args.labels_sha256, "label checksum mismatch"
    )
    raw = args.predictions.read_bytes()
    _need(
        hashlib.sha256(raw).hexdigest() == args.predictions_sha256,
        "prediction checksum mismatch",
    )
    predicted = json.loads(raw)
    _need(
        isinstance(predicted, dict)
        and predicted.get("checkpoint_sha256") == args.checkpoint_sha256
        and predicted.get("fingerprint") == args.fingerprint
        and predicted.get("updates") == args.updates,
        "prediction checkpoint mismatch",
    )
    report = summarize(x, json.loads(key), predicted, args.inputs_sha256)
    report["predictions_sha256"] = args.predictions_sha256
    report["labels_sha256"] = args.labels_sha256
    write_once(args.out, report)


if __name__ == "__main__":
    main()
