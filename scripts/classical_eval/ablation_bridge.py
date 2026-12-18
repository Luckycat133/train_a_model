"""Bridge classical-eval reports and validation receipts into T4 ablation gating.

Pure Python 3.9+ stdlib implementation with zero PyTorch/NumPy imports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from scripts.colab_r4.ablation_plan import (
    AblationSpecError,
    evaluate_ablation_gate,
    verify_ablation_spec,
)

from . import panels

_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_HEX = re.compile(r"[0-9a-f]+\Z")

_PAIRED_FLAGS = (
    "loop",
    "short_eos",
    "empty",
    "refrain_repeat",
    "book_title_dense",
    "alternating_template",
    "periodic_review",
)


class BridgeError(ValueError):
    """Structured error raised when bridging eval artifacts into ablation gates."""

    def __init__(self, code: str, message: str, *, details: Optional[Dict[str, Any]] = None):
        self.code = code
        self.details = details or {}
        super().__init__(f"{code}: {message}")


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64.fullmatch(value))


def _is_hex(value: Any) -> bool:
    return isinstance(value, str) and bool(value) and bool(_HEX.fullmatch(value))


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _canonical_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _check_identity(
    *,
    label: str,
    sha256: Any,
    fingerprint: Any,
    updates: Any,
    expected_sha256: Optional[str] = None,
    expected_fingerprint: Optional[str] = None,
    expected_updates: Optional[int] = None,
) -> Tuple[str, str, int]:
    if not _is_hex64(sha256):
        raise BridgeError("invalid-checkpoint-sha", f"{label} missing or invalid checkpoint_sha256")
    if not _is_hex(fingerprint):
        raise BridgeError("invalid-fingerprint", f"{label} missing or invalid fingerprint")
    if type(updates) is not int or updates <= 0:
        raise BridgeError("invalid-updates", f"{label} missing or invalid updates")

    if expected_sha256 is not None and sha256 != expected_sha256:
        raise BridgeError(
            "checkpoint-mismatch",
            f"{label} checkpoint_sha256 {sha256} != {expected_sha256}",
        )
    if expected_fingerprint is not None and fingerprint != expected_fingerprint:
        raise BridgeError(
            "fingerprint-mismatch",
            f"{label} fingerprint {fingerprint} != {expected_fingerprint}",
        )
    if expected_updates is not None and updates != expected_updates:
        raise BridgeError(
            "updates-mismatch",
            f"{label} updates {updates} != {expected_updates}",
        )
    return sha256, fingerprint, updates


def _extract_group_count(group: Dict[str, Any], group_name: str) -> int:
    if "items" in group:
        count = group["items"]
    elif "count" in group:
        count = group["count"]
    elif isinstance(group.get("model"), dict) and "count" in group["model"]:
        count = group["model"]["count"]
    else:
        raise BridgeError("missing-variant-count", f"variant group {group_name!r} missing count")
    if type(count) is not int or count <= 0:
        raise BridgeError("invalid-variant-count", f"variant group {group_name!r} has non-positive count")
    return count


def _extract_weighted_variant_acc(report: Dict[str, Any]) -> float:
    variant = report.get("variant")
    if not isinstance(variant, dict) or not variant:
        raise BridgeError("missing-variant", "eval_report missing non-empty variant groups")

    total_weight = 0
    weighted_sum = 0.0
    for group_name, group in variant.items():
        if not isinstance(group, dict):
            raise BridgeError("invalid-variant-group", f"variant group {group_name!r} must be an object")
        count = _extract_group_count(group, str(group_name))
        joint = group.get("joint")
        if not isinstance(joint, dict) or not _is_finite_number(joint.get("top1")):
            raise BridgeError(
                "missing-variant-top1",
                f"variant group {group_name!r} missing finite joint.top1",
            )
        top1 = float(joint["top1"])
        weighted_sum += top1 * count
        total_weight += count

    if total_weight <= 0:
        raise BridgeError("empty-variant-groups", "variant groups total weight must be positive")
    return weighted_sum / total_weight


def _diagnose_continuation_text(text: str, short_han_threshold: int) -> Dict[str, Any]:
    diag = panels.diagnose(text)
    han = int(diag["han"])
    return {
        "han": han,
        "loop": diag["priority"] == "loop",
        "short_eos": han < short_han_threshold,
        "empty": han == 0,
        "refrain_repeat": "refrain_repeat" in diag["flags"],
        "book_title_dense": "book_title_dense" in diag["flags"],
        "alternating_template": "alternating_template" in diag["flags"],
        "periodic_review": "periodic_review" in diag["flags"],
    }


def _collect_continuation_samples(predictions: Dict[str, Any]) -> List[Tuple[str, Any, str]]:
    if not isinstance(predictions, dict):
        raise BridgeError("invalid-predictions", "predictions must be a JSON object")
    items = predictions.get("items")
    if not isinstance(items, list):
        raise BridgeError("invalid-predictions", "predictions items must be a list")

    records: List[Tuple[str, Any, str]] = []
    for row in items:
        if not isinstance(row, dict):
            raise BridgeError("invalid-prediction-item", "prediction item must be an object")
        samples = row.get("samples")
        if samples is None:
            continue
        if not isinstance(samples, list) or not samples:
            raise BridgeError("invalid-samples", "prediction samples must be a non-empty list")
        item_id = row.get("id")
        if not isinstance(item_id, str) or not item_id:
            raise BridgeError("invalid-item-id", "prediction item missing string id")
        for sample in samples:
            if not isinstance(sample, dict) or not isinstance(sample.get("continuation"), str):
                raise BridgeError("invalid-sample", f"invalid sample in item {item_id!r}")
            records.append((item_id, sample.get("seed"), sample["continuation"]))
    return records


def extract_arm_metrics(
    eval_report: Dict[str, Any],
    validation_receipt: Dict[str, Any],
    predictions: Optional[Dict[str, Any]] = None,
    short_han_threshold: int = 120,
) -> Dict[str, Any]:
    """Extract gated arm metrics from a classical-eval report and validation receipt."""
    if not isinstance(eval_report, dict):
        raise BridgeError("invalid-report", "eval_report must be a JSON object")
    if eval_report.get("format") != "classical-eval-report-v1":
        raise BridgeError(
            "invalid-report-format",
            f"unsupported eval_report format: {eval_report.get('format')!r}",
        )
    if type(short_han_threshold) is not int or short_han_threshold <= 0:
        raise BridgeError("invalid-threshold", "short_han_threshold must be a positive int")

    if not isinstance(validation_receipt, dict):
        raise BridgeError("invalid-receipt", "validation_receipt must be a JSON object")
    receipt = validation_receipt.get("receipt")
    if not isinstance(receipt, dict):
        raise BridgeError("invalid-receipt", "validation_receipt missing receipt object")
    if receipt.get("complete") is not True:
        raise BridgeError("incomplete-receipt", "validation receipt is not marked complete")

    rep_sha, rep_fp, rep_updates = _check_identity(
        label="eval_report",
        sha256=eval_report.get("checkpoint_sha256"),
        fingerprint=eval_report.get("fingerprint"),
        updates=eval_report.get("updates"),
    )
    _check_identity(
        label="validation_receipt",
        sha256=receipt.get("sha256"),
        fingerprint=receipt.get("fingerprint"),
        updates=receipt.get("updates"),
        expected_sha256=rep_sha,
        expected_fingerprint=rep_fp,
        expected_updates=rep_updates,
    )

    splits = validation_receipt.get("splits")
    if not isinstance(splits, dict):
        raise BridgeError("missing-splits", "validation_receipt missing splits object")
    old_split = splits.get("old")
    new_split = splits.get("new")
    if not isinstance(old_split, dict) or not _is_finite_number(old_split.get("ppl")):
        raise BridgeError("missing-old-ppl", "validation_receipt missing finite splits.old.ppl")
    if not isinstance(new_split, dict) or not _is_finite_number(new_split.get("ppl")):
        raise BridgeError("missing-new-ppl", "validation_receipt missing finite splits.new.ppl")

    fill = eval_report.get("fill")
    if not isinstance(fill, dict):
        raise BridgeError("missing-fill", "eval_report missing fill object")
    fill_scores = fill.get("joint") if isinstance(fill.get("joint"), dict) else fill.get("model")
    if not isinstance(fill_scores, dict):
        raise BridgeError("missing-fill", "eval_report missing fill.joint (or fill.model)")
    cloze_top1 = fill_scores.get("top1")
    if not _is_finite_number(cloze_top1):
        raise BridgeError("missing-cloze-top1", "eval_report missing finite fill.joint.top1")

    variant_acc = _extract_weighted_variant_acc(eval_report)

    if predictions is not None:
        _check_identity(
            label="predictions",
            sha256=predictions.get("checkpoint_sha256"),
            fingerprint=predictions.get("fingerprint"),
            updates=predictions.get("updates"),
            expected_sha256=rep_sha,
            expected_fingerprint=rep_fp,
            expected_updates=rep_updates,
        )
        samples = _collect_continuation_samples(predictions)
        if not samples:
            raise BridgeError("missing-samples", "predictions contain no continuation samples")
        diags = [_diagnose_continuation_text(text, short_han_threshold) for _, _, text in samples]
        loop_count = sum(1 for d in diags if d["loop"])
        short_eos_count = sum(1 for d in diags if d["short_eos"])
        empty_count = sum(1 for d in diags if d["empty"])
        sample_count = len(diags)
        metrics_source = "predictions"
    else:
        continuation = eval_report.get("continuation")
        if not isinstance(continuation, dict):
            raise BridgeError("missing-continuation", "eval_report missing continuation summary")
        prompts = continuation.get("prompts")
        seeds_per_prompt = continuation.get("seeds_per_prompt")
        if type(prompts) is not int or prompts <= 0 or type(seeds_per_prompt) is not int or seeds_per_prompt <= 0:
            raise BridgeError("invalid-continuation", "continuation prompts/seeds_per_prompt must be positive ints")
        sample_count = prompts * seeds_per_prompt
        for key in ("loop_rate", "length_ge_120_rate", "no_han_rate"):
            if not _is_finite_number(continuation.get(key)):
                raise BridgeError("invalid-continuation", f"continuation missing finite {key}")
        loop_count = int(round(float(continuation["loop_rate"]) * sample_count))
        short_eos_count = int(round((1.0 - float(continuation["length_ge_120_rate"])) * sample_count))
        empty_count = int(round(float(continuation["no_han_rate"]) * sample_count))
        metrics_source = "report"

    return {
        "checkpoint_sha256": rep_sha,
        "fingerprint": rep_fp,
        "updates": rep_updates,
        "old_ppl": float(old_split["ppl"]),
        "new_ppl": float(new_split["ppl"]),
        "cloze_top1": float(cloze_top1),
        "variant_acc": float(variant_acc),
        "loop_count": loop_count,
        "short_eos_count": short_eos_count,
        "empty_count": empty_count,
        "continuation_samples": sample_count,
        "metrics_source": metrics_source,
    }


def _index_continuations(predictions: Dict[str, Any], arm: str) -> Dict[str, List[Tuple[Any, str]]]:
    if not isinstance(predictions, dict) or not isinstance(predictions.get("items"), list):
        raise BridgeError("invalid-predictions", f"{arm} predictions must contain an items list")
    indexed: Dict[str, List[Tuple[Any, str]]] = {}
    for row in predictions["items"]:
        if not isinstance(row, dict):
            raise BridgeError("invalid-prediction-item", f"{arm} item must be an object")
        samples = row.get("samples")
        if samples is None:
            continue
        if not isinstance(samples, list) or not samples:
            raise BridgeError("invalid-samples", f"{arm} samples must be a non-empty list")
        item_id = row.get("id")
        if not isinstance(item_id, str) or not item_id:
            raise BridgeError("invalid-item-id", f"{arm} item missing string id")
        if item_id in indexed:
            raise BridgeError("duplicate-item-id", f"{arm} duplicate continuation item_id {item_id!r}")
        pairs: List[Tuple[Any, str]] = []
        for s in samples:
            if not isinstance(s, dict) or not isinstance(s.get("continuation"), str):
                raise BridgeError("invalid-sample", f"{arm} item {item_id!r} has invalid sample")
            pairs.append((s.get("seed"), s["continuation"]))
        indexed[item_id] = pairs
    return indexed


def compare_paired_continuations(
    control_predictions: Dict[str, Any],
    treatment_predictions: Dict[str, Any],
    short_han_threshold: int = 120,
) -> Dict[str, Any]:
    """Compare paired control vs treatment continuations per (item_id, seed)."""
    if type(short_han_threshold) is not int or short_han_threshold <= 0:
        raise BridgeError("invalid-threshold", "short_han_threshold must be a positive int")

    ctrl_map = _index_continuations(control_predictions, "control")
    treat_map = _index_continuations(treatment_predictions, "treatment")

    if set(ctrl_map.keys()) != set(treat_map.keys()):
        missing_in_treat = sorted(set(ctrl_map.keys()) - set(treat_map.keys()))
        extra_in_treat = sorted(set(treat_map.keys()) - set(ctrl_map.keys()))
        raise BridgeError(
            "item-set-mismatch",
            "control and treatment continuation item_id sets differ",
            details={"missing_in_treatment": missing_in_treat, "extra_in_treatment": extra_in_treat},
        )

    totals = {flag: {"total": 0, "control": 0, "treatment": 0, "resolved": 0, "added": 0} for flag in _PAIRED_FLAGS}
    by_seed_acc: Dict[str, Dict[str, Dict[str, int]]] = defaultdict(
        lambda: {flag: {"total": 0, "control": 0, "treatment": 0, "resolved": 0, "added": 0} for flag in _PAIRED_FLAGS}
    )

    total_pairs = 0
    for item_id in sorted(ctrl_map.keys()):
        c_samples = ctrl_map[item_id]
        t_samples = treat_map[item_id]
        c_seeds = [seed for seed, _ in c_samples]
        t_seeds = [seed for seed, _ in t_samples]
        if c_seeds != t_seeds:
            raise BridgeError(
                "seed-mismatch",
                f"seed list mismatch for item_id {item_id!r}: {c_seeds} != {t_seeds}",
            )
        for (seed, c_text), (_, t_text) in zip(c_samples, t_samples):
            total_pairs += 1
            c_diag = _diagnose_continuation_text(c_text, short_han_threshold)
            t_diag = _diagnose_continuation_text(t_text, short_han_threshold)
            seed_key = str(seed)
            for flag in _PAIRED_FLAGS:
                c_flag = bool(c_diag[flag])
                t_flag = bool(t_diag[flag])
                resolved = int(c_flag and not t_flag)
                added = int(t_flag and not c_flag)

                bucket = totals[flag]
                bucket["total"] += 1
                bucket["control"] += int(c_flag)
                bucket["treatment"] += int(t_flag)
                bucket["resolved"] += resolved
                bucket["added"] += added

                s_bucket = by_seed_acc[seed_key][flag]
                s_bucket["total"] += 1
                s_bucket["control"] += int(c_flag)
                s_bucket["treatment"] += int(t_flag)
                s_bucket["resolved"] += resolved
                s_bucket["added"] += added

    by_seed = {seed: by_seed_acc[seed] for seed in sorted(by_seed_acc.keys())}
    return {
        "items": len(ctrl_map),
        "pairs": total_pairs,
        "flags": totals,
        "by_seed": by_seed,
    }


def build_ablation_verdict(
    spec: Dict[str, Any],
    control_report: Dict[str, Any],
    control_validation: Dict[str, Any],
    treatment_report: Dict[str, Any],
    treatment_validation: Dict[str, Any],
    control_predictions: Optional[Dict[str, Any]] = None,
    treatment_predictions: Optional[Dict[str, Any]] = None,
    policy: Optional[Dict[str, Any]] = None,
    short_han_threshold: int = 120,
) -> Dict[str, Any]:
    """Build a canonical T4 ablation verdict from verified reports and receipts."""
    try:
        verified_spec = verify_ablation_spec(spec)
    except AblationSpecError as exc:
        raise BridgeError("invalid-spec", str(exc)) from exc

    if (control_predictions is None) != (treatment_predictions is None):
        raise BridgeError(
            "paired-predictions-required",
            "both control_predictions and treatment_predictions must be provided together or omitted",
        )

    ctrl_split = control_report.get("split")
    treat_split = treatment_report.get("split")
    if not isinstance(ctrl_split, str) or ctrl_split != treat_split:
        raise BridgeError("split-mismatch", f"control split {ctrl_split!r} != treatment split {treat_split!r}")

    ctrl_input_sha = control_report.get("input_sha256")
    treat_input_sha = treatment_report.get("input_sha256")
    if not _is_hex64(ctrl_input_sha) or ctrl_input_sha != treat_input_sha:
        raise BridgeError(
            "input-sha-mismatch",
            f"control input_sha256 {ctrl_input_sha!r} != treatment input_sha256 {treat_input_sha!r}",
        )

    ctrl_metrics = extract_arm_metrics(
        control_report,
        control_validation,
        predictions=control_predictions,
        short_han_threshold=short_han_threshold,
    )
    treat_metrics = extract_arm_metrics(
        treatment_report,
        treatment_validation,
        predictions=treatment_predictions,
        short_han_threshold=short_han_threshold,
    )

    if ctrl_metrics["checkpoint_sha256"] == treat_metrics["checkpoint_sha256"]:
        raise BridgeError(
            "self-comparison",
            "control and treatment reports reference the same checkpoint_sha256",
        )

    gate = evaluate_ablation_gate(ctrl_metrics, treat_metrics, policy=policy)

    spec_sha256 = verified_spec.get("spec_sha256")
    if not _is_hex64(spec_sha256):
        spec_sha256 = hashlib.sha256(
            _canonical_bytes({k: v for k, v in verified_spec.items() if k != "spec_sha256"})
        ).hexdigest()

    verdict: Dict[str, Any] = {
        "format": "t4-ablation-verdict-v1",
        "quality_passed": False,
        "spec_sha256": spec_sha256,
        "split": ctrl_split,
        "input_sha256": ctrl_input_sha,
        "control": ctrl_metrics,
        "treatment": treat_metrics,
        "gate": gate,
    }

    if control_predictions is not None and treatment_predictions is not None:
        verdict["paired_continuations"] = compare_paired_continuations(
            control_predictions,
            treatment_predictions,
            short_han_threshold=short_han_threshold,
        )

    verdict["verdict_sha256"] = hashlib.sha256(_canonical_bytes(verdict)).hexdigest()
    return verdict


def _load_json(path: Path, label: str) -> Dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise BridgeError("invalid-json", f"failed to read {label} from {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise BridgeError("invalid-json", f"{label} at {path} must be a JSON object")
    return data


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Bridge classical-eval reports into a T4 ablation verdict.",
        allow_abbrev=False,
    )
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--control-report", type=Path, required=True)
    parser.add_argument("--control-validation", type=Path, required=True)
    parser.add_argument("--treatment-report", type=Path, required=True)
    parser.add_argument("--treatment-validation", type=Path, required=True)
    parser.add_argument("--control-predictions", type=Path, default=None)
    parser.add_argument("--treatment-predictions", type=Path, default=None)
    parser.add_argument("--policy", type=Path, default=None)
    parser.add_argument("--short-han-threshold", type=int, default=120)
    parser.add_argument("--out", type=Path, default=None)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    spec = _load_json(args.spec, "spec")
    control_report = _load_json(args.control_report, "control_report")
    control_validation = _load_json(args.control_validation, "control_validation")
    treatment_report = _load_json(args.treatment_report, "treatment_report")
    treatment_validation = _load_json(args.treatment_validation, "treatment_validation")
    control_predictions = (
        _load_json(args.control_predictions, "control_predictions")
        if args.control_predictions is not None
        else None
    )
    treatment_predictions = (
        _load_json(args.treatment_predictions, "treatment_predictions")
        if args.treatment_predictions is not None
        else None
    )
    policy = _load_json(args.policy, "policy") if args.policy is not None else None

    verdict = build_ablation_verdict(
        spec=spec,
        control_report=control_report,
        control_validation=control_validation,
        treatment_report=treatment_report,
        treatment_validation=treatment_validation,
        control_predictions=control_predictions,
        treatment_predictions=treatment_predictions,
        policy=policy,
        short_han_threshold=args.short_han_threshold,
    )

    rendered = json.dumps(verdict, sort_keys=True, ensure_ascii=False, indent=2)
    if args.out is not None:
        if args.out.exists():
            raise BridgeError("output-exists", f"refusing to overwrite existing output file: {args.out}")
        args.out.write_text(rendered + "\n", encoding="utf-8")

    print(rendered)
    return 0 if verdict["gate"]["promote"] else 1


if __name__ == "__main__":
    sys.exit(main())
