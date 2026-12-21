"""Offline evaluation cadence planner and deterministic blind-review packet builder.

Pure Python 3.9+ standard library implementation with zero PyTorch/NumPy/GPU
imports. Planning and blinding artifacts always carry ``quality_passed: False``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

CADENCE_FORMAT = "classical-eval-cadence-v1"
BLIND_PACKET_FORMAT = "classical-blind-review-packet-v1"
BLIND_KEY_FORMAT = "classical-blind-review-key-v1"

DEFAULT_CADENCE_STEPS = 1000
DEFAULT_BLIND_SEED = 20261221

_HEX64 = re.compile(r"[0-9a-f]{64}\Z")


class EvalCadenceError(ValueError):
    """Structured error raised during cadence planning, blinding, or CLI execution."""

    def __init__(self, code: str, message: str, *, details: Optional[Dict[str, Any]] = None) -> None:
        self.code = code
        self.details = details or {}
        super().__init__(f"{code}: {message}")


def _is_strict_int_ge_zero(value: Any) -> bool:
    return type(value) is int and value >= 0


def _is_strict_pos_int(value: Any) -> bool:
    return type(value) is int and value > 0


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64.fullmatch(value))


def _canonical_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _compute_digest(payload: Dict[str, Any], digest_key: str) -> str:
    body = {k: v for k, v in payload.items() if k != digest_key}
    return hashlib.sha256(_canonical_bytes(body)).hexdigest()


def _normalize_seed(raw_seed: Any) -> Any:
    if raw_seed is None:
        return None
    if isinstance(raw_seed, bool):
        raise EvalCadenceError("invalid-seed", "seed must not be a boolean")
    if isinstance(raw_seed, (int, str)):
        return raw_seed
    raise EvalCadenceError("invalid-seed", f"unsupported seed type: {type(raw_seed).__name__}")


def _seed_sort_key(seed: Any) -> str:
    if seed is None:
        return "null"
    return f"{type(seed).__name__}:{seed}"


def _normalize_evaluated_steps(already_evaluated_steps: Iterable[Any]) -> List[int]:
    if isinstance(already_evaluated_steps, (str, bytes)):
        raise EvalCadenceError("invalid-evaluated-steps", "already_evaluated_steps must be an iterable of ints")
    steps: List[int] = []
    for raw in already_evaluated_steps:
        if not _is_strict_int_ge_zero(raw):
            raise EvalCadenceError("invalid-evaluated-steps", f"evaluated step must be strict int >= 0: {raw!r}")
        steps.append(int(raw))
    return sorted(set(steps))


def select_eval_candidates(
    checkpoints: Sequence[Dict[str, Any]],
    *,
    expected_fingerprint: Optional[str] = None,
    cadence_steps: int = DEFAULT_CADENCE_STEPS,
    include_latest: bool = True,
    already_evaluated_steps: Iterable[Any] = (),
) -> Dict[str, Any]:
    """Select verified checkpoint milestones for offline evaluation."""
    if isinstance(checkpoints, (str, bytes)) or not isinstance(checkpoints, Sequence):
        raise EvalCadenceError("invalid-checkpoints", "checkpoints must be a sequence of checkpoint dicts")
    if not _is_strict_pos_int(cadence_steps):
        raise EvalCadenceError("invalid-cadence-steps", "cadence_steps must be a strict positive int")
    if type(include_latest) is not bool:
        raise EvalCadenceError("invalid-include-latest", "include_latest must be a bool")
    if expected_fingerprint is not None and (not isinstance(expected_fingerprint, str) or not expected_fingerprint.strip()):
        raise EvalCadenceError("invalid-fingerprint", "expected_fingerprint must be a non-empty string when provided")

    evaluated_set = set(_normalize_evaluated_steps(already_evaluated_steps))

    eligible: List[Dict[str, Any]] = []
    ineligible: List[Dict[str, Any]] = []

    for idx, ckpt in enumerate(checkpoints):
        if not isinstance(ckpt, dict):
            ineligible.append({
                "index": idx,
                "reasons": ["invalid-checkpoint"],
            })
            continue

        updates = ckpt.get("updates")
        sha = ckpt.get("sha256")
        fp = ckpt.get("fingerprint")
        complete = ckpt.get("complete")
        ckpt_id = ckpt.get("checkpoint_id")

        reasons: List[str] = []
        if complete is not True:
            reasons.append("incomplete")
        if not _is_hex64(sha):
            reasons.append("invalid-sha256")
        if not _is_strict_int_ge_zero(updates):
            reasons.append("invalid-updates")
        if expected_fingerprint is not None and fp != expected_fingerprint:
            reasons.append("fingerprint-mismatch")

        entry: Dict[str, Any] = {
            "index": idx,
            "updates": updates if _is_strict_int_ge_zero(updates) else None,
            "sha256": sha if isinstance(sha, str) else None,
            "fingerprint": fp if isinstance(fp, str) else None,
        }
        if isinstance(ckpt_id, str) and ckpt_id.strip():
            entry["checkpoint_id"] = ckpt_id.strip()

        if reasons:
            entry["reasons"] = reasons
            ineligible.append(entry)
        else:
            eligible.append(entry)

    eligible.sort(key=lambda item: (item["updates"], item["index"]))

    step_counts: Dict[int, int] = {}
    for item in eligible:
        step_counts[item["updates"]] = step_counts.get(item["updates"], 0) + 1

    duplicate_steps = {step for step, count in step_counts.items() if count > 1}
    if duplicate_steps:
        deduped_eligible: List[Dict[str, Any]] = []
        for item in eligible:
            if item["updates"] in duplicate_steps:
                quarantined = dict(item)
                quarantined["reasons"] = ["duplicate-step"]
                ineligible.append(quarantined)
            else:
                deduped_eligible.append(item)
        eligible = deduped_eligible

    candidate_steps = set()
    latest_step: Optional[int] = eligible[-1]["updates"] if eligible else None
    for item in eligible:
        step = item["updates"]
        if step % cadence_steps == 0:
            candidate_steps.add(step)
        if include_latest and latest_step is not None and step == latest_step:
            candidate_steps.add(step)

    selected: List[Dict[str, Any]] = []
    skipped_evaluated: List[Dict[str, Any]] = []

    for item in eligible:
        step = item["updates"]
        if step not in candidate_steps:
            continue
        if step in evaluated_set:
            skipped_evaluated.append(dict(item))
        else:
            selected.append(dict(item))

    plan: Dict[str, Any] = {
        "format": CADENCE_FORMAT,
        "quality_passed": False,
        "cadence_steps": cadence_steps,
        "include_latest": include_latest,
        "expected_fingerprint": expected_fingerprint,
        "already_evaluated_steps": sorted(evaluated_set),
        "eligible_count": len(eligible),
        "ineligible_count": len(ineligible),
        "selected_count": len(selected),
        "skipped_evaluated_count": len(skipped_evaluated),
        "selected": selected,
        "skipped_evaluated": skipped_evaluated,
        "ineligible": ineligible,
    }
    plan["plan_sha256"] = _compute_digest(plan, "plan_sha256")
    return plan


def _index_arm_samples(
    samples: Sequence[Dict[str, Any]],
    arm_name: str,
) -> Dict[str, Dict[str, Any]]:
    if isinstance(samples, (str, bytes)) or not isinstance(samples, Sequence):
        raise EvalCadenceError("invalid-samples", f"{arm_name} samples must be a sequence of dicts")
    if not samples:
        raise EvalCadenceError("empty-samples", f"{arm_name} samples must be non-empty")

    indexed: Dict[str, Dict[str, Any]] = {}
    for idx, row in enumerate(samples):
        if not isinstance(row, dict):
            raise EvalCadenceError("invalid-sample", f"{arm_name} sample[{idx}] must be a dict")
        item_id = row.get("item_id")
        if not isinstance(item_id, str) or not item_id.strip():
            raise EvalCadenceError("invalid-item-id", f"{arm_name} sample[{idx}] missing non-empty item_id")
        item_id = item_id.strip()
        if item_id in indexed:
            raise EvalCadenceError("duplicate-item-id", f"{arm_name} duplicate item_id: {item_id!r}")
        prompt = row.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise EvalCadenceError("invalid-prompt", f"{arm_name} sample[{idx}] missing non-empty prompt")
        continuation = row.get("continuation")
        if not isinstance(continuation, str):
            raise EvalCadenceError("invalid-continuation", f"{arm_name} sample[{idx}] missing string continuation")
        seed = _normalize_seed(row.get("seed"))
        indexed[item_id] = {
            "item_id": item_id,
            "prompt": prompt,
            "continuation": continuation,
            "seed": seed,
        }
    return indexed


def _contains_forbidden_label(text: str, forbidden: Sequence[str]) -> bool:
    lowered = text.lower()
    for label in forbidden:
        if not label:
            continue
        low = label.lower()
        is_ascii_word = bool(re.fullmatch(r"[A-Za-z0-9_]+", label))
        if is_ascii_word:
            pattern = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(low) + r"(?![A-Za-z0-9_])")
            if pattern.search(lowered):
                return True
        elif low in lowered:
            return True
    return False


def build_blind_review_packet(
    arm_a_samples: Sequence[Dict[str, Any]],
    arm_b_samples: Sequence[Dict[str, Any]],
    *,
    seed: int = DEFAULT_BLIND_SEED,
    arm_a_label: str = "control",
    arm_b_label: str = "treatment",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Build a deterministic blinded review packet and private unblinding key."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise EvalCadenceError("invalid-seed", "seed must be an integer")
    if not isinstance(arm_a_label, str) or not arm_a_label.strip():
        raise EvalCadenceError("invalid-arm-label", "arm_a_label must be a non-empty string")
    if not isinstance(arm_b_label, str) or not arm_b_label.strip():
        raise EvalCadenceError("invalid-arm-label", "arm_b_label must be a non-empty string")

    label_a = arm_a_label.strip()
    label_b = arm_b_label.strip()
    if label_a.lower() == label_b.lower():
        raise EvalCadenceError("duplicate-arm-label", "arm_a_label and arm_b_label must differ")

    map_a = _index_arm_samples(arm_a_samples, "arm_a")
    map_b = _index_arm_samples(arm_b_samples, "arm_b")

    keys_a = set(map_a.keys())
    keys_b = set(map_b.keys())
    if keys_a != keys_b:
        missing_in_b = sorted(keys_a - keys_b)
        extra_in_b = sorted(keys_b - keys_a)
        raise EvalCadenceError(
            "unpaired-items",
            "arm_a and arm_b item_id sets do not match 1-to-1",
            details={"missing_in_b": missing_in_b, "extra_in_b": extra_in_b},
        )

    ordered_ids = sorted(keys_a)
    rng = random.Random(seed)

    blinded_items: List[Dict[str, Any]] = []
    key_mapping: Dict[str, Dict[str, str]] = {}

    forbidden_labels = (label_a, label_b)
    leak_detected = False

    for item_id in ordered_ids:
        row_a = map_a[item_id]
        row_b = map_b[item_id]
        if row_a["prompt"] != row_b["prompt"]:
            raise EvalCadenceError(
                "prompt-mismatch",
                f"prompt mismatch for item_id {item_id!r}",
                details={"arm_a_prompt": row_a["prompt"], "arm_b_prompt": row_b["prompt"]},
            )

        swap = rng.choice((False, True))
        if swap:
            cand_a_text = row_b["continuation"]
            cand_b_text = row_a["continuation"]
            mapping = {"A": label_b, "B": label_a}
        else:
            cand_a_text = row_a["continuation"]
            cand_b_text = row_b["continuation"]
            mapping = {"A": label_a, "B": label_b}

        if _contains_forbidden_label(row_a["prompt"], forbidden_labels) or _contains_forbidden_label(
            cand_a_text, forbidden_labels
        ) or _contains_forbidden_label(cand_b_text, forbidden_labels):
            leak_detected = True

        blinded_items.append({
            "item_id": item_id,
            "prompt": row_a["prompt"],
            "candidates": {
                "A": cand_a_text,
                "B": cand_b_text,
            },
        })
        key_mapping[item_id] = mapping

    if leak_detected:
        raise EvalCadenceError(
            "blind-label-leak",
            "arm label detected inside blinded packet content",
        )

    packet: Dict[str, Any] = {
        "format": BLIND_PACKET_FORMAT,
        "quality_passed": False,
        "seed": seed,
        "item_count": len(blinded_items),
        "blind_leak_check_passed": True,
        "items": blinded_items,
    }
    packet["packet_sha256"] = _compute_digest(packet, "packet_sha256")

    key: Dict[str, Any] = {
        "format": BLIND_KEY_FORMAT,
        "quality_passed": False,
        "seed": seed,
        "packet_sha256": packet["packet_sha256"],
        "item_count": len(key_mapping),
        "arms": {
            "a": label_a,
            "b": label_b,
        },
        "assignments": key_mapping,
    }
    key["key_sha256"] = _compute_digest(key, "key_sha256")

    return packet, key


def render_blind_review_markdown(packet: Dict[str, Any]) -> str:
    """Render a deterministic Markdown blind-review sheet with zero arm identity."""
    if not isinstance(packet, dict) or packet.get("format") != BLIND_PACKET_FORMAT:
        raise EvalCadenceError("invalid-packet", "packet must be a classical-blind-review-packet-v1 dict")
    items = packet.get("items")
    if not isinstance(items, list) or not items:
        raise EvalCadenceError("invalid-packet", "packet missing non-empty items list")

    lines = [
        "# Blind Review Packet",
        "",
        f"- Format: `{BLIND_PACKET_FORMAT}`",
        f"- Quality passed: `{packet.get('quality_passed')}`",
        f"- Seed: `{packet.get('seed')}`",
        f"- Items: `{len(items)}`",
        "",
    ]
    for idx, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise EvalCadenceError("invalid-packet", f"packet item[{idx - 1}] must be a dict")
        item_id = item.get("item_id")
        prompt = item.get("prompt")
        candidates = item.get("candidates")
        if not isinstance(item_id, str) or not isinstance(prompt, str) or not isinstance(candidates, dict):
            raise EvalCadenceError("invalid-packet", f"packet item[{idx - 1}] missing required fields")
        cand_a = candidates.get("A")
        cand_b = candidates.get("B")
        if not isinstance(cand_a, str) or not isinstance(cand_b, str):
            raise EvalCadenceError("invalid-packet", f"packet item[{idx - 1}] missing Candidate A/B text")
        lines.extend([
            f"## Item {idx}: `{item_id}`",
            "",
            f"**Prompt:** {prompt}",
            "",
            "### Candidate A",
            cand_a,
            "",
            "### Candidate B",
            cand_b,
            "",
        ])
    return "\n".join(lines) + "\n"


def verify_blind_packet(
    packet: Dict[str, Any],
    key: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, List[str]]:
    """Verify a blinded review packet and optional unblinding key."""
    errors: List[str] = []
    if not isinstance(packet, dict):
        return False, ["packet must be a JSON object"]
    if packet.get("format") != BLIND_PACKET_FORMAT:
        errors.append(f"unexpected packet format: {packet.get('format')!r}")
    if packet.get("quality_passed") is not False:
        errors.append("packet quality_passed must be False")
    if packet.get("blind_leak_check_passed") is not True:
        errors.append("packet blind_leak_check_passed must be True")

    items = packet.get("items")
    item_count = packet.get("item_count")
    packet_ids: List[str] = []
    if not isinstance(items, list):
        errors.append("packet items must be a list")
    else:
        if type(item_count) is not int or item_count != len(items):
            errors.append("packet item_count does not match items length")
        for idx, item in enumerate(items):
            if not isinstance(item, dict) or not isinstance(item.get("item_id"), str):
                errors.append(f"packet item[{idx}] missing string item_id")
                continue
            packet_ids.append(item["item_id"])
            candidates = item.get("candidates")
            if not isinstance(candidates, dict) or set(candidates.keys()) != {"A", "B"}:
                errors.append(f"packet item[{idx}] must have exact candidate keys A and B")

    packet_digest = packet.get("packet_sha256")
    if not _is_hex64(packet_digest):
        errors.append("packet_sha256 must be lowercase 64-hex")
    else:
        expected_packet_digest = _compute_digest(packet, "packet_sha256")
        if packet_digest != expected_packet_digest:
            errors.append("packet_sha256 mismatch")

    if key is not None:
        if not isinstance(key, dict):
            errors.append("key must be a JSON object")
        else:
            if key.get("format") != BLIND_KEY_FORMAT:
                errors.append(f"unexpected key format: {key.get('format')!r}")
            if key.get("quality_passed") is not False:
                errors.append("key quality_passed must be False")
            if key.get("packet_sha256") != packet_digest:
                errors.append("key packet_sha256 does not match packet_sha256")
            assignments = key.get("assignments")
            if not isinstance(assignments, dict):
                errors.append("key assignments must be a dict")
            else:
                key_ids = sorted(assignments.keys())
                if sorted(packet_ids) != key_ids or len(set(packet_ids)) != len(packet_ids):
                    errors.append("key assignments do not match packet item_id coverage 1-to-1")
                arms = key.get("arms")
                allowed_arms: Optional[set[str]] = None
                if arms is not None:
                    if not isinstance(arms, dict):
                        errors.append("key arms must be a dict")
                    else:
                        arm_a = arms.get("a")
                        arm_b = arms.get("b")
                        if not isinstance(arm_a, str) or not arm_a.strip() or not isinstance(arm_b, str) or not arm_b.strip():
                            errors.append("key arms must contain non-empty string a and b")
                        elif arm_a.strip().lower() == arm_b.strip().lower():
                            errors.append("key arms a and b must differ")
                        else:
                            allowed_arms = {arm_a.strip(), arm_b.strip()}
                for item_id, mapping in assignments.items():
                    if not isinstance(mapping, dict) or set(mapping.keys()) != {"A", "B"}:
                        errors.append(f"key assignment for {item_id!r} must map A and B")
                        continue
                    val_a = mapping.get("A")
                    val_b = mapping.get("B")
                    if not isinstance(val_a, str) or not val_a.strip() or not isinstance(val_b, str) or not val_b.strip():
                        errors.append(f"key assignment values for {item_id!r} must be non-empty strings")
                        continue
                    if val_a.strip().lower() == val_b.strip().lower():
                        errors.append(f"key assignment values for {item_id!r} must be distinct")
                    if allowed_arms is not None and {val_a.strip(), val_b.strip()} != allowed_arms:
                        errors.append(f"key assignment values for {item_id!r} must match key arms")
            key_digest = key.get("key_sha256")
            if not _is_hex64(key_digest):
                errors.append("key_sha256 must be lowercase 64-hex")
            else:
                expected_key_digest = _compute_digest(key, "key_sha256")
                if key_digest != expected_key_digest:
                    errors.append("key_sha256 mismatch")

    return len(errors) == 0, errors


def _load_json_object(path: Path, label: str) -> Dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - defensive IO guard
        raise EvalCadenceError("invalid-json", f"failed to read {label} from {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise EvalCadenceError("invalid-json", f"{label} at {path} must be a JSON object")
    return data


def _write_exclusive(out_path: Path, content: str) -> None:
    if out_path.exists():
        raise EvalCadenceError("output-exists", f"refusing to overwrite existing file: {out_path}")
    parent = out_path.parent
    if not parent.exists() or not parent.is_dir():
        raise EvalCadenceError("output-error", f"output directory does not exist: {parent}")
    payload = content.encode("utf-8")
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(dir=str(parent), prefix=".eval-cadence-", delete=False) as fh:
            tmp_path = Path(fh.name)
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.link(str(tmp_path), str(out_path))
    except FileExistsError as exc:
        raise EvalCadenceError("output-exists", f"refusing to overwrite existing file: {out_path}") from exc
    except OSError as exc:
        raise EvalCadenceError("output-error", f"failed to create output file {out_path}: {exc}") from exc
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Offline evaluation cadence planner and blind-review packet builder.",
        allow_abbrev=False,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    select_p = subparsers.add_parser("select-candidates", help="Select verified checkpoint milestones.")
    select_p.add_argument("--checkpoints", type=Path, required=True, help="JSON file containing checkpoint list or object.")
    select_p.add_argument("--expected-fingerprint", type=str, default=None)
    select_p.add_argument("--cadence-steps", type=int, default=DEFAULT_CADENCE_STEPS)
    select_p.add_argument("--no-latest", action="store_true", help="Exclude latest complete checkpoint if off-cadence.")
    select_p.add_argument("--already-evaluated", type=int, nargs="*", default=())
    select_p.add_argument("--out", type=Path, default=None)

    build_p = subparsers.add_parser("build-blind-packet", help="Build a blinded A/B review packet and key.")
    build_p.add_argument("--arm-a", type=Path, required=True, help="JSON file containing arm A samples.")
    build_p.add_argument("--arm-b", type=Path, required=True, help="JSON file containing arm B samples.")
    build_p.add_argument("--seed", type=int, default=DEFAULT_BLIND_SEED)
    build_p.add_argument("--arm-a-label", type=str, default="control")
    build_p.add_argument("--arm-b-label", type=str, default="treatment")
    build_p.add_argument("--packet-out", type=Path, required=True)
    build_p.add_argument("--key-out", type=Path, required=True)
    build_p.add_argument("--md-out", type=Path, default=None)

    verify_p = subparsers.add_parser("verify-packet", help="Verify a blinded review packet and optional key.")
    verify_p.add_argument("--packet", type=Path, required=True)
    verify_p.add_argument("--key", type=Path, default=None)

    return parser


def _extract_checkpoints(raw: Any) -> Sequence[Dict[str, Any]]:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict) and isinstance(raw.get("checkpoints"), list):
        return raw["checkpoints"]
    raise EvalCadenceError("invalid-checkpoints", "checkpoints file must contain a JSON list or {'checkpoints': [...]}")


def _extract_samples(raw: Any, label: str) -> Sequence[Dict[str, Any]]:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict) and isinstance(raw.get("samples"), list):
        return raw["samples"]
    raise EvalCadenceError("invalid-samples", f"{label} file must contain a JSON list or {'samples': [...]}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code != 0 else 0

    try:
        if args.command == "select-candidates":
            try:
                raw = json.loads(args.checkpoints.read_text(encoding="utf-8"))
            except Exception as exc:
                raise EvalCadenceError("invalid-json", f"failed to read checkpoints: {exc}") from exc
            checkpoints = _extract_checkpoints(raw)
            plan = select_eval_candidates(
                checkpoints,
                expected_fingerprint=args.expected_fingerprint,
                cadence_steps=args.cadence_steps,
                include_latest=not args.no_latest,
                already_evaluated_steps=args.already_evaluated,
            )
            rendered = json.dumps(plan, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
            if args.out is not None:
                _write_exclusive(args.out, rendered)
            sys.stdout.write(rendered)
            return 0 if plan["selected_count"] > 0 else 1

        if args.command == "build-blind-packet":
            try:
                raw_a = json.loads(args.arm_a.read_text(encoding="utf-8"))
                raw_b = json.loads(args.arm_b.read_text(encoding="utf-8"))
            except Exception as exc:
                raise EvalCadenceError("invalid-json", f"failed to read arm samples: {exc}") from exc
            samples_a = _extract_samples(raw_a, "arm_a")
            samples_b = _extract_samples(raw_b, "arm_b")
            packet, key = build_blind_review_packet(
                samples_a,
                samples_b,
                seed=args.seed,
                arm_a_label=args.arm_a_label,
                arm_b_label=args.arm_b_label,
            )
            packet_json = json.dumps(packet, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
            key_json = json.dumps(key, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
            md_text = render_blind_review_markdown(packet)

            outputs: List[Tuple[Path, str]] = [
                (args.packet_out, packet_json),
                (args.key_out, key_json),
            ]
            if args.md_out is not None:
                outputs.append((args.md_out, md_text))

            resolved_paths = [p.resolve() for p, _ in outputs]
            if len(set(resolved_paths)) != len(resolved_paths):
                raise EvalCadenceError("duplicate-output-path", "packet-out, key-out, and md-out must be distinct paths")
            for out_path, _ in outputs:
                if out_path.exists():
                    raise EvalCadenceError("output-exists", f"refusing to overwrite existing file: {out_path}")

            written_paths: List[Path] = []
            try:
                for out_path, content in outputs:
                    _write_exclusive(out_path, content)
                    written_paths.append(out_path)
            except Exception:
                for created in reversed(written_paths):
                    try:
                        created.unlink()
                    except OSError:
                        pass
                raise

            sys.stdout.write(json.dumps({
                "format": BLIND_PACKET_FORMAT,
                "quality_passed": False,
                "packet_sha256": packet["packet_sha256"],
                "key_sha256": key["key_sha256"],
                "item_count": packet["item_count"],
            }, sort_keys=True, ensure_ascii=False, indent=2) + "\n")
            return 0

        if args.command == "verify-packet":
            packet = _load_json_object(args.packet, "packet")
            key = _load_json_object(args.key, "key") if args.key is not None else None
            ok, errors = verify_blind_packet(packet, key=key)
            sys.stdout.write(json.dumps({
                "valid": ok,
                "errors": errors,
                "packet_sha256": packet.get("packet_sha256"),
            }, sort_keys=True, ensure_ascii=False, indent=2) + "\n")
            return 0 if ok else 1

        raise EvalCadenceError("unknown-command", f"unsupported command: {args.command}")
    except EvalCadenceError as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2


if __name__ == "__main__":
    sys.exit(main())
