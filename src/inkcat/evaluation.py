"""Pure-standard-library evaluation, aggregation and report guardrails."""
from __future__ import annotations

import math
import unicodedata
from fractions import Fraction
from pathlib import Path
from typing import Iterable, Optional

from .chat_template import CONTROL_TOKEN_RE
from .data import parse_strict_json
from .source_io import FileSnapshot, iter_jsonl_lines
from .loss_metrics import add_weighted_loss, weighted_loss_mean

_DIALOGUE_ROLES = frozenset({"system", "user", "assistant", "tool_response"})


def reject_report_input_alias(output: Optional[Path | str], *inputs: Optional[Path | str]) -> None:
    """Do not let a report overwrite its weights, vocabulary or data sources."""
    if output is None:
        return
    destination = Path(output)
    for item in inputs:
        if item is None:
            continue
        source = Path(item)
        if destination.resolve() == source.resolve():
            raise ValueError(f"report output {destination} aliases input {source}")
        try:
            same_file = destination.samefile(source)
        except FileNotFoundError:
            same_file = False
        if same_file:
            raise ValueError(f"report output {destination} aliases input {source}")


def finite_metric_or_none(value) -> Optional[float]:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def validate_training_metrics(metrics: dict) -> None:
    for name in ("loss", "tok_s", "peak_vram_mb"):
        if finite_metric_or_none(metrics.get(name)) is None:
            raise RuntimeError(f"non-finite or invalid training metric {name}: {metrics.get(name)!r}")
    for name in ("micro_loss", "avg_loss", "lr"):
        if name in metrics and finite_metric_or_none(metrics[name]) is None:
            raise RuntimeError(f"non-finite or invalid training metric {name}: {metrics[name]!r}")
    tokens = metrics.get("tokens")
    if type(tokens) is not int or tokens < 0:
        raise RuntimeError(f"invalid supervised token count: {tokens!r}")


def validation_metrics(observations: Iterable[tuple[float, int]]) -> dict:
    """NLL per actual shifted, non-masked target token, not per example."""
    total_loss = Fraction(0)
    total_examples = total_tokens = 0
    for loss, tokens in observations:
        if type(tokens) is not int or tokens < 0:
            raise ValueError(f"invalid validation target count: {tokens!r}")
        if tokens == 0:
            continue
        if finite_metric_or_none(loss) is None:
            raise ValueError(f"non-finite or invalid validation loss: {loss!r}")
        total_loss = add_weighted_loss(total_loss, float(loss), tokens)
        total_tokens += tokens
        total_examples += 1
    if not total_tokens:
        return {"val_nll": None, "val_ppl": None, "val_tokens": 0, "val_examples": 0, "val_ppl_overflow": False}
    # Exact weighted total avoids raw overflow as well as underflow from
    # rounding each tiny normalized contribution before adding it.
    mean_nll = weighted_loss_mean(total_loss, total_tokens)
    try:
        perplexity = math.exp(mean_nll)
    except OverflowError:
        perplexity = None
    return {"val_nll": mean_nll, "val_ppl": perplexity, "val_tokens": total_tokens,
            "val_examples": total_examples, "val_ppl_overflow": perplexity is None}


def _excess_ngram_repetition(text: str, n: int) -> float:
    if n <= 0 or len(text) < n:
        return 0.0
    total = len(text) - n + 1
    seen: set[str] = set()
    excess = 0
    for i in range(total):
        gram = text[i:i + n]
        if gram in seen:
            excess += 1
        else:
            seen.add(gram)
    return excess / total


def _is_han(ch: str) -> bool:
    return ch == "\u3007" or unicodedata.name(ch, "").startswith(("CJK UNIFIED IDEOGRAPH-", "CJK COMPATIBILITY IDEOGRAPH-"))


def compute_generation_metrics(text: str) -> dict:
    """Metrics on visible text; include assigned extended Han ideographs."""
    char_len = len(text)
    han_chars = sum(1 for ch in text if _is_han(ch))
    return {
        "char_len": char_len,
        "han_chars": han_chars,
        "han_ratio": han_chars / char_len if char_len else 0.0,
        "rep4": _excess_ngram_repetition(text, 4),
        "rep8": _excess_ngram_repetition(text, 8),
        "non_empty": bool(text.strip()),
    }


def generated_suffix(out, prompt_ids: list[int], budget: int, *, vocab_size: int) -> list[int]:
    """Validate a single generated tensor row before decoding or committing it."""
    try:
        shape = tuple(out.shape)
        if len(shape) != 2 or shape[0] != 1:
            raise RuntimeError("generation output must be a single [1, sequence] token row")
        all_ids = out[0].tolist()
    except (AttributeError, IndexError, TypeError) as exc:
        raise RuntimeError("generation output is not a readable token row") from exc
    if (not isinstance(all_ids, list) or len(all_ids) != shape[1]
            or any(type(tid) is not int or not 0 <= tid < vocab_size for tid in all_ids)
            or all_ids[:len(prompt_ids)] != prompt_ids
            or not 0 < len(all_ids) - len(prompt_ids) <= budget):
        raise RuntimeError("generation output does not match prompt, vocabulary, or positive token budget")
    return all_ids[len(prompt_ids):]


def generation_token_metrics(ids: list[int], *, id_to_token: dict, special_ids: set[int],
                             eos_id: int, unk_id: int) -> dict:
    """Expose IDs hidden by decode(skip_special=True), excluding terminal EOS from coverage."""
    if eos_id in ids[:-1]:
        raise RuntimeError("generation continued past its EOS token")
    eos_stopped = bool(ids and ids[-1] == eos_id)
    body = ids[:-1] if eos_stopped else ids
    unknown = sum(tid == unk_id or tid not in id_to_token for tid in body)
    control = sum(tid != unk_id and tid in id_to_token and tid in special_ids for tid in body)
    decoded = len(body) - unknown - control
    return {
        "eos_stopped": eos_stopped,
        "generated_tokens": len(ids),
        "decoded_tokens": decoded,
        "unknown_tokens": unknown,
        "control_tokens": control,
        "text_token_ratio": decoded / len(body) if body else 0.0,
        "unknown_token_ratio": unknown / len(body) if body else 0.0,
        "control_token_ratio": control / len(body) if body else 0.0,
    }


def generation_summary(items: list[dict]) -> dict:
    count = len(items)
    def mean(name: str) -> float:
        return math.fsum(float(row[name]) for row in items) / count if count else 0.0
    generated = sum(row["generated_tokens"] for row in items)
    decoded = sum(row["decoded_tokens"] for row in items)
    unknown = sum(row["unknown_tokens"] for row in items)
    control = sum(row["control_tokens"] for row in items)
    chars = sum(row["char_len"] for row in items)
    han = sum(row["han_chars"] for row in items)
    content_tokens = decoded + unknown + control
    return {
        "num_prompts": count,
        "mean_han_ratio": mean("han_ratio"),
        "mean_rep4": mean("rep4"),
        "mean_rep8": mean("rep8"),
        "eos_rate": mean("eos_stopped"),
        "non_empty_rate": mean("non_empty"),
        "generated_tokens": generated,
        "decoded_tokens": decoded,
        "unknown_tokens": unknown,
        "control_tokens": control,
        "text_token_ratio": decoded / content_tokens if content_tokens else 0.0,
        "unknown_token_ratio": unknown / content_tokens if content_tokens else 0.0,
        "control_token_ratio": control / content_tokens if content_tokens else 0.0,
        "corpus_han_ratio": han / chars if chars else 0.0,
    }


def validate_generation_options(*, max_new_tokens: int, temperature: float, top_k: int,
                                top_p: float, repetition_penalty: float) -> None:
    if type(max_new_tokens) is not int or max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be a positive integer")
    if finite_metric_or_none(temperature) is None:
        raise ValueError("temperature must be finite and non-negative")
    if type(top_k) is not int or top_k < 0:
        raise ValueError("top_k must be a non-negative integer")
    probability = finite_metric_or_none(top_p)
    if probability is None or not 0 < probability <= 1:
        raise ValueError("top_p must be finite and in (0, 1]")
    penalty = finite_metric_or_none(repetition_penalty)
    if penalty is None or penalty < 1:
        raise ValueError("repetition_penalty must be finite and >= 1")


def resume_token_accounting(meta: dict, *, stage: str, cursor: int, seq_len: int, tokens_seen: int) -> tuple[int, str]:
    """Avoid mixing pre-shift legacy counters with today's supervised targets."""
    basis = meta.get("tokens_seen_basis")
    if basis in ("shifted_targets", "legacy_plus_shifted_targets"):
        return tokens_seen, basis
    # Older packed pretraining counted every token of each L+1 window.
    # This is exactly convertible when the saved count matches the window rule.
    if basis is None and stage == "pretrain" and tokens_seen == cursor * (seq_len + 1):
        return cursor * seq_len, "shifted_targets"
    # Round-9 SFT fingerprints identify the already-shift-masked feature format.
    if basis is None and stage == "sft" and isinstance(meta.get("resume_context"), dict):
        return tokens_seen, "shifted_targets"
    return tokens_seen, "legacy_plus_shifted_targets"


def _panel_row(row) -> dict:
    if not isinstance(row, dict):
        raise ValueError("evaluation row must be a JSON object")
    category = row.get("category") or row.get("task") or "chat"
    if not isinstance(category, str) or not category.strip():
        raise ValueError("category/task must be a nonblank string")
    if "prompt" in row:
        if not isinstance(row["prompt"], str):
            raise ValueError("prompt must be a nonblank string")
        messages = [{"role": "user", "content": row["prompt"]}]
    else:
        raw = row.get("messages")
        if not isinstance(raw, list) or not raw:
            raise ValueError("expected prompt or nonempty messages")
        messages = []
        for index, message in enumerate(raw, 1):
            if not isinstance(message, dict):
                raise ValueError(f"message {index} must be a JSON object")
            # Preserve the old unambiguous single-content prompt form.
            role = message.get("role", "user" if len(raw) == 1 else None)
            if not isinstance(role, str) or role not in _DIALOGUE_ROLES:
                raise ValueError(f"message {index} has unsupported role {role!r}")
            content = message.get("content")
            if not isinstance(content, str):
                raise ValueError(f"message {index} content must be a string")
            for field in ("images", "tool_calls"):
                if message.get(field) not in (None, []):
                    raise ValueError(f"message {index} {field} are unsupported in text-only evaluation")
            messages.append({"role": role, "content": content})
        # A held-out SFT row's final assistant message is a reference answer,
        # not part of the prompt. Earlier assistant replies are real history.
        if messages[-1]["role"] == "assistant":
            messages = messages[:-1]
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("evaluation messages must end with a user prompt (optionally followed by a reference answer)")
    prompt = messages[-1]["content"]
    if not prompt.strip():
        raise ValueError("prompt must be a nonblank string")
    for index, message in enumerate(messages, 1):
        try:
            message["content"].encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError(f"message {index} content must contain valid Unicode") from exc
        if CONTROL_TOKEN_RE.search(message["content"]):
            raise ValueError(f"message {index} content contains a control token")
    return {"category": category, "prompt": prompt, "messages": messages}


def load_evaluation_panel(path: Optional[Path | str], default: Iterable[dict]) -> list[dict]:
    if path is None:
        return [_panel_row(row) for row in default]
    path = Path(path)
    panel = []
    with FileSnapshot(path, subject="evaluation panel").open() as handle:
        for lineno, raw in enumerate(iter_jsonl_lines(handle), 1):
            try:
                line = raw.decode("utf-8")
                if line.strip():
                    panel.append(_panel_row(parse_strict_json(line)))
            except (ValueError, UnicodeError) as exc:
                raise ValueError(f"{path}:{lineno}: {exc}") from exc
    if not panel:
        raise ValueError(f"{path}: empty evaluation panel")
    return panel
