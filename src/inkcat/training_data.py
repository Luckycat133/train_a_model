"""Immutable packed-window and Classical Chat JSONL preparation (stdlib only)."""
from __future__ import annotations

import array
import contextlib
import hashlib
import json
import os
import random
import re
import stat
import sys
import unicodedata
from pathlib import Path
from typing import Any, Callable, Optional

from .chat_template import SPECIAL_TOKENS, Message, render_conversation
from .data import parse_strict_json

DEFAULT_SEED = 20261230

_SPECIAL_TOKEN_RE = re.compile(r"<\|[^>]+\|>")
# Actual conversation turns only; keep system and legacy tool-response roles
# as masked context. BOS/EOS, modality, thinking and tool-call delimiters are not roles.
_SFT_MESSAGE_ROLES = frozenset({"system", "user", "assistant", "tool_response"})
_SFT_ROLE_TOKENS: dict[str, str] = {
    "system": "<|system|>",
    "user": SPECIAL_TOKENS["user"],
    "assistant": SPECIAL_TOKENS["assistant"],
    "tool_response": SPECIAL_TOKENS["tool_response"],
}


def _validate_sft_messages(messages: list[Message], max_len: int) -> None:
    if type(max_len) is not int or max_len < 2:
        raise ValueError("max_len must be at least 2 for next-token SFT")
    for index, message in enumerate(messages, 1):
        if not isinstance(message.role, str) or message.role not in _SFT_MESSAGE_ROLES:
            raise ValueError(f"message {index} has unsupported role {message.role!r}")
        if not isinstance(message.content, str):
            raise ValueError(f"message {index} content must be a string")
        if _SPECIAL_TOKEN_RE.search(message.content):
            raise ValueError(f"message {index} content must not contain a control token")


def _render_message_body(message: Message) -> str:
    if not message.tool_calls:
        return message.content
    parts = [message.content]
    for call in message.tool_calls:
        parts.append(
            f"{SPECIAL_TOKENS['tool_call']}"
            + json.dumps(
                {"name": call.name, "arguments": call.arguments},
                ensure_ascii=False,
            )
            + f"{SPECIAL_TOKENS['tool_call_end']}"
        )
    return "".join(parts)


def encode_final_reply(
    messages: list[Message],
    encode: Callable[[str], list[int]],
    *,
    max_len: int,
    include_truncation: bool = False,
) -> dict[str, Any]:
    """Shared Classical Chat masking for both the legacy and Unicode encoders.

    Only a terminal assistant turn is a target; earlier turns form its prompt.
    The generation prefix, not markup found inside text, determines that
    boundary. Omit the template separator *after* the final EOS, since decoding
    stops at EOS and that newline would consume a real answer slot.
    """
    _validate_sft_messages(messages, max_len)
    rendered = render_conversation(messages, enable_thinking=False).removesuffix("\n")
    ids = encode(rendered)
    prompt_len = len(ids)
    if messages and messages[-1].role == "assistant":
        prefix = render_conversation(messages[:-1], enable_thinking=False, add_generation_prompt=True)
        prompt_len = len(encode(prefix))
    original_len = len(ids)
    original_targets = original_len - max(prompt_len, min(1, original_len))
    if len(ids) > max_len:
        trim = len(ids) - max_len
        ids = ids[trim:]
        prompt_len = max(0, prompt_len - trim)
    # The model shifts labels by one; the first retained token is context
    # even if left-truncation removed the entire original prompt.
    prompt_len = max(prompt_len, min(1, len(ids)))
    labels = [-100] * prompt_len + ids[prompt_len:]
    result: dict[str, Any] = {
        "input_ids": ids,
        "labels": labels,
        "prompt_len": prompt_len,
        "num_trained_tokens": sum(1 for t in labels if t != -100),
    }
    if include_truncation:
        result["truncation"] = {
            "dropped_input_tokens": original_len - len(ids),
            "dropped_supervised_targets": original_targets - result["num_trained_tokens"],
        }
    return result


def encode_multi_turn_chat(
    messages: list[Message],
    encode_fn: Callable[[str], list[int]],
    *,
    max_len: int = 1024,
    include_truncation: bool = False,
) -> dict[str, Any]:
    """Encode multi-turn chat supervising every assistant reply and its trailing EOS.

    Every ``<|bos|>``, ``<|system|>``, ``<|user|>``, ``<|tool_response|>``, and
    ``<|assistant|>`` header token, all non-assistant turn bodies/EOS markers,
    and inter-turn template newlines are masked with ``-100``. Each assistant
    turn's content (plus any rendered tool calls) and its trailing ``<|eos|>``
    are supervised. Left-truncation preserves exact alignment and masks index 0
    for next-token shift parity.
    """
    _validate_sft_messages(messages, max_len)
    ids: list[int] = []
    labels: list[int] = []
    masked_parts: list[str] = [SPECIAL_TOKENS["bos"]]
    eos_token = SPECIAL_TOKENS["eos"]

    def flush_masked() -> None:
        if not masked_parts:
            return
        chunk_ids = encode_fn("".join(masked_parts))
        ids.extend(chunk_ids)
        labels.extend([-100] * len(chunk_ids))
        masked_parts.clear()

    last_index = len(messages) - 1
    for idx, message in enumerate(messages):
        role_token = _SFT_ROLE_TOKENS[message.role]
        body = _render_message_body(message)
        trailing_nl = "" if idx == last_index else "\n"
        if message.role == "assistant":
            masked_parts.append(f"\n{role_token}")
            flush_masked()
            reply_ids = encode_fn(f"{body}{eos_token}")
            ids.extend(reply_ids)
            labels.extend(reply_ids)
            if trailing_nl:
                masked_parts.append(trailing_nl)
        else:
            masked_parts.append(f"\n{role_token}{body}{eos_token}{trailing_nl}")
    flush_masked()

    if labels:
        labels[0] = -100
    original_len = len(ids)
    original_targets = sum(1 for t in labels if t != -100)
    if len(ids) > max_len:
        trim = len(ids) - max_len
        ids = ids[trim:]
        labels = labels[trim:]
    # The model shifts labels by one; the first retained token is context
    # even if left-truncation sliced into an assistant turn.
    if labels:
        labels[0] = -100
    num_trained_tokens = sum(1 for t in labels if t != -100)
    prompt_len = next((i for i, t in enumerate(labels) if t != -100), len(ids))
    result: dict[str, Any] = {
        "input_ids": ids,
        "labels": labels,
        "prompt_len": prompt_len,
        "num_trained_tokens": num_trained_tokens,
    }
    if include_truncation:
        result["truncation"] = {
            "dropped_input_tokens": original_len - len(ids),
            "dropped_supervised_targets": original_targets - num_trained_tokens,
        }
    return result


class _FileSnapshot:
    """One source identity throughout preflight and subsequent packed reads."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.info = self.path.stat()
        if not stat.S_ISREG(self.info.st_mode):
            raise ValueError(f"{self.path}: training data must be a regular file")

    @staticmethod
    def signature(info):
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    def check(self, info=None) -> None:
        try:
            current = self.path.stat() if info is None else info
        except FileNotFoundError as exc:
            raise ValueError(f"{self.path}: training data changed or disappeared") from exc
        if self.signature(current) != self.signature(self.info):
            raise ValueError(f"{self.path}: training data changed after opening the snapshot")

    @contextlib.contextmanager
    def open(self):
        self.check()
        with self.path.open("rb") as handle:
            self.check(os.fstat(handle.fileno()))
            try:
                yield handle
            finally:
                self.check(os.fstat(handle.fileno()))
                self.check()


def read_source_json(path: Path | str):
    """Read a small vocabulary JSON from one checked source snapshot."""
    snapshot = _FileSnapshot(path)
    with snapshot.open() as handle:
        try:
            return parse_strict_json(handle.read().decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError(f"{path}: invalid vocabulary JSON: {exc}") from exc


def tokenizer_data_report(tokenizer) -> dict:
    vocab = tokenizer.vocab
    specials = tokenizer.special_ids
    unreachable = sum(
        len(token) != 1 or unicodedata.normalize("NFC", token) != token
        for token, tid in vocab.items() if tid not in specials and not (
            token.startswith("<|") and token.endswith("|>")
        )
    )
    encoded = json.dumps(vocab, sort_keys=True, separators=(",", ":")).encode()
    return {"tokenizer_sha256": hashlib.sha256(encoded).hexdigest(),
            "vocab_ids": len(set(vocab.values())), "unreachable_text_entries": unreachable}


class PackedTokenWindowIndex:
    """Historic non-overlapping LE uint16 windows; tail/accounting explicit.

    Retains the original seeded permutation and held-out tail-window layout for
    checkpoint compatibility. No overlapping stride or re-shuffling is silently
    introduced. Reads check the initially indexed file identity.
    """

    def __init__(self, train_bin: Path | str, seq_len: int, *, val_windows: int = 0,
                 seed: int = DEFAULT_SEED, vocab_size: Optional[int] = None):
        self.train_bin = Path(train_bin)
        if type(seq_len) is not int or seq_len <= 0:
            raise ValueError("seq_len must be a positive integer")
        if vocab_size is not None and (type(vocab_size) is not int or vocab_size <= 0):
            raise ValueError("vocab_size must be a positive integer")
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        self.seq_len = seq_len
        self.seed = seed
        self.vocab_size = vocab_size
        self.window_tokens = seq_len + 1
        self._snapshot = _FileSnapshot(self.train_bin)
        file_size = self._snapshot.info.st_size
        if file_size % 2:
            raise ValueError(f"truncated uint16 token in {self.train_bin}: {file_size} bytes")
        self.total_tokens = file_size // 2
        self.num_windows, self.tail_tokens = divmod(self.total_tokens, self.window_tokens)
        if type(val_windows) is not int or not 0 <= val_windows <= self.num_windows:
            raise ValueError(f"val_windows {val_windows!r} out of range [0, {self.num_windows}] or not an integer")
        self.val_windows = val_windows
        self.num_train_windows = self.num_windows - val_windows
        self._train_indices = list(range(self.num_train_windows))
        random.Random(seed).shuffle(self._train_indices)

    @property
    def num_val_windows(self) -> int:
        return self.val_windows

    @property
    def train_indices(self) -> list[int]:
        return list(self._train_indices)

    def _read_raw_window(self, handle, window_idx: int) -> bytes:
        size = self.window_tokens * 2
        handle.seek(window_idx * size)
        raw = handle.read(size)
        if len(raw) != size:
            raise ValueError(f"{self.train_bin}: short read at window {window_idx}: {len(raw)} bytes, expected {size}")
        return raw

    def _tokens(self, raw: bytes, label: str) -> array.array:
        tokens = array.array("H")
        tokens.frombytes(raw)
        if sys.byteorder != "little":
            tokens.byteswap()
        if self.vocab_size is not None and tokens and max(tokens) >= self.vocab_size:
            offset, value = next((idx, val) for idx, val in enumerate(tokens) if val >= self.vocab_size)
            raise ValueError(f"{self.train_bin}: {label}: token id {value} at offset {offset} outside [0, {self.vocab_size})")
        return tokens

    def read_window(self, window_idx: int) -> tuple[list[int], list[int]]:
        if type(window_idx) is not int or not 0 <= window_idx < self.num_windows:
            raise IndexError(f"window index {window_idx!r} out of range [0, {self.num_windows}) or not an integer")
        with self._snapshot.open() as handle:
            raw = self._read_raw_window(handle, window_idx)
            token_list = self._tokens(raw, f"window {window_idx}").tolist()
        return token_list[:-1], token_list[1:]

    def val_window_id(self, val_idx: int) -> int:
        if type(val_idx) is not int or not 0 <= val_idx < self.val_windows:
            raise IndexError(f"val index {val_idx!r} out of range [0, {self.val_windows}) or not an integer")
        return self.num_train_windows + val_idx

    def train_window_id(self, cursor: int) -> int:
        if type(cursor) is not int or cursor < 0:
            raise ValueError("train window cursor must be a non-negative integer")
        if self.num_train_windows == 0:
            raise ValueError("no train windows available")
        return self._train_indices[cursor % self.num_train_windows]

    def preflight(self, *, known_ids: Optional[set[int]] = None) -> dict:
        """Hash and range-check every byte, including the unused tail.

        Compare exact raw windows across train/validation. The validation hash
        index is bounded by the held-out window count; byte comparisons verify
        hits, so hashes alone never prove overlap.
        """
        if not self.num_train_windows:
            raise ValueError("no train windows available after validation split")
        digest = hashlib.sha256()
        validation_hashes: dict[bytes, list[int]] = {}
        with self._snapshot.open() as handle:
            for vi in range(self.num_val_windows):
                wid = self.val_window_id(vi)
                raw = self._read_raw_window(handle, wid)
                validation_hashes.setdefault(hashlib.sha256(raw).digest(), []).append(wid)
            for wid in range(self.num_windows):
                raw = self._read_raw_window(handle, wid)
                tokens = self._tokens(raw, f"window {wid}")
                if known_ids is not None:
                    missing = set(tokens) - known_ids
                    if missing:
                        raise ValueError(f"{self.train_bin}: window {wid}: token id {min(missing)} is not in the tokenizer vocabulary")
                digest.update(raw)
                if validation_hashes and wid < self.num_train_windows:
                    for val_wid in validation_hashes.get(hashlib.sha256(raw).digest(), ()):
                        if raw == self._read_raw_window(handle, val_wid):
                            raise ValueError(f"{self.train_bin}: exact train/validation window overlap "
                                             f"(train window {wid}, validation window {val_wid})")
            handle.seek(self.num_windows * self.window_tokens * 2)
            tail = handle.read(self.tail_tokens * 2)
            if len(tail) != self.tail_tokens * 2 or handle.read(1):
                raise ValueError(f"{self.train_bin}: training data changed during packed preflight")
            tokens = self._tokens(tail, "unused tail")
            if known_ids is not None:
                missing = set(tokens) - known_ids
                if missing:
                    raise ValueError(f"{self.train_bin}: unused tail token id {min(missing)} is not in the tokenizer vocabulary")
            digest.update(tail)
        return {
            "schema_version": "inkcat-packed-preflight-v1", "quality_passed": False,
            "train_bin": str(self.train_bin), "sha256": digest.hexdigest(),
            "total_tokens": self.total_tokens, "seq_len": self.seq_len,
            "seed": self.seed, "vocab_size": self.vocab_size,
            "window_tokens": self.window_tokens, "train_windows": self.num_train_windows,
            "validation_windows": self.val_windows, "unused_tail_tokens": self.tail_tokens,
            "unused_transitions": max(0, self.total_tokens - 1 - self.num_windows * self.seq_len),
            "train_targets_per_epoch": self.num_train_windows * self.seq_len,
            "validation_targets": self.val_windows * self.seq_len,
            "validation_duplicate_windows": sum(len(ids) - 1 for ids in validation_hashes.values()),
            "exact_window_overlap_checked": bool(self.val_windows),
            "tokenizer_membership_checked": known_ids is not None,
            "document_disjoint_verified": False,
        }


def _feature_bytes(feature: dict) -> bytes:
    return json.dumps([feature["input_ids"], feature["labels"]], separators=(",", ":")).encode()


class SFTPartition:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.features: list[dict] = []
        self.index: dict[bytes, tuple[int, dict]] = {}
        self.report: dict = {}


def load_sft_partition(path: Path | str, tokenizer, seq_len: int, *, limit: Optional[int] = None,
                       forbidden: Optional[SFTPartition] = None,
                       supervise_all_turns: bool = False) -> SFTPartition:
    """Validate all source rows before choosing the historical first-N sample."""
    if type(seq_len) is not int or seq_len < 2:
        raise ValueError("seq_len must be at least 2 for next-token SFT")
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError("SFT limit must be a non-negative integer")
    if type(supervise_all_turns) is not bool:
        raise ValueError("supervise_all_turns must be a bool")
    partition = SFTPartition(path)
    snapshot = _FileSnapshot(partition.path)
    source_sha = hashlib.sha256()
    feature_sha = hashlib.sha256()
    seen: set[bytes] = set()
    count = duplicates = targets = unknown_targets = unknown_content = lineno = 0
    truncated_examples = dropped_input = dropped_targets = selected_targets = 0
    with snapshot.open() as handle:
        for chunk in handle:
            source_sha.update(chunk)
            for raw in chunk.splitlines():
                lineno += 1
                try:
                    line = raw.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise ValueError(f"{partition.path}:{lineno}: invalid UTF-8: {exc}") from exc
                if not line.strip():
                    continue
                try:
                    row = parse_strict_json(line)
                    if not isinstance(row, dict) or not isinstance(row.get("messages"), list) or not row["messages"]:
                        raise ValueError("messages must be a nonempty array")
                    messages = []
                    for index, message in enumerate(row["messages"], 1):
                        if not isinstance(message, dict) or not isinstance(message.get("role"), str):
                            raise ValueError(f"message {index} must have a string role")
                        if not isinstance(message.get("content"), str):
                            raise ValueError(f"message {index} content must be a string")
                        message["content"].encode("utf-8")  # reject unpaired JSON surrogate escapes
                        messages.append(Message(role=message["role"], content=message["content"]))
                    if supervise_all_turns:
                        feature = tokenizer.encode_chat(
                            messages,
                            max_len=seq_len,
                            include_truncation=True,
                            supervise_all_assistant_turns=True,
                        )
                    else:
                        feature = tokenizer.encode_chat(messages, max_len=seq_len, include_truncation=True)
                    truncation = feature.pop("truncation")
                    if messages[-1].role != "assistant":
                        raise ValueError("expected a final assistant reply")
                    if not messages[-1].content.strip():
                        raise ValueError("final assistant reply must be nonblank")
                    if supervise_all_turns:
                        for idx, msg in enumerate(messages[:-1], 1):
                            if msg.role == "assistant" and not msg.content.strip():
                                raise ValueError(f"assistant message {idx} must be nonblank")
                    if feature["num_trained_tokens"] == 0:
                        raise ValueError("no supervised next-token targets")
                    encoded = _feature_bytes(feature)
                    fingerprint = hashlib.sha256(encoded).digest()
                    if forbidden is not None and fingerprint in forbidden.index:
                        train_line, train_feature = forbidden.index[fingerprint]
                        if _feature_bytes(train_feature) == encoded:
                            raise ValueError(f"exact encoded train/validation overlap with {forbidden.path}:{train_line}")
                except (ValueError, KeyError) as exc:
                    raise ValueError(f"{partition.path}:{lineno}: {exc}") from exc
                feature_sha.update(encoded)
                feature_sha.update(b"\n")
                if fingerprint in seen:
                    duplicates += 1
                seen.add(fingerprint)
                count += 1
                if truncation["dropped_input_tokens"]:
                    truncated_examples += 1
                dropped_input += truncation["dropped_input_tokens"]
                dropped_targets += truncation["dropped_supervised_targets"]
                labels = feature["labels"][1:]
                targets += sum(value != -100 for value in labels)
                unknown_targets += sum(value == tokenizer.unk_id for value in labels)
                if supervise_all_turns:
                    reply_token_ids = [
                        tid
                        for msg in messages
                        if msg.role == "assistant"
                        for tid in tokenizer.encode(msg.content)
                    ]
                    if reply_token_ids and all(tid == tokenizer.unk_id for tid in reply_token_ids):
                        unknown_content += 1
                elif all(tid == tokenizer.unk_id for tid in tokenizer.encode(messages[-1].content)):
                    unknown_content += 1
                if limit is None or len(partition.features) < limit:
                    partition.features.append(feature)
                    selected_targets += feature["num_trained_tokens"]
                    # Training keeps every feature, so we can verify held-out
                    # hash hits against the exact model-visible sequence.
                    if forbidden is None and limit is None:
                        partition.index.setdefault(fingerprint, (lineno, feature))
    partition.report = {
        "path": str(partition.path), "source_sha256": source_sha.hexdigest(),
        "feature_sha256": feature_sha.hexdigest(), "total_examples": count,
        "selected_examples": len(partition.features), "duplicate_examples": duplicates,
        "excluded_examples": count - len(partition.features), "selected_supervised_targets": selected_targets,
        "supervised_targets": targets, "unknown_supervised_targets": unknown_targets,
        "all_unknown_reply_examples": unknown_content,
        "truncated_examples": truncated_examples, "dropped_input_tokens": dropped_input,
        "dropped_supervised_targets": dropped_targets,
    }
    return partition


def prepare_sft_partitions(
    train_path: Path | str,
    val_path: Optional[Path | str],
    tokenizer,
    seq_len: int,
    *,
    supervise_all_turns: bool = False,
):
    if type(supervise_all_turns) is not bool:
        raise ValueError("supervise_all_turns must be a bool")
    train_path = Path(train_path)
    if val_path is not None:
        val_path = Path(val_path)
        if train_path.resolve() == val_path.resolve() or train_path.samefile(val_path):
            raise ValueError("training and validation refer to the same file")
    train = load_sft_partition(train_path, tokenizer, seq_len, supervise_all_turns=supervise_all_turns)
    if not train.features:
        raise ValueError(f"no training examples found in {train_path}")
    val = (
        load_sft_partition(
            val_path, tokenizer, seq_len, limit=64, forbidden=train, supervise_all_turns=supervise_all_turns
        )
        if val_path is not None
        else None
    )
    if val is not None and not val.features:
        raise ValueError(f"no validation examples found in {val_path}")
    report = {
        "schema_version": "inkcat-sft-preflight-v1", "quality_passed": False, "seq_len": seq_len,
        "supervise_all_turns": supervise_all_turns,
        "train": train.report, "validation": val.report if val else None,
        "tokenizer": tokenizer_data_report(tokenizer),
        "exact_encoded_overlap_checked": val is not None, "document_disjoint_verified": False,
    }
    return train.features, val.features if val else [], report
