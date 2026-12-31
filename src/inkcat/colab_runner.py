"""Colab Tesla T4 runner for pretrain / SFT / benchmark jobs (lazy torch).

The public API splits into two layers:

* Pure-stdlib layer -- imports and runs with **zero** third-party dependencies,
  so it works on Python 3.9+ even when ``torch`` is not installed:
  :class:`UnicodeCharTokenizer`, :class:`PackedTokenWindowIndex`,
  :func:`find_latest_checkpoint`, :func:`prune_old_checkpoints`,
  :func:`atomic_write_json`.

* Lazy-torch layer -- torch is imported inside each helper, never at module
  import time: :func:`run_benchmark_entries`, :func:`run_pretrain`,
  :func:`run_sft`, and the :func:`main` CLI (``python -m inkcat.colab_runner ...``).
"""
from __future__ import annotations

import argparse
import array
import contextlib
import gc
import json
import math
import os
import random
import re
import sys
import tempfile
import time
import unicodedata
import warnings
from pathlib import Path
from typing import Any, Iterable, Optional

try:
    import torch  # type: ignore[import-not-found]
    _HAS_TORCH = True
except Exception:  # torch not installed
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

from .chat_template import Message, render_conversation
from .checkpoints import (
    checkpoint_candidates, checkpoint_filename_step, json_sha256, resume_progress, sft_feature_sha256,
    sha256_file, validate_model_state,
)
from .config import ModelSpec, MODEL_PRESETS
from .kernels import build_t4_optimizer
from .trainer_t4 import ChatSFTBatchCollator, T4TrainConfig, T4Trainer, encode_final_reply

_SPECIAL_TOKEN_RE = re.compile(r"<\|[^>]+\|>")

DEFAULT_SEED = 20261230
DEFAULT_TARGET_VOCAB_SIZE = 16576

# Base tokens the vocab file is expected to provide; their ids are preserved
# exactly as stored in the file.
_ALIAS_SOURCES = {
    "<|pad|>": "<pad>",
    "<|unk|>": "<unk>",
    "<|bos|>": "<bos>",
    "<|eos|>": "<eos>",
}

# Special tokens (from inkcat.chat_template, plus <|system|>) registered into
# free ids starting at the number of distinct base IDs, in this order.
_REGISTER_TOKENS = (
    "<|user|>",
    "<|assistant|>",
    "<|think|>",
    "<|/think|>",
    "<|image_start|>",
    "<|image_pad|>",
    "<|image_end|>",
    "<|tool_call|>",
    "<|/tool_call|>",
    "<|tool_response|>",
    "<|/tool_response|>",
    "<|system|>",
)


def _require_torch() -> None:
    if not _HAS_TORCH:
        raise RuntimeError(
            "torch is required for this operation; install torch to run benchmark/pretrain/sft"
        )


def _resolve_device(device: str = "auto") -> str:
    device = str(device)
    if device == "auto":
        if _HAS_TORCH and torch.cuda.is_available():  # type: ignore[attr-defined]
            return "cuda"
        return "cpu"
    return device


def _cuda_amp_ctx(device: str):
    if device == "cuda" and _HAS_TORCH and torch.cuda.is_available():  # type: ignore[attr-defined]
        return torch.amp.autocast("cuda", dtype=torch.float16)  # type: ignore[attr-defined]
    return contextlib.nullcontext()


# ---------------------------------------------------------------------------
# Pure-stdlib layer
# ---------------------------------------------------------------------------

def _unique_vocab_entries(pairs: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    """Keep duplicate JSON object keys and list tokens from silently replacing IDs."""
    entries: dict[str, Any] = {}
    for token, value in pairs:
        if not isinstance(token, str) or not token:
            raise ValueError("vocab token must be a nonempty string")
        if token in entries:
            raise ValueError(f"duplicate vocab token or key: {token!r}")
        entries[token] = value
    return entries


class UnicodeCharTokenizer:
    """Character-level tokenizer with a Unicode NFC vocabulary.

    Loads a vocab JSON of the form::

        {"type": "unicode_character", "vocab": {token: id} | [token, ...],
         "normalization": "NFC"}

    Base ids (``<pad>``, ``<unk>``, ``<bos>``, ``<eos>``) are required and preserved
    from the file. Their ``<|...|>`` aliases are also accepted as input.
    Remaining special tokens from :data:`inkcat.chat_template.SPECIAL_TOKENS`
    (plus ``<|system|>``) are registered into free ids starting at the number
    of distinct base IDs.
    """

    def __init__(
        self,
        vocab: dict[str, int],
        *,
        unk_id: int,
        pad_id: int,
        bos_id: int,
        eos_id: int,
        special_ids: set[int],
    ) -> None:
        self._vocab = dict(vocab)
        self._id_to_token = {tid: token for token, tid in self._vocab.items()}
        # Keep decode deterministic when a file includes both spellings.
        for alias in _ALIAS_SOURCES:
            if alias in self._vocab:
                self._id_to_token[self._vocab[alias]] = alias
        self.unk_id = int(unk_id)
        self.pad_id = int(pad_id)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self._special_ids = set(special_ids)

    @property
    def vocab(self) -> dict[str, int]:
        return self._vocab

    @property
    def id_to_token(self) -> dict[int, str]:
        return self._id_to_token

    @property
    def special_ids(self) -> set[int]:
        return set(self._special_ids)

    @classmethod
    def from_file(
        cls, path: Path | str, *, target_vocab_size: int = DEFAULT_TARGET_VOCAB_SIZE
    ) -> "UnicodeCharTokenizer":
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_vocab_entries)
        if not isinstance(data, dict):
            raise ValueError(f"vocab JSON must be an object, got {type(data).__name__}")
        if data.get("type") != "unicode_character":
            raise ValueError(f"unsupported vocab type: {data.get('type')!r}")
        raw_vocab = data.get("vocab")
        if isinstance(raw_vocab, dict):
            base_vocab: dict[str, int] = raw_vocab
        elif isinstance(raw_vocab, list):
            base_vocab = _unique_vocab_entries((token, idx) for idx, token in enumerate(raw_vocab))
        else:
            raise ValueError('vocab JSON must contain "vocab" as an object or array')

        target_vocab_size = int(target_vocab_size)
        used_ids: dict[int, str] = {}
        for token, tid in base_vocab.items():
            if type(tid) is not int:
                raise ValueError(f"vocab id for {token!r} must be an integer")
            if tid < 0 or tid >= target_vocab_size:
                raise ValueError(
                    f"vocab id {tid} for {token!r} is outside [0, {target_vocab_size})"
                )
            source = _ALIAS_SOURCES.get(token, token)
            if tid in used_ids and used_ids[tid] != source:
                raise ValueError(f"duplicate vocab id {tid} for {token!r}")
            used_ids[tid] = source

        vocab: dict[str, int] = dict(base_vocab)

        # Aliases share base ids; they do not consume new ids.
        for alias, source in _ALIAS_SOURCES.items():
            if source in vocab:
                if alias in vocab and vocab[alias] != vocab[source]:
                    raise ValueError(f"conflicting vocab ids for {source!r} and {alias!r}")
                vocab[alias] = vocab[source]
            elif alias not in vocab:
                raise ValueError(f"missing required vocab token {source!r} or {alias!r}")

        pad_id = vocab["<|pad|>"]
        unk_id = vocab["<|unk|>"]
        bos_id = vocab["<|bos|>"]
        eos_id = vocab["<|eos|>"]

        # Skip occupied sparse IDs. An explicit alias pair counts as one slot.
        next_id = len(used_ids)
        for token in _REGISTER_TOKENS:
            if token in vocab:
                continue
            while next_id in used_ids:
                next_id += 1
            if next_id >= target_vocab_size:
                raise ValueError(
                    f"target_vocab_size {target_vocab_size} too small to register {token!r}"
                )
            vocab[token] = next_id
            next_id += 1

        special_ids = {pad_id, unk_id, bos_id, eos_id} | {vocab[t] for t in _REGISTER_TOKENS}
        return cls(vocab, unk_id=unk_id, pad_id=pad_id, bos_id=bos_id, eos_id=eos_id,
                   special_ids=special_ids)

    def encode(self, text: str) -> list[int]:
        """Encode ``text``: special tokens kept intact, other spans NFC
        normalized and encoded character by character."""
        ids: list[int] = []
        pos = 0
        for match in _SPECIAL_TOKEN_RE.finditer(text):
            if match.start() > pos:
                span = unicodedata.normalize("NFC", text[pos:match.start()])
                ids.extend(self._vocab.get(ch, self.unk_id) for ch in span)
            token = match.group(0)
            ids.append(self._vocab.get(token, self.unk_id))
            pos = match.end()
        if pos < len(text):
            span = unicodedata.normalize("NFC", text[pos:])
            ids.extend(self._vocab.get(ch, self.unk_id) for ch in span)
        return ids

    def decode(self, ids: list[int], *, skip_special: bool = False) -> str:
        chars: list[str] = []
        for tid in ids:
            token = self._id_to_token.get(int(tid))
            if token is None:
                continue
            if skip_special and int(tid) in self._special_ids:
                continue
            chars.append(token)
        return "".join(chars)

    def encode_chat(
        self, messages: list[Message], *, max_len: int = 1024
    ) -> dict[str, Any]:
        """Encode the terminal assistant reply and EOS, masking its context."""
        return encode_final_reply(messages, self.encode, max_len=max_len)


class PackedTokenWindowIndex:
    """Deterministic window index over a raw ``uint16`` little-endian ``train.bin``.

    ``total_tokens = file_size // 2``; non-overlapping ``seq_len + 1`` windows;
    the last ``val_windows`` windows are held out for validation; train windows
    are deterministically permuted with ``seed``.  Reads touch only
    ``(seq_len + 1) * 2`` bytes per window (``seek`` + ``read`` +
    ``array("H")``). When ``vocab_size`` is given, each read checks every token
    including the final target before it can reach the model.
    """

    def __init__(
        self,
        train_bin: Path | str,
        seq_len: int,
        *,
        val_windows: int = 0,
        seed: int = DEFAULT_SEED,
        vocab_size: Optional[int] = None,
    ) -> None:
        self.train_bin = Path(train_bin)
        self.seq_len = int(seq_len)
        if self.seq_len <= 0:
            raise ValueError("seq_len must be positive")
        if vocab_size is not None and vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        self.vocab_size = vocab_size
        self.window_tokens = self.seq_len + 1
        file_size = self.train_bin.stat().st_size
        if file_size % 2:
            raise ValueError(f"truncated uint16 token in {self.train_bin}: {file_size} bytes")
        self.total_tokens = file_size // 2
        self.num_windows = self.total_tokens // self.window_tokens
        val_windows = int(val_windows)
        if val_windows < 0 or val_windows > self.num_windows:
            raise ValueError(
                f"val_windows {val_windows} out of range [0, {self.num_windows}]"
            )
        self.val_windows = val_windows
        self.num_train_windows = self.num_windows - self.val_windows
        train_indices = list(range(self.num_train_windows))
        random.Random(int(seed)).shuffle(train_indices)
        self._train_indices = train_indices

    @property
    def num_val_windows(self) -> int:
        """Number of held-out validation windows."""
        return self.val_windows

    @property
    def train_indices(self) -> list[int]:
        """Deterministically permuted train window indices."""
        return list(self._train_indices)

    def read_window(self, window_idx: int) -> tuple[list[int], list[int]]:
        """Read absolute window ``window_idx`` from the file (O(1) RAM)."""
        window_idx = int(window_idx)
        if not 0 <= window_idx < self.num_windows:
            raise IndexError(f"window index {window_idx} out of range [0, {self.num_windows})")
        offset = window_idx * self.window_tokens * 2
        with open(self.train_bin, "rb") as handle:
            handle.seek(offset)
            raw = handle.read(self.window_tokens * 2)
        if len(raw) != self.window_tokens * 2:
            raise EOFError(
                f"short read at window {window_idx}: {len(raw)} bytes, "
                f"expected {self.window_tokens * 2}"
            )
        tokens = array.array("H")
        tokens.frombytes(raw)
        if sys.byteorder != "little":
            tokens.byteswap()
        token_list = tokens.tolist()
        if self.vocab_size is not None:
            largest = max(token_list)
            if largest >= self.vocab_size:
                raise ValueError(f"window {window_idx}: token id {largest} outside [0, {self.vocab_size})")
        return token_list[:-1], token_list[1:]

    def val_window_id(self, val_idx: int) -> int:
        """Absolute window id of validation window ``val_idx``."""
        val_idx = int(val_idx)
        if not 0 <= val_idx < self.val_windows:
            raise IndexError(f"val index {val_idx} out of range [0, {self.val_windows})")
        return self.num_train_windows + val_idx

    def train_window_id(self, cursor: int) -> int:
        """Train window id for cursor ``cursor``; wraps cleanly across epochs
        (``epoch = cursor // len(train_indices)``)."""
        cursor = int(cursor)
        if self.num_train_windows == 0:
            raise ValueError("no train windows available")
        return self._train_indices[cursor % self.num_train_windows]


def find_latest_checkpoint(checkpoint_dir: Path | str) -> Optional[Path]:
    """Return the highest committed step, rejecting ambiguous or broken names."""
    checkpoints = checkpoint_candidates(checkpoint_dir)
    return checkpoints[-1][1] if checkpoints else None


def _validate_retention(keep_last: int) -> None:
    if type(keep_last) is not int or keep_last < 0:
        raise ValueError("keep_last must be a non-negative integer (0 disables pruning)")


def prune_old_checkpoints(checkpoint_dir: Path | str, keep_last: int = 2) -> list[Path]:
    """Keep the last N committed files; zero retains all (disables pruning)."""
    _validate_retention(keep_last)
    checkpoints = checkpoint_candidates(checkpoint_dir)
    to_remove = [path for _, path in checkpoints[:-keep_last]] if keep_last else []
    removed: list[Path] = []
    for path in to_remove:
        try:
            path.unlink()
            removed.append(path)
        except OSError as exc:
            warnings.warn(f"could not prune checkpoint {path}: {exc}", RuntimeWarning, stacklevel=2)
    return removed


def _validate_checkpoint_outputs(checkpoint_dir: Path | str, status_file: Path | str, keep_last: int) -> None:
    _validate_retention(keep_last)
    directory = Path(checkpoint_dir).resolve()
    status_path = Path(status_file)
    for candidate in (status_path, status_path.resolve()):
        if candidate.parent.resolve() == directory and checkpoint_filename_step(candidate) is not None:
            raise ValueError("status file must not overwrite a numbered checkpoint")


@contextlib.contextmanager
def _report_session_failures(write_status):
    """Record a failed/interrupted session without obscuring the original error."""
    try:
        yield
    except BaseException as exc:
        try:
            write_status("failed", error=f"{type(exc).__name__}: {exc}")
        except Exception as status_error:
            print(f"warning: could not report session failure: {status_error}", file=sys.stderr)
        raise


def atomic_write_json(path: Path | str, payload: dict[str, Any]) -> None:
    """Write JSON atomically: temp file + fsync + os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp:
            json.dump(payload, tmp, indent=2, sort_keys=True, ensure_ascii=False)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _excess_ngram_repetition(text: str, n: int) -> float:
    if n <= 0 or len(text) < n:
        return 0.0
    total = len(text) - n + 1
    seen: set[str] = set()
    excess = 0
    for i in range(total):
        gram = text[i : i + n]
        if gram in seen:
            excess += 1
        else:
            seen.add(gram)
    return excess / total


def compute_generation_metrics(text: str) -> dict[str, Any]:
    """Compute lightweight character/CJK and n-gram repetition metrics (pure stdlib)."""
    char_len = len(text)
    han_chars = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    han_ratio = (han_chars / char_len) if char_len > 0 else 0.0
    rep4 = _excess_ngram_repetition(text, 4)
    rep8 = _excess_ngram_repetition(text, 8)
    return {
        "char_len": char_len,
        "han_chars": han_chars,
        "han_ratio": han_ratio,
        "rep4": rep4,
        "rep8": rep8,
        "non_empty": bool(text.strip()),
    }


DEFAULT_CLASSICAL_EVAL_PANEL: tuple[dict[str, str], ...] = (
    {
        "category": "chat",
        "prompt": "子曰：学而时习之，不亦说乎？请以古风简答。",
    },
    {
        "category": "compose_poem",
        "prompt": "请作七言绝句一首，题为《秋江夜泊》。",
    },
    {
        "category": "revise_poem",
        "prompt": "润色下句：春风吹绿江南岸，明月照亮旧城楼。",
    },
    {
        "category": "classical_writing",
        "prompt": "仿欧阳修笔法，写一段书斋记事。",
    },
)


# ---------------------------------------------------------------------------
# Lazy-torch layer
# ---------------------------------------------------------------------------

def _benchmark_one(
    *,
    spec: ModelSpec,
    optimizer_name: str,
    seq_len: int,
    micro_batch: int,
    steps: int,
    grad_accum: int,
    chunk_size: int,
    device: str,
) -> dict[str, Any]:
    from .model import InkcatForCausalLM
    from .trainer_t4 import T4TrainConfig, T4Trainer

    torch.manual_seed(137)
    model = InkcatForCausalLM(spec).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    optimizer = build_t4_optimizer(
        model,
        optimizer_name=optimizer_name,
        lr=3e-4,
        weight_decay=0.1,
        is_cuda=device == "cuda",
    )
    config = T4TrainConfig(
        model_preset=spec.name if spec.name in MODEL_PRESETS else "inkcat-0.2-t4-500m",
        stage="pretrain",
        optimizer=optimizer_name,
        lr=3e-4,
        min_lr=1e-5,
        warmup_steps=0,
        max_steps=max(steps, 1),
        micro_batch_size=micro_batch,
        grad_accum_steps=grad_accum,
        seq_len=seq_len,
        chunk_size=chunk_size,
    )
    trainer = T4Trainer(config, model, optimizer=optimizer, device=device)
    input_ids = torch.randint(0, spec.vocab_size, (micro_batch, seq_len), device=device)
    labels = torch.randint(0, spec.vocab_size, (micro_batch, seq_len), device=device)
    batch = {"input_ids": input_ids, "labels": labels}

    trainer.train_step(batch)  # warmup
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    losses: list[float] = []
    t0 = time.perf_counter()
    for _ in range(max(steps, 1)):
        metrics = trainer.train_step(batch)
        losses.append(float(metrics["loss"]))
    if device == "cuda":
        torch.cuda.synchronize()

    dt = max(time.perf_counter() - t0, 1e-9)
    peak_vram = (
        torch.cuda.max_memory_allocated() / (1024 * 1024) if device == "cuda" else 0.0
    )
    return {
        "param_count": int(param_count),
        "peak_vram_mb": round(float(peak_vram), 2),
        "tok_s": round(float(micro_batch * seq_len * len(losses) / dt), 4),
        "sec_per_step": round(dt / max(len(losses), 1), 6),
        "initial_loss": round(losses[0], 6),
        "final_loss": round(losses[-1], 6),
        "finite": bool(all(math.isfinite(v) for v in losses)),
        "oom": False,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
    }


def run_benchmark_entries(
    entries: list[dict],
    *,
    train_bin: Optional[Path] = None,
    steps: int = 6,
    grad_accum: int = 4,
    chunk_size: int = 256,
    device: str = "auto",
) -> dict:
    """Benchmark one or more ``{"spec", "optimizer", "seq_len", "micro_batch"}``
    entries.  Returns ``{"device", "num_entries", "results"}`` with per-entry
    metrics (gpu_name, torch_version, cuda_version, preset, optimizer,
    param_count, peak_vram_mb, tok_s, sec_per_step, initial_loss, final_loss,
    finite, oom, error)."""
    _require_torch()
    import torch  # noqa: F401

    device = _resolve_device(device)
    del train_bin  # reserved for future packed-file input
    results: list[dict[str, Any]] = []
    for entry in entries:
        spec = entry["spec"]
        optimizer_name = str(entry.get("optimizer", "adamw"))
        seq_len = int(entry.get("seq_len", 1024))
        micro_batch = int(entry.get("micro_batch", 1))
        entry_result: dict[str, Any] = {
            "preset": spec.name,
            "optimizer": optimizer_name,
            "seq_len": seq_len,
            "micro_batch": micro_batch,
            "device": device,
            "gpu_name": "cpu",
            "torch_version": getattr(torch, "__version__", "unknown"),
            "cuda_version": getattr(getattr(torch, "version", None), "cuda", None),
            "param_count": None,
            "peak_vram_mb": 0.0,
            "tok_s": 0.0,
            "sec_per_step": 0.0,
            "initial_loss": None,
            "final_loss": None,
            "finite": False,
            "oom": False,
            "error": None,
        }
        try:
            metrics = _benchmark_one(
                spec=spec,
                optimizer_name=optimizer_name,
                seq_len=seq_len,
                micro_batch=micro_batch,
                steps=int(steps),
                grad_accum=int(grad_accum),
                chunk_size=int(chunk_size),
                device=device,
            )
            entry_result.update(metrics)
        except Exception as exc:  # keep benchmarking the remaining entries
            msg = str(exc).lower()
            oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
            is_oom = (oom_cls is not None and isinstance(exc, oom_cls)) or (
                "out of memory" in msg
            )
            entry_result["oom"] = bool(is_oom)
            entry_result["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            gc.collect()
            if device == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
                try:
                    torch.cuda.reset_peak_memory_stats()
                except Exception:
                    pass
        results.append(entry_result)
    return {"device": device, "num_entries": len(results), "results": results}


def _validate_training_batch(micro_batch: int, grad_accum: int) -> None:
    # An empty accumulation range would spin forever without advancing step.
    if grad_accum <= 0:
        raise ValueError("--grad-accum must be positive")
    if micro_batch <= 0:
        raise ValueError("--micro-batch must be positive")


def run_pretrain(
    spec: ModelSpec,
    *,
    optimizer: str,
    train_bin: Path,
    tokenizer_path: Optional[Path] = None,
    checkpoint_dir: Path,
    status_file: Path,
    seq_len: int = 1024,
    micro_batch: int = 2,
    grad_accum: int = 8,
    chunk_size: int = 256,
    lr: float = 3e-4,
    min_lr: float = 3e-5,
    warmup_steps: int = 100,
    max_steps: int = 10000,
    session_steps: Optional[int] = None,
    save_every_steps: int = 50,
    save_every_seconds: float = 180.0,
    eval_every_steps: int = 100,
    val_windows: int = 32,
    keep_checkpoints: int = 2,
    seed: int = DEFAULT_SEED,
    device: str = "auto",
) -> dict:
    """Run (or resume) a pretraining session on a packed ``train.bin`` file."""
    _validate_training_batch(micro_batch, grad_accum)
    _validate_checkpoint_outputs(checkpoint_dir, status_file, keep_checkpoints)
    index = PackedTokenWindowIndex(
        train_bin, seq_len=seq_len, val_windows=val_windows, seed=int(seed), vocab_size=spec.vocab_size
    )
    if not index.num_train_windows:
        raise ValueError("no train windows available after validation split")
    tokenizer: Optional[UnicodeCharTokenizer] = None
    if tokenizer_path is not None:
        tokenizer = UnicodeCharTokenizer.from_file(tokenizer_path, target_vocab_size=spec.vocab_size)

    _require_torch()
    import torch  # noqa: F401

    from .model import InkcatForCausalLM

    torch.manual_seed(int(seed))
    device = _resolve_device(device)
    checkpoint_dir = Path(checkpoint_dir)
    status_file = Path(status_file)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    status_file.parent.mkdir(parents=True, exist_ok=True)
    latest = find_latest_checkpoint(checkpoint_dir)
    resume_context = {
        "train_sha256": sha256_file(index.train_bin, expected_size=index.total_tokens * 2),
        "seq_len": seq_len,
        "val_windows": val_windows,
        "num_train_windows": index.num_train_windows,
    }

    model = InkcatForCausalLM(spec).to(device)  # _init_weights ran in __init__
    optim = build_t4_optimizer(
        model,
        optimizer_name=optimizer,
        lr=lr,
        weight_decay=0.1,
        is_cuda=device == "cuda",
    )
    config_preset = spec.name if spec.name in MODEL_PRESETS else "inkcat-0.2-t4-500m"
    config = T4TrainConfig(
        model_preset=config_preset,
        stage="pretrain",
        optimizer=optimizer,
        lr=lr,
        min_lr=min_lr,
        warmup_steps=warmup_steps,
        max_steps=max_steps,
        micro_batch_size=micro_batch,
        grad_accum_steps=grad_accum,
        seq_len=seq_len,
        chunk_size=chunk_size,
    )
    trainer = T4Trainer(config, model, optimizer=optim, device=device)

    step = 0
    window_cursor = 0
    tokens_seen = 0
    latest_checkpoint: Optional[Path] = None

    if latest is not None:
        loaded = trainer.load_checkpoint(latest, weights_only=True)
        step, window_cursor, tokens_seen = resume_progress(
            loaded, seed=int(seed), cursor_key="window_cursor", context=resume_context
        )
        latest_checkpoint = latest

    target = (
        max_steps
        if session_steps is None
        else min(int(max_steps), step + int(session_steps))
    )

    start_time = time.perf_counter()
    last_save_time = start_time
    last_metrics: Optional[dict] = None
    val_nll: Optional[float] = None
    val_ppl: Optional[float] = None
    samples: Optional[list[str]] = None

    def epoch_of(cursor: int) -> int:
        return cursor // max(index.num_train_windows, 1)

    def evaluate() -> None:
        nonlocal val_nll, val_ppl
        if index.num_val_windows == 0:
            val_nll = None
            val_ppl = None
            return
        model.eval()
        total = 0.0
        count = 0
        with torch.no_grad(), _cuda_amp_ctx(device):
            for vi in range(index.num_val_windows):
                abs_window = index.num_train_windows + vi
                if abs_window >= index.num_windows:
                    break
                x, y = index.read_window(abs_window)
                full = x + [y[-1]]
                input_ids = torch.tensor([full], dtype=torch.long, device=device)
                labels = torch.tensor([full], dtype=torch.long, device=device)
                loss, _ = model(input_ids, labels=labels, chunk_size=chunk_size)
                total += float(loss.detach())
                count += 1
        model.train()
        if count == 0:
            val_nll = None
            val_ppl = None
        else:
            val_nll = total / count
            val_ppl = math.exp(min(val_nll, 20.0))

    def generate_samples() -> None:
        nonlocal samples
        if tokenizer is None:
            samples = None
            return
        prompts = ["春風又綠江南岸，", "月落烏啼霜滿天，", "子曰：學而時習之，"]
        outs: list[str] = []
        model.eval()
        with torch.no_grad(), _cuda_amp_ctx(device):
            for prompt in prompts:
                prompt_ids = tokenizer.encode(prompt)
                input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                out = model.generate(
                    input_ids,
                    max_new_tokens=32,
                    temperature=0.8,
                    top_k=40,
                    eos_token_id=tokenizer.eos_id,
                )
                gen = out[0, len(prompt_ids) :].tolist()
                outs.append(tokenizer.decode(gen, skip_special=True))
        model.train()
        samples = outs

    def save_current() -> None:
        nonlocal last_save_time, latest_checkpoint
        ckpt_path = checkpoint_dir / f"checkpoint_step_{step:06d}.pt"
        meta = {
            "step": step,
            "window_cursor": window_cursor,
            "tokens_seen": tokens_seen,
            "seed": int(seed),
            "resume_context": resume_context,
        }
        trainer.save_checkpoint(ckpt_path, step=step, meta=meta)
        latest_checkpoint = ckpt_path
        last_save_time = time.perf_counter()
        prune_old_checkpoints(checkpoint_dir, keep_last=keep_checkpoints)

    def write_status(state: str, *, error: Optional[str] = None) -> None:
        if last_metrics is None:
            train_loss = None
            tok_s = 0.0
            peak_vram_mb = 0.0
        else:
            train_loss = float(last_metrics["loss"])
            tok_s = float(last_metrics["tok_s"])
            peak_vram_mb = float(last_metrics["peak_vram_mb"])
        payload = {
            "state": state,
            "preset": spec.name,
            "optimizer": optimizer,
            "step": step,
            "max_steps": max_steps,
            "window_cursor": window_cursor,
            "epoch": epoch_of(window_cursor),
            "tokens_seen": tokens_seen,
            "train_loss": train_loss,
            "val_nll": val_nll,
            "val_ppl": val_ppl,
            "lr": float(trainer.optimizer.param_groups[0]["lr"]),
            "tok_s": tok_s,
            "peak_vram_mb": peak_vram_mb,
            "samples": samples or [],
            "latest_checkpoint": (
                str(latest_checkpoint) if latest_checkpoint is not None else None
            ),
            "checkpoint_step": checkpoint_filename_step(latest_checkpoint) if latest_checkpoint is not None else None,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "quality_passed": False,
        }
        if error is not None:
            payload["error"] = error
        atomic_write_json(status_file, payload)

    # Immediate live status for remote monitoring, before any training step.
    with _report_session_failures(write_status):
        write_status("running")

        while step < target:
            for _ in range(grad_accum):
                if step >= target:
                    break
                seqs = []
                for _ in range(micro_batch):
                    abs_window = index.train_window_id(window_cursor)
                    window_cursor += 1
                    x, y = index.read_window(abs_window)
                    seqs.append(x + [y[-1]])
                batch = {
                    "input_ids": torch.tensor(seqs, dtype=torch.long, device=device),
                    "labels": torch.tensor(seqs, dtype=torch.long, device=device),
                }
                last_metrics = trainer.train_step(batch)
                step = trainer.global_step
                tokens_seen += int(last_metrics["tokens"])
                if last_metrics["stepped"]:
                    do_eval = eval_every_steps > 0 and (
                        step % eval_every_steps == 0 or step == target
                    )
                    now = time.perf_counter()
                    do_save = (
                        step == target
                        or (save_every_steps > 0 and step % save_every_steps == 0)
                        or (now - last_save_time) >= save_every_seconds
                    )
                    # Publish the restart point before optional evaluation/sampling.
                    if do_save:
                        save_current()
                    if do_eval:
                        evaluate()
                        generate_samples()
                    write_status("running")
                    break

        write_status("completed")
    return {
        "state": "completed",
        "step": step,
        "window_cursor": window_cursor,
        "epoch": epoch_of(window_cursor),
        "tokens_seen": tokens_seen,
        "train_loss": float(last_metrics["loss"]) if last_metrics else None,
        "val_nll": val_nll,
        "val_ppl": val_ppl,
        "samples": samples,
        "latest_checkpoint": (
            str(latest_checkpoint) if latest_checkpoint is not None else None
        ),
        "status_file": str(status_file),
    }


def _load_sft_features(
    path: Path, tokenizer: UnicodeCharTokenizer, seq_len: int, *, limit: Optional[int] = None
) -> list[dict[str, Any]]:
    """Preflight every JSONL record; keep old messages schema and row order."""
    features: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("messages"), list) or not row["messages"]:
                    raise ValueError("messages must be a nonempty array")
                messages: list[Message] = []
                for index, message in enumerate(row["messages"], 1):
                    if not isinstance(message, dict) or not isinstance(message.get("role"), str):
                        raise ValueError(f"message {index} must have a string role")
                    if not isinstance(message.get("content"), str):
                        raise ValueError(f"message {index} content must be a string")
                    messages.append(Message(role=message["role"], content=message["content"]))
                feature = tokenizer.encode_chat(messages, max_len=seq_len)
                if messages[-1].role != "assistant":
                    raise ValueError("expected a final assistant reply")
                if not messages[-1].content.strip():
                    raise ValueError("final assistant reply must be nonblank")
                if feature["num_trained_tokens"] == 0:
                    raise ValueError("no supervised next-token targets")
            except (ValueError, KeyError) as exc:
                raise ValueError(f"{path}:{lineno}: {exc}") from exc
            # Preserve the first-64 evaluation policy, but validate every row.
            if limit is None or len(features) < limit:
                features.append(feature)
    return features


def run_sft(
    spec: ModelSpec,
    *,
    optimizer: str,
    train_jsonl: Path,
    val_jsonl: Optional[Path],
    tokenizer_path: Path,
    init_checkpoint: Optional[Path],
    checkpoint_dir: Path,
    status_file: Path,
    seq_len: int = 1024,
    micro_batch: int = 2,
    grad_accum: int = 8,
    chunk_size: int = 256,
    lr: float = 5e-5,
    min_lr: float = 5e-6,
    warmup_steps: int = 50,
    max_steps: int = 2000,
    session_steps: Optional[int] = None,
    save_every_steps: int = 50,
    save_every_seconds: float = 180.0,
    eval_every_steps: int = 100,
    keep_checkpoints: int = 2,
    seed: int = DEFAULT_SEED,
    device: str = "auto",
) -> dict:
    """Run (or resume) a Classical Chinese SFT session on JSONL chat data."""
    _validate_training_batch(micro_batch, grad_accum)
    _validate_checkpoint_outputs(checkpoint_dir, status_file, keep_checkpoints)
    if init_checkpoint is not None and Path(init_checkpoint).resolve() == Path(status_file).resolve():
        raise ValueError("status file must not overwrite the initialization checkpoint")
    if seq_len < 2:
        raise ValueError("--seq-len must be at least 2 for next-token SFT")
    tokenizer = UnicodeCharTokenizer.from_file(tokenizer_path, target_vocab_size=spec.vocab_size)
    train_jsonl = Path(train_jsonl)
    train_features = _load_sft_features(train_jsonl, tokenizer, seq_len)
    if not train_features:
        raise ValueError(f"no training examples found in {train_jsonl}")
    val_features = _load_sft_features(Path(val_jsonl), tokenizer, seq_len, limit=64) if val_jsonl is not None else []

    _require_torch()
    import torch  # noqa: F401

    from .model import InkcatForCausalLM

    torch.manual_seed(int(seed))
    device = _resolve_device(device)
    init_checkpoint = Path(init_checkpoint) if init_checkpoint is not None else None
    checkpoint_dir = Path(checkpoint_dir)
    status_file = Path(status_file)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    status_file.parent.mkdir(parents=True, exist_ok=True)
    latest = find_latest_checkpoint(checkpoint_dir)
    resume_context = {
        "train_sha256": sft_feature_sha256(train_features),
        "tokenizer_sha256": json_sha256(tokenizer.vocab),
        "seq_len": seq_len,
        "num_train_examples": len(train_features),
    }

    collator = ChatSFTBatchCollator(pad_token_id=tokenizer.pad_id)

    model = InkcatForCausalLM(spec).to(device)
    optim = build_t4_optimizer(
        model,
        optimizer_name=optimizer,
        lr=lr,
        weight_decay=0.1,
        is_cuda=device == "cuda",
    )
    config_preset = spec.name if spec.name in MODEL_PRESETS else "inkcat-0.2-t4-500m"
    config = T4TrainConfig(
        model_preset=config_preset,
        stage="sft",
        optimizer=optimizer,
        lr=lr,
        min_lr=min_lr,
        warmup_steps=warmup_steps,
        max_steps=max_steps,
        micro_batch_size=micro_batch,
        grad_accum_steps=grad_accum,
        seq_len=seq_len,
        chunk_size=chunk_size,
    )
    trainer = T4Trainer(config, model, optimizer=optim, device=device)

    step = 0
    example_cursor = 0
    tokens_seen = 0
    latest_checkpoint: Optional[Path] = None

    if latest is not None:
        loaded = trainer.load_checkpoint(latest, weights_only=True)
        step, example_cursor, tokens_seen = resume_progress(
            loaded, seed=int(seed), cursor_key="example_cursor", context=resume_context
        )
        latest_checkpoint = latest
    elif init_checkpoint is not None:
        payload = torch.load(init_checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or "model_state_dict" not in payload:
            raise ValueError(f"{init_checkpoint}: missing model_state_dict for SFT initialization")
        validate_model_state(payload["model_state_dict"], model.state_dict())
        model.load_state_dict(payload["model_state_dict"], strict=True)

    rng = random.Random(int(seed))
    order = list(range(len(train_features)))
    rng.shuffle(order)

    target = (
        max_steps
        if session_steps is None
        else min(int(max_steps), step + int(session_steps))
    )

    start_time = time.perf_counter()
    last_save_time = start_time
    last_metrics: Optional[dict] = None
    val_nll: Optional[float] = None
    val_ppl: Optional[float] = None
    samples: Optional[list[str]] = None

    def epoch_of(cursor: int) -> int:
        return cursor // max(len(train_features), 1)

    def evaluate() -> None:
        nonlocal val_nll, val_ppl
        if not val_features:
            val_nll = None
            val_ppl = None
            return
        model.eval()
        total = 0.0
        count = 0
        with torch.no_grad(), _cuda_amp_ctx(device):
            for feat in val_features:
                input_ids = torch.tensor(
                    [feat["input_ids"]], dtype=torch.long, device=device
                )
                labels = torch.tensor([feat["labels"]], dtype=torch.long, device=device)
                loss, _ = model(input_ids, labels=labels, chunk_size=chunk_size)
                total += float(loss.detach())
                count += 1
        model.train()
        if count == 0:
            val_nll = None
            val_ppl = None
        else:
            val_nll = total / count
            val_ppl = math.exp(min(val_nll, 20.0))

    def generate_samples() -> None:
        nonlocal samples
        conversations = [
            [{"role": "user", "content": item["prompt"]}]
            for item in DEFAULT_CLASSICAL_EVAL_PANEL
        ]
        outs: list[str] = []
        model.eval()
        with torch.no_grad(), _cuda_amp_ctx(device):
            for messages in conversations:
                rendered = render_conversation(
                    [Message(role=m["role"], content=m["content"]) for m in messages],
                    enable_thinking=False,
                    add_generation_prompt=True,
                )
                prompt_ids = tokenizer.encode(rendered)
                input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
                out = model.generate(
                    input_ids,
                    max_new_tokens=48,
                    temperature=0.8,
                    top_k=40,
                    eos_token_id=tokenizer.eos_id,
                )
                gen = out[0, len(prompt_ids) :].tolist()
                outs.append(tokenizer.decode(gen, skip_special=True))
        model.train()
        samples = outs

    def save_current() -> None:
        nonlocal last_save_time, latest_checkpoint
        ckpt_path = checkpoint_dir / f"checkpoint_step_{step:06d}.pt"
        meta = {
            "step": step,
            "example_cursor": example_cursor,
            "tokens_seen": tokens_seen,
            "seed": int(seed),
            "resume_context": resume_context,
        }
        trainer.save_checkpoint(ckpt_path, step=step, meta=meta)
        latest_checkpoint = ckpt_path
        last_save_time = time.perf_counter()
        prune_old_checkpoints(checkpoint_dir, keep_last=keep_checkpoints)

    def write_status(state: str, *, error: Optional[str] = None) -> None:
        if last_metrics is None:
            train_loss = None
            tok_s = 0.0
            peak_vram_mb = 0.0
        else:
            train_loss = float(last_metrics["loss"])
            tok_s = float(last_metrics["tok_s"])
            peak_vram_mb = float(last_metrics["peak_vram_mb"])
        payload = {
            "state": state,
            "preset": spec.name,
            "optimizer": optimizer,
            "step": step,
            "max_steps": max_steps,
            "window_cursor": example_cursor,
            "epoch": epoch_of(example_cursor),
            "tokens_seen": tokens_seen,
            "train_loss": train_loss,
            "val_nll": val_nll,
            "val_ppl": val_ppl,
            "lr": float(trainer.optimizer.param_groups[0]["lr"]),
            "tok_s": tok_s,
            "peak_vram_mb": peak_vram_mb,
            "samples": samples or [],
            "latest_checkpoint": (
                str(latest_checkpoint) if latest_checkpoint is not None else None
            ),
            "checkpoint_step": checkpoint_filename_step(latest_checkpoint) if latest_checkpoint is not None else None,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "quality_passed": False,
        }
        if error is not None:
            payload["error"] = error
        atomic_write_json(status_file, payload)

    with _report_session_failures(write_status):
        write_status("running")

        while step < target:
            for _ in range(grad_accum):
                if step >= target:
                    break
                batch_features: list[dict[str, Any]] = []
                for _ in range(micro_batch):
                    batch_features.append(train_features[order[example_cursor % len(order)]])
                    example_cursor += 1
                batch = collator(batch_features)
                last_metrics = trainer.train_step(batch)
                step = trainer.global_step
                tokens_seen += int(last_metrics["tokens"])
                if last_metrics["stepped"]:
                    do_eval = eval_every_steps > 0 and (
                        step % eval_every_steps == 0 or step == target
                    )
                    now = time.perf_counter()
                    do_save = (
                        step == target
                        or (save_every_steps > 0 and step % save_every_steps == 0)
                        or (now - last_save_time) >= save_every_seconds
                    )
                    # Publish the restart point before optional evaluation/sampling.
                    if do_save:
                        save_current()
                    if do_eval:
                        evaluate()
                        generate_samples()
                    write_status("running")
                    break

        write_status("completed")
    return {
        "state": "completed",
        "step": step,
        "window_cursor": example_cursor,
        "epoch": epoch_of(example_cursor),
        "tokens_seen": tokens_seen,
        "train_loss": float(last_metrics["loss"]) if last_metrics else None,
        "val_nll": val_nll,
        "val_ppl": val_ppl,
        "samples": samples,
        "latest_checkpoint": (
            str(latest_checkpoint) if latest_checkpoint is not None else None
        ),
        "status_file": str(status_file),
    }


def run_eval_chat(
    *,
    checkpoint: Path | str,
    tokenizer_path: Path | str,
    preset: str = "inkcat-0.2-t4-500m",
    prompts_jsonl: Optional[Path | str] = None,
    output: Optional[Path | str] = None,
    max_new_tokens: int = 64,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.15,
    seed: int = DEFAULT_SEED,
    device: str = "auto",
) -> dict[str, Any]:
    """Evaluate a checkpoint on Classical Chat prompts using KV-cached generation."""
    if preset not in MODEL_PRESETS:
        raise KeyError(f"unknown model preset: {preset!r}")
    spec = MODEL_PRESETS[preset]
    tokenizer = UnicodeCharTokenizer.from_file(tokenizer_path, target_vocab_size=spec.vocab_size)

    _require_torch()
    import torch  # noqa: F401

    from .model import InkcatForCausalLM

    resolved_device = _resolve_device(device)
    torch.manual_seed(int(seed))

    model = InkcatForCausalLM(spec).to(resolved_device)
    payload = torch.load(Path(checkpoint), map_location=resolved_device, weights_only=True)
    state_dict = payload["model_state_dict"] if isinstance(payload, dict) and "model_state_dict" in payload else payload
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    panel: list[dict[str, str]]
    if prompts_jsonl is not None:
        panel = []
        with Path(prompts_jsonl).open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                category = str(row.get("category") or row.get("task") or "chat")
                if "prompt" in row:
                    prompt = str(row["prompt"])
                elif "messages" in row and row["messages"]:
                    prompt = str(row["messages"][0].get("content", ""))
                else:
                    prompt = ""
                panel.append({"category": category, "prompt": prompt})
    else:
        panel = [dict(item) for item in DEFAULT_CLASSICAL_EVAL_PANEL]

    items: list[dict[str, Any]] = []
    with torch.no_grad(), _cuda_amp_ctx(resolved_device):
        for item in panel:
            category = item["category"]
            prompt = item["prompt"]
            rendered = render_conversation(
                [Message(role="user", content=prompt)],
                enable_thinking=False,
                add_generation_prompt=True,
            )
            prompt_ids = tokenizer.encode(rendered)
            input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=resolved_device)
            out = model.generate(
                input_ids,
                max_new_tokens=int(max_new_tokens),
                temperature=float(temperature),
                top_k=int(top_k),
                top_p=float(top_p),
                repetition_penalty=float(repetition_penalty),
                eos_token_id=tokenizer.eos_id,
            )
            gen_ids = out[0, len(prompt_ids) :].tolist()
            eos_stopped = bool(gen_ids and gen_ids[-1] == tokenizer.eos_id)
            response = tokenizer.decode(gen_ids, skip_special=True)
            metrics = compute_generation_metrics(response)
            items.append(
                {
                    "category": category,
                    "prompt": prompt,
                    "response": response,
                    "eos_stopped": eos_stopped,
                    **metrics,
                }
            )

    n = len(items)
    summary = {
        "num_prompts": n,
        "mean_han_ratio": (sum(x["han_ratio"] for x in items) / n) if n else 0.0,
        "mean_rep4": (sum(x["rep4"] for x in items) / n) if n else 0.0,
        "mean_rep8": (sum(x["rep8"] for x in items) / n) if n else 0.0,
        "eos_rate": (sum(1.0 for x in items if x["eos_stopped"]) / n) if n else 0.0,
        "non_empty_rate": (sum(1.0 for x in items if x["non_empty"]) / n) if n else 0.0,
    }
    report: dict[str, Any] = {
        "preset": preset,
        "checkpoint": str(checkpoint),
        "device": resolved_device,
        "summary": summary,
        "items": items,
        "quality_passed": False,
    }
    if output is not None:
        atomic_write_json(Path(output), report)
    return report


def export_fp16_weights(
    *,
    checkpoint: Path | str,
    output: Path | str,
    preset: str = "inkcat-0.2-t4-500m",
    config_output: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Export a checkpoint's model weights as FP16 on CPU, stripping optimizer/scaler state."""
    _require_torch()
    import torch  # noqa: F401

    if preset not in MODEL_PRESETS:
        raise KeyError(f"unknown model preset: {preset!r}")
    spec = MODEL_PRESETS[preset]

    payload = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        raw_state = payload["model_state_dict"]
        step = int(payload.get("step", 0))
    else:
        raw_state = payload
        step = 0

    fp16_state: dict[str, Any] = {}
    num_tensors = 0
    param_count = 0
    for key, tensor in raw_state.items():
        num_tensors += 1
        param_count += int(tensor.numel())
        t = tensor.detach().cpu()
        if t.is_floating_point():
            t = t.to(dtype=torch.float16)
        fp16_state[key] = t

    export_payload = {
        "schema_version": "inkcat-0.2-fp16-v1",
        "preset": preset,
        "step": step,
        "model_state_dict": fp16_state,
    }

    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(out_path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as tmp:
            torch.save(export_payload, tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_name, out_path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise

    config_out_str: Optional[str] = None
    if config_output is not None:
        cfg_path = Path(config_output)
        cfg_payload = {
            "name": spec.name,
            "vocab_size": spec.vocab_size,
            "hidden_size": spec.hidden_size,
            "num_layers": spec.num_layers,
            "num_attention_heads": spec.num_attention_heads,
            "num_key_value_heads": spec.num_key_value_heads,
            "intermediate_size": spec.intermediate_size,
            "max_position_embeddings": spec.max_position_embeddings,
            "tie_word_embeddings": spec.tie_word_embeddings,
            "vision_enabled": spec.vision_enabled,
            "languages": list(spec.languages),
            "dtype": "float16",
        }
        atomic_write_json(cfg_path, cfg_payload)
        config_out_str = str(cfg_path)

    return {
        "output": str(out_path),
        "preset": preset,
        "step": step,
        "num_tensors": num_tensors,
        "param_count": param_count,
        "bytes": int(out_path.stat().st_size),
        "config_output": config_out_str,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

_OPTIMIZER_CHOICES = ("adamw", "adamw8bit", "adafactor", "sgd")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m inkcat.colab_runner",
        description="Inkcat 0.2 Colab Tesla T4 runner: benchmark / pretrain / SFT",
    )
    sub = parser.add_subparsers(dest="command")

    p_bench = sub.add_parser("benchmark", help="Benchmark micro-batches on a model preset")
    p_bench.add_argument("--preset", default="inkcat-0.2-t4-500m", choices=sorted(MODEL_PRESETS))
    p_bench.add_argument("--presets", default=None, help="Comma-separated preset:optimizer:seq_len:micro_batch entries")
    p_bench.add_argument("--seq-len", type=int, default=64)
    p_bench.add_argument("--micro-batch", type=int, default=1)
    p_bench.add_argument("--steps", type=int, default=6)
    p_bench.add_argument("--grad-accum", type=int, default=4)
    p_bench.add_argument("--chunk-size", type=int, default=256)
    p_bench.add_argument("--optimizer", default="adamw", choices=_OPTIMIZER_CHOICES)
    p_bench.add_argument("--device", default="auto")
    p_bench.add_argument("--output", default=None, help="Write result JSON to this path atomically")

    p_pre = sub.add_parser("pretrain", help="Run a pretraining session on a packed train.bin")
    p_pre.add_argument("--train-bin", required=True)
    p_pre.add_argument("--checkpoint-dir", required=True)
    p_pre.add_argument("--status-file", required=True)
    p_pre.add_argument("--tokenizer-path", default=None)
    p_pre.add_argument("--preset", default="inkcat-0.2-t4-500m", choices=sorted(MODEL_PRESETS))
    p_pre.add_argument("--optimizer", default="adamw", choices=_OPTIMIZER_CHOICES)
    p_pre.add_argument("--seq-len", type=int, default=1024)
    p_pre.add_argument("--micro-batch", type=int, default=2)
    p_pre.add_argument("--grad-accum", type=int, default=8)
    p_pre.add_argument("--chunk-size", type=int, default=256)
    p_pre.add_argument("--lr", type=float, default=3e-4)
    p_pre.add_argument("--min-lr", type=float, default=3e-5)
    p_pre.add_argument("--warmup-steps", type=int, default=100)
    p_pre.add_argument("--max-steps", type=int, default=10000)
    p_pre.add_argument("--session-steps", type=int, default=None)
    p_pre.add_argument("--save-every-steps", type=int, default=50)
    p_pre.add_argument("--save-every-seconds", type=float, default=180.0)
    p_pre.add_argument("--eval-every-steps", type=int, default=100)
    p_pre.add_argument("--val-windows", type=int, default=32)
    p_pre.add_argument("--keep-checkpoints", type=int, default=2)
    p_pre.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_pre.add_argument("--device", default="auto")

    p_sft = sub.add_parser("sft", help="Run a Classical Chinese SFT session on JSONL chat data")
    p_sft.add_argument("--train-jsonl", required=True)
    p_sft.add_argument("--tokenizer-path", required=True)
    p_sft.add_argument("--val-jsonl", default=None)
    p_sft.add_argument("--init-checkpoint", default=None)
    p_sft.add_argument("--checkpoint-dir", required=True)
    p_sft.add_argument("--status-file", required=True)
    p_sft.add_argument("--preset", default="inkcat-0.2-t4-500m", choices=sorted(MODEL_PRESETS))
    p_sft.add_argument("--optimizer", default="adamw", choices=_OPTIMIZER_CHOICES)
    p_sft.add_argument("--seq-len", type=int, default=1024)
    p_sft.add_argument("--micro-batch", type=int, default=2)
    p_sft.add_argument("--grad-accum", type=int, default=8)
    p_sft.add_argument("--chunk-size", type=int, default=256)
    p_sft.add_argument("--lr", type=float, default=5e-5)
    p_sft.add_argument("--min-lr", type=float, default=5e-6)
    p_sft.add_argument("--warmup-steps", type=int, default=50)
    p_sft.add_argument("--max-steps", type=int, default=2000)
    p_sft.add_argument("--session-steps", type=int, default=None)
    p_sft.add_argument("--save-every-steps", type=int, default=50)
    p_sft.add_argument("--save-every-seconds", type=float, default=180.0)
    p_sft.add_argument("--eval-every-steps", type=int, default=100)
    p_sft.add_argument("--keep-checkpoints", type=int, default=2)
    p_sft.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_sft.add_argument("--device", default="auto")

    p_eval = sub.add_parser("eval-chat", help="Evaluate a checkpoint on Classical Chat prompts")
    p_eval.add_argument("--checkpoint", required=True)
    p_eval.add_argument("--tokenizer-path", required=True)
    p_eval.add_argument("--preset", default="inkcat-0.2-t4-500m", choices=sorted(MODEL_PRESETS))
    p_eval.add_argument("--prompts-jsonl", default=None)
    p_eval.add_argument("--output", default=None)
    p_eval.add_argument("--max-new-tokens", type=int, default=64)
    p_eval.add_argument("--temperature", type=float, default=0.7)
    p_eval.add_argument("--top-k", type=int, default=40)
    p_eval.add_argument("--top-p", type=float, default=0.9)
    p_eval.add_argument("--repetition-penalty", type=float, default=1.15)
    p_eval.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_eval.add_argument("--device", default="auto")

    p_exp = sub.add_parser("export-fp16", help="Export FP16 model weights from a checkpoint")
    p_exp.add_argument("--checkpoint", required=True)
    p_exp.add_argument("--output", required=True)
    p_exp.add_argument("--preset", default="inkcat-0.2-t4-500m", choices=sorted(MODEL_PRESETS))
    p_exp.add_argument("--config-output", default=None)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    command = args.command
    if command is None:
        parser.print_help(sys.stderr)
        return 2

    try:
        if command == "benchmark":
            entries: list[dict] = []
            if args.presets:
                for item in args.presets.split(","):
                    item = item.strip()
                    if not item:
                        continue
                    parts = item.split(":")
                    if len(parts) != 4:
                        print(
                            f"error: invalid --presets entry {item!r}, expected preset:optimizer:seq_len:micro_batch",
                            file=sys.stderr,
                        )
                        return 2
                    preset_name, optimizer_name, seq_len, micro_batch = parts
                    if preset_name not in MODEL_PRESETS:
                        print(
                            f"error: unknown preset {preset_name!r}", file=sys.stderr
                        )
                        return 2
                    entries.append(
                        {
                            "spec": MODEL_PRESETS[preset_name],
                            "optimizer": optimizer_name,
                            "seq_len": int(seq_len),
                            "micro_batch": int(micro_batch),
                        }
                    )
            else:
                spec = MODEL_PRESETS[args.preset]
                entries = [
                    {
                        "spec": spec,
                        "optimizer": args.optimizer,
                        "seq_len": args.seq_len,
                        "micro_batch": args.micro_batch,
                    }
                ]
            result = run_benchmark_entries(
                entries,
                steps=args.steps,
                grad_accum=args.grad_accum,
                chunk_size=args.chunk_size,
                device=args.device,
            )
            result_json = json.dumps(result, indent=2, ensure_ascii=False)
            if args.output:
                atomic_write_json(Path(args.output), result)
            else:
                print(result_json)
            return 0
        if command == "pretrain":
            spec = MODEL_PRESETS[args.preset]
            result = run_pretrain(
                spec,
                optimizer=args.optimizer,
                train_bin=Path(args.train_bin),
                tokenizer_path=Path(args.tokenizer_path) if args.tokenizer_path else None,
                checkpoint_dir=args.checkpoint_dir,
                status_file=args.status_file,
                seq_len=args.seq_len,
                micro_batch=args.micro_batch,
                grad_accum=args.grad_accum,
                chunk_size=args.chunk_size,
                lr=args.lr,
                min_lr=args.min_lr,
                warmup_steps=args.warmup_steps,
                max_steps=args.max_steps,
                session_steps=args.session_steps,
                save_every_steps=args.save_every_steps,
                save_every_seconds=args.save_every_seconds,
                eval_every_steps=args.eval_every_steps,
                val_windows=args.val_windows,
                keep_checkpoints=args.keep_checkpoints,
                seed=args.seed,
                device=args.device,
            )
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0
        if command == "sft":
            spec = MODEL_PRESETS[args.preset]
            result = run_sft(
                spec,
                optimizer=args.optimizer,
                train_jsonl=Path(args.train_jsonl),
                val_jsonl=Path(args.val_jsonl) if args.val_jsonl else None,
                tokenizer_path=Path(args.tokenizer_path),
                init_checkpoint=Path(args.init_checkpoint) if args.init_checkpoint else None,
                checkpoint_dir=args.checkpoint_dir,
                status_file=args.status_file,
                seq_len=args.seq_len,
                micro_batch=args.micro_batch,
                grad_accum=args.grad_accum,
                chunk_size=args.chunk_size,
                lr=args.lr,
                min_lr=args.min_lr,
                warmup_steps=args.warmup_steps,
                max_steps=args.max_steps,
                session_steps=args.session_steps,
                save_every_steps=args.save_every_steps,
                save_every_seconds=args.save_every_seconds,
                eval_every_steps=args.eval_every_steps,
                keep_checkpoints=args.keep_checkpoints,
                seed=args.seed,
                device=args.device,
            )
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0
        if command == "eval-chat":
            result = run_eval_chat(
                checkpoint=args.checkpoint,
                tokenizer_path=args.tokenizer_path,
                preset=args.preset,
                prompts_jsonl=args.prompts_jsonl,
                output=args.output,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                seed=args.seed,
                device=args.device,
            )
            if not args.output:
                print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0
        if command == "export-fp16":
            result = export_fp16_weights(
                checkpoint=args.checkpoint,
                output=args.output,
                preset=args.preset,
                config_output=args.config_output,
            )
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
