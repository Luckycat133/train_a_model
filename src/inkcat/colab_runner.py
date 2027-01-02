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
import contextlib
import gc
import json
import math
import random
import sys
import stat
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

from .publication import PublicationCommittedError, atomic_publish, sync_directory
from .artifact_io import read_torch_artifact
from .chat_cli import add_chat_arguments, run_chat
from .chat_template import CONTROL_TOKEN_RE, Message, render_conversation
from .checkpoints import (
    checkpoint_candidates, checkpoint_filename_step, resume_progress,
    validate_model_state_shapes, validate_training_header,
)
from .config import ModelSpec, MODEL_PRESETS, SUPPORTED_OPTIMIZERS, decoder_parameter_shapes
from .device_runtime import (autocast_context, is_cuda_device, peak_allocated_mib, reset_device_peak,
                             resolve_compute_precision, resolve_device, runtime_metadata)
from .evaluation import (
    compute_generation_metrics, finite_metric_or_none, generation_summary, generation_token_metrics, generated_suffix,
    load_evaluation_panel, reject_report_input_alias, resume_token_accounting, validate_generation_options, validate_training_metrics,
    validation_metrics,
)
from .kernels import build_t4_optimizer
from .model_loading import build_runtime_model, can_skip_resume_initialization, install_validated_weights
from .trainer_t4 import (
    ChatSFTBatchCollator,
    T4TrainConfig,
    T4Trainer,
    encode_final_reply,
    encode_multi_turn_chat,
    resume_setting_changes,
)
from .optimizer_state import (declared_optimizer_kind, named_parameter_layout,
                              validate_optimizer_snapshot, validate_scaler_state)
from .source_io import FileSnapshot
from .training_data import (
    DEFAULT_SEED, PackedTokenWindowIndex, load_sft_partition, prepare_sft_partitions, read_source_json,
    tokenizer_data_report,
)
from .randomness import SAMPLING_SEED_BASIS, derive_seed, make_generator, seeded_rng_scope, validate_rng_state, validate_seed
from .session_runtime import CyclicTargetCounter, new_progress_ledger, session_writer_lock, verify_progress_ledger
from .weight_artifacts import (
    checkpoint_tokenizer_hash, export_weight_artifact, load_weight_artifact, validate_weight_tensors,
    verify_fp16_sidecar, verify_tokenizer_hash,
)


DEFAULT_TARGET_VOCAB_SIZE = 16576
MAX_CONSECUTIVE_AMP_OVERFLOWS = 16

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
    return resolve_device(device, torch if _HAS_TORCH else None)


def _cuda_amp_ctx(device: str, *, use_amp: Optional[bool] = None):
    return autocast_context(torch, device, use_amp=is_cuda_device(device) if use_amp is None else use_amp)


# ---------------------------------------------------------------------------
# Pure-stdlib layer
# ---------------------------------------------------------------------------

def _unique_vocab_entries(pairs: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    """Keep duplicate list tokens from silently replacing IDs."""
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
        self._source_snapshot = None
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
        return dict(self._vocab)

    @property
    def id_to_token(self) -> dict[int, str]:
        return dict(self._id_to_token)

    @property
    def special_ids(self) -> set[int]:
        return set(self._special_ids)

    @classmethod
    def from_file(
        cls, path: Path | str, *, target_vocab_size: int = DEFAULT_TARGET_VOCAB_SIZE
    ) -> "UnicodeCharTokenizer":
        path = Path(path)
        snapshot = FileSnapshot(path, subject="tokenizer vocabulary")
        data = read_source_json(path, _snapshot=snapshot)
        if not isinstance(data, dict):
            raise ValueError(f"vocab JSON must be an object, got {type(data).__name__}")
        if data.get("type") != "unicode_character":
            raise ValueError(f"unsupported vocab type: {data.get('type')!r}")
        if data.get("normalization", "NFC") != "NFC":
            raise ValueError("unicode_character tokenizer normalization must be NFC")
        raw_vocab = data.get("vocab")
        if isinstance(raw_vocab, dict):
            base_vocab: dict[str, int] = raw_vocab
        elif isinstance(raw_vocab, list):
            base_vocab = _unique_vocab_entries((token, idx) for idx, token in enumerate(raw_vocab))
        else:
            raise ValueError('vocab JSON must contain "vocab" as an object or array')

        if type(target_vocab_size) is not int or target_vocab_size <= 0:
            raise ValueError("target_vocab_size must be a positive integer")
        used_ids: dict[int, str] = {}
        for token, tid in base_vocab.items():
            if not token:
                raise ValueError("vocab token must be a nonempty string")
            try:
                token.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ValueError(f"vocab token {token!r} is not valid Unicode") from exc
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
        tokenizer = cls(vocab, unk_id=unk_id, pad_id=pad_id, bos_id=bos_id, eos_id=eos_id,
                        special_ids=special_ids)
        tokenizer._source_snapshot = snapshot
        snapshot.check()
        return tokenizer

    def check_source(self) -> None:
        """Recheck vocabulary identity during a combined data preflight."""
        if self._source_snapshot is not None:
            self._source_snapshot.check()

    def encode(self, text: str) -> list[int]:
        """Encode ``text``: special tokens kept intact, other spans NFC
        normalized and encoded character by character."""
        ids: list[int] = []
        pos = 0
        for match in CONTROL_TOKEN_RE.finditer(text):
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
        self,
        messages: list[Message],
        *,
        max_len: int = 1024,
        include_truncation: bool = False,
        supervise_all_assistant_turns: bool = False,
    ) -> dict[str, Any]:
        """Encode chat messages for SFT, optionally supervising every assistant turn."""
        if type(supervise_all_assistant_turns) is not bool:
            raise ValueError("supervise_all_assistant_turns must be a bool")
        if supervise_all_assistant_turns:
            return encode_multi_turn_chat(
                messages, self.encode, max_len=max_len, include_truncation=include_truncation
            )
        return encode_final_reply(messages, self.encode, max_len=max_len, include_truncation=include_truncation)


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
    if removed:
        try:
            sync_directory(checkpoint_dir)
        except OSError as exc:
            warnings.warn(f"checkpoint retention directory durability unconfirmed: {exc}", RuntimeWarning, stacklevel=2)
    return removed


def _validate_checkpoint_outputs(checkpoint_dir: Path | str, status_file: Path | str, keep_last: int) -> None:
    _validate_retention(keep_last)
    directory = Path(checkpoint_dir).resolve()
    status_path = Path(status_file)
    if status_path.resolve() == directory:
        raise ValueError("status file must not be the checkpoint directory")
    try:
        if not stat.S_ISDIR(directory.stat().st_mode):
            raise ValueError("checkpoint directory must be a directory")
    except FileNotFoundError:
        pass
    try:
        if not stat.S_ISREG(status_path.lstat().st_mode):
            raise ValueError("status file must be an ordinary file, not a directory or symlink")
    except FileNotFoundError:
        pass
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


@contextlib.contextmanager
def _report_setup_failures(status_file, *, stage, spec, optimizer, seed, max_steps):
    """Report operational setup failure, not rejected input/resume contracts."""
    setup = {"active": True, "phase": "device_setup", "candidate_checkpoint": None,
             "candidate_checkpoint_checked": False, "execution_info": {}}
    try:
        yield setup
    except (RuntimeError, OSError, MemoryError, KeyboardInterrupt) as exc:
        if setup["active"]:
            candidate = setup["candidate_checkpoint"]
            peak = None
            setup_device = setup["execution_info"].get("device")
            if setup_device is not None and is_cuda_device(setup_device):
                try:
                    peak = finite_metric_or_none(peak_allocated_mib(torch, setup_device))
                except Exception:
                    pass
            try:
                atomic_write_json(status_file, {
                    **setup["execution_info"], "state": "failed", "phase": setup["phase"], "stage": stage,
                    "preset": spec.name, "optimizer": optimizer, "seed": seed, "max_steps": max_steps,
                    "step": None, "window_cursor": None, "tokens_seen": None, "observed_trainer_step": None,
                    "latest_checkpoint": None, "checkpoint_step": None,
                    "candidate_checkpoint": str(candidate) if candidate is not None else None,
                    "candidate_checkpoint_checked": setup["candidate_checkpoint_checked"],
                    "candidate_checkpoint_step": checkpoint_filename_step(candidate) if candidate is not None else None,
                    "peak_vram_mb": peak, "peak_vram_measured": peak is not None, "quality_passed": False,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "error": f"{type(exc).__name__}: {exc}",
                })
            except Exception as status_error:
                print(f"warning: could not report setup failure: {status_error}", file=sys.stderr)
        raise


def atomic_write_json(path: Path | str, payload: dict[str, Any]) -> None:
    """Write JSON with synced staging and a checked publication boundary."""
    atomic_publish(path, lambda handle: json.dump(payload, handle, indent=2, sort_keys=True,
                                                  ensure_ascii=False, allow_nan=False), binary=False)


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
    precision: str,
    progress: Optional[dict] = None,
) -> dict[str, Any]:
    from .model import InkcatForCausalLM
    from .trainer_t4 import T4TrainConfig, T4Trainer

    cuda = is_cuda_device(device)
    progress = {} if progress is None else progress
    progress["measurement_phase"] = "setup"
    baseline_vram = torch.cuda.memory_allocated(device) / (1024 ** 2) if cuda else 0.0
    progress["baseline_vram_mb"] = round(baseline_vram, 2)
    with seeded_rng_scope(torch, device, 137):
        model = build_runtime_model(InkcatForCausalLM, spec, device)
        param_count = sum(p.numel() for p in model.parameters())
        progress["param_count"] = int(param_count)
        optimizer = build_t4_optimizer(
            model, optimizer_name=optimizer_name, lr=3e-4, weight_decay=0.1, is_cuda=cuda,
        )
        config = T4TrainConfig(
            model_preset=spec.name, model_spec=spec, stage="pretrain", optimizer=optimizer_name,
            lr=3e-4, min_lr=1e-5, warmup_steps=0, max_steps=max(steps, 1),
            micro_batch_size=micro_batch, grad_accum_steps=grad_accum, seq_len=seq_len, chunk_size=chunk_size,
            use_amp=precision == "fp16",
        )
        trainer = T4Trainer(config, model, optimizer=optimizer, device=device)
        progress["optimizer_impl"] = type(optimizer).__name__
        progress["optimizer_fused"] = all(group.get("fused", False) is True for group in optimizer.param_groups)
        input_ids = torch.randint(0, spec.vocab_size, (micro_batch, seq_len), device=device)
        labels = torch.randint(0, spec.vocab_size, (micro_batch, seq_len), device=device)
        batch = {"input_ids": input_ids, "labels": labels}

        # A skipped warmup is not an optimizer-state allocation test. Complete
        # one real update before timing, replaying bounded AMP overflow attempts.
        warmup_attempts = 0
        progress["measurement_phase"] = "warmup"
        for _ in range(MAX_CONSECUTIVE_AMP_OVERFLOWS):
            warmup_attempts += 1
            progress["warmup_update_attempts"] = warmup_attempts
            warmup = trainer.train_step(batch, flush=True)
            if warmup["stepped"]:
                break
            progress["warmup_skipped_updates"] = warmup_attempts
            if warmup.get("skip_reason") != "amp_overflow":
                raise RuntimeError(f"benchmark warmup did not update: {warmup.get('skip_reason')}")
        else:
            raise RuntimeError("benchmark warmup exceeded consecutive AMP overflow limit")
        if cuda:
            torch.cuda.synchronize(device)
        warmup_peak = peak_allocated_mib(torch, device)
        progress.update(warmup_peak_vram_mb=round(warmup_peak, 2), peak_vram_mb=round(warmup_peak, 2),
                        peak_vram_measured=cuda, warmup_skipped_updates=warmup_attempts - 1)
        reset_device_peak(torch, device)
        progress["measurement_phase"] = "timed"

        losses: list[float] = []
        supervised_tokens = 0
        initial_step = trainer.global_step
        skipped_windows = 0
        t0 = time.perf_counter()
        for _ in range(steps):
            metrics = trainer.train_step(batch)
            losses.append(float(metrics["micro_loss"]))
            supervised_tokens += int(metrics["tokens"])
            skipped_windows += int(metrics["boundary"] and not metrics["stepped"])
        if cuda:
            torch.cuda.synchronize(device)
        dt = max(time.perf_counter() - t0, 1e-9)
        timed_peak = peak_allocated_mib(torch, device)
        return {
            "measurement_phase": "completed",
            "param_count": int(param_count),
            "optimizer_impl": type(optimizer).__name__,
            "optimizer_fused": all(group.get("fused", False) is True for group in optimizer.param_groups),
            "baseline_vram_mb": round(baseline_vram, 2),
            "warmup_peak_vram_mb": round(warmup_peak, 2),
            "timed_peak_vram_mb": round(timed_peak, 2),
            "peak_vram_mb": round(max(warmup_peak, timed_peak), 2),
            "peak_vram_measured": cuda,
            "warmup_update_attempts": warmup_attempts,
            "warmup_skipped_updates": warmup_attempts - 1,
            "tok_s": round(float(micro_batch * seq_len * len(losses) / dt), 4),
            "supervised_tok_s": round(supervised_tokens / dt, 4),
            "sec_per_step": round(dt / len(losses), 6),
            "step_unit": "micro_batch",
            "measured_micro_batches": len(losses),
            "trainer_step_increments": trainer.global_step - initial_step,
            "optimizer_updates": trainer.global_step - initial_step,
            "skipped_update_windows": skipped_windows,
            "pending_micro_batches": metrics["pending_micro_steps"],
            "initial_loss": round(losses[0], 6),
            "final_loss": round(losses[-1], 6),
            "finite": bool(all(math.isfinite(v) for v in losses)),
            "oom": False,
        }


def run_benchmark_entries(
    entries: list[dict],
    *,
    train_bin: Optional[Path] = None,
    steps: int = 6,
    grad_accum: int = 4,
    chunk_size: int = 256,
    device: str = "auto",
    precision: Optional[str] = None,
) -> dict:
    """Benchmark synthetic micro-batches, pinning device/precision and peak scope."""
    if type(steps) is not int or steps <= 0:
        raise ValueError("benchmark steps must be positive")
    if type(grad_accum) is not int or grad_accum <= 0 or type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("benchmark grad_accum and chunk_size must be positive")
    if not entries:
        raise ValueError("benchmark requires at least one entry")
    _require_torch()
    import torch  # noqa: F401

    device = _resolve_device(device)
    precision = resolve_compute_precision(precision, device)
    info = runtime_metadata(torch, device, precision)
    cuda = is_cuda_device(device)
    del train_bin  # reserved for future packed-file input
    results: list[dict[str, Any]] = []
    for entry in entries:
        raw = entry if isinstance(entry, dict) else {}
        spec = raw.get("spec")
        optimizer_name = raw.get("optimizer", "adamw")
        seq_len = raw.get("seq_len", 1024)
        micro_batch = raw.get("micro_batch", 1)
        entry_result: dict[str, Any] = {
            **info,
            "preset": spec.name if isinstance(spec, ModelSpec) else None,
            "optimizer": optimizer_name if isinstance(optimizer_name, str) else None,
            "optimizer_impl": None,
            "optimizer_fused": None,
            "seq_len": seq_len if type(seq_len) is int else None,
            "micro_batch": micro_batch if type(micro_batch) is int else None,
            "torch_version": getattr(torch, "__version__", "unknown"),
            "cuda_version": getattr(getattr(torch, "version", None), "cuda", None),
            "param_count": None,
            "peak_vram_mb": 0.0,
            "peak_vram_measured": False,
            "warmup_peak_vram_mb": None,
            "timed_peak_vram_mb": None,
            "tok_s": 0.0,
            "sec_per_step": 0.0,
            "initial_loss": None,
            "final_loss": None,
            "finite": False,
            "oom": False,
            "error": None,
        }
        started = False
        try:
            if not isinstance(spec, ModelSpec):
                raise ValueError("benchmark entry requires a ModelSpec")
            if type(seq_len) is not int or seq_len < 2 or type(micro_batch) is not int or micro_batch <= 0:
                raise ValueError("benchmark requires integer seq_len >= 2 and micro_batch > 0")
            if seq_len > spec.max_position_embeddings:
                raise ValueError(f"benchmark seq_len exceeds model context limit {spec.max_position_embeddings}")
            if optimizer_name not in SUPPORTED_OPTIMIZERS:
                raise ValueError(f"unsupported benchmark optimizer: {optimizer_name!r}")
            reset_device_peak(torch, device)
            started = True
            metrics = _benchmark_one(spec=spec, optimizer_name=optimizer_name, seq_len=seq_len,
                                     micro_batch=micro_batch, steps=steps, grad_accum=grad_accum,
                                     chunk_size=chunk_size, device=device, precision=precision, progress=entry_result)
            entry_result.update(metrics)
            invalid = [
                name for name in ("initial_loss", "final_loss", "tok_s", "supervised_tok_s", "sec_per_step", "peak_vram_mb",
                                  "warmup_peak_vram_mb", "timed_peak_vram_mb", "baseline_vram_mb")
                if name in metrics and finite_metric_or_none(metrics[name]) is None
            ]
            for name in invalid:
                entry_result[name] = None
            if invalid or not metrics.get("finite"):
                entry_result["finite"] = False
                entry_result["error"] = "non-finite or invalid benchmark metrics" + (f": {', '.join(invalid)}" if invalid else "")
        except Exception as exc:
            oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
            entry_result["oom"] = bool((oom_cls is not None and isinstance(exc, oom_cls)) or "out of memory" in str(exc).lower())
            entry_result["error"] = f"{type(exc).__name__}: {exc}"
            if started and cuda:
                try:
                    observed = finite_metric_or_none(peak_allocated_mib(torch, device))
                    if observed is not None:
                        observed = round(observed, 2)
                        phase = entry_result.get("measurement_phase")
                        if phase == "timed":
                            entry_result["timed_peak_vram_mb"] = observed
                        else:
                            entry_result["warmup_peak_vram_mb"] = observed
                        entry_result["peak_vram_mb"] = max(observed, entry_result.get("warmup_peak_vram_mb") or 0.0)
                        entry_result["peak_vram_measured"] = True
                except Exception:
                    pass  # the original failure remains the result
        finally:
            gc.collect()
            if started and cuda:
                try:
                    with torch.cuda.device(device):
                        torch.cuda.empty_cache()
                except Exception as exc:
                    entry_result["cleanup_error"] = f"{type(exc).__name__}: {exc}"
                    entry_result["finite"] = False
                    if entry_result["error"] is None:
                        entry_result["error"] = "benchmark CUDA cleanup failed"
        results.append(entry_result)
    return {**info, "seed": 137, "rng_scope": "isolated_selected_device", "num_entries": len(results),
            "num_finite_entries": sum(bool(entry["finite"]) for entry in results),
            "results": results, "quality_passed": False}


def _validate_training_batch(micro_batch: int, grad_accum: int) -> None:
    # An empty accumulation range would spin forever without advancing step.
    if type(grad_accum) is not int or grad_accum <= 0:
        raise ValueError("--grad-accum must be a positive integer")
    if type(micro_batch) is not int or micro_batch <= 0:
        raise ValueError("--micro-batch must be a positive integer")


def _validate_training_rates(lr: float, min_lr: float) -> None:
    if any(type(rate) not in (int, float) or finite_metric_or_none(rate) is None for rate in (lr, min_lr)):
        raise ValueError("training lr and min_lr must be finite and non-negative")


def _validate_session_limits(max_steps, session_steps, save_every_steps, save_every_seconds, eval_every_steps):
    for name, value in (("max_steps", max_steps), ("save_every_steps", save_every_steps),
                        ("eval_every_steps", eval_every_steps)):
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
    if session_steps is not None and (type(session_steps) is not int or session_steps < 0):
        raise ValueError("session_steps must be a non-negative integer")
    if (type(save_every_seconds) not in (int, float) or save_every_seconds < 0
            or (type(save_every_seconds) is float and math.isnan(save_every_seconds))):
        raise ValueError("save_every_seconds must be non-negative")


def _resume_step_basis(meta: dict, step: int) -> str:
    if step == 0:
        return "successful_optimizer_updates"
    basis = meta.get("step_basis")
    return basis if basis in ("successful_optimizer_updates", "legacy_plus_successful_updates") else "legacy_plus_successful_updates"


def _prepare_init_weights(init_checkpoint: Path, spec: ModelSpec, *, tokenizer_hash: Optional[str]):
    """Load and validate weights-only initialization state before allocating a model."""
    artifact = load_weight_artifact(init_checkpoint, spec, torch)
    validate_weight_tensors(artifact.state, torch)
    verified = verify_tokenizer_hash(artifact.tokenizer_sha256, tokenizer_hash)
    initialization = {
        "source_format": artifact.source_format,
        "source_step": artifact.step,
        "source_identity_basis": artifact.identity_basis,
        "origin_identity_basis": artifact.origin_identity_basis,
        "origin_format": artifact.origin_format,
        "tokenizer_verified": verified,
    }
    return artifact, initialization


def _preflight_resume(path, config, spec, *, seed, context, target_counter, tokenizer_hash, device):
    """Resolve persisted session identity before creating any live model/optimizer."""
    artifact = read_torch_artifact(path, torch, reject_symlink=True)
    payload = artifact.payload
    validate_training_header(payload, path, config, expected_model_spec=spec, warn_legacy=False)
    expected_shapes = decoder_parameter_shapes(spec)
    validate_model_state_shapes(payload.get("model_state_dict"), expected_shapes)
    resume_setting_changes(payload["config"], config)
    stage = config.stage
    cursor_key = "window_cursor" if stage == "pretrain" else "example_cursor"
    step, cursor, tokens = resume_progress(payload, seed=seed, cursor_key=cursor_key, context=context)
    meta = payload["meta"]
    tokens, token_basis = resume_token_accounting(meta, stage=stage, cursor=cursor,
                                                   seq_len=config.seq_len, tokens_seen=tokens)
    progress_basis = verify_progress_ledger(meta, stage=stage, step=step, cursor=cursor,
                                            tokens=tokens, target_counter=target_counter, token_basis=token_basis)
    if progress_basis == "legacy_cursor_only" and token_basis == "shifted_targets" and tokens != target_counter(cursor):
        token_basis = "legacy_plus_shifted_targets"
    prior_hash = checkpoint_tokenizer_hash(payload)
    verify_tokenizer_hash(prior_hash, tokenizer_hash)
    if "rng_state_dict" in payload:
        validate_rng_state(payload["rng_state_dict"], torch, device, saved_device=payload["config"].get("device"))
    # Metadata and numerical state are inspected before allocating the actual
    # decoder or moving moments to an accelerator.
    validate_scaler_state(payload.get("scaler_state_dict"))
    if hasattr(torch, "Tensor"):
        validate_weight_tensors(payload["model_state_dict"], torch)
        validate_optimizer_snapshot(
            payload["optimizer_state_dict"], declared_optimizer_kind(payload["config"]), torch,
            layout=named_parameter_layout(payload, expected_shapes, torch), cpu_only=True,
        )
    artifact.check()
    return artifact, {
        "step": step, "cursor": cursor, "tokens": tokens, "token_basis": token_basis,
        "progress_basis": progress_basis, "step_basis": _resume_step_basis(meta, step),
        "tokenizer_hash": tokenizer_hash or prior_hash, "initialization": meta.get("initialization"),
    }


def _collect_update_window(trainer, make_batch, cursor: int, grad_accum: int, record_micro, *,
                           micro_batch: Optional[int] = None, target_counter=None):
    """Validate a complete update attempt without committing its input cursor."""
    pending_cursor = cursor
    window_tokens = 0
    starting_step = trainer.global_step
    for micro_index in range(grad_accum):
        previous_cursor = pending_cursor
        batch, pending_cursor = make_batch(pending_cursor)
        if (type(pending_cursor) is not int or pending_cursor <= previous_cursor
                or (micro_batch is not None and pending_cursor - previous_cursor != micro_batch)):
            raise RuntimeError("batch cursor did not advance by the expected input count")
        metrics = trainer.train_step(batch)
        stepped = metrics.get("stepped")
        boundary = metrics.get("boundary", stepped)
        tokens = metrics.get("tokens")
        if type(stepped) is not bool or type(boundary) is not bool or type(tokens) is not int or tokens < 0:
            raise RuntimeError("trainer returned invalid update boundary or target count")
        if target_counter is not None and tokens != target_counter(pending_cursor) - target_counter(previous_cursor):
            raise RuntimeError("trainer supervised target count disagrees with the data window")
        record_micro(metrics)
        window_tokens += tokens
        expected_step = starting_step + int(stepped)
        if trainer.global_step != expected_step or (stepped and not boundary):
            raise RuntimeError("trainer optimizer update boundary and global step disagree")
        if boundary:
            if micro_index + 1 != grad_accum:
                raise RuntimeError("trainer reached an unexpected early accumulation boundary")
            applied = metrics.get("applied_tokens", window_tokens if stepped else 0)
            if type(applied) is not int or applied != (window_tokens if stepped else 0):
                raise RuntimeError("trainer applied-target count disagrees with accumulation window")
            return metrics, pending_cursor, window_tokens
    raise RuntimeError("trainer did not reach its gradient accumulation boundary")


def _training_samples(model, tokenizer: UnicodeCharTokenizer, prompts: list[list[int]], *,
                      max_new_tokens: int, context_limit: int, vocab_size: int, device: str, use_amp: bool,
                      seed: int, step: int, purpose: str) -> tuple[list[str], list[dict]]:
    texts, diagnostics = [], []
    special_ids = tokenizer.special_ids
    model.eval()
    try:
        with torch.no_grad(), _cuda_amp_ctx(device, use_amp=use_amp):
            for prompt_ids in prompts:
                budget = min(max_new_tokens, context_limit - len(prompt_ids))
                if budget <= 0:
                    raise ValueError("sample prompt leaves no model context for generation")
                sample_seed = derive_seed(seed, purpose, step, prompt_ids)
                with seeded_rng_scope(torch, device, sample_seed):
                    out = model.generate(
                        torch.tensor([prompt_ids], dtype=torch.long, device=device),
                        max_new_tokens=budget, temperature=0.8, top_k=40, eos_token_id=tokenizer.eos_id, use_amp=use_amp,
                        generator=make_generator(torch, device, sample_seed),
                    )
                gen_ids = generated_suffix(out, prompt_ids, budget, vocab_size=vocab_size)
                metrics = generation_token_metrics(gen_ids, id_to_token=tokenizer.id_to_token,
                                                   special_ids=special_ids, eos_id=tokenizer.eos_id,
                                                   unk_id=tokenizer.unk_id)
                text = tokenizer.decode(gen_ids, skip_special=True)
                texts.append(text)
                diagnostics.append({**compute_generation_metrics(text), **metrics, "sampling_seed_hex": f"{sample_seed:016x}"})
    finally:
        model.train()
    return texts, diagnostics


def _prepare_packed_data(spec: ModelSpec, train_bin: Path | str, seq_len: int, val_windows: int,
                         seed: int, tokenizer_path: Optional[Path | str]):
    seed = validate_seed(seed)
    if seq_len + 1 > spec.max_position_embeddings:
        raise ValueError(f"packed seq_len + 1 must fit model context limit {spec.max_position_embeddings}")
    index = PackedTokenWindowIndex(train_bin, seq_len=seq_len, val_windows=val_windows,
                                   seed=seed, vocab_size=spec.vocab_size)
    if not index.num_train_windows:
        raise ValueError("no train windows available after validation split")
    tokenizer = None
    if tokenizer_path is not None:
        tokenizer = UnicodeCharTokenizer.from_file(tokenizer_path, target_vocab_size=spec.vocab_size)
    report = index.preflight(known_ids=set(tokenizer.vocab.values()) if tokenizer is not None else None)
    if tokenizer is not None:
        report["tokenizer"] = tokenizer_data_report(tokenizer)
        tokenizer.check_source()
    index._snapshot.check()
    return index, tokenizer, report


def run_pretrain(
    spec: ModelSpec,
    *,
    optimizer: str,
    train_bin: Path,
    tokenizer_path: Optional[Path] = None,
    init_checkpoint: Optional[Path | str] = None,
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
    precision: Optional[str] = None,
) -> dict:
    """Run (or resume) a pretraining session on a packed ``train.bin`` file."""
    seed = validate_seed(seed)
    _validate_training_batch(micro_batch, grad_accum)
    _validate_training_rates(lr, min_lr)
    _validate_session_limits(max_steps, session_steps, save_every_steps, save_every_seconds, eval_every_steps)
    _validate_checkpoint_outputs(checkpoint_dir, status_file, keep_checkpoints)
    reject_report_input_alias(status_file, train_bin, tokenizer_path, init_checkpoint)
    decoder_parameter_shapes(spec)
    config = T4TrainConfig(
        model_preset=spec.name,
        model_spec=spec,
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
        use_amp=False,
    )
    index, tokenizer, data_report = _prepare_packed_data(spec, train_bin, seq_len, val_windows, seed, tokenizer_path)
    target_counter = CyclicTargetCounter([seq_len])

    with session_writer_lock(checkpoint_dir, status_file), _report_setup_failures(
        status_file, stage="pretrain", spec=spec, optimizer=optimizer, seed=seed, max_steps=max_steps,
    ) as setup:
        _require_torch()
        import torch  # noqa: F401

        from .model import InkcatForCausalLM

        device = _resolve_device(device)
        precision = resolve_compute_precision(precision, device)
        execution_info = runtime_metadata(torch, device, precision)
        setup["execution_info"] = execution_info
        use_amp = precision == "fp16"
        config.use_amp = use_amp
        reset_device_peak(torch, device)
        with seeded_rng_scope(torch, device, seed):
            init_checkpoint = Path(init_checkpoint) if init_checkpoint is not None else None
            checkpoint_dir = Path(checkpoint_dir)
            status_file = Path(status_file)
            setup["phase"] = "checkpoint_discovery"
            latest = find_latest_checkpoint(checkpoint_dir)
            setup["candidate_checkpoint"] = latest
            setup["candidate_checkpoint_checked"] = True
            resume_context = {
                "train_sha256": data_report["sha256"],
                "seq_len": seq_len,
                "val_windows": val_windows,
                "num_train_windows": index.num_train_windows,
            }
            recorded_tokenizer_hash = data_report.get("tokenizer", {}).get("tokenizer_sha256")
            resume_artifact = resume = None
            initialization = None
            init_artifact = None
            if latest is not None:
                setup["phase"] = "checkpoint_preflight"
                resume_artifact, resume = _preflight_resume(
                    latest, config, spec, seed=seed, context=resume_context,
                    target_counter=target_counter, tokenizer_hash=recorded_tokenizer_hash, device=device,
                )
            elif init_checkpoint is not None:
                setup["phase"] = "initialization_weights"
                setup["active"] = False
                init_artifact, initialization = _prepare_init_weights(
                    init_checkpoint, spec, tokenizer_hash=recorded_tokenizer_hash,
                )
                recorded_tokenizer_hash = recorded_tokenizer_hash or init_artifact.tokenizer_sha256
                setup["active"] = True

            setup["phase"] = "output_setup"
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            status_file.parent.mkdir(parents=True, exist_ok=True)
            setup["phase"] = "model_initialization"
            model = build_runtime_model(
                InkcatForCausalLM, spec, "cpu" if init_artifact is not None else device,
                checkpoint_layout=can_skip_resume_initialization(resume_artifact, optimizer),
            )
            if init_artifact is not None:
                # Keep historical seeded CPU initialization, but transfer only
                # the installed checkpoint weights to the selected device.
                install_validated_weights(init_artifact, model, torch)
                model = model.to(device)
                init_artifact.check()
                del init_artifact
            setup["phase"] = "optimizer_initialization"
            optim = build_t4_optimizer(
                model,
                optimizer_name=optimizer,
                lr=lr,
                weight_decay=0.1,
                is_cuda=is_cuda_device(device),
            )
            trainer = T4Trainer(config, model, optimizer=optim, device=device)

            step = 0
            window_cursor = 0
            tokens_seen = 0
            tokens_seen_basis = "shifted_targets"
            step_basis = "successful_optimizer_updates"
            session_target_tokens = 0
            session_applied_target_tokens = 0
            session_update_attempts = 0
            session_skipped_updates = 0
            session_rng_replayed_windows = 0
            consecutive_overflows = 0
            last_update_skip_reason = None
            latest_checkpoint: Optional[Path] = None
            rng_resume_basis = "fresh_seed"
            resume_settings_basis = "fresh"
            resume_settings_changes: list[str] = []
            progress_basis = "fresh_commit_ledger"

            checkpoint_read_basis = None
            if resume_artifact is not None:
                setup["phase"] = "checkpoint_restore"
                loaded = trainer.restore_checkpoint(resume_artifact)
                del resume_artifact
                checkpoint_read_basis = loaded.get("checkpoint_read_basis")
                rng_resume_basis = loaded.get("rng_resume_basis", "legacy_rng_unavailable")
                resume_settings_basis = loaded.get("resume_settings_basis", "legacy_partial_settings")
                resume_settings_changes = loaded.get("resume_settings_changes", [])
                step, window_cursor, tokens_seen = resume["step"], resume["cursor"], resume["tokens"]
                tokens_seen_basis = resume["token_basis"]
                progress_basis = resume["progress_basis"]
                step_basis = resume["step_basis"]
                recorded_tokenizer_hash = resume["tokenizer_hash"]
                initialization = resume["initialization"]
                latest_checkpoint = latest

            initial_step = step
            progress_ledger = new_progress_ledger("pretrain", step=step, cursor=window_cursor, tokens=tokens_seen,
                                                  micro_batch=micro_batch, grad_accum=grad_accum)
            setup["active"] = False
            phase = "training"
            outcome = None
            target = (
                max_steps
                if session_steps is None
                else min(int(max_steps), step + int(session_steps))
            )

            start_time = time.perf_counter()
            last_save_time = start_time
            last_metrics: Optional[dict] = None
            val_metrics = validation_metrics([])
            val_step: Optional[int] = None
            samples: Optional[list[str]] = None
            samples_metrics: Optional[list[dict]] = None
            samples_step: Optional[int] = None

            def epoch_of(cursor: int) -> int:
                return cursor // max(index.num_train_windows, 1)

            def evaluate() -> None:
                nonlocal val_metrics, val_step
                observations = []
                if index.num_val_windows:
                    model.eval()
                    try:
                        with seeded_rng_scope(torch, device, derive_seed(seed, "pretrain-validation", step)), torch.no_grad(), _cuda_amp_ctx(device, use_amp=use_amp):
                            with index.open_reader() as read:
                                for vi in range(index.num_val_windows):
                                    full = read(index.val_window_id(vi))
                                    tokens = torch.tensor([full], dtype=torch.long, device=device)
                                    # Both tensors are identical, read-only
                                    # shifted causal LM inputs and targets.
                                    loss, _ = model(tokens, labels=tokens, chunk_size=chunk_size)
                                    observations.append((float(loss.detach()), len(full) - 1))
                    finally:
                        model.train()
                val_metrics = validation_metrics(observations)
                val_step = step

            def generate_samples() -> None:
                nonlocal samples, samples_metrics, samples_step
                if tokenizer is None:
                    samples, samples_metrics, samples_step = None, None, None
                    return
                prompts = ["春風又綠江南岸，", "月落烏啼霜滿天，", "子曰：學而時習之，"]
                samples, samples_metrics = _training_samples(
                    model, tokenizer, [tokenizer.encode(prompt) for prompt in prompts],
                    max_new_tokens=32, context_limit=spec.max_position_embeddings, vocab_size=spec.vocab_size, device=device, use_amp=use_amp,
                    seed=seed, step=step, purpose="pretrain-samples",
                )
                samples_step = step

            def save_current() -> None:
                nonlocal last_save_time, latest_checkpoint, phase
                phase = "checkpoint_save"
                ckpt_path = checkpoint_dir / f"checkpoint_step_{step:06d}.pt"
                if ckpt_path.exists() or ckpt_path.is_symlink():
                    raise RuntimeError(f"refusing to overwrite an already-existing session checkpoint: {ckpt_path}")
                meta = {
                    "step": step,
                    "window_cursor": window_cursor,
                    "tokens_seen": tokens_seen,
                    "tokens_seen_basis": tokens_seen_basis,
                    "step_basis": step_basis,
                    "seed": seed,
                    "sampling_seed_basis": SAMPLING_SEED_BASIS,
                    "resume_context": resume_context,
                    "progress_ledger": progress_ledger,
                    "tokenizer_sha256": recorded_tokenizer_hash,
                    "initialization": initialization,
                }
                verify_progress_ledger(meta, stage="pretrain", step=step, cursor=window_cursor, tokens=tokens_seen,
                                       target_counter=target_counter, token_basis=tokens_seen_basis)
                try:
                    trainer.save_checkpoint(ckpt_path, step=step, meta=meta, exclusive=True)
                except FileExistsError as exc:
                    raise RuntimeError(f"refusing to overwrite an already-existing session checkpoint: {ckpt_path}") from exc
                except PublicationCommittedError:
                    # The new checkpoint is visible but not durability-
                    # confirmed. Report that boundary and never prune old.
                    latest_checkpoint = ckpt_path
                    phase = "checkpoint_durability"
                    raise
                latest_checkpoint = ckpt_path
                last_save_time = time.perf_counter()
                phase = "checkpoint_retention"
                prune_old_checkpoints(checkpoint_dir, keep_last=keep_checkpoints)

            def write_status(state: str, *, error: Optional[str] = None) -> None:
                if last_metrics is None:
                    train_loss = None
                    tok_s = 0.0
                    peak_vram_mb = 0.0
                else:
                    train_loss = finite_metric_or_none(last_metrics.get("loss"))
                    tok_s = finite_metric_or_none(last_metrics.get("tok_s"))
                    peak_vram_mb = finite_metric_or_none(last_metrics.get("peak_vram_mb"))
                payload = {
                    **execution_info,
                    "peak_vram_measured": bool(is_cuda_device(device) and last_metrics is not None),
                    "state": state,
                    "phase": phase,
                    "outcome": outcome if state == "completed" else None,
                    "stage": "pretrain",
                    "observed_trainer_step": trainer.global_step,
                    "progress_basis": progress_basis,
                    "preset": spec.name,
                    "optimizer": optimizer,
                    "optimizer_impl": type(trainer.optimizer).__name__,
                    "optimizer_fused": all(group.get("fused", False) is True for group in trainer.optimizer.param_groups),
                    "step": step,
                    "max_steps": max_steps,
                    "window_cursor": window_cursor,
                    "epoch": epoch_of(window_cursor),
                    "tokens_seen": tokens_seen,
                    "tokens_seen_basis": tokens_seen_basis,
                    "session_target_tokens": session_target_tokens,
                    "session_applied_target_tokens": session_applied_target_tokens,
                    "session_update_attempts": session_update_attempts,
                    "session_skipped_updates": session_skipped_updates,
                    "session_rng_replayed_windows": session_rng_replayed_windows,
                    "consecutive_overflows": consecutive_overflows,
                    "last_update_skip_reason": last_update_skip_reason,
                    "step_basis": step_basis,
                    "seed": seed,
                    "sampling_seed_basis": SAMPLING_SEED_BASIS,
                    "checkpoint_read_basis": checkpoint_read_basis,
                    "rng_resume_basis": rng_resume_basis,
                    "resume_settings_basis": resume_settings_basis,
                    "resume_settings_changes": resume_settings_changes,
                    "data_preflight": data_report,
                    "initialization": initialization,
                    "train_loss": train_loss,
                    **val_metrics,
                    "val_step": val_step,
                    "lr": finite_metric_or_none(trainer.optimizer.param_groups[0]["lr"]),
                    "tok_s": tok_s,
                    "peak_vram_mb": peak_vram_mb,
                    "samples": samples or [],
                    "samples_metrics": samples_metrics or [],
                    "samples_step": samples_step,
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
            def make_batch(cursor: int):
                windows = [index.train_window_id(cursor + offset) for offset in range(micro_batch)]
                seqs = index.read_sequences(windows)
                tokens = torch.tensor(seqs, dtype=torch.long, device=device)
                return {"input_ids": tokens, "labels": tokens}, cursor + micro_batch

            def record_micro(metrics: dict) -> None:
                nonlocal last_metrics, session_target_tokens
                last_metrics = metrics
                validate_training_metrics(metrics)
                session_target_tokens += metrics["tokens"]

            with _report_session_failures(write_status):
                write_status("running")

                while step < target:
                    phase = "training"
                    metrics, pending_cursor, window_tokens = _collect_update_window(
                        trainer, make_batch, window_cursor, grad_accum, record_micro,
                        micro_batch=micro_batch, target_counter=target_counter,
                    )
                    session_update_attempts += 1
                    last_update_skip_reason = metrics.get("skip_reason")
                    if not metrics["stepped"]:
                        session_skipped_updates += 1
                        session_rng_replayed_windows += int(bool(metrics.get("rng_replayed")))
                        if last_update_skip_reason != "amp_overflow":
                            raise RuntimeError(f"accumulation window did not produce an update: {last_update_skip_reason}")
                        consecutive_overflows += 1
                        if consecutive_overflows >= MAX_CONSECUTIVE_AMP_OVERFLOWS:
                            raise RuntimeError(f"{consecutive_overflows} consecutive AMP overflows; last committed cursor retained")
                        # Replay exactly the same samples at the reduced scale. The
                        # cumulative cursor/tokens represent successful update windows.
                        write_status("running")
                        continue

                    consecutive_overflows = 0
                    step = trainer.global_step  # publish runner step/cursor/targets together at the verified boundary
                    window_cursor = pending_cursor
                    tokens_seen += window_tokens
                    session_applied_target_tokens += window_tokens
                    do_eval = eval_every_steps > 0 and (step % eval_every_steps == 0 or step == target)
                    now = time.perf_counter()
                    do_save = (step == target or (save_every_steps > 0 and step % save_every_steps == 0)
                               or (now - last_save_time) >= save_every_seconds)
                    if do_save:
                        save_current()
                    if do_eval:
                        phase = "validation"
                        evaluate()
                        phase = "sampling"
                        generate_samples()
                    phase = "training"
                    write_status("running")

                outcome = ("target_completed" if step > initial_step else
                           "no_updates_requested" if session_steps == 0 or (step == 0 and max_steps == 0) else "already_at_target")
                phase = "completed"
                write_status("completed")
            return {
                **execution_info,
                "peak_vram_measured": bool(is_cuda_device(device) and last_metrics is not None),
                "state": "completed",
                "phase": phase,
                "outcome": outcome,
                "observed_trainer_step": trainer.global_step,
                "progress_basis": progress_basis,
                "step": step,
                "window_cursor": window_cursor,
                "epoch": epoch_of(window_cursor),
                "tokens_seen": tokens_seen,
                "tokens_seen_basis": tokens_seen_basis,
                "session_target_tokens": session_target_tokens,
                "session_applied_target_tokens": session_applied_target_tokens,
                "session_update_attempts": session_update_attempts,
                "session_skipped_updates": session_skipped_updates,
                "session_rng_replayed_windows": session_rng_replayed_windows,
                "consecutive_overflows": consecutive_overflows,
                "last_update_skip_reason": last_update_skip_reason,
                "step_basis": step_basis,
                "seed": seed,
                "sampling_seed_basis": SAMPLING_SEED_BASIS,
                "checkpoint_read_basis": checkpoint_read_basis,
                "rng_resume_basis": rng_resume_basis,
                "resume_settings_basis": resume_settings_basis,
                "resume_settings_changes": resume_settings_changes,
                "data_preflight": data_report,
                "initialization": initialization,
                "train_loss": finite_metric_or_none(last_metrics.get("loss")) if last_metrics else None,
                **val_metrics,
                "val_step": val_step,
                "samples": samples,
                "samples_metrics": samples_metrics,
                "samples_step": samples_step,
                "quality_passed": False,
                "latest_checkpoint": (
                    str(latest_checkpoint) if latest_checkpoint is not None else None
                ),
                "checkpoint_step": checkpoint_filename_step(latest_checkpoint) if latest_checkpoint is not None else None,
                "status_file": str(status_file),
            }


def _load_sft_features(
    path: Path,
    tokenizer: UnicodeCharTokenizer,
    seq_len: int,
    *,
    limit: Optional[int] = None,
    supervise_all_turns: bool = False,
) -> list[dict[str, Any]]:
    """Compatibility wrapper for preflighting a standalone messages JSONL."""
    return load_sft_partition(
        path, tokenizer, seq_len, limit=limit, supervise_all_turns=supervise_all_turns
    ).features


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
    precision: Optional[str] = None,
    supervise_all_turns: bool = False,
) -> dict:
    """Run (or resume) a Classical Chinese SFT session on JSONL chat data."""
    seed = validate_seed(seed)
    if type(supervise_all_turns) is not bool:
        raise ValueError("supervise_all_turns must be a bool")
    _validate_training_batch(micro_batch, grad_accum)
    _validate_training_rates(lr, min_lr)
    _validate_session_limits(max_steps, session_steps, save_every_steps, save_every_seconds, eval_every_steps)
    _validate_checkpoint_outputs(checkpoint_dir, status_file, keep_checkpoints)
    reject_report_input_alias(status_file, train_jsonl, val_jsonl, tokenizer_path, init_checkpoint)
    decoder_parameter_shapes(spec)
    config = T4TrainConfig(
        model_preset=spec.name,
        model_spec=spec,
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
        use_amp=False,
    )
    if seq_len < 2:
        raise ValueError("--seq-len must be at least 2 for next-token SFT")
    if seq_len > spec.max_position_embeddings:
        raise ValueError(f"SFT seq_len exceeds model context limit {spec.max_position_embeddings}")
    tokenizer = UnicodeCharTokenizer.from_file(tokenizer_path, target_vocab_size=spec.vocab_size)
    train_features, val_features, data_report = prepare_sft_partitions(
        train_jsonl, val_jsonl, tokenizer, seq_len, supervise_all_turns=supervise_all_turns
    )
    rng = random.Random(seed)
    order = list(range(len(train_features)))
    rng.shuffle(order)
    target_counter = CyclicTargetCounter(sum(label != -100 for label in train_features[i]["labels"][1:]) for i in order)

    with session_writer_lock(checkpoint_dir, status_file), _report_setup_failures(
        status_file, stage="sft", spec=spec, optimizer=optimizer, seed=seed, max_steps=max_steps,
    ) as setup:
        _require_torch()
        import torch  # noqa: F401

        from .model import InkcatForCausalLM

        device = _resolve_device(device)
        precision = resolve_compute_precision(precision, device)
        execution_info = runtime_metadata(torch, device, precision)
        setup["execution_info"] = execution_info
        use_amp = precision == "fp16"
        config.use_amp = use_amp
        reset_device_peak(torch, device)
        with seeded_rng_scope(torch, device, seed):
            setup["phase"] = "output_setup"
            init_checkpoint = Path(init_checkpoint) if init_checkpoint is not None else None
            checkpoint_dir = Path(checkpoint_dir)
            status_file = Path(status_file)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            status_file.parent.mkdir(parents=True, exist_ok=True)
            setup["phase"] = "checkpoint_discovery"
            latest = find_latest_checkpoint(checkpoint_dir)
            setup["candidate_checkpoint"] = latest
            setup["candidate_checkpoint_checked"] = True
            resume_context = {
                "train_sha256": data_report["train"]["feature_sha256"],
                "tokenizer_sha256": data_report["tokenizer"]["tokenizer_sha256"],
                "seq_len": seq_len,
                "num_train_examples": len(train_features),
            }
            if supervise_all_turns:
                resume_context["supervise_all_turns"] = True

            resume_artifact = resume = None
            if latest is not None:
                setup["phase"] = "checkpoint_preflight"
                resume_artifact, resume = _preflight_resume(
                    latest, config, spec, seed=seed, context=resume_context,
                    target_counter=target_counter, tokenizer_hash=resume_context["tokenizer_sha256"], device=device,
                )

            collator = ChatSFTBatchCollator(pad_token_id=tokenizer.pad_id)
            initialization = None
            artifact = None
            if latest is None and init_checkpoint is not None:
                setup["phase"] = "initialization_weights"
                artifact, initialization = _prepare_init_weights(
                    init_checkpoint, spec, tokenizer_hash=resume_context["tokenizer_sha256"],
                )
            setup["phase"] = "model_initialization"
            model = build_runtime_model(
                InkcatForCausalLM, spec, "cpu" if artifact is not None else device,
                checkpoint_layout=can_skip_resume_initialization(resume_artifact, optimizer),
            )
            if artifact is not None:
                install_validated_weights(artifact, model, torch)
                model = model.to(device)
                artifact.check()
                del artifact
            setup["phase"] = "optimizer_initialization"
            optim = build_t4_optimizer(
                model,
                optimizer_name=optimizer,
                lr=lr,
                weight_decay=0.1,
                is_cuda=is_cuda_device(device),
            )
            trainer = T4Trainer(config, model, optimizer=optim, device=device)

            step = 0
            example_cursor = 0
            tokens_seen = 0
            tokens_seen_basis = "shifted_targets"
            step_basis = "successful_optimizer_updates"
            session_target_tokens = 0
            session_applied_target_tokens = 0
            session_update_attempts = 0
            session_skipped_updates = 0
            session_rng_replayed_windows = 0
            consecutive_overflows = 0
            last_update_skip_reason = None
            latest_checkpoint: Optional[Path] = None
            rng_resume_basis = "fresh_seed"
            resume_settings_basis = "fresh"
            resume_settings_changes: list[str] = []
            progress_basis = "fresh_commit_ledger"

            checkpoint_read_basis = None
            if resume_artifact is not None:
                setup["phase"] = "checkpoint_restore"
                loaded = trainer.restore_checkpoint(resume_artifact)
                del resume_artifact
                checkpoint_read_basis = loaded.get("checkpoint_read_basis")
                rng_resume_basis = loaded.get("rng_resume_basis", "legacy_rng_unavailable")
                resume_settings_basis = loaded.get("resume_settings_basis", "legacy_partial_settings")
                resume_settings_changes = loaded.get("resume_settings_changes", [])
                step, example_cursor, tokens_seen = resume["step"], resume["cursor"], resume["tokens"]
                tokens_seen_basis = resume["token_basis"]
                progress_basis = resume["progress_basis"]
                step_basis = resume["step_basis"]
                initialization = resume["initialization"]
                latest_checkpoint = latest

            initial_step = step
            progress_ledger = new_progress_ledger("sft", step=step, cursor=example_cursor, tokens=tokens_seen,
                                                  micro_batch=micro_batch, grad_accum=grad_accum)
            setup["active"] = False
            phase = "training"
            outcome = None
            target = (
                max_steps
                if session_steps is None
                else min(int(max_steps), step + int(session_steps))
            )

            start_time = time.perf_counter()
            last_save_time = start_time
            last_metrics: Optional[dict] = None
            val_metrics = validation_metrics([])
            val_step: Optional[int] = None
            samples: Optional[list[str]] = None
            samples_metrics: Optional[list[dict]] = None
            samples_step: Optional[int] = None

            def epoch_of(cursor: int) -> int:
                return cursor // max(len(train_features), 1)

            def evaluate() -> None:
                nonlocal val_metrics, val_step
                observations = []
                if val_features:
                    model.eval()
                    try:
                        with seeded_rng_scope(torch, device, derive_seed(seed, "sft-validation", step)), torch.no_grad(), _cuda_amp_ctx(device, use_amp=use_amp):
                            for feat in val_features:
                                target_count = sum(t != -100 for t in feat["labels"][1:])
                                if not target_count:
                                    continue
                                input_ids = torch.tensor([feat["input_ids"]], dtype=torch.long, device=device)
                                labels = torch.tensor([feat["labels"]], dtype=torch.long, device=device)
                                loss, _ = model(input_ids, labels=labels, chunk_size=chunk_size)
                                observations.append((float(loss.detach()), target_count))
                    finally:
                        model.train()
                val_metrics = validation_metrics(observations)
                val_step = step

            def generate_samples() -> None:
                nonlocal samples, samples_metrics, samples_step
                prompts = [
                    tokenizer.encode(render_conversation([Message(role="user", content=item["prompt"])],
                                                       enable_thinking=False, add_generation_prompt=True))
                    for item in DEFAULT_CLASSICAL_EVAL_PANEL
                ]
                samples, samples_metrics = _training_samples(
                    model, tokenizer, prompts, max_new_tokens=48,
                    context_limit=spec.max_position_embeddings, vocab_size=spec.vocab_size, device=device, use_amp=use_amp,
                    seed=seed, step=step, purpose="sft-samples",
                )
                samples_step = step

            def save_current() -> None:
                nonlocal last_save_time, latest_checkpoint, phase
                phase = "checkpoint_save"
                ckpt_path = checkpoint_dir / f"checkpoint_step_{step:06d}.pt"
                if ckpt_path.exists() or ckpt_path.is_symlink():
                    raise RuntimeError(f"refusing to overwrite an already-existing session checkpoint: {ckpt_path}")
                meta = {
                    "step": step,
                    "example_cursor": example_cursor,
                    "tokens_seen": tokens_seen,
                    "tokens_seen_basis": tokens_seen_basis,
                    "step_basis": step_basis,
                    "seed": seed,
                    "sampling_seed_basis": SAMPLING_SEED_BASIS,
                    "resume_context": resume_context,
                    "progress_ledger": progress_ledger,
                    "initialization": initialization,
                }
                verify_progress_ledger(meta, stage="sft", step=step, cursor=example_cursor, tokens=tokens_seen,
                                       target_counter=target_counter, token_basis=tokens_seen_basis)
                try:
                    trainer.save_checkpoint(ckpt_path, step=step, meta=meta, exclusive=True)
                except FileExistsError as exc:
                    raise RuntimeError(f"refusing to overwrite an already-existing session checkpoint: {ckpt_path}") from exc
                except PublicationCommittedError:
                    # The new checkpoint is visible but not durability-
                    # confirmed. Report that boundary and never prune old.
                    latest_checkpoint = ckpt_path
                    phase = "checkpoint_durability"
                    raise
                latest_checkpoint = ckpt_path
                last_save_time = time.perf_counter()
                phase = "checkpoint_retention"
                prune_old_checkpoints(checkpoint_dir, keep_last=keep_checkpoints)

            def write_status(state: str, *, error: Optional[str] = None) -> None:
                if last_metrics is None:
                    train_loss = None
                    tok_s = 0.0
                    peak_vram_mb = 0.0
                else:
                    train_loss = finite_metric_or_none(last_metrics.get("loss"))
                    tok_s = finite_metric_or_none(last_metrics.get("tok_s"))
                    peak_vram_mb = finite_metric_or_none(last_metrics.get("peak_vram_mb"))
                payload = {
                    **execution_info,
                    "peak_vram_measured": bool(is_cuda_device(device) and last_metrics is not None),
                    "state": state,
                    "phase": phase,
                    "outcome": outcome if state == "completed" else None,
                    "stage": "sft",
                    "observed_trainer_step": trainer.global_step,
                    "progress_basis": progress_basis,
                    "preset": spec.name,
                    "optimizer": optimizer,
                    "optimizer_impl": type(trainer.optimizer).__name__,
                    "optimizer_fused": all(group.get("fused", False) is True for group in trainer.optimizer.param_groups),
                    "step": step,
                    "max_steps": max_steps,
                    "window_cursor": example_cursor,
                    "epoch": epoch_of(example_cursor),
                    "tokens_seen": tokens_seen,
                    "tokens_seen_basis": tokens_seen_basis,
                    "session_target_tokens": session_target_tokens,
                    "session_applied_target_tokens": session_applied_target_tokens,
                    "session_update_attempts": session_update_attempts,
                    "session_skipped_updates": session_skipped_updates,
                    "session_rng_replayed_windows": session_rng_replayed_windows,
                    "consecutive_overflows": consecutive_overflows,
                    "last_update_skip_reason": last_update_skip_reason,
                    "step_basis": step_basis,
                    "seed": seed,
                    "sampling_seed_basis": SAMPLING_SEED_BASIS,
                    "checkpoint_read_basis": checkpoint_read_basis,
                    "rng_resume_basis": rng_resume_basis,
                    "resume_settings_basis": resume_settings_basis,
                    "resume_settings_changes": resume_settings_changes,
                    "data_preflight": data_report,
                    "supervise_all_turns": supervise_all_turns,
                    "initialization": initialization,
                    "train_loss": train_loss,
                    **val_metrics,
                    "val_step": val_step,
                    "lr": finite_metric_or_none(trainer.optimizer.param_groups[0]["lr"]),
                    "tok_s": tok_s,
                    "peak_vram_mb": peak_vram_mb,
                    "samples": samples or [],
                    "samples_metrics": samples_metrics or [],
                    "samples_step": samples_step,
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

            def make_batch(cursor: int):
                features = [train_features[order[(cursor + offset) % len(order)]] for offset in range(micro_batch)]
                return collator(features), cursor + micro_batch

            def record_micro(metrics: dict) -> None:
                nonlocal last_metrics, session_target_tokens
                last_metrics = metrics
                validate_training_metrics(metrics)
                session_target_tokens += metrics["tokens"]

            with _report_session_failures(write_status):
                write_status("running")

                while step < target:
                    phase = "training"
                    metrics, pending_cursor, window_tokens = _collect_update_window(
                        trainer, make_batch, example_cursor, grad_accum, record_micro,
                        micro_batch=micro_batch, target_counter=target_counter,
                    )
                    session_update_attempts += 1
                    last_update_skip_reason = metrics.get("skip_reason")
                    if not metrics["stepped"]:
                        session_skipped_updates += 1
                        session_rng_replayed_windows += int(bool(metrics.get("rng_replayed")))
                        if last_update_skip_reason != "amp_overflow":
                            raise RuntimeError(f"accumulation window did not produce an update: {last_update_skip_reason}")
                        consecutive_overflows += 1
                        if consecutive_overflows >= MAX_CONSECUTIVE_AMP_OVERFLOWS:
                            raise RuntimeError(f"{consecutive_overflows} consecutive AMP overflows; last committed cursor retained")
                        # Replay exactly the same samples at the reduced scale. The
                        # cumulative cursor/tokens represent successful update windows.
                        write_status("running")
                        continue

                    consecutive_overflows = 0
                    step = trainer.global_step  # publish runner step/cursor/targets together at the verified boundary
                    example_cursor = pending_cursor
                    tokens_seen += window_tokens
                    session_applied_target_tokens += window_tokens
                    do_eval = eval_every_steps > 0 and (step % eval_every_steps == 0 or step == target)
                    now = time.perf_counter()
                    do_save = (step == target or (save_every_steps > 0 and step % save_every_steps == 0)
                               or (now - last_save_time) >= save_every_seconds)
                    if do_save:
                        save_current()
                    if do_eval:
                        phase = "validation"
                        evaluate()
                        phase = "sampling"
                        generate_samples()
                    phase = "training"
                    write_status("running")

                outcome = ("target_completed" if step > initial_step else
                           "no_updates_requested" if session_steps == 0 or (step == 0 and max_steps == 0) else "already_at_target")
                phase = "completed"
                write_status("completed")
            return {
                **execution_info,
                "peak_vram_measured": bool(is_cuda_device(device) and last_metrics is not None),
                "state": "completed",
                "phase": phase,
                "outcome": outcome,
                "observed_trainer_step": trainer.global_step,
                "progress_basis": progress_basis,
                "step": step,
                "window_cursor": example_cursor,
                "epoch": epoch_of(example_cursor),
                "tokens_seen": tokens_seen,
                "tokens_seen_basis": tokens_seen_basis,
                "session_target_tokens": session_target_tokens,
                "session_applied_target_tokens": session_applied_target_tokens,
                "session_update_attempts": session_update_attempts,
                "session_skipped_updates": session_skipped_updates,
                "session_rng_replayed_windows": session_rng_replayed_windows,
                "consecutive_overflows": consecutive_overflows,
                "last_update_skip_reason": last_update_skip_reason,
                "step_basis": step_basis,
                "seed": seed,
                "sampling_seed_basis": SAMPLING_SEED_BASIS,
                "checkpoint_read_basis": checkpoint_read_basis,
                "rng_resume_basis": rng_resume_basis,
                "resume_settings_basis": resume_settings_basis,
                "resume_settings_changes": resume_settings_changes,
                "data_preflight": data_report,
                "supervise_all_turns": supervise_all_turns,
                "initialization": initialization,
                "train_loss": finite_metric_or_none(last_metrics.get("loss")) if last_metrics else None,
                **val_metrics,
                "val_step": val_step,
                "samples": samples,
                "samples_metrics": samples_metrics,
                "samples_step": samples_step,
                "quality_passed": False,
                "latest_checkpoint": (
                    str(latest_checkpoint) if latest_checkpoint is not None else None
                ),
                "checkpoint_step": checkpoint_filename_step(latest_checkpoint) if latest_checkpoint is not None else None,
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
    precision: Optional[str] = None,
) -> dict[str, Any]:
    """Evaluate full model weights on a validated, nonempty Classical Chat panel."""
    seed = validate_seed(seed)
    if preset not in MODEL_PRESETS:
        raise KeyError(f"unknown model preset: {preset!r}")
    spec = MODEL_PRESETS[preset]
    reject_report_input_alias(output, checkpoint, tokenizer_path, prompts_jsonl)
    validate_generation_options(max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k,
                                top_p=top_p, repetition_penalty=repetition_penalty)
    temperature, top_p, repetition_penalty = float(temperature), float(top_p), float(repetition_penalty)
    tokenizer = UnicodeCharTokenizer.from_file(tokenizer_path, target_vocab_size=spec.vocab_size)
    panel = load_evaluation_panel(prompts_jsonl, DEFAULT_CLASSICAL_EVAL_PANEL)
    encoded_panel = []
    for index, item in enumerate(panel, 1):
        rendered = render_conversation(
            [Message(**message) for message in item["messages"]],
            enable_thinking=False, add_generation_prompt=True,
        )
        prompt_ids = tokenizer.encode(rendered)
        if len(prompt_ids) + max_new_tokens > spec.max_position_embeddings:
            raise ValueError(f"evaluation prompt {index} plus max_new_tokens exceeds model context limit "
                             f"{spec.max_position_embeddings}")
        encoded_panel.append((item, prompt_ids))

    _require_torch()
    import torch  # noqa: F401

    from .model import InkcatForCausalLM

    resolved_device = _resolve_device(device)
    precision = resolve_compute_precision(precision, resolved_device)
    execution_info = runtime_metadata(torch, resolved_device, precision)
    use_amp = precision == "fp16"
    artifact = load_weight_artifact(checkpoint, spec, torch)
    validate_weight_tensors(artifact.state, torch)
    tokenizer_hash = tokenizer_data_report(tokenizer)["tokenizer_sha256"]
    tokenizer_verified = verify_tokenizer_hash(artifact.tokenizer_sha256, tokenizer_hash)
    with seeded_rng_scope(torch, resolved_device, seed):
        model = build_runtime_model(InkcatForCausalLM, spec, resolved_device, checkpoint_layout=True)
        install_validated_weights(artifact, model, torch)
        artifact.state = {}  # load_state_dict copied the values; do not retain mapped source tensors
        model.eval()

        items: list[dict[str, Any]] = []
        id_to_token = tokenizer.id_to_token
        special_ids = tokenizer.special_ids
        with torch.no_grad(), _cuda_amp_ctx(resolved_device, use_amp=use_amp):
            for item, prompt_ids in encoded_panel:
                input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=resolved_device)
                sample_seed = derive_seed(seed, "eval-chat", item["category"], prompt_ids)
                with seeded_rng_scope(torch, resolved_device, sample_seed):
                    out = model.generate(
                        input_ids,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                        eos_token_id=tokenizer.eos_id,
                        use_amp=use_amp,
                        generator=make_generator(torch, resolved_device, sample_seed),
                    )
                gen_ids = generated_suffix(out, prompt_ids, max_new_tokens, vocab_size=spec.vocab_size)
                token_metrics = generation_token_metrics(
                    gen_ids, id_to_token=id_to_token, special_ids=special_ids,
                    eos_id=tokenizer.eos_id, unk_id=tokenizer.unk_id,
                )
                response = tokenizer.decode(gen_ids, skip_special=True)
                items.append({
                    "category": item["category"],
                    "prompt": item["prompt"],
                    "messages": item["messages"],
                    "response": response,
                    "sampling_seed_hex": f"{sample_seed:016x}",
                    **compute_generation_metrics(response),
                    **token_metrics,
                })

        categories = sorted({item["category"] for item in items})
        report: dict[str, Any] = {
            **execution_info,
            "preset": preset,
            "checkpoint": str(checkpoint),
            "checkpoint_step": artifact.step,
            "checkpoint_format": artifact.source_format,
            "checkpoint_identity_basis": artifact.identity_basis,
            "checkpoint_origin_identity_basis": artifact.origin_identity_basis,
            "checkpoint_origin_format": artifact.origin_format,
            "checkpoint_tokenizer_sha256": artifact.tokenizer_sha256,
            "tokenizer_sha256": tokenizer_hash,
            "tokenizer_verified": tokenizer_verified,
            "device": resolved_device,
            "generation": {"max_new_tokens": max_new_tokens, "temperature": temperature, "top_k": top_k,
                           "top_p": top_p, "repetition_penalty": repetition_penalty, "seed": seed,
                               "sampling_seed_basis": SAMPLING_SEED_BASIS},
            "summary": generation_summary(items),
            "by_category": {category: generation_summary([item for item in items if item["category"] == category])
                            for category in categories},
            "items": items,
            "quality_passed": False,
        }
        artifact.check()
        if output is not None:
            reject_report_input_alias(output, checkpoint, tokenizer_path, prompts_jsonl)
            atomic_write_json(Path(output), report)
        return report


def export_fp16_weights(
    *,
    checkpoint: Path | str,
    output: Path | str,
    preset: str = "inkcat-0.2-t4-500m",
    config_output: Optional[Path | str] = None,
) -> dict[str, Any]:
    """Export validated model weights only; optional config is bound by SHA-256."""
    reject_report_input_alias(output, checkpoint)
    reject_report_input_alias(config_output, checkpoint, output)
    if preset not in MODEL_PRESETS:
        raise KeyError(f"unknown model preset: {preset!r}")
    _require_torch()
    import torch
    return export_weight_artifact(checkpoint=checkpoint, output=output, spec=MODEL_PRESETS[preset],
                                  config_output=config_output, torch_module=torch)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

_OPTIMIZER_CHOICES = SUPPORTED_OPTIMIZERS


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m inkcat.colab_runner",
        description="Inkcat 0.2 Colab Tesla T4 runner: benchmark / pretrain / SFT",
    )
    sub = parser.add_subparsers(dest="command")

    p_data = sub.add_parser("preflight-data", help="Check packed or SFT data/splits without loading torch or a model")
    source = p_data.add_mutually_exclusive_group(required=True)
    source.add_argument("--train-bin")
    source.add_argument("--train-jsonl")
    p_data.add_argument("--val-jsonl")
    p_data.add_argument("--tokenizer-path")
    p_data.add_argument("--preset", default="inkcat-0.2-t4-500m", choices=sorted(MODEL_PRESETS))
    p_data.add_argument("--seq-len", type=int, default=1024)
    p_data.add_argument("--val-windows", type=int, default=None, help="Packed tail validation windows (default 32)")
    p_data.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_data.add_argument(
        "--supervise-all-turns",
        action="store_true",
        help="Supervise every assistant turn in multi-turn SFT preflight",
    )
    p_data.add_argument("--output", help="Write report JSON atomically; never overwrite inputs")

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
    p_bench.add_argument("--precision", choices=("auto", "fp16", "fp32"), default="auto")
    p_bench.add_argument("--output", default=None, help="Write result JSON to this path atomically")

    p_pre = sub.add_parser("pretrain", help="Run a pretraining session on a packed train.bin")
    p_pre.add_argument("--train-bin", required=True)
    p_pre.add_argument("--checkpoint-dir", required=True)
    p_pre.add_argument("--status-file", required=True)
    p_pre.add_argument("--tokenizer-path", default=None)
    p_pre.add_argument(
        "--init-checkpoint",
        default=None,
        help="Optional checkpoint or FP16 weight artifact for fresh weights-only initialization when checkpoint-dir is empty",
    )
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
    p_pre.add_argument("--precision", choices=("auto", "fp16", "fp32"), default="auto")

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
    p_sft.add_argument("--precision", choices=("auto", "fp16", "fp32"), default="auto")
    p_sft.add_argument(
        "--supervise-all-turns",
        action="store_true",
        help="Supervise every assistant turn (not only the final reply) in multi-turn SFT",
    )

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
    p_eval.add_argument("--precision", choices=("auto", "fp16", "fp32"), default="auto")

    p_chat = sub.add_parser("chat", help="Interactive or single-prompt local Classical Chinese chat")
    add_chat_arguments(p_chat)
    from .chat_server import add_serve_arguments
    add_serve_arguments(sub.add_parser("serve", help="Local Classical Chinese Web Chat Playground"))


    p_exp = sub.add_parser("export-fp16", help="Export FP16 model weights from a checkpoint")
    p_exp.add_argument("--checkpoint", required=True)
    p_exp.add_argument("--output", required=True)
    p_exp.add_argument("--preset", default="inkcat-0.2-t4-500m", choices=sorted(MODEL_PRESETS))
    p_exp.add_argument("--config-output", default=None)
    p_verify = sub.add_parser("verify-export", help="Verify FP16 weights/config byte binding without torch")
    p_verify.add_argument("--weights", required=True)
    p_verify.add_argument("--config", required=True)

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    command = args.command
    if command is None:
        parser.print_help(sys.stderr)
        return 2

    try:
        if command == "preflight-data":
            spec = MODEL_PRESETS[args.preset]
            sources = (args.train_bin, args.train_jsonl, args.val_jsonl, args.tokenizer_path)
            reject_report_input_alias(args.output, *sources)
            if args.train_bin is not None:
                if args.val_jsonl is not None:
                    raise ValueError("--val-jsonl is only supported for SFT preflight")
                if args.supervise_all_turns:
                    raise ValueError("--supervise-all-turns is only supported for SFT preflight")
                _, _, report = _prepare_packed_data(
                    spec, args.train_bin, args.seq_len, args.val_windows if args.val_windows is not None else 32,
                    args.seed, args.tokenizer_path,
                )
            else:
                if args.val_windows is not None:
                    raise ValueError("--val-windows is only supported for packed preflight")
                if args.tokenizer_path is None:
                    raise ValueError("--tokenizer-path is required for SFT preflight")
                if args.seq_len > spec.max_position_embeddings:
                    raise ValueError(f"SFT seq_len exceeds model context limit {spec.max_position_embeddings}")
                tokenizer = UnicodeCharTokenizer.from_file(args.tokenizer_path, target_vocab_size=spec.vocab_size)
                _, _, report = prepare_sft_partitions(
                    args.train_jsonl,
                    args.val_jsonl,
                    tokenizer,
                    args.seq_len,
                    supervise_all_turns=args.supervise_all_turns,
                )
            if args.output:
                reject_report_input_alias(args.output, *sources)
                atomic_write_json(args.output, report)
            else:
                print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
            return 0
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
                device=args.device, precision=args.precision,
            )
            result_json = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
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
                val_windows=args.val_windows,
                keep_checkpoints=args.keep_checkpoints,
                seed=args.seed,
                device=args.device, precision=args.precision,
            )
            print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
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
                device=args.device, precision=args.precision,
                supervise_all_turns=args.supervise_all_turns,
            )
            print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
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
                device=args.device, precision=args.precision,
            )
            if not args.output:
                print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
            return 0
        if command == "serve":
            from .chat_server import run_serve
            return run_serve(args)
        if command == "chat":
            run_chat(
                checkpoint=args.checkpoint,
                tokenizer_path=args.tokenizer_path,
                preset=args.preset,
                prompt=args.prompt,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                max_history_turns=args.max_history_turns,
                seed=args.seed,
                device=args.device,
                precision=args.precision,
                as_json=args.as_json,
            )
            return 0
        if command == "verify-export":
            result = verify_fp16_sidecar(args.weights, args.config)
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
            return 0

        if command == "export-fp16":
            result = export_fp16_weights(
                checkpoint=args.checkpoint,
                output=args.output,
                preset=args.preset,
                config_output=args.config_output,
            )
            print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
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
