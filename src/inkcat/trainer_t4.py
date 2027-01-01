"""Colab Tesla T4 pretrain + classical-chat SFT training engine (lazy torch).

``T4TrainConfig``, ``cosine_lr_with_warmup``, tokenization and chat-example
encoding are pure standard library; the ``T4Trainer`` itself requires torch.
"""
from __future__ import annotations

import math
import os
import re
import tempfile
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

try:
    import torch
    _HAS_TORCH = True
except Exception:  # torch not installed
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

from .artifact_io import TorchArtifact, detach_mapped_optimizer_storage, read_torch_artifact
from .chat_template import Message, render_conversation
from .checkpoints import CHECKPOINT_SCHEMA, optimizer_parameter_names, validate_step, validate_training_payload
from .config import MODEL_PRESETS, SUPPORTED_OPTIMIZERS, ModelSpec, model_spec_payload
from .kernels import MemoryEfficientAdafactor, build_t4_optimizer
from .weight_artifacts import checkpoint_tokenizer_hash, validate_weight_tensors
from .randomness import capture_rng_state, restore_rng_state, validate_rng_state
from .device_runtime import (autocast_context, is_cuda_device, optimizer_dispatch_groups, optimizer_state_for_device,
                             peak_allocated_mib, resolve_device)

_SPECIAL_TOKEN_RE = re.compile(r"<\|[^>]+\|>")
# Only actual conversation turns; keep the rendered legacy tool-response role
# as history. BOS/EOS, modality, thinking and tool-call delimiters are not roles.
_SFT_MESSAGE_ROLES = frozenset({"user", "assistant", "tool_response"})


def _tokenize_text(text: str, vocab: dict) -> list[int]:
    """Deterministic tokenizer: special tokens first, then whitespace runs.

    Special tokens are never split or swallowed by adjacent text runs.
    """
    unk_id = vocab.get("<|unk|>", 0)
    ids: list[int] = []
    pos = 0
    for match in _SPECIAL_TOKEN_RE.finditer(text):
        if match.start() > pos:
            ids.extend(vocab.get(tok, unk_id) for tok in text[pos:match.start()].split())
        ids.append(vocab.get(match.group(0), unk_id))
        pos = match.end()
    if pos < len(text):
        ids.extend(vocab.get(tok, unk_id) for tok in text[pos:].split())
    return ids


@dataclass
class T4TrainConfig:
    """Colab T4 training configuration.

    ``stage`` is "pretrain" or "sft"; ``optimizer`` one of adamw/adamw8bit/
    adafactor/sgd.  ``sequence-chunked cross-entropy`` (chunk_size=256) keeps
    the logits buffer small on 15-16 GiB T4s.
    """

    model_preset: str
    stage: str = "pretrain"
    optimizer: str = "adamw"
    lr: float = 3e-4
    min_lr: float = 1e-5
    warmup_steps: int = 100
    max_steps: int = 1000
    micro_batch_size: int = 2
    grad_accum_steps: int = 8
    seq_len: int = 2048
    chunk_size: int = 256
    max_grad_norm: float = 1.0
    gradient_checkpointing: bool = True
    use_amp: bool = True
    save_every_steps: int = 100
    save_every_seconds: float = 180.0
    checkpoint_dir: str = "./checkpoints"
    model_spec: Optional[ModelSpec] = None

    def __post_init__(self) -> None:
        if self.model_spec is not None:
            if not isinstance(self.model_spec, ModelSpec) or self.model_spec.name != self.model_preset:
                raise ValueError("model_spec must describe the configured model_preset")
        elif self.model_preset not in MODEL_PRESETS:
            raise KeyError(f"unknown model preset: {self.model_preset!r}")
        if type(self.use_amp) is not bool or type(self.gradient_checkpointing) is not bool:
            raise ValueError("use_amp and gradient_checkpointing must be bools")
        if self.stage not in ("pretrain", "sft"):
            raise ValueError(f"unsupported stage: {self.stage!r}")
        if self.optimizer not in SUPPORTED_OPTIMIZERS:
            raise ValueError(f"unsupported optimizer: {self.optimizer!r}")
        for name in ("grad_accum_steps", "micro_batch_size", "seq_len", "chunk_size"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("warmup_steps", "max_steps"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if isinstance(self.max_grad_norm, bool) or not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be finite and positive")
        if any(isinstance(rate, bool) or not math.isfinite(rate) or rate < 0 for rate in (self.lr, self.min_lr)):
            raise ValueError("learning rates must be finite and non-negative")


_UPDATE_SETTING_NAMES = ("lr", "min_lr", "warmup_steps", "max_steps", "micro_batch_size",
                         "grad_accum_steps", "seq_len", "chunk_size", "max_grad_norm",
                         "gradient_checkpointing", "use_amp")


def _update_settings(config: T4TrainConfig) -> dict:
    return {name: getattr(config, name) for name in _UPDATE_SETTING_NAMES}


def resume_setting_changes(saved_config, current_config) -> tuple[str, list[str]]:
    current = _update_settings(current_config)
    if "update_settings" not in saved_config:
        old = {name: saved_config[name] for name in ("lr", "min_lr") if name in saved_config}
        return "legacy_partial_settings", sorted(name for name, value in old.items() if value != current[name])
    saved = saved_config["update_settings"]
    if not isinstance(saved, dict) or set(saved) != set(current):
        raise ValueError("checkpoint update_settings fields are invalid")
    for name, value in saved.items():
        expected = current[name]
        if type(expected) is bool:
            valid = type(value) is bool
        elif name in ("lr", "min_lr", "max_grad_norm"):
            try:
                valid = type(value) in (int, float) and math.isfinite(value) and (value > 0 if name == "max_grad_norm" else value >= 0)
            except OverflowError:
                valid = False
        else:
            valid = type(value) is int and value >= (0 if name in ("warmup_steps", "max_steps") else 1)
        if not valid:
            raise ValueError(f"checkpoint update_settings {name} is invalid")
    return "saved_update_settings", sorted(name for name in current if saved[name] != current[name])


def cosine_lr_with_warmup(step: int, warmup_steps: int, max_steps: int, peak_lr: float, min_lr: float) -> float:
    """Cosine learning rate schedule with linear warmup (pure Python)."""
    step = int(step)
    warmup_steps = int(warmup_steps)
    max_steps = int(max_steps)
    if warmup_steps > 0 and step < warmup_steps:
        return float(peak_lr) * step / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(max_steps - warmup_steps, 1)
    progress = min(max(progress, 0.0), 1.0)
    return float(min_lr) + 0.5 * (float(peak_lr) - float(min_lr)) * (1.0 + math.cos(math.pi * progress))


def encode_final_reply(messages: list[Message], encode: Callable[[str], list[int]], *, max_len: int,
                       include_truncation: bool = False) -> dict:
    """Shared Classical Chat masking for both the legacy and Unicode encoders.

    Only a terminal assistant turn is a target; earlier turns form its prompt.
    The generation prefix, not markup found inside text, determines that
    boundary. Omit the template separator *after* the final EOS, since decoding
    stops at EOS and that newline would consume a real answer slot.
    """
    if max_len < 2:
        raise ValueError("max_len must be at least 2 for next-token SFT")
    for index, message in enumerate(messages, 1):
        if not isinstance(message.role, str) or message.role not in _SFT_MESSAGE_ROLES:
            raise ValueError(f"message {index} has unsupported role {message.role!r}")
        if not isinstance(message.content, str):
            raise ValueError(f"message {index} content must be a string")
        if _SPECIAL_TOKEN_RE.search(message.content):
            raise ValueError(f"message {index} content must not contain a control token")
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
    result = {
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


def encode_chat_example(messages: list[Message], vocab: dict, *, max_len: int = 2048) -> dict:
    """Encode legacy whitespace-tokenized Classical Chat examples."""
    return encode_final_reply(messages, lambda text: _tokenize_text(text, vocab), max_len=max_len)


class ChatSFTBatchCollator:
    """Pads a list of encoded chat examples into a batch."""

    def __init__(self, pad_token_id: int = 0, label_pad_token_id: int = -100) -> None:
        self.pad_token_id = pad_token_id
        self.label_pad_token_id = label_pad_token_id

    def __call__(self, features: list[dict]) -> dict:
        if not _HAS_TORCH:
            raise RuntimeError("torch is required for ChatSFTBatchCollator")
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids = []
        labels = []
        for f in features:
            pad = max_len - len(f["input_ids"])
            input_ids.append(list(f["input_ids"]) + [self.pad_token_id] * pad)
            labels.append(list(f["labels"]) + [self.label_pad_token_id] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class T4Trainer:
    """Colab T4 trainer: AMP + GradScaler on CUDA, gradient accumulation,

    grad norm clipping, throughput/peak-VRAM reporting, atomic checkpoints.
    """

    def __init__(
        self,
        config: T4TrainConfig,
        model,
        optimizer=None,
        train_dataloader=None,
        device: str = "cpu",
    ) -> None:
        if not _HAS_TORCH:
            raise RuntimeError("torch is required for T4Trainer")
        self.config = config
        actual_spec = getattr(model, "spec", None)
        if config.model_spec is not None and isinstance(actual_spec, ModelSpec):
            if model_spec_payload(actual_spec) != model_spec_payload(config.model_spec):
                raise ValueError("configured model_spec differs from actual model")
        self.device = resolve_device(device, torch)
        self.is_cuda = is_cuda_device(self.device)
        self._initial_use_amp = config.use_amp
        self.compute_precision = "fp16" if self.is_cuda and config.use_amp else "fp32"
        self.model = model.to(self.device) if hasattr(model, "to") else model
        self.train_dataloader = train_dataloader
        if optimizer is None:
            optimizer = build_t4_optimizer(
                self.model,
                optimizer_name=config.optimizer,
                lr=config.lr,
                weight_decay=0.1,
                is_cuda=self.is_cuda,
            )
        optimizer_parameter_names(self.model, optimizer)
        self.optimizer = optimizer
        self._optimizer_dispatch_groups = optimizer_dispatch_groups(optimizer)
        optim = getattr(torch, "optim", None)
        builtin = tuple(kind for kind in (getattr(optim, "AdamW", None), getattr(optim, "SGD", None))
                        if isinstance(kind, type))
        if type(optimizer) in builtin or isinstance(optimizer, MemoryEfficientAdafactor):
            for group in optimizer.param_groups:
                for param in group["params"]:
                    for key, value in optimizer.state.get(param, {}).items():
                        if key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer", "row", "col"):
                            if getattr(value, "device", None) != param.device:
                                raise ValueError(f"optimizer state {key} is on a different device than its model parameter")
        if self.is_cuda and config.use_amp:
            self.scaler = self._new_grad_scaler("cuda")
        else:
            self.scaler = None
        self.global_step = 0
        self._micro_step = 0
        self._pending_micro_steps = 0
        self._window_rng_state = None
        self._loss_normalizer = 1
        self._accumulation_shape = None
        self._update_attempts = 0
        self._skipped_updates = 0
        self._running_tokens = 0
        self._running_loss_sum = 0.0
        self._step_loss_sum = 0.0
        self._step_tokens = 0
        self._start_time = time.perf_counter()
        self._checkpoint_restore_failed = False
        self._training_step_failed = False
        self._zero_grad()
        if config.gradient_checkpointing and hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable()
        elif not config.gradient_checkpointing and hasattr(self.model, "gradient_checkpointing_disable"):
            self.model.gradient_checkpointing_disable()

    @staticmethod
    def _new_grad_scaler(device: str):
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
            return torch.amp.GradScaler(device)
        return torch.cuda.amp.GradScaler()

    def _zero_grad(self) -> None:
        self.optimizer.zero_grad(set_to_none=True)
        if hasattr(self.model, "zero_grad"):
            self.model.zero_grad(set_to_none=True)

    def _require_healthy(self) -> None:
        if self._checkpoint_restore_failed:
            raise RuntimeError("checkpoint restore failed; reload a valid checkpoint before training")
        if self._training_step_failed:
            raise RuntimeError("training step failed; reload a valid checkpoint before continuing or saving")

    def train_step(self, batch: dict, *, flush: bool = False) -> dict:
        """Accumulate a true supervised-token mean; flush the final short window if requested."""
        self._require_healthy()
        try:
            # Backward/optimizer must also run outside any caller's ambient
            # autocast; the selected AMP context is enabled only for forward.
            with autocast_context(torch, self.device, use_amp=False):
                return self._train_micro_batch(batch, flush=flush)
        except BaseException:
            # Backward or an optimizer may have partially mutated the graph
            # or weights. A clean checkpoint reload is the safe recovery.
            self._training_step_failed = True
            try:
                self._zero_grad()
            except Exception:
                pass
            raise

    def _train_micro_batch(self, batch: dict, *, flush: bool) -> dict:
        config = self.config
        if type(config.use_amp) is not bool or config.use_amp != getattr(self, "_initial_use_amp", config.use_amp):
            raise RuntimeError("AMP precision cannot change after trainer construction; create a new trainer")
        model = self.model
        # Capture once per AMP accumulation window. A skipped overflow must
        # replay stochastic masks/draws as well as the runner's data cursor.
        if self._pending_micro_steps == 0 and self.scaler is not None:
            self._window_rng_state = capture_rng_state(torch, self.device)
        model.train()
        input_ids = batch["input_ids"].to(self.device)
        labels = batch["labels"].to(self.device)
        if len(input_ids.shape) != 2 or input_ids.shape != labels.shape:
            raise ValueError("input_ids and labels must have matching [batch, sequence] shapes")
        with torch.no_grad():
            valid_tokens = int((labels[:, 1:] != -100).sum().item())
        accumulation_shape = (config.micro_batch_size, config.seq_len, config.grad_accum_steps)
        normalizer = math.prod(accumulation_shape)
        if not self._pending_micro_steps:
            self._loss_normalizer = normalizer
            self._accumulation_shape = accumulation_shape
        elif self._accumulation_shape != accumulation_shape:
            raise RuntimeError("cannot change accumulation configuration inside an unfinished window")

        amp_ctx = autocast_context(torch, self.device, use_amp=self.is_cuda and config.use_amp)
        with amp_ctx:
            loss, _ = model(input_ids, labels=labels, chunk_size=config.chunk_size)
            micro_loss = float(loss.detach())
            if not math.isfinite(micro_loss) or micro_loss < 0:
                raise RuntimeError(f"non-finite or invalid training loss: {micro_loss!r}")
            # Accumulate token sums in a bounded scale comparable to the
            # ordinary mean loss (important under FP16), then normalize by
            # the actual supervised count at the update boundary.
            dtype = getattr(loss, "dtype", None)
            if dtype is not None and dtype in (torch.float16, torch.bfloat16):
                loss = loss.float()
            loss = loss * (valid_tokens / self._loss_normalizer)
        if valid_tokens:
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

        self._micro_step += 1
        self._pending_micro_steps += 1
        self._running_tokens += valid_tokens
        self._running_loss_sum += micro_loss * valid_tokens
        self._step_loss_sum += micro_loss * valid_tokens
        self._step_tokens += valid_tokens

        boundary = flush or self._pending_micro_steps >= config.grad_accum_steps
        stepped = False
        skip_reason = None
        rng_replayed = False
        applied_tokens = 0
        window_tokens = self._step_tokens
        current_lr = float(self.optimizer.param_groups[0]["lr"])
        if boundary:
            self._update_attempts += 1
            if not window_tokens:
                skip_reason = "no_targets"
            else:
                current_lr = cosine_lr_with_warmup(
                    self.global_step + 1, config.warmup_steps, config.max_steps, config.lr, config.min_lr,
                )
                for group in self.optimizer.param_groups:
                    group["lr"] = current_lr
                params = [p for group in self.optimizer.param_groups for p in group["params"] if p.grad is not None]
                if not params:
                    raise RuntimeError("supervised accumulation produced no optimizer gradients")
                scale_before = None
                if self.scaler is not None:
                    scale_before = float(self.scaler.get_scale())
                    self.scaler.unscale_(self.optimizer)
                with torch.no_grad():
                    for param in params:
                        param.grad.mul_(self._loss_normalizer / window_tokens)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(params, config.max_grad_norm))
                if not math.isfinite(grad_norm):
                    if self.scaler is None:
                        raise RuntimeError("non-finite gradient norm before optimizer update")
                    # unscale_ has already recorded non-finite gradients for
                    # GradScaler. Update its scale without calling optimizer.step.
                    self.scaler.update()
                    skip_reason = "amp_overflow"
                elif self.scaler is not None:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    if float(self.scaler.get_scale()) < scale_before:
                        skip_reason = "amp_overflow"
                    else:
                        stepped = True
                else:
                    self.optimizer.step()
                    stepped = True
            if stepped:
                self.global_step += 1
                applied_tokens = window_tokens
            else:
                self._skipped_updates += 1
            self._zero_grad()
            if skip_reason == "amp_overflow":
                snapshot = getattr(self, "_window_rng_state", None)
                restore_rng_state(snapshot, torch, self.device)
                rng_replayed = snapshot is not None
            self._window_rng_state = None

        elapsed = time.perf_counter() - self._start_time
        if boundary:
            step_loss = self._step_loss_sum / max(self._step_tokens, 1)
            self._step_loss_sum = 0.0
            self._step_tokens = 0
            self._pending_micro_steps = 0
            self._accumulation_shape = None
        else:
            step_loss = micro_loss
        return {
            "loss": step_loss,
            "micro_loss": micro_loss,
            "avg_loss": self._running_loss_sum / max(self._running_tokens, 1),
            "global_step": self.global_step,
            "stepped": stepped,
            "boundary": boundary,
            "skip_reason": skip_reason,
            "rng_replayed": rng_replayed,
            "window_tokens": window_tokens,
            "applied_tokens": applied_tokens,
            "pending_micro_steps": self._pending_micro_steps,
            "update_attempts": self._update_attempts,
            "skipped_updates": self._skipped_updates,
            "micro_step": self._micro_step,
            "lr": current_lr,
            "tokens": valid_tokens,
            "tok_s": self._running_tokens / max(elapsed, 1e-9),
            "peak_vram_mb": peak_allocated_mib(torch, self.device),
            "peak_vram_measured": self.is_cuda,
            "peak_vram_scope": "process_device_peak_allocated" if self.is_cuda else None,
            "device": self.device,
            "compute_precision": "fp16" if self.is_cuda and config.use_amp else "fp32",
        }

    def save_checkpoint(self, path, *, step: Optional[int] = None, meta: Optional[dict] = None) -> Path:
        """Atomic checkpoint save: temp file + fsync + os.replace."""
        if not _HAS_TORCH:
            raise RuntimeError("torch is required for T4Trainer.save_checkpoint")
        self._require_healthy()
        config = self.config
        if self._pending_micro_steps:
            raise RuntimeError("cannot save during an incomplete gradient accumulation window")
        path = Path(path)
        saved_step = validate_step(self.global_step if step is None else step, path)
        if meta is not None and (not isinstance(meta, dict) or ("step" in meta and (
            type(meta["step"]) is not int or meta["step"] != saved_step
        ))):
            raise ValueError(f"{path}: invalid checkpoint step metadata")
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": CHECKPOINT_SCHEMA,
            "step": saved_step,
            # Torch ZIP serialization stages each non-CPU storage itself.
            # Keep only detached live references here, rather than allocating
            # an entire second model in host memory before serializing.
            "model_state_dict": {k: v.detach() for k, v in self.model.state_dict().items()},
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scaler_state_dict": (
                self.scaler.state_dict() if self.scaler is not None else None
            ),
            "config": {
                "model_preset": config.model_preset,
                "stage": config.stage,
                "optimizer": config.optimizer,
                "optimizer_impl": type(self.optimizer).__name__,
                "lr": config.lr,
                "min_lr": config.min_lr,
                "update_settings": _update_settings(config),
            },
            "meta": meta or {},
        }
        if hasattr(self, "compute_precision"):
            payload["config"].update(device=self.device, compute_precision=self.compute_precision)
        rng_state = capture_rng_state(torch, self.device)
        if rng_state is not None:
            payload["rng_state_dict"] = rng_state
        actual_spec = getattr(self.model, "spec", None)
        if isinstance(actual_spec, ModelSpec) and actual_spec.name == config.model_preset:
            if config.model_spec is not None and model_spec_payload(actual_spec) != model_spec_payload(config.model_spec):
                raise ValueError("configured model_spec differs from actual model")
            payload["model_spec"] = model_spec_payload(actual_spec)
        parameter_names = optimizer_parameter_names(self.model, self.optimizer)
        if parameter_names is not None:
            payload["optimizer_param_names"] = parameter_names
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as tmp:
                torch.save(payload, tmp)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_name, path)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return path

    def load_checkpoint(self, path, *, weights_only: bool = True) -> dict:
        """Restore a full training checkpoint, validating before state mutation.

        A failed state application blocks training/saving until a fresh
        successful restore; duplicating a T4 model and optimizer for an in-memory
        rollback would not fit the device.
        """
        if not _HAS_TORCH:
            raise RuntimeError("torch is required for T4Trainer.load_checkpoint")
        if weights_only is not True:
            raise ValueError("training checkpoint restore requires weights_only=True")
        return self.restore_checkpoint(read_torch_artifact(path, torch))

    def restore_checkpoint(self, artifact: TorchArtifact) -> dict:
        """Apply the same source snapshot used by runner preflight; never reload it."""
        if not _HAS_TORCH:
            raise RuntimeError("torch is required for T4Trainer.restore_checkpoint")
        artifact.check()
        payload, path = artifact.payload, artifact.snapshot.path
        actual_spec = getattr(self.model, "spec", None)
        step = validate_training_payload(
            payload, path, self.config, self.model.state_dict(), self.optimizer,
            parameter_names=optimizer_parameter_names(self.model, self.optimizer),
            expected_model_spec=actual_spec if isinstance(actual_spec, ModelSpec) else None,
        )
        checkpoint_tokenizer_hash(payload)
        # Inkcat decoder weights are all real floating tensors; check the
        # actual destination dtype before any live state mutation. Generic
        # external models may also have integer buffers of their own.
        if isinstance(actual_spec, ModelSpec):
            validate_weight_tensors(payload["model_state_dict"], torch, target_state=self.model.state_dict())
        if isinstance(self.optimizer, MemoryEfficientAdafactor):
            self.optimizer.validate_state_dict(payload["optimizer_state_dict"])
        settings_basis, settings_changes = resume_setting_changes(payload["config"], self.config)
        rng_state = payload.get("rng_state_dict")
        if "rng_state_dict" in payload:
            rng_basis = validate_rng_state(rng_state, torch, self.device, saved_device=payload["config"].get("device"))
            if rng_basis in ("partial_rng_cross_device", "restored_cuda_index_changed", "restored_rng_runtime_version_changed"):
                warnings.warn(f"checkpoint RNG continuity is limited by runtime/device change: {rng_basis}",
                              RuntimeWarning, stacklevel=2)
        else:
            rng_basis = "legacy_rng_unavailable"
            if hasattr(torch, "get_rng_state"):
                warnings.warn("legacy checkpoint has no RNG state; stochastic continuation is not verified",
                              RuntimeWarning, stacklevel=2)
        saved_precision = payload["config"].get("compute_precision")
        current_precision = getattr(self, "compute_precision", None)
        if saved_precision is not None and saved_precision not in ("fp16", "fp32"):
            raise ValueError("checkpoint compute_precision is invalid")
        precision_changed = saved_precision is not None and current_precision is not None and saved_precision != current_precision
        if precision_changed:
            warnings.warn(f"resuming with compute precision {current_precision} instead of {saved_precision}",
                          RuntimeWarning, stacklevel=2)
        # From this point a loader may have partially mutated state even if it
        # raises. Leave the trainer blocked unless every component restores.
        artifact.check()
        self._checkpoint_restore_failed = True
        self.model.load_state_dict(payload["model_state_dict"], strict=True)
        self.optimizer.load_state_dict(optimizer_state_for_device(
            payload["optimizer_state_dict"], self.optimizer, torch,
            dispatch_groups=getattr(self, "_optimizer_dispatch_groups", None),
        ))
        if artifact.mapped:
            detach_mapped_optimizer_storage(self.optimizer, payload["optimizer_state_dict"], torch)
        if self.scaler is not None:
            # A failure between unscale_/step/update may leave private scaler
            # per-optimizer stages unusable. Recreate the public torch scaler
            # before applying the saved state (or fresh defaults for CPU v1).
            if getattr(self, "is_cuda", False):
                self.scaler = self._new_grad_scaler("cuda")
            elif hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler") and isinstance(self.scaler, torch.amp.GradScaler):
                self.scaler = self._new_grad_scaler("cpu")
            if payload.get("scaler_state_dict") and not precision_changed:
                self.scaler.load_state_dict(payload["scaler_state_dict"])
        # A replacement detected after any application leaves the trainer
        # blocked, exactly like a partially failed optimizer restore.
        artifact.check()
        self._zero_grad()
        restore_rng_state(rng_state, torch, self.device)
        self.global_step = step
        self._micro_step = 0
        self._pending_micro_steps = 0
        self._window_rng_state = None
        self._loss_normalizer = 1
        self._accumulation_shape = None
        self._update_attempts = 0
        self._skipped_updates = 0
        self._running_tokens = 0
        self._running_loss_sum = 0.0
        self._step_loss_sum = 0.0
        self._step_tokens = 0
        self._start_time = time.perf_counter()
        self._checkpoint_restore_failed = False
        self._training_step_failed = False
        return {
            "step": self.global_step,
            "missing_keys": [],
            "unexpected_keys": [],
            "meta": payload.get("meta", {}),
            "checkpoint_read_basis": "private_mmap" if artifact.mapped else "eager_cpu",
            "rng_resume_basis": rng_basis,
            "resume_settings_basis": settings_basis,
            "resume_settings_changes": settings_changes,
        }
