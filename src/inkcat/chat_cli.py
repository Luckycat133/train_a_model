"""Interactive local Classical Chinese Chat CLI for Inkcat 0.2 (optional torch).

Splits into two layers:

* Pure-stdlib layer -- imports and runs with **zero** third-party dependencies
  on Python 3.9–3.12 even when ``torch`` is not installed (guarded via
  top-level ``try: import torch``): :class:`ChatSession`,
  :func:`run_chat_repl`, :func:`add_chat_arguments`, :func:`build_parser`.

* Torch-backed layer -- requires ``torch`` at runtime (checked via
  ``_require_torch()``) when constructing or running
  :class:`ClassicalChatEngine` (or :func:`run_chat` / :func:`main`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional, TextIO

try:
    import torch  # type: ignore[import-not-found]
    _HAS_TORCH = True
except Exception:  # torch not installed
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

from .chat_template import Message, render_conversation
from .checkpoints import validate_model_state
from .config import MODEL_PRESETS, ModelSpec
from .device_runtime import (
    autocast_context,
    is_mps_device,
    resolve_compute_precision,
    resolve_device,
    runtime_metadata,
)
from .evaluation import (
    compute_generation_metrics,
    generation_token_metrics,
    validate_generation_options,
)
from .randomness import (
    SAMPLING_SEED_BASIS,
    derive_seed,
    make_generator,
    seeded_rng_scope,
    validate_seed,
)
from .training_data import tokenizer_data_report
from .weight_artifacts import (
    load_weight_artifact,
    validate_weight_tensors,
    verify_tokenizer_hash,
)

DEFAULT_CHAT_MAX_NEW_TOKENS = 128
DEFAULT_CHAT_TEMPERATURE = 0.7
DEFAULT_CHAT_TOP_K = 40
DEFAULT_CHAT_TOP_P = 0.9
DEFAULT_CHAT_REPETITION_PENALTY = 1.15
DEFAULT_MAX_HISTORY_TURNS = 8


def _require_torch() -> None:
    if not _HAS_TORCH:
        raise RuntimeError(
            "torch is required for ClassicalChatEngine; install torch to run local chat inference"
        )


def _validate_max_history_turns(value: int) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("max_history_turns must be a non-negative integer")
    return value


def _validate_nonblank_text(value: str, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonblank string")
    return value


def _trim_messages_by_turns(messages: list[Message], max_turns: int) -> list[Message]:
    """Keep at most ``max_turns`` recent completed user/assistant exchanges.

    If ``messages`` ends with a pending ``user`` message, that pending message
    is always preserved and up to ``max_turns`` prior completed exchanges are
    retained before it.
    """
    if not messages:
        return []
    pending_user: list[Message] = []
    completed = list(messages)
    if completed[-1].role == "user":
        pending_user = [completed.pop()]
    if max_turns == 0:
        return pending_user

    # Group completed history into turns starting at each user message so
    # trimming never splits a user prompt from its assistant reply.
    turn_starts = [idx for idx, msg in enumerate(completed) if msg.role == "user"]
    if not turn_starts:
        return pending_user
    if len(turn_starts) > max_turns:
        completed = completed[turn_starts[-max_turns]:]
    return completed + pending_user


def _drop_oldest_turn(messages: list[Message]) -> list[Message]:
    """Drop the oldest turn from the front of ``messages``, keeping the final message."""
    if len(messages) <= 1:
        return list(messages)
    # Find the second user message (or the last message if none).
    for idx in range(1, len(messages)):
        if messages[idx].role == "user":
            return messages[idx:]
    return messages[-1:]


# ---------------------------------------------------------------------------
# Pure-stdlib layer
# ---------------------------------------------------------------------------

class ChatSession:
    """Pure-stdlib multi-turn chat state manager with sliding context window."""

    def __init__(
        self,
        *,
        max_history_turns: int = DEFAULT_MAX_HISTORY_TURNS,
        max_context_tokens: Optional[int] = None,
    ) -> None:
        self._max_history_turns = _validate_max_history_turns(max_history_turns)
        if max_context_tokens is not None and (type(max_context_tokens) is not int or max_context_tokens <= 0):
            raise ValueError("max_context_tokens must be a positive integer")
        self._max_context_tokens = max_context_tokens
        self._messages: list[Message] = []

    @property
    def max_history_turns(self) -> int:
        return self._max_history_turns

    @property
    def max_context_tokens(self) -> Optional[int]:
        return self._max_context_tokens

    @property
    def messages(self) -> list[Message]:
        return list(self._messages)

    @property
    def num_turns(self) -> int:
        """Number of completed (user, assistant) turns currently retained."""
        completed = self._messages[:-1] if self._messages and self._messages[-1].role == "user" else self._messages
        return sum(1 for msg in completed if msg.role == "assistant")

    def reset(self) -> None:
        """Clear all conversation history."""
        self._messages.clear()

    def add_user_message(self, content: str) -> Message:
        """Append a user message, trimming prior history to ``max_history_turns``."""
        _validate_nonblank_text(content, "user message")
        if self._messages and self._messages[-1].role == "user":
            raise ValueError("cannot append two consecutive user messages without an assistant reply")
        message = Message(role="user", content=content)
        self._messages.append(message)
        self._messages = _trim_messages_by_turns(self._messages, self._max_history_turns)
        return message

    def add_assistant_message(self, content: str) -> Message:
        """Append an assistant reply to complete the current turn and trim history."""
        if not isinstance(content, str):
            raise ValueError("assistant message must be a string")
        if not self._messages or self._messages[-1].role != "user":
            raise ValueError("assistant message must follow a user message")
        message = Message(role="assistant", content=content)
        self._messages.append(message)
        self._messages = _trim_messages_by_turns(self._messages, self._max_history_turns)
        return message

    def record_turn(self, user_text: str, assistant_text: str) -> None:
        """Record one completed (user, assistant) exchange and apply turn trimming."""
        _validate_nonblank_text(user_text, "user_text")
        if not isinstance(assistant_text, str):
            raise ValueError("assistant_text must be a string")
        if self._messages and self._messages[-1].role == "user":
            self._messages.pop()
        self._messages.append(Message(role="user", content=user_text))
        self._messages.append(Message(role="assistant", content=assistant_text))
        self._messages = _trim_messages_by_turns(self._messages, self._max_history_turns)

    def _candidate_messages(self, user_text: Optional[str]) -> list[Message]:
        if user_text is not None:
            _validate_nonblank_text(user_text, "user_text")
            base = self._messages[:-1] if self._messages and self._messages[-1].role == "user" else self._messages
            return _trim_messages_by_turns(list(base) + [Message(role="user", content=user_text)], self._max_history_turns)
        return _trim_messages_by_turns(self._messages, self._max_history_turns)

    def prepare_prompt(
        self,
        user_text: Optional[str],
        tokenizer: Any,
        *,
        max_prompt_tokens: Optional[int] = None,
    ) -> tuple[list[Message], str, list[int], int]:
        """Render and tokenize a prompt, dropping oldest history turns to fit budget.

        Returns ``(kept_messages, rendered_prompt, prompt_ids, trimmed_history_turns)``.
        """
        budget = max_prompt_tokens if max_prompt_tokens is not None else self._max_context_tokens
        if budget is not None and (type(budget) is not int or budget <= 0):
            raise ValueError("max_prompt_tokens must be a positive integer")
        candidate = self._candidate_messages(user_text)
        trimmed_turns = 0
        while True:
            rendered = render_conversation(
                candidate,
                enable_thinking=False,
                add_generation_prompt=True,
            )
            prompt_ids = tokenizer.encode(rendered)
            if budget is None or len(prompt_ids) <= budget:
                return candidate, rendered, prompt_ids, trimmed_turns
            if len(candidate) <= 1:
                raise ValueError(
                    f"prompt ({len(prompt_ids)} tokens) exceeds available context budget ({budget} tokens)"
                )
            candidate = _drop_oldest_turn(candidate)
            trimmed_turns += 1

    def build_prompt(
        self,
        user_text: Optional[str] = None,
        *,
        tokenizer: Any = None,
        max_prompt_tokens: Optional[int] = None,
    ) -> str:
        """Render the current conversation (plus optional ``user_text``) into a prompt."""
        if tokenizer is not None:
            _, rendered, _, _ = self.prepare_prompt(
                user_text, tokenizer, max_prompt_tokens=max_prompt_tokens
            )
            return rendered
        candidate = self._candidate_messages(user_text)
        return render_conversation(
            candidate,
            enable_thinking=False,
            add_generation_prompt=True,
        )

    def format_history(self) -> str:
        """Render retained multi-turn history for human-readable ``/history`` output."""
        if not self._messages:
            return "(对话历史为空)"
        lines: list[str] = []
        turn_idx = 0
        for msg in self._messages:
            if msg.role == "user":
                turn_idx += 1
                lines.append(f"[{turn_idx}] 你: {msg.content}")
            elif msg.role == "assistant":
                lines.append(f"[{turn_idx}] 灵猫: {msg.content}")
            else:
                lines.append(f"[{turn_idx}] {msg.role}: {msg.content}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Lazy-torch layer
# ---------------------------------------------------------------------------

def _generated_suffix(out, prompt_ids: list[int], budget: int) -> list[int]:
    all_ids = out[0].tolist()
    if all_ids[:len(prompt_ids)] != prompt_ids or len(all_ids) - len(prompt_ids) > budget:
        raise RuntimeError("generation output does not match the input prompt/token budget")
    return all_ids[len(prompt_ids):]


def _make_sampling_generator(torch_module, input_device, seed: int):
    try:
        return make_generator(torch_module, input_device, seed)
    except RuntimeError:
        if is_mps_device(input_device):
            mps = getattr(torch_module, "mps", None)
            if mps is not None and callable(getattr(mps, "manual_seed", None)):
                mps.manual_seed(seed)
            return None
        raise


class ClassicalChatEngine:
    """Lazy-torch Classical Chinese chat engine supporting FP16 and full checkpoints."""

    def __init__(
        self,
        *,
        checkpoint: Path | str,
        tokenizer_path: Path | str,
        preset: str = "inkcat-0.2-t4-500m",
        spec: Optional[ModelSpec] = None,
        device: str = "auto",
        precision: Optional[str] = None,
        max_history_turns: int = DEFAULT_MAX_HISTORY_TURNS,
        seed: Optional[int] = None,
    ) -> None:
        _validate_max_history_turns(max_history_turns)
        if seed is not None:
            seed = validate_seed(seed)
        if spec is None:
            if preset not in MODEL_PRESETS:
                raise KeyError(f"unknown model preset: {preset!r}")
            spec = MODEL_PRESETS[preset]
        elif not isinstance(spec, ModelSpec):
            raise TypeError("spec must be a ModelSpec instance")

        # Pure-stdlib tokenizer validation before requiring torch or loading weights.
        from .colab_runner import UnicodeCharTokenizer

        tokenizer = UnicodeCharTokenizer.from_file(tokenizer_path, target_vocab_size=spec.vocab_size)
        tokenizer_hash = tokenizer_data_report(tokenizer)["tokenizer_sha256"]

        _require_torch()
        from .model import InkcatForCausalLM

        resolved_device = resolve_device(device, torch, allow_mps=True)
        resolved_precision = resolve_compute_precision(precision, resolved_device)
        execution_info = runtime_metadata(torch, resolved_device, resolved_precision)
        use_amp = resolved_precision == "fp16"

        artifact = load_weight_artifact(checkpoint, spec, torch)
        validate_weight_tensors(artifact.state, torch)
        tokenizer_verified = verify_tokenizer_hash(artifact.tokenizer_sha256, tokenizer_hash)

        model = InkcatForCausalLM(spec).to(resolved_device)
        validate_model_state(artifact.state, model.state_dict())
        model.load_state_dict(artifact.state, strict=True)
        artifact.check()
        artifact.state = {}  # release mapped source tensors after load_state_dict copy
        model.eval()

        self.checkpoint = str(checkpoint)
        self.spec = spec
        self.preset = spec.name
        self.tokenizer = tokenizer
        self.tokenizer_sha256 = tokenizer_hash
        self.checkpoint_tokenizer_sha256 = artifact.tokenizer_sha256
        self.tokenizer_verified = tokenizer_verified
        self.checkpoint_step = artifact.step
        self.checkpoint_format = artifact.source_format
        self.checkpoint_identity_basis = artifact.identity_basis
        self.checkpoint_origin_identity_basis = artifact.origin_identity_basis
        self.checkpoint_origin_format = artifact.origin_format
        self.device = resolved_device
        self.precision = resolved_precision
        self.use_amp = use_amp
        self.execution_info = execution_info
        self.seed = seed
        self.model = model
        self.session = ChatSession(
            max_history_turns=max_history_turns,
            max_context_tokens=spec.max_position_embeddings,
        )
        self._turn_counter = 0

    def reset(self) -> None:
        """Reset the default conversation session and sampling turn counter."""
        self.session.reset()
        self._turn_counter = 0

    def reply(
        self,
        user_text: str,
        *,
        session: Optional[ChatSession] = None,
        max_new_tokens: int = DEFAULT_CHAT_MAX_NEW_TOKENS,
        temperature: float = DEFAULT_CHAT_TEMPERATURE,
        top_k: int = DEFAULT_CHAT_TOP_K,
        top_p: float = DEFAULT_CHAT_TOP_P,
        repetition_penalty: float = DEFAULT_CHAT_REPETITION_PENALTY,
        seed: Optional[int] = None,
    ) -> dict[str, Any]:
        """Generate one assistant reply, update session history, and return metrics."""
        _validate_nonblank_text(user_text, "user_text")
        validate_generation_options(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )
        temperature = float(temperature)
        top_p = float(top_p)
        repetition_penalty = float(repetition_penalty)

        effective_seed = self.seed if seed is None else validate_seed(seed)
        active_session = self.session if session is None else session
        max_prompt_tokens = self.spec.max_position_embeddings - max_new_tokens
        if max_prompt_tokens <= 0:
            raise ValueError(
                f"max_new_tokens ({max_new_tokens}) leaves no context for prompt in model context limit "
                f"{self.spec.max_position_embeddings}"
            )

        _, _, prompt_ids, trimmed_history_turns = active_session.prepare_prompt(
            user_text, self.tokenizer, max_prompt_tokens=max_prompt_tokens
        )
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)

        t0 = time.perf_counter()
        sampling_seed_hex: Optional[str] = None
        with torch.no_grad(), autocast_context(torch, self.device, use_amp=self.use_amp):
            if effective_seed is not None:
                turn_seed = derive_seed(effective_seed, "chat-reply", self._turn_counter, prompt_ids)
                sampling_seed_hex = f"{turn_seed:016x}"
                with seeded_rng_scope(torch, self.device, turn_seed):
                    gen = _make_sampling_generator(torch, input_ids.device, turn_seed)
                    out = self.model.generate(
                        input_ids,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        repetition_penalty=repetition_penalty,
                        eos_token_id=self.tokenizer.eos_id,
                        use_amp=self.use_amp,
                        generator=gen,
                    )
            else:
                out = self.model.generate(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    eos_token_id=self.tokenizer.eos_id,
                    use_amp=self.use_amp,
                )
        elapsed_s = max(time.perf_counter() - t0, 1e-9)

        gen_ids = _generated_suffix(out, prompt_ids, max_new_tokens)
        token_metrics = generation_token_metrics(
            gen_ids,
            id_to_token=self.tokenizer.id_to_token,
            special_ids=self.tokenizer.special_ids,
            eos_id=self.tokenizer.eos_id,
            unk_id=self.tokenizer.unk_id,
        )
        response = self.tokenizer.decode(gen_ids, skip_special=True)
        text_metrics = compute_generation_metrics(response)

        active_session.record_turn(user_text, response)
        self._turn_counter += 1

        result: dict[str, Any] = {
            **self.execution_info,
            "preset": self.preset,
            "checkpoint": self.checkpoint,
            "checkpoint_step": self.checkpoint_step,
            "checkpoint_format": self.checkpoint_format,
            "checkpoint_identity_basis": self.checkpoint_identity_basis,
            "checkpoint_origin_identity_basis": self.checkpoint_origin_identity_basis,
            "checkpoint_origin_format": self.checkpoint_origin_format,
            "checkpoint_tokenizer_sha256": self.checkpoint_tokenizer_sha256,
            "tokenizer_sha256": self.tokenizer_sha256,
            "tokenizer_verified": self.tokenizer_verified,
            "prompt": user_text,
            "reply": response,
            "eos_stopped": token_metrics["eos_stopped"],
            "metrics": {
                **text_metrics,
                **token_metrics,
                "prompt_tokens": len(prompt_ids),
                "trimmed_history_turns": trimmed_history_turns,
                "history_turns": active_session.num_turns,
                "elapsed_seconds": round(elapsed_s, 6),
                "tokens_per_second": round(token_metrics["generated_tokens"] / elapsed_s, 4),
            },
            "generation": {
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
                "repetition_penalty": repetition_penalty,
                "seed": effective_seed,
                "sampling_seed_basis": SAMPLING_SEED_BASIS if effective_seed is not None else None,
                "sampling_seed_hex": sampling_seed_hex,
            },
            "quality_passed": False,
        }
        return result


# ---------------------------------------------------------------------------
# Interactive REPL & CLI helpers (pure stdlib)
# ---------------------------------------------------------------------------

def run_chat_repl(
    engine: Any,
    *,
    session: Optional[ChatSession] = None,
    max_new_tokens: int = DEFAULT_CHAT_MAX_NEW_TOKENS,
    temperature: float = DEFAULT_CHAT_TEMPERATURE,
    top_k: int = DEFAULT_CHAT_TOP_K,
    top_p: float = DEFAULT_CHAT_TOP_P,
    repetition_penalty: float = DEFAULT_CHAT_REPETITION_PENALTY,
    seed: Optional[int] = None,
    as_json: bool = False,
    input_fn: Optional[Callable[[str], str]] = None,
    output_stream: Optional[TextIO] = None,
    error_stream: Optional[TextIO] = None,
) -> int:
    """Run an interactive Classical Chinese chat REPL over ``engine``."""
    validate_generation_options(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
    )
    active_session = session if session is not None else getattr(engine, "session", None)
    if active_session is None:
        active_session = ChatSession()
    read_line = input_fn if input_fn is not None else input
    out = output_stream if output_stream is not None else sys.stdout
    err = error_stream if error_stream is not None else sys.stderr

    if not as_json:
        preset = getattr(engine, "preset", "unknown")
        device = getattr(engine, "device", "unknown")
        out.write(
            f"Inkcat 0.2 Classical Chinese Chat (preset={preset}, device={device}, "
            f"max_history_turns={active_session.max_history_turns})\n"
        )
        out.write("Commands: /reset, /history, /help, /quit (/exit)\n")
        out.flush()

    prompt_prefix = "" if as_json else "你> "
    while True:
        try:
            raw = read_line(prompt_prefix)
        except (EOFError, KeyboardInterrupt):
            if not as_json:
                out.write("\n")
                out.flush()
            return 0
        text = raw.strip()
        if not text:
            continue
        if text in ("/quit", "/exit"):
            return 0
        if text == "/reset":
            if active_session is getattr(engine, "session", None) and callable(getattr(engine, "reset", None)):
                engine.reset()
            else:
                active_session.reset()
            if as_json:
                out.write(json.dumps({"event": "reset", "history_turns": 0}, ensure_ascii=False, allow_nan=False) + "\n")
            else:
                out.write("已清空对话历史。\n")
            out.flush()
            continue
        if text == "/history":
            if as_json:
                payload = {
                    "event": "history",
                    "turns": active_session.num_turns,
                    "messages": [{"role": m.role, "content": m.content} for m in active_session.messages],
                }
                out.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
            else:
                out.write(active_session.format_history() + "\n")
            out.flush()
            continue
        if text == "/help":
            if as_json:
                payload = {"event": "help", "commands": ["/reset", "/history", "/help", "/quit", "/exit"]}
                out.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
            else:
                out.write("可用命令: /reset (清空历史), /history (查看历史), /help (帮助), /quit 或 /exit (退出)\n")
            out.flush()
            continue
        if text.startswith("/"):
            if as_json:
                out.write(json.dumps({"event": "error", "error": f"unknown command: {text}"}, ensure_ascii=False, allow_nan=False) + "\n")
                out.flush()
            else:
                err.write(f"未知命令: {text}（输入 /help 查看可用命令）\n")
                err.flush()
            continue

        try:
            result = engine.reply(
                text,
                session=active_session,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                seed=seed,
            )
        except ValueError as exc:
            if as_json:
                out.write(json.dumps({"event": "error", "error": str(exc)}, ensure_ascii=False, allow_nan=False) + "\n")
                out.flush()
            else:
                err.write(f"error: {exc}\n")
                err.flush()
            continue

        if as_json:
            out.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
        else:
            out.write(f"灵猫> {result['reply']}\n")
        out.flush()


def run_chat(
    *,
    checkpoint: Path | str,
    tokenizer_path: Path | str,
    preset: str = "inkcat-0.2-t4-500m",
    prompt: Optional[str] = None,
    max_new_tokens: int = DEFAULT_CHAT_MAX_NEW_TOKENS,
    temperature: float = DEFAULT_CHAT_TEMPERATURE,
    top_k: int = DEFAULT_CHAT_TOP_K,
    top_p: float = DEFAULT_CHAT_TOP_P,
    repetition_penalty: float = DEFAULT_CHAT_REPETITION_PENALTY,
    max_history_turns: int = DEFAULT_MAX_HISTORY_TURNS,
    seed: Optional[int] = None,
    device: str = "auto",
    precision: Optional[str] = None,
    as_json: bool = False,
    input_fn: Optional[Callable[[str], str]] = None,
    output_stream: Optional[TextIO] = None,
    error_stream: Optional[TextIO] = None,
) -> Optional[dict[str, Any]]:
    """Run single-prompt or interactive Classical Chinese chat."""
    _validate_max_history_turns(max_history_turns)
    validate_generation_options(
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
    )
    if prompt is not None:
        _validate_nonblank_text(prompt, "--prompt")
    if seed is not None:
        seed = validate_seed(seed)

    engine = ClassicalChatEngine(
        checkpoint=checkpoint,
        tokenizer_path=tokenizer_path,
        preset=preset,
        device=device,
        precision=precision,
        max_history_turns=max_history_turns,
        seed=seed,
    )
    out = output_stream if output_stream is not None else sys.stdout
    if prompt is not None:
        result = engine.reply(
            prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            seed=seed,
        )
        if as_json:
            out.write(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        else:
            out.write(f"{result['reply']}\n")
        out.flush()
        return result

    run_chat_repl(
        engine,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        seed=seed,
        as_json=as_json,
        input_fn=input_fn,
        output_stream=out,
        error_stream=error_stream,
    )
    return None


def add_chat_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach standard local chat CLI options to ``parser``."""
    parser.add_argument("--checkpoint", required=True, help="Path to FP16 weight artifact or full training checkpoint")
    parser.add_argument("--tokenizer-path", required=True, help="Path to unicode_character vocab JSON")
    parser.add_argument("--preset", default="inkcat-0.2-t4-500m", choices=sorted(MODEL_PRESETS))
    parser.add_argument("--prompt", default=None, help="Single-turn prompt (omit to start interactive REPL)")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_CHAT_MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=DEFAULT_CHAT_TEMPERATURE)
    parser.add_argument("--top-k", type=int, default=DEFAULT_CHAT_TOP_K)
    parser.add_argument("--top-p", type=float, default=DEFAULT_CHAT_TOP_P)
    parser.add_argument("--repetition-penalty", type=float, default=DEFAULT_CHAT_REPETITION_PENALTY)
    parser.add_argument("--max-history-turns", type=int, default=DEFAULT_MAX_HISTORY_TURNS)
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed for reproducible sampling")
    parser.add_argument("--device", default="auto", help="Execution device: auto, cpu, mps, cuda, or cuda:N")
    parser.add_argument("--precision", choices=("auto", "fp16", "fp32"), default="auto")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit structured JSON output")
    return parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m inkcat.chat_cli",
        description="Inkcat 0.2 interactive local Classical Chinese chat CLI",
    )
    return add_chat_arguments(parser)


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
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
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
