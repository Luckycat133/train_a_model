"""Chat template, special tokens, and assistant-turn parsing (pure stdlib)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

SPECIAL_TOKENS: dict[str, str] = {
    "bos": "<|bos|>",
    "eos": "<|eos|>",
    "user": "<|user|>",
    "assistant": "<|assistant|>",
    "think": "<|think|>",
    "think_end": "<|/think|>",
    "image_start": "<|image_start|>",
    "image_pad": "<|image_pad|>",
    "image_end": "<|image_end|>",
    "tool_call": "<|tool_call|>",
    "tool_call_end": "<|/tool_call|>",
    "tool_response": "<|tool_response|>",
    "tool_response_end": "<|/tool_response|>",
}

_ROLE_TOKENS: dict[str, str] = {
    **SPECIAL_TOKENS,
    "system": "<|system|>",
}

# A literal, incomplete opening marker in content must never consume the
# following real template marker. Stop at any new opening angle bracket.
CONTROL_TOKEN_RE = re.compile(r"<\|[^<>]+\|>")

_THINK_RE = re.compile(r"<\|think\|>(.*?)<\|/think\|>", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<\|tool_call\|>(.*?)<\|/tool_call\|>", re.DOTALL)
_BLOCK_RE = re.compile(
    r"<\|think\|>.*?<\|/think\|>|<\|tool_call\|>.*?<\|/tool_call\|>", re.DOTALL
)


@dataclass
class ImageRef:
    image_id: str
    path: Optional[str] = None
    mime_type: str = "image/jpeg"
    tiles: Optional[Any] = None


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class Message:
    role: str
    content: str
    images: list[ImageRef] = field(default_factory=list)
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: Optional[str] = None


@dataclass
class ParsedTurn:
    thinking: str
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    parse_errors: list[str] = field(default_factory=list)


def _render_tools(tools: list[dict[str, Any]] | None) -> str:
    if not tools:
        return ""
    return (
        "You have access to the following tools, which you may invoke by emitting "
        f"{SPECIAL_TOKENS['tool_call']}...{SPECIAL_TOKENS['tool_call_end']} blocks:\n"
        + json.dumps(tools, ensure_ascii=False, indent=2)
        + "\n"
    )


def render_message_parts(message: Message, *, strict_sft: bool = False) -> tuple[str, str, str]:
    """Return the canonical header, body and EOS (no following separator).

    The 0.2 SFT path validates structured direct-API tool payloads before
    rendering; the general 0.3 template retains its existing serialization.
    """
    header = f"\n{_ROLE_TOKENS[message.role]}"
    body = [message.content]
    for call in message.tool_calls or ():
        try:
            if strict_sft and (
                not isinstance(call, ToolCall)
                or not isinstance(call.name, str)
                or not call.name.strip()
                or not isinstance(call.arguments, dict)
            ):
                raise ValueError("expected a nonblank name and JSON object arguments")
            payload = json.dumps(
                {"name": call.name, "arguments": call.arguments},
                ensure_ascii=False, allow_nan=not strict_sft,
            )
            if strict_sft:
                payload.encode("utf-8")
                if CONTROL_TOKEN_RE.search(payload):
                    raise ValueError("payload must not contain a control token")
        except (TypeError, ValueError, AttributeError) as exc:
            if not strict_sft:
                raise
            raise ValueError(f"invalid tool call: {exc}") from exc
        body.extend((SPECIAL_TOKENS["tool_call"], payload, SPECIAL_TOKENS["tool_call_end"]))
    return header, "".join(body), SPECIAL_TOKENS["eos"]


def render_conversation(
    messages: list[Message],
    *,
    tools: list[dict[str, Any]] | None = None,
    enable_thinking: bool = True,
    add_generation_prompt: bool = False,
) -> str:
    """Render a list of :class:`Message` into a single prompt string."""
    parts: list[str] = []
    if tools:
        parts.append(_render_tools(tools))
    parts.append(SPECIAL_TOKENS["bos"])
    for message in messages:
        parts.extend(render_message_parts(message))
        parts.append("\n")
    if add_generation_prompt:
        parts.append(f"\n{SPECIAL_TOKENS['assistant']}")
        if enable_thinking:
            parts.append(SPECIAL_TOKENS["think"])
    return "".join(parts)


def parse_assistant_turn(text: str) -> ParsedTurn:
    """Extract thinking, content, tool calls, and parse errors from a turn."""
    thinking_match = _THINK_RE.search(text)
    thinking = thinking_match.group(1).strip() if thinking_match else ""

    tool_calls: list[ToolCall] = []
    parse_errors: list[str] = []
    for block in _TOOL_CALL_RE.findall(text):
        block = block.strip()
        try:
            payload = json.loads(block)
            name = payload.get("name", "")
            arguments = payload.get("arguments", {})
            if not isinstance(arguments, dict):
                raise ValueError("arguments must be a JSON object")
            tool_calls.append(ToolCall(name=str(name), arguments=arguments))
        except (json.JSONDecodeError, ValueError) as exc:
            parse_errors.append(f"malformed <|tool_call|> block: {exc}")

    content = _BLOCK_RE.sub("", text).strip()
    return ParsedTurn(
        thinking=thinking,
        content=content,
        tool_calls=tool_calls,
        parse_errors=parse_errors,
    )
