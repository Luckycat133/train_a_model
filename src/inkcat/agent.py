"""Deterministic agent loop over <|think|> + <|tool_call|> turns (pure stdlib)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .chat_template import Message, SPECIAL_TOKENS, parse_assistant_turn
from .tools import ToolCall, ToolRegistry, ToolResult


@dataclass
class AgentConfig:
    max_steps: int = 6
    enable_thinking: bool = True


@dataclass
class AgentStep:
    step_idx: int
    thinking: str
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_results: list[ToolResult] = field(default_factory=list)
    parse_errors: list[str] = field(default_factory=list)


@dataclass
class AgentTrajectory:
    steps: list[AgentStep] = field(default_factory=list)
    final_answer: str = ""

    def to_jsonl_record(self) -> dict[str, Any]:
        return {
            "schema_version": "inkcat-agent-trajectory-v2",
            "steps": [
                {
                    "step_idx": step.step_idx,
                    "thinking": step.thinking,
                    "content": step.content,
                    "tool_calls": [
                        {"name": c.name, "arguments": c.arguments} for c in step.tool_calls
                    ],
                    "tool_results": [
                        {"ok": r.ok, "output": r.output, "error": r.error}
                        for r in step.tool_results
                    ],
                    "parse_errors": step.parse_errors,
                }
                for step in self.steps
            ],
            "final_answer": self.final_answer,
        }


class AgentLoop:
    """Executes think -> tool call -> tool response -> final answer loops."""

    def __init__(
        self,
        model_fn: Callable[[str], str],
        registry: ToolRegistry,
        config: Optional[AgentConfig] = None,
    ) -> None:
        self.model_fn = model_fn
        self.registry = registry
        self.config = config or AgentConfig()

    def run(self, user_message: str) -> AgentTrajectory:
        trajectory = AgentTrajectory()
        messages: list[Message] = [
            Message(role="user", content=user_message)
        ]
        step_idx = 0
        while step_idx < self.config.max_steps:
            prompt = _render_prompt(messages, self.registry, self.config.enable_thinking)
            raw = self.model_fn(prompt)
            turn = parse_assistant_turn(raw)
            step = AgentStep(
                step_idx=step_idx,
                thinking=turn.thinking,
                content=turn.content,
                tool_calls=turn.tool_calls,
                parse_errors=turn.parse_errors,
            )
            trajectory.steps.append(step)

            if not turn.tool_calls:
                trajectory.final_answer = turn.content or raw.strip()
                break

            tool_messages: list[str] = []
            for call in turn.tool_calls:
                result = self.registry.execute(call)
                step.tool_results.append(result)
                tool_messages.append(
                    f"{SPECIAL_TOKENS['tool_response']}"
                    + json.dumps(
                        {"name": call.name, "ok": result.ok, "output": result.output, "error": result.error},
                        ensure_ascii=False,
                    )
                    + f"{SPECIAL_TOKENS['tool_response_end']}"
                )
            messages.append(
                Message(
                    role="assistant",
                    content=turn.content,
                    tool_calls=turn.tool_calls,
                )
            )
            messages.append(Message(role="user", content="".join(tool_messages)))
            step_idx += 1

        if step_idx >= self.config.max_steps and not trajectory.final_answer:
            trajectory.final_answer = trajectory.steps[-1].content if trajectory.steps else ""
        return trajectory


def _render_prompt(
    messages: list[Message],
    registry: ToolRegistry,
    enable_thinking: bool,
) -> str:
    parts: list[str] = [SPECIAL_TOKENS["bos"]]
    if registry.to_schema_list():
        parts.append(
            "Available tools:\n" + json.dumps(registry.to_schema_list(), ensure_ascii=False)
        )
    for message in messages:
        parts.append(f"\n{SPECIAL_TOKENS[message.role]}{message.content}")
        if message.tool_calls:
            for call in message.tool_calls:
                parts.append(
                    f"{SPECIAL_TOKENS['tool_call']}"
                    + json.dumps({"name": call.name, "arguments": call.arguments}, ensure_ascii=False)
                    + f"{SPECIAL_TOKENS['tool_call_end']}"
                )
        parts.append(f"{SPECIAL_TOKENS['eos']}\n")
    parts.append(SPECIAL_TOKENS["assistant"])
    if enable_thinking:
        parts.append(SPECIAL_TOKENS["think"])
    return "".join(parts)
