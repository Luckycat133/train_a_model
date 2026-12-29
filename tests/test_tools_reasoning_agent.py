"""Tests for inkcat.tools, inkcat.reasoning, and inkcat.agent."""
from __future__ import annotations

from inkcat.agent import AgentConfig, AgentLoop, AgentTrajectory
from inkcat.chat_template import ToolCall
from inkcat.reasoning import (
    ExactMatchVerifier,
    FormatVerifier,
    NumericToleranceVerifier,
    ReasoningTrace,
    ToolCallVerifier,
    VerificationResult,
    extract_reasoning_trace,
)
from inkcat.tools import ToolResult, ToolRegistry, ToolSpec


def _add_handler(a: int, b: int) -> int:
    return a + b


def _fail_handler(boom: str) -> None:
    raise ValueError(boom)


def make_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="add",
            description="add two integers",
            parameters={
                "type": "object",
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "integer"},
                },
                "required": ["a", "b"],
            },
        ),
        _add_handler,
    )
    registry.register(
        ToolSpec(
            name="fail",
            description="always fails",
            parameters={
                "type": "object",
                "properties": {"boom": {"type": "string"}},
                "required": ["boom"],
            },
        ),
        _fail_handler,
    )
    return registry


def test_tool_schema_list() -> None:
    registry = make_registry()
    schemas = registry.to_schema_list()
    assert len(schemas) == 2
    assert schemas[0] == {
        "type": "function",
        "function": {
            "name": "add",
            "description": "add two integers",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "integer"},
                },
                "required": ["a", "b"],
            },
        },
    }


def test_tool_execute_success() -> None:
    registry = make_registry()
    result = registry.execute(ToolCall(name="add", arguments={"a": 2, "b": 3}))
    assert isinstance(result, ToolResult)
    assert result.ok is True
    assert result.output == 5
    assert result.error is None


def test_tool_execute_unknown_tool() -> None:
    registry = make_registry()
    result = registry.execute(ToolCall(name="nope", arguments={}))
    assert result.ok is False
    assert "unknown tool" in result.error


def test_tool_execute_handler_exception() -> None:
    registry = make_registry()
    result = registry.execute(ToolCall(name="fail", arguments={"boom": "kaboom"}))
    assert result.ok is False
    assert result.error == "kaboom"


def test_tool_validation_required() -> None:
    registry = make_registry()
    result = registry.execute(ToolCall(name="add", arguments={"a": 1}))
    assert result.ok is False
    assert "missing required argument" in result.error


def test_tool_validation_strict_types() -> None:
    registry = make_registry()
    # bool rejected where integer expected
    result = registry.execute(ToolCall(name="add", arguments={"a": True, "b": 2}))
    assert result.ok is False
    assert "integer" in result.error
    result = registry.execute(ToolCall(name="add", arguments={"a": 2, "b": 2.5}))
    assert result.ok is False
    assert "integer" in result.error


def test_tool_validation_enum() -> None:
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="pick",
            description="pick one",
            parameters={
                "type": "object",
                "properties": {
                    "choice": {"type": "string", "enum": ["x", "y"]}
                },
                "required": ["choice"],
            },
        ),
        lambda choice: choice,
    )
    assert registry.execute(ToolCall(name="pick", arguments={"choice": "x"})).ok is True
    result = registry.execute(ToolCall(name="pick", arguments={"choice": "z"}))
    assert result.ok is False
    assert "enum" in result.error


def test_extract_reasoning_trace() -> None:
    trace = extract_reasoning_trace(
        "<|think|>reason here<|/think|>final answer"
    )
    assert isinstance(trace, ReasoningTrace)
    assert trace.thinking == "reason here"
    assert trace.content == "final answer"


def test_extract_reasoning_trace_tools_and_errors() -> None:
    trace = extract_reasoning_trace(
        f"{ToolCall.__module__} "
        f"<|tool_call|>{{bad json<|/tool_call|>"
    )
    assert len(trace.parse_errors) == 1
    assert "<|tool_call|>" not in trace.content


def test_verification_result_dataclass() -> None:
    res = VerificationResult(score=1.0, passed=True, details={"a": 1})
    assert res.score == 1.0
    assert res.passed is True


def test_format_verifier() -> None:
    v = FormatVerifier(require_thinking=True)
    assert v.verify("<|think|>x<|/think|>").passed is True
    assert v.verify("no tags").passed is False
    v2 = FormatVerifier(require_thinking=False)
    assert v2.verify("no tags").passed is True


def test_exact_match_verifier() -> None:
    v = ExactMatchVerifier()
    assert v.verify("hello", "hello").passed is True
    assert v.verify("Hello ", "hello").passed is True  # normalized
    assert v.verify("hello", "world").passed is False


def test_numeric_tolerance_verifier() -> None:
    v = NumericToleranceVerifier(tolerance=0.01)
    assert v.verify("value is 41.999", 42.0).passed is True
    assert v.verify("value is 42.5", 42.0).passed is False
    assert v.verify("no numbers", 42.0).passed is False


def test_tool_call_verifier() -> None:
    v = ToolCallVerifier(required_names=["calc"])
    good = "<|tool_call|>{\"name\": \"calc\"}<|/tool_call|>"
    assert v.verify(good).passed is True
    bad = "<|tool_call|>{not json}<|/tool_call|>"
    res = v.verify(bad)
    assert res.passed is False
    assert len(res.details["errors"]) == 1
    missing = v.verify("<|tool_call|>{\"name\": \"other\"}<|/tool_call|>")
    assert missing.passed is False
    assert "calc" in missing.details["missing_required"]


def test_agent_trajectory_to_jsonl_record() -> None:
    trajectory = AgentTrajectory(final_answer="final")
    record = trajectory.to_jsonl_record()
    assert record["schema_version"] == "inkcat-agent-trajectory-v2"
    assert record["steps"] == []
    assert record["final_answer"] == "final"


def test_agent_loop_single_turn_final() -> None:
    registry = make_registry()

    def model_fn(prompt: str) -> str:
        return "<|think|>thinking<|/think|>no tools needed"

    loop = AgentLoop(model_fn, registry, AgentConfig(max_steps=6))
    trajectory = loop.run("hello")
    assert len(trajectory.steps) == 1
    assert trajectory.steps[0].thinking == "thinking"
    assert trajectory.final_answer == "no tools needed"
    record = trajectory.to_jsonl_record()
    assert record["steps"][0]["step_idx"] == 0


def test_agent_loop_tool_turns() -> None:
    registry = make_registry()
    calls = []

    def model_fn(prompt: str) -> str:
        calls.append(1)
        if len(calls) == 1:
            return (
                "<|think|>need add<|/think|>"
                "<|tool_call|>{\"name\": \"add\", \"arguments\": {\"a\": 1, \"b\": 2}}<|/tool_call|>"
            )
        return "<|think|>got result<|/think|>3"

    loop = AgentLoop(model_fn, registry, AgentConfig(max_steps=6))
    trajectory = loop.run("compute 1+2")
    assert len(trajectory.steps) == 2
    assert trajectory.steps[0].tool_calls[0].name == "add"
    assert trajectory.steps[0].tool_results[0].ok is True
    assert trajectory.steps[0].tool_results[0].output == 3
    assert trajectory.final_answer == "3"


def test_agent_loop_enforces_max_steps() -> None:
    registry = make_registry()

    def model_fn(prompt: str) -> str:
        return "<|tool_call|>{\"name\": \"add\", \"arguments\": {\"a\": 1, \"b\": 1}}<|/tool_call|>"

    loop = AgentLoop(model_fn, registry, AgentConfig(max_steps=2))
    trajectory = loop.run("keep calling")
    assert len(trajectory.steps) <= 2
