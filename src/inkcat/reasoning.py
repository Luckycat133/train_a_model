"""Reasoning trace extraction and deterministic verifiers (pure stdlib)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from .chat_template import _THINK_RE, _TOOL_CALL_RE, _BLOCK_RE, ToolCall

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


@dataclass
class ReasoningTrace:
    thinking: str
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    parse_errors: list[str] = field(default_factory=list)
    score: float = 0.0


@dataclass
class VerificationResult:
    score: float
    passed: bool
    details: dict[str, Any] = field(default_factory=dict)


def extract_reasoning_trace(text: str) -> ReasoningTrace:
    """Extract a :class:`ReasoningTrace` from raw model text."""
    thinking_match = _THINK_RE.search(text)
    thinking = thinking_match.group(1).strip() if thinking_match else ""

    tool_calls: list[ToolCall] = []
    parse_errors: list[str] = []
    import json

    for block in _TOOL_CALL_RE.findall(text):
        block = block.strip()
        try:
            payload = json.loads(block)
            if not isinstance(payload, dict):
                raise ValueError("tool_call payload must be a JSON object")
            tool_calls.append(
                ToolCall(name=str(payload.get("name", "")), arguments=payload.get("arguments", {}) or {})
            )
        except (json.JSONDecodeError, ValueError) as exc:
            parse_errors.append(f"malformed <|tool_call|> block: {exc}")

    content = _BLOCK_RE.sub("", text).strip()
    return ReasoningTrace(
        thinking=thinking,
        content=content,
        tool_calls=tool_calls,
        parse_errors=parse_errors,
    )


class FormatVerifier:
    """Verifies that <|think|>...</|think|> tags are well formed."""

    def __init__(self, require_thinking: bool = True) -> None:
        self.require_thinking = require_thinking

    def verify(self, text: str) -> VerificationResult:
        has_open = "<|think|>" in text
        has_close = "<|/think|>" in text
        ok = (not self.require_thinking) or (has_open and has_close)
        score = 1.0 if ok else 0.0
        return VerificationResult(
            score=score,
            passed=score >= 1.0,
            details={
                "has_think_open": has_open,
                "has_think_close": has_close,
                "require_thinking": self.require_thinking,
            },
        )


class ExactMatchVerifier:
    """Verifies content equals an expected string after normalization."""

    def __init__(self, case_sensitive: bool = False, strip: bool = True) -> None:
        self.case_sensitive = case_sensitive
        self.strip = strip

    def _normalize(self, value: str) -> str:
        if self.strip:
            value = value.strip()
        if not self.case_sensitive:
            value = value.lower()
        return value

    def verify(self, text: str, expected: str) -> VerificationResult:
        actual = self._normalize(text)
        target = self._normalize(expected)
        score = 1.0 if actual == target else 0.0
        return VerificationResult(
            score=score,
            passed=score >= 1.0,
            details={"expected": expected, "actual": text},
        )


class NumericToleranceVerifier:
    """Verifies the first number in text is within tolerance of expected."""

    def __init__(self, tolerance: float = 1e-6) -> None:
        self.tolerance = tolerance

    def verify(self, text: str, expected: float) -> VerificationResult:
        match = _NUMBER_RE.search(text)
        if match is None:
            return VerificationResult(
                score=0.0,
                passed=False,
                details={"expected": expected, "actual": None, "error": "no number found"},
            )
        actual = float(match.group(0))
        passed = abs(actual - expected) <= self.tolerance
        score = 1.0 if passed else 0.0
        return VerificationResult(
            score=score,
            passed=passed,
            details={"expected": expected, "actual": actual, "tolerance": self.tolerance},
        )


class ToolCallVerifier:
    """Verifies that tool calls in text parse as valid JSON."""

    def __init__(self, required_names: Optional[list[str]] = None) -> None:
        self.required_names = required_names or []

    def verify(self, text: str) -> VerificationResult:
        import json

        blocks = _TOOL_CALL_RE.findall(text)
        parsed: list[dict[str, Any]] = []
        errors: list[str] = []
        for block in blocks:
            try:
                payload = json.loads(block)
                if not isinstance(payload, dict):
                    raise ValueError("payload must be a JSON object")
                parsed.append(payload)
            except (json.JSONDecodeError, ValueError) as exc:
                errors.append(str(exc))

        names = [str(p.get("name", "")) for p in parsed]
        missing = [n for n in self.required_names if n not in names]
        ok = not errors and not missing
        score = 1.0 if ok else 0.0
        return VerificationResult(
            score=score,
            passed=score >= 1.0,
            details={
                "tool_call_count": len(blocks),
                "parsed": parsed,
                "errors": errors,
                "missing_required": missing,
            },
        )
