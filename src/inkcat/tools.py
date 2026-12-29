"""Strict JSON-schema tool specification, validation, and registry (pure stdlib)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from .chat_template import ToolCall


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolResult:
    ok: bool
    output: Any = None
    error: Optional[str] = None
    tool_call_id: Optional[str] = None


class ToolRegistry:
    """Registry of named tools with strict JSON-schema argument validation."""

    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}
        self._handlers: dict[str, Callable[..., Any]] = {}

    def register(self, spec: ToolSpec, handler: Callable[..., Any]) -> None:
        self._specs[spec.name] = spec
        self._handlers[spec.name] = handler

    def to_schema_list(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                },
            }
            for spec in self._specs.values()
        ]

    def get(self, name: str) -> Optional[ToolSpec]:
        return self._specs.get(name)

    # -- validation -----------------------------------------------------
    @staticmethod
    def _check_type(value: Any, type_name: str) -> None:
        if type_name == "string":
            if not isinstance(value, str):
                raise TypeError(f"expected string, got {type(value).__name__}")
        elif type_name == "integer":
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"expected integer, got {type(value).__name__}")
        elif type_name == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"expected number, got {type(value).__name__}")
        elif type_name == "boolean":
            if not isinstance(value, bool):
                raise TypeError(f"expected boolean, got {type(value).__name__}")
        elif type_name == "array":
            if not isinstance(value, list):
                raise TypeError(f"expected array, got {type(value).__name__}")
        elif type_name == "object":
            if not isinstance(value, dict):
                raise TypeError(f"expected object, got {type(value).__name__}")
        else:
            raise ValueError(f"unsupported JSON-schema type: {type_name!r}")

    @classmethod
    def validate_arguments(
        cls, parameters: dict[str, Any], arguments: dict[str, Any]
    ) -> None:
        if not isinstance(arguments, dict):
            raise TypeError("arguments must be a JSON object")

        required = parameters.get("required", [])
        if not isinstance(required, list):
            raise ValueError("'required' must be a list")
        for key in required:
            if key not in arguments:
                raise ValueError(f"missing required argument: {key}")

        properties = parameters.get("properties", {})
        for key, value in arguments.items():
            if key not in properties:
                continue  # undeclared keys are tolerated
            schema = properties[key]
            if not isinstance(schema, dict):
                continue
            type_name = schema.get("type")
            if type_name is not None:
                cls._check_type(value, type_name)
            if "enum" in schema and value not in schema["enum"]:
                raise ValueError(
                    f"argument {key!r} value {value!r} not in enum {schema['enum']}"
                )
            if type_name == "object" and isinstance(value, dict):
                nested = schema.get("properties", {})
                nested_required = schema.get("required", [])
                for k in nested_required:
                    if k not in value:
                        raise ValueError(f"missing required property: {key}.{k}")
                for k, v in value.items():
                    if k in nested and isinstance(nested[k], dict):
                        nt = nested[k].get("type")
                        if nt is not None:
                            cls._check_type(v, nt)

    def execute(self, call: ToolCall) -> ToolResult:
        spec = self._specs.get(call.name)
        if spec is None:
            return ToolResult(ok=False, error=f"unknown tool: {call.name}")
        try:
            self.validate_arguments(spec.parameters, call.arguments)
            handler = self._handlers[call.name]
            output = handler(**call.arguments)
            return ToolResult(ok=True, output=output)
        except Exception as exc:  # noqa: BLE001 - convert to ToolResult
            return ToolResult(ok=False, error=str(exc))
