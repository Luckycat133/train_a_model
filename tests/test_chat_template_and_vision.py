"""Tests for inkcat.chat_template and inkcat.vision."""
from __future__ import annotations

from inkcat.chat_template import (
    SPECIAL_TOKENS,
    ImageRef,
    Message,
    ParsedTurn,
    ToolCall,
    parse_assistant_turn,
    render_conversation,
)
from inkcat.vision import (
    TilePlan,
    VisionEncoderSpec,
    plan_image_tiles,
)


REQUIRED_TOKENS = {
    "<|bos|>",
    "<|eos|>",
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
}


def test_special_tokens() -> None:
    assert set(SPECIAL_TOKENS.values()) == REQUIRED_TOKENS
    assert SPECIAL_TOKENS["think"] == "<|think|>"
    assert SPECIAL_TOKENS["tool_call_end"] == "<|/tool_call|>"


def test_dataclasses_defaults() -> None:
    image = ImageRef(image_id="img-1")
    assert image.image_id == "img-1"
    assert image.path is None
    assert image.mime_type == "image/jpeg"

    call = ToolCall(name="calc", arguments={"a": 1})
    assert call.name == "calc"
    assert call.arguments == {"a": 1}

    message = Message(role="user", content="hello")
    assert message.role == "user"
    assert message.content == "hello"
    assert message.images == []
    assert message.tool_calls == []
    assert message.tool_call_id is None

    turn = ParsedTurn(thinking="", content="")
    assert turn.parse_errors == []


def test_render_conversation_structure() -> None:
    messages = [
        Message(role="user", content="你好"),
        Message(role="assistant", content="<|think|>thinking<|/think|>世界!"),
    ]
    rendered = render_conversation(messages)
    assert SPECIAL_TOKENS["bos"] in rendered
    assert SPECIAL_TOKENS["eos"] in rendered
    assert "你好" in rendered
    assert "世界!" in rendered

    rendered_gp = render_conversation(messages, add_generation_prompt=True)
    assert rendered_gp.endswith(SPECIAL_TOKENS["assistant"] + SPECIAL_TOKENS["think"])

    rendered_tools = render_conversation(
        messages,
        tools=[{"type": "function", "function": {"name": "calc"}}],
        enable_thinking=True,
    )
    assert "calc" in rendered_tools


def test_render_conversation_tool_calls() -> None:
    messages = [
        Message(
            role="assistant",
            content="",
            tool_calls=[ToolCall(name="calc", arguments={"expression": "1+1"})],
        )
    ]
    rendered = render_conversation(messages)
    assert SPECIAL_TOKENS["tool_call"] in rendered
    assert SPECIAL_TOKENS["tool_call_end"] in rendered
    assert "calc" in rendered
    assert "1+1" in rendered


def test_parse_assistant_turn_thinking_and_content() -> None:
    text = "<|think|>step by step<|/think|>The answer is 42."
    turn = parse_assistant_turn(text)
    assert turn.thinking == "step by step"
    assert turn.content == "The answer is 42."
    assert turn.tool_calls == []
    assert turn.parse_errors == []


def test_parse_assistant_turn_tool_calls() -> None:
    text = (
        "<|think|>computing<|/think|>"
        f'{SPECIAL_TOKENS["tool_call"]}{{"name": "calc", "arguments": {{"expression": "2*3"}}}}'
        f"{SPECIAL_TOKENS['tool_call_end']}"
        "done"
    )
    turn = parse_assistant_turn(text)
    assert turn.thinking == "computing"
    assert "done" in turn.content
    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0].name == "calc"
    assert turn.tool_calls[0].arguments == {"expression": "2*3"}
    assert turn.parse_errors == []


def test_parse_assistant_turn_malformed_json_does_not_crash() -> None:
    text = f"{SPECIAL_TOKENS['tool_call']}{{not json}}{SPECIAL_TOKENS['tool_call_end']}"
    turn = parse_assistant_turn(text)
    assert turn.tool_calls == []
    assert len(turn.parse_errors) == 1
    assert "malformed" in turn.parse_errors[0]


def test_vision_encoder_spec_defaults() -> None:
    spec = VisionEncoderSpec()
    assert spec.image_size == 448
    assert spec.patch_size == 14
    assert spec.spatial_merge == 2
    assert spec.max_tiles == 6
    assert spec.include_thumbnail is True
    assert spec.hidden_size == 1152


def test_plan_image_tiles_deterministic() -> None:
    spec = VisionEncoderSpec()
    p1 = plan_image_tiles(1024, 768, spec)
    p2 = plan_image_tiles(1024, 768, spec)
    assert p1 == p2
    assert isinstance(p1, TilePlan)
    assert p1.grid_w >= 1
    assert p1.grid_h >= 1
    assert p1.grid_w * p1.grid_h <= spec.max_tiles
    expected_num_tiles = p1.grid_w * p1.grid_h + (1 if spec.include_thumbnail else 0)
    assert p1.num_tiles == expected_num_tiles
    tokens_per_tile = (448 // 14 // 2) ** 2
    assert p1.tokens_per_tile == tokens_per_tile
    assert p1.total_image_tokens == p1.num_tiles * tokens_per_tile
    assert p1.aspect_distortion >= 0.0


def test_plan_image_tiles_aspect_aware() -> None:
    wide = plan_image_tiles(2048, 512, VisionEncoderSpec(max_tiles=6))
    tall = plan_image_tiles(512, 2048, VisionEncoderSpec(max_tiles=6))
    assert wide.grid_w >= wide.grid_h
    assert tall.grid_h >= tall.grid_w


def test_plan_image_tiles_validation() -> None:
    for bad in (True, False):
        try:
            plan_image_tiles(bad, 100)  # type: ignore[arg-type]
        except TypeError:
            pass
        else:
            raise AssertionError(f"expected TypeError for width={bad}")
        try:
            plan_image_tiles(100, bad)  # type: ignore[arg-type]
        except TypeError:
            pass
        else:
            raise AssertionError(f"expected TypeError for height={bad}")
    for bad in (0, -1):
        try:
            plan_image_tiles(bad, 100)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for width={bad}")
        try:
            plan_image_tiles(100, bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for height={bad}")
