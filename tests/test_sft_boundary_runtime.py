"""Real template/mask and model-visible multi-turn split contracts."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from inkcat import colab_runner as runner
from inkcat.chat_template import Message, ToolCall, render_conversation
from inkcat.config import MODEL_PRESETS
from inkcat.trainer_t4 import encode_chat_example
from inkcat.training_data import load_sft_partition, prepare_sft_partitions


def _tokenizer(tmp_path: Path):
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps({
        "type": "unicode_character",
        "vocab": ["<pad>", "<unk>", "<bos>", "<eos>", "\n", "春", "月", "秋", "水", "山", "<", "|", ">", "é"],
    }, ensure_ascii=False), encoding="utf-8")
    return runner.UnicodeCharTokenizer.from_file(path), path


def _row(*turns):
    return {"messages": [{"role": role, "content": content} for role, content in turns]}


def _write(path, *rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=True) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.mark.parametrize("all_turns", [False, True])
@pytest.mark.parametrize("role", ["user", "assistant"])
def test_literal_incomplete_marker_does_not_consume_structural_eos(tmp_path, all_turns, role):
    tok, _ = _tokenizer(tmp_path)
    user, reply = ("春<|", "月") if role == "user" else ("春", "月<|")
    messages = [Message("user", user), Message("assistant", reply)]
    expected_prefix = (
        tok.encode("<|bos|>\n<|user|>") + tok.encode(user)
        + tok.encode("<|eos|>\n\n<|assistant|>")
    )
    expected_reply = tok.encode(reply) + [tok.eos_id]
    feature = tok.encode_chat(messages, supervise_all_assistant_turns=all_turns)
    assert feature["input_ids"] == expected_prefix + expected_reply
    assert feature["labels"] == [-100] * len(expected_prefix) + expected_reply
    assert tok.encode(render_conversation(messages, enable_thinking=False).removesuffix("\n")) == feature["input_ids"]
    assert feature["num_trained_tokens"] == len(expected_reply)
    assert tok.encode(render_conversation(messages[:1], enable_thinking=False, add_generation_prompt=True)) == expected_prefix


@pytest.mark.parametrize("all_turns", [False, True])
def test_legacy_whitespace_tokenizer_keeps_structural_markers(all_turns):
    vocab = {"<|unk|>": 0, "<|bos|>": 1, "<|eos|>": 2, "<|user|>": 3,
             "<|assistant|>": 4, "春<|": 5, "月<|": 6}
    feature = encode_chat_example(
        [Message("user", "春<|"), Message("assistant", "月<|")], vocab,
        supervise_all_assistant_turns=all_turns,
    )
    assert feature["input_ids"] == [1, 3, 5, 2, 4, 6, 2]
    assert feature["labels"] == [-100] * 5 + [6, 2]


@pytest.mark.parametrize("all_turns", [False, True])
@pytest.mark.parametrize("call", [
    ToolCall("<|eos|>", {}),
    ToolCall("lookup", {"query": "春<|assistant|>月"}),
    ToolCall("lookup", {"value": float("nan")}),
    ToolCall("lookup", {"value": "\ud800"}),
])
def test_structured_tool_payload_cannot_inject_control_or_invalid_json(tmp_path, all_turns, call):
    tok, _ = _tokenizer(tmp_path)
    messages = [Message("user", "春"), Message("assistant", "月", tool_calls=[call])]
    with pytest.raises(ValueError, match="message 2.*tool call"):
        tok.encode_chat(messages, supervise_all_assistant_turns=all_turns)


@pytest.mark.parametrize("all_turns", [False, True])
def test_valid_direct_tool_call_and_legacy_tool_response_keep_exact_template(tmp_path, all_turns):
    tok, _ = _tokenizer(tmp_path)
    messages = [
        Message("system", "山"),
        Message("user", "春"),
        Message("assistant", "月", tool_calls=[ToolCall("lookup", {"q": "月<|"})]),
        Message("tool_response", "水"),
        Message("assistant", "秋"),
    ]
    feature = tok.encode_chat(messages, supervise_all_assistant_turns=all_turns)
    rendered = render_conversation(messages, enable_thinking=False).removesuffix("\n")
    assert feature["input_ids"] == tok.encode(rendered)
    assert feature["input_ids"].count(tok.eos_id) == len(messages)
    labels = [tid for tid in feature["labels"] if tid != -100]
    expected = tok.encode("秋") + [tok.eos_id]
    if all_turns:
        body = "月<|tool_call|>" + json.dumps({"name": "lookup", "arguments": {"q": "月<|"}}, ensure_ascii=False) + "<|/tool_call|>"
        expected = tok.encode(body) + [tok.eos_id] + expected
    assert labels == expected


@pytest.mark.parametrize("field,value", [
    ("images", [{"image_id": "not-a-text-feature"}]),
    ("tool_calls", [{"name": "lookup", "arguments": {"q": "春"}}]),
])
def test_text_jsonl_never_silently_drops_nonempty_structured_payload(tmp_path, field, value):
    tok, _ = _tokenizer(tmp_path)
    row = _row(("user", "春"), ("assistant", "月"))
    row["messages"][1][field] = value
    path = _write(tmp_path / "train.jsonl", _row(("user", "秋"), ("assistant", "水")), row)
    with pytest.raises(ValueError, match=rf"train.jsonl:2.*message 2.*{field}"):
        load_sft_partition(path, tok, 64)


def test_empty_legacy_attachment_lists_and_row_metadata_stay_compatible(tmp_path):
    tok, _ = _tokenizer(tmp_path)
    row = _row(("user", "春"), ("assistant", "月"))
    row["messages"][0].update(images=[], tool_calls=None)
    row["messages"][1].update(images=None, tool_calls=[], tool_call_id="metadata")
    row["task"] = "chat"
    path = _write(tmp_path / "train.jsonl", row)
    assert load_sft_partition(path, tok, 64).features == [
        tok.encode_chat([Message("user", "春"), Message("assistant", "月")], max_len=64)
    ]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("beyond_cap", [False, True])
def test_multiturn_split_rejects_exact_supervised_prefix_not_whole_row(
    tmp_path, monkeypatch, reverse, beyond_cap
):
    _, vocab_path = _tokenizer(tmp_path)
    short = _row(("user", "春"), ("assistant", "月"))
    long = _row(("user", "春"), ("assistant", "月"), ("user", "秋"), ("assistant", "水"))
    train_row, val_row = (short, long) if reverse else (long, short)
    train = _write(tmp_path / "train.jsonl", train_row)
    other = _row(("user", "山"), ("assistant", "秋"))
    val = _write(tmp_path / "val.jsonl", *([other] * 64 if beyond_cap else []), val_row)
    # Under legacy final-only masking, the matching earlier reply in the long
    # conversation is context, not a target, so this precise check allows it.
    tok = runner.UnicodeCharTokenizer.from_file(vocab_path)
    prepare_sft_partitions(train, val, tok, 64, supervise_all_turns=False)
    monkeypatch.setattr(runner, "_require_torch", lambda: pytest.fail("reached model allocation"))
    with pytest.raises(ValueError, match=rf"val.jsonl:{65 if beyond_cap else 1}.*supervised.*overlap.*train.jsonl:1"):
        runner.run_sft(
            MODEL_PRESETS["inkcat-0.2-t4-500m"], optimizer="adamw",
            train_jsonl=train, val_jsonl=val, tokenizer_path=vocab_path, init_checkpoint=None,
            checkpoint_dir=tmp_path / "ckpts", status_file=tmp_path / "status.json",
            seq_len=64, supervise_all_turns=True,
        )
    assert not (tmp_path / "ckpts").exists() and not (tmp_path / "status.json").exists()


def test_different_context_and_truncated_away_reply_are_not_false_overlap(tmp_path):
    tok, _ = _tokenizer(tmp_path)
    train = _write(tmp_path / "train.jsonl",
                   _row(("user", "春"), ("assistant", "月"), ("user", "秋"), ("assistant", "水" * 24)))
    val = _write(tmp_path / "val.jsonl", _row(("user", "春"), ("assistant", "月")))
    _, _, report = prepare_sft_partitions(train, val, tok, 12, supervise_all_turns=True)
    assert report["exact_supervised_span_overlap_checked"] is True
    assert report["document_disjoint_verified"] is False
    _write(val, _row(("user", "山"), ("assistant", "月")))
    prepare_sft_partitions(train, val, tok, 64, supervise_all_turns=True)


@pytest.mark.parametrize("all_turns", [False, True])
@pytest.mark.parametrize("max_len,content_count,all_unknown,eos_only", [(3, 1, 1, 0), (2, 0, 0, 1)])
def test_report_distinguishes_retained_content_from_source_reply(
    tmp_path, all_turns, max_len, content_count, all_unknown, eos_only
):
    tok, _ = _tokenizer(tmp_path)
    path = _write(tmp_path / "train.jsonl",
                  _row(("user", "山"), ("assistant", "水"), ("user", "月"), ("assistant", "春甲乙")))
    part = load_sft_partition(path, tok, max_len, supervise_all_turns=all_turns)
    assert part.report["all_unknown_reply_examples"] == 0  # source contains known characters
    assert part.report["effective_reply_content_targets"] == content_count
    assert part.report["effective_unknown_reply_content_targets"] == content_count
    assert part.report["effective_all_unknown_reply_examples"] == all_unknown
    assert part.report["eos_only_supervised_examples"] == eos_only
    assert part.report["supervised_targets"] == content_count + 1


def test_normal_legacy_and_multiturn_features_match_pre_refactor_golden(tmp_path):
    """168 features captured from 3672b69, both encoders and all cut lengths."""
    import hashlib

    tok, _ = _tokenizer(tmp_path)
    cases = [
        [],
        [Message("user", "春")],
        [Message("assistant", "")],
        [Message("system", "山"), Message("user", "春"), Message("assistant", "月")],
        [Message("user", "春\n山"), Message("assistant", "水\n月"), Message("user", "秋"), Message("assistant", "月")],
        [Message("user", "e\u0301"), Message("assistant", "春é\n月"), Message("tool_response", "山"), Message("assistant", "甲")],
        [Message("user", "春"), Message("assistant", "月", tool_calls=[ToolCall("lookup", {"q": "水"})]),
         Message("tool_response", "水"), Message("assistant", "秋")],
    ]
    features = []
    for messages in cases:
        for all_turns in (False, True):
            for max_len in (2, 3, 7, 16, 64, 1024):
                features.append(tok.encode_chat(messages, max_len=max_len, include_truncation=True,
                                                supervise_all_assistant_turns=all_turns))
                features.append(encode_chat_example(messages, tok.vocab, max_len=max_len,
                                                    supervise_all_assistant_turns=all_turns))
    assert len(features) == 168
    assert hashlib.sha256(json.dumps(features, sort_keys=True, separators=(",", ":")).encode()).hexdigest() == (
        "a5d182636cf70388200bb8a36027fc3ffc99d96fbba6bcb50d8ea67103a0070e"
    )


def test_eval_panel_accepts_current_sft_system_turn_without_reference_leak(tmp_path):
    from inkcat.evaluation import load_evaluation_panel

    row = _row(("system", "山"), ("user", "春"), ("assistant", "月"), ("user", "秋"), ("assistant", "水"))
    panel = load_evaluation_panel(_write(tmp_path / "eval.jsonl", row), [])
    assert panel[0]["messages"] == row["messages"][:-1]
    assert panel[0]["prompt"] == "秋"


@pytest.mark.parametrize("payload,expected", [
    ('{"prompt":"春","prompt":"月"}', "duplicate"),
    ('{"prompt":"春","meta":NaN}', "non-finite"),
    ('{"prompt":"\\ud800"}', "valid Unicode"),
    ('{"messages":[{"role":"user","content":"春","images":[{}]}]}', "images"),
])
def test_eval_panel_rejects_ambiguous_text_input(tmp_path, payload, expected):
    from inkcat.evaluation import load_evaluation_panel

    path = tmp_path / "eval.jsonl"
    path.write_text(payload + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=rf"eval.jsonl:1.*{expected}"):
        load_evaluation_panel(path, [])
