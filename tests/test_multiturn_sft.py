"""Tests for Multi-Turn Assistant-Only SFT loss masking (stdlib + PyTorch CPU)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from inkcat import colab_runner as runner
from inkcat.chat_template import Message, render_conversation
from inkcat.colab_runner import DEFAULT_SEED, UnicodeCharTokenizer, _build_parser, _load_sft_features
from inkcat.config import ModelSpec
from inkcat.trainer_t4 import encode_chat_example, encode_final_reply, encode_multi_turn_chat
from inkcat.training_data import (
    encode_multi_turn_chat as td_encode_multi_turn_chat,
    load_sft_partition,
    prepare_sft_partitions,
)


def _write_vocab(tmp_path: Path, name: str = "vocab.json") -> Path:
    chars = list(dict.fromkeys("汝乃古風詩人春夏秋冬花雪月山水江夜泊問答一二三，。？！\n"))
    tokens = ["<pad>", "<unk>", "<bos>", "<eos>", *chars]
    path = tmp_path / name
    path.write_text(
        json.dumps({"type": "unicode_character", "vocab": tokens, "normalization": "NFC"}, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# Pure-stdlib tests (always run without torch)
# ---------------------------------------------------------------------------

def test_encode_multi_turn_chat_exported_in_both_modules() -> None:
    assert encode_multi_turn_chat is td_encode_multi_turn_chat


def test_encode_multi_turn_matches_encode_final_reply_on_single_turn(tmp_path: Path) -> None:
    tok = UnicodeCharTokenizer.from_file(_write_vocab(tmp_path))
    for messages in (
        [Message("user", "春風"), Message("assistant", "秋月夜")],
        [Message("system", "古風"), Message("user", "春風"), Message("assistant", "秋月夜")],
    ):
        for max_len in (1024, 12, 4, 2):
            final_enc = encode_final_reply(messages, tok.encode, max_len=max_len, include_truncation=True)
            multi_enc = encode_multi_turn_chat(messages, tok.encode, max_len=max_len, include_truncation=True)
            assert multi_enc == final_enc


def test_encode_multi_turn_masks_all_headers_and_supervises_every_assistant_turn(tmp_path: Path) -> None:
    tok = UnicodeCharTokenizer.from_file(_write_vocab(tmp_path))
    messages = [
        Message("system", "古風詩人"),
        Message("user", "問一春風"),
        Message("assistant", "答一秋月"),
        Message("user", "問二山水"),
        Message("assistant", "答二夜泊"),
        Message("user", "問三江花"),
        Message("assistant", "答三雪月"),
    ]

    # Default (supervise_all_assistant_turns=False) preserves 100% backwards compatibility.
    default_enc = tok.encode_chat(messages, max_len=1024)
    assert [t for t in default_enc["labels"] if t != -100] == tok.encode("答三雪月<|eos|>")

    # Multi-turn mode supervises ALL 3 assistant replies + their trailing <|eos|>.
    multi_enc = tok.encode_chat(messages, max_len=1024, supervise_all_assistant_turns=True)
    rendered = render_conversation(messages, enable_thinking=False).removesuffix("\n")
    assert multi_enc["input_ids"] == tok.encode(rendered)
    assert len(multi_enc["input_ids"]) == len(multi_enc["labels"])

    # Every supervised token sequence equals exactly the concatenation of the
    # 3 assistant turns' content + <|eos|>.
    expected_supervised = (
        tok.encode("答一秋月<|eos|>")
        + tok.encode("答二夜泊<|eos|>")
        + tok.encode("答三雪月<|eos|>")
    )
    actual_supervised = [t for t in multi_enc["labels"] if t != -100]
    assert actual_supervised == expected_supervised
    assert multi_enc["num_trained_tokens"] == len(expected_supervised)

    # Every header token (<|bos|>, <|system|>, <|user|>, <|assistant|>) MUST be -100.
    header_ids = {
        tok.bos_id,
        tok.vocab["<|system|>"],
        tok.vocab["<|user|>"],
        tok.vocab["<|assistant|>"],
    }
    for tid, label in zip(multi_enc["input_ids"], multi_enc["labels"]):
        if tid in header_ids:
            assert label == -100, f"header token {tok.decode([tid])} was not masked"
        if label != -100:
            assert label == tid

    # Specifically verify <|eos|> after system/user turns is masked while <|eos|>
    # after assistant turns is supervised (3 supervised <|eos|> tokens total).
    eos_labels = [label for tid, label in zip(multi_enc["input_ids"], multi_enc["labels"]) if tid == tok.eos_id]
    assert eos_labels == [-100, -100, tok.eos_id, -100, tok.eos_id, -100, tok.eos_id]

    # Verify the newline separators immediately after assistant <|eos|> are masked.
    nl_id = tok.vocab["\n"]
    for idx, (tid, label) in enumerate(zip(multi_enc["input_ids"], multi_enc["labels"])):
        if tid == nl_id:
            assert label == -100, f"template newline at index {idx} was not masked"

    # First index is always masked for next-token shift parity.
    assert multi_enc["labels"][0] == -100
    assert multi_enc["prompt_len"] == next(i for i, v in enumerate(multi_enc["labels"]) if v != -100)
    assert all(v == -100 for v in multi_enc["labels"][: multi_enc["prompt_len"]])


def test_encode_multi_turn_left_truncation_exactness_across_all_cut_points(tmp_path: Path) -> None:
    tok = UnicodeCharTokenizer.from_file(_write_vocab(tmp_path))
    messages = [
        Message("user", "問一春"),
        Message("assistant", "答一秋月"),
        Message("user", "問二山"),
        Message("assistant", "答二江水"),
    ]
    full = encode_multi_turn_chat(messages, tok.encode, max_len=1024, include_truncation=True)
    full_ids = full["input_ids"]
    full_labels = full["labels"]
    full_targets = full["num_trained_tokens"]
    assert full["truncation"] == {"dropped_input_tokens": 0, "dropped_supervised_targets": 0}
    assert full_targets == len(tok.encode("答一秋月<|eos|>")) + len(tok.encode("答二江水<|eos|>"))

    # Exhaustively verify every possible left-truncation length from 2 up to len(full_ids).
    for max_len in range(2, len(full_ids) + 1):
        trunc = encode_multi_turn_chat(messages, tok.encode, max_len=max_len, include_truncation=True)
        trim = len(full_ids) - max_len
        expected_ids = full_ids[trim:]
        expected_labels = list(full_labels[trim:])
        expected_labels[0] = -100  # index 0 is context under next-token shift
        expected_trained = sum(1 for v in expected_labels if v != -100)

        assert trunc["input_ids"] == expected_ids
        assert trunc["labels"] == expected_labels
        assert trunc["num_trained_tokens"] == expected_trained
        assert trunc["labels"][0] == -100
        assert trunc["truncation"]["dropped_input_tokens"] == trim
        assert trunc["truncation"]["dropped_supervised_targets"] == full_targets - expected_trained
        assert sum(1 for v in trunc["labels"][1:] if v != -100) == trunc["num_trained_tokens"]


def test_encode_multi_turn_zero_remaining_targets_and_partition_validation(tmp_path: Path) -> None:
    tok = UnicodeCharTokenizer.from_file(_write_vocab(tmp_path))

    # No assistant turns -> 0 trained tokens.
    no_asst = tok.encode_chat([Message("user", "春風")], max_len=32, supervise_all_assistant_turns=True)
    assert no_asst["num_trained_tokens"] == 0
    assert no_asst["labels"] == [-100] * len(no_asst["input_ids"])

    # Assistant turn truncated completely away because trailing user turn exceeds max_len -> 0 trained tokens.
    dropped = tok.encode_chat(
        [Message("user", "春"), Message("assistant", "秋"), Message("user", "山水江夜泊風花雪月")],
        max_len=6,
        supervise_all_assistant_turns=True,
        include_truncation=True,
    )
    assert dropped["num_trained_tokens"] == 0
    assert dropped["labels"] == [-100] * 6
    assert dropped["truncation"]["dropped_supervised_targets"] == 2

    # Blank earlier assistant turn rejected cleanly when supervise_all_turns=True.
    bad_jsonl = tmp_path / "bad_multi.jsonl"
    bad_jsonl.write_text(
        json.dumps({
            "messages": [
                {"role": "user", "content": "問一"},
                {"role": "assistant", "content": "   "},
                {"role": "user", "content": "問二"},
                {"role": "assistant", "content": "答二"},
            ]
        }, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="assistant message 2 must be nonblank"):
        load_sft_partition(bad_jsonl, tok, seq_len=64, supervise_all_turns=True)

    # Non-bool supervise_all_turns rejected strictly.
    with pytest.raises(ValueError, match="bool"):
        tok.encode_chat([Message("user", "春"), Message("assistant", "秋")], supervise_all_assistant_turns=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="bool"):
        load_sft_partition(bad_jsonl, tok, seq_len=64, supervise_all_turns=1)  # type: ignore[arg-type]


def test_encode_chat_example_legacy_multiturn_opt_in() -> None:
    vocab = {
        "<|bos|>": 0, "<|eos|>": 1, "<|user|>": 2, "<|assistant|>": 3,
        "<|system|>": 4, "<|unk|>": 5, "春": 6, "秋": 7, "月": 8, "風": 9,
    }
    messages = [
        Message("system", "風"),
        Message("user", "春"),
        Message("assistant", "秋"),
        Message("user", "風"),
        Message("assistant", "月"),
    ]
    default_enc = encode_chat_example(messages, vocab, max_len=64)
    assert [t for t in default_enc["labels"] if t != -100] == [vocab["月"], vocab["<|eos|>"]]
    multi_enc = encode_chat_example(messages, vocab, max_len=64, supervise_all_assistant_turns=True)
    assert [t for t in multi_enc["labels"] if t != -100] == [
        vocab["秋"], vocab["<|eos|>"], vocab["月"], vocab["<|eos|>"]
    ]


def test_cli_flags_and_preflight_supervise_all_turns_without_torch(tmp_path: Path, monkeypatch, capsys) -> None:
    parser = _build_parser()
    sft_args = parser.parse_args([
        "sft",
        "--train-jsonl", "train.jsonl",
        "--tokenizer-path", "vocab.json",
        "--checkpoint-dir", "ckpts",
        "--status-file", "status.json",
        "--supervise-all-turns",
    ])
    assert sft_args.supervise_all_turns is True

    sft_default = parser.parse_args([
        "sft",
        "--train-jsonl", "train.jsonl",
        "--tokenizer-path", "vocab.json",
        "--checkpoint-dir", "ckpts",
        "--status-file", "status.json",
    ])
    assert sft_default.supervise_all_turns is False

    vocab_path = _write_vocab(tmp_path)
    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text(
        json.dumps({
            "messages": [
                {"role": "user", "content": "問一春風"},
                {"role": "assistant", "content": "答一秋月"},
                {"role": "user", "content": "問二山水"},
                {"role": "assistant", "content": "答二夜泊"},
            ]
        }, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(runner, "_require_torch", lambda: pytest.fail("reached torch"))

    assert runner.main([
        "preflight-data", "--train-jsonl", str(train_jsonl),
        "--tokenizer-path", str(vocab_path), "--seq-len", "64",
    ]) == 0
    report_default = json.loads(capsys.readouterr().out)
    assert report_default["supervise_all_turns"] is False
    assert report_default["train"]["supervised_targets"] == 5  # 答二夜泊 + <|eos|>

    assert runner.main([
        "preflight-data", "--train-jsonl", str(train_jsonl),
        "--tokenizer-path", str(vocab_path), "--seq-len", "64",
        "--supervise-all-turns",
    ]) == 0
    report_multi = json.loads(capsys.readouterr().out)
    assert report_multi["supervise_all_turns"] is True
    assert report_multi["train"]["supervised_targets"] == 10  # 答一秋月<|eos|> + 答二夜泊<|eos|>
    assert report_multi["train"]["feature_sha256"] != report_default["train"]["feature_sha256"]

    # _load_sft_features forwards supervise_all_turns cleanly.
    tok = UnicodeCharTokenizer.from_file(vocab_path)
    feats_default = _load_sft_features(train_jsonl, tok, 64)
    feats_multi = _load_sft_features(train_jsonl, tok, 64, supervise_all_turns=True)
    assert feats_default[0]["num_trained_tokens"] == 5
    assert feats_multi[0]["num_trained_tokens"] == 10

    # prepare_sft_partitions reports supervise_all_turns accurately.
    _, _, prep = prepare_sft_partitions(train_jsonl, None, tok, 64, supervise_all_turns=True)
    assert prep["supervise_all_turns"] is True


# ---------------------------------------------------------------------------
# Real PyTorch CPU end-to-end test (skips cleanly without torch)
# ---------------------------------------------------------------------------

def test_run_sft_supervise_all_turns_trains_resumes_and_blocks_mode_mismatch(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from inkcat.colab_runner import run_sft

    spec = ModelSpec(
        name="inkcat-0.2-multiturn-tiny",
        vocab_size=64,
        hidden_size=16,
        num_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=32,
        max_position_embeddings=128,
        tie_word_embeddings=True,
        vision_enabled=False,
    )
    vocab_path = _write_vocab(tmp_path)
    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text(
        json.dumps({
            "messages": [
                {"role": "system", "content": "古風"},
                {"role": "user", "content": "問一春風"},
                {"role": "assistant", "content": "答一秋月"},
                {"role": "user", "content": "問二山水"},
                {"role": "assistant", "content": "答二夜泊"},
            ]
        }, ensure_ascii=False) + "\n"
        + json.dumps({
            "messages": [
                {"role": "user", "content": "春風花雪"},
                {"role": "assistant", "content": "秋月山水"},
                {"role": "user", "content": "夜泊江風"},
                {"role": "assistant", "content": "冬雪古風"},
            ]
        }, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    val_jsonl = tmp_path / "val.jsonl"
    val_jsonl.write_text(
        json.dumps({
            "messages": [
                {"role": "user", "content": "問三風月"},
                {"role": "assistant", "content": "答三江山"},
                {"role": "user", "content": "問一山水"},
                {"role": "assistant", "content": "答一花雪"},
            ]
        }, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Run default (final-reply only): 2 steps * 1 example * 5 targets = 10 targets.
    res_default = run_sft(
        spec,
        optimizer="adamw",
        train_jsonl=train_jsonl,
        val_jsonl=val_jsonl,
        tokenizer_path=vocab_path,
        init_checkpoint=None,
        checkpoint_dir=tmp_path / "ckpts_default",
        status_file=tmp_path / "status_default.json",
        seq_len=64,
        micro_batch=1,
        grad_accum=1,
        warmup_steps=0,
        max_steps=2,
        save_every_steps=1,
        eval_every_steps=2,
        seed=DEFAULT_SEED,
        device="cpu",
        supervise_all_turns=False,
    )
    assert res_default["supervise_all_turns"] is False
    assert res_default["tokens_seen"] == 10
    assert math.isfinite(res_default["train_loss"])

    # Run multi-turn (supervise_all_turns=True): 2 steps * 1 example * 10 targets = 20 targets.
    ckpt_multi = tmp_path / "ckpts_multi"
    status_multi = tmp_path / "status_multi.json"
    res_multi = run_sft(
        spec,
        optimizer="adamw",
        train_jsonl=train_jsonl,
        val_jsonl=val_jsonl,
        tokenizer_path=vocab_path,
        init_checkpoint=None,
        checkpoint_dir=ckpt_multi,
        status_file=status_multi,
        seq_len=64,
        micro_batch=1,
        grad_accum=1,
        warmup_steps=0,
        max_steps=2,
        save_every_steps=1,
        eval_every_steps=2,
        seed=DEFAULT_SEED,
        device="cpu",
        supervise_all_turns=True,
    )
    assert res_multi["supervise_all_turns"] is True
    assert res_multi["tokens_seen"] == 20
    assert math.isfinite(res_multi["train_loss"])
    assert math.isfinite(res_multi["val_nll"])
    status_payload = json.loads(status_multi.read_text(encoding="utf-8"))
    assert status_payload["supervise_all_turns"] is True
    assert status_payload["quality_passed"] is False

    # Resuming with supervise_all_turns=True succeeds cleanly.
    res_resumed = run_sft(
        spec,
        optimizer="adamw",
        train_jsonl=train_jsonl,
        val_jsonl=val_jsonl,
        tokenizer_path=vocab_path,
        init_checkpoint=None,
        checkpoint_dir=ckpt_multi,
        status_file=status_multi,
        seq_len=64,
        micro_batch=1,
        grad_accum=1,
        warmup_steps=0,
        max_steps=3,
        save_every_steps=1,
        eval_every_steps=3,
        seed=DEFAULT_SEED,
        device="cpu",
        supervise_all_turns=True,
    )
    assert res_resumed["step"] == 3
    assert res_resumed["tokens_seen"] == 30

    # Attempting to resume a supervise_all_turns=True checkpoint with supervise_all_turns=False is rejected!
    with pytest.raises(ValueError, match="resume"):
        run_sft(
            spec,
            optimizer="adamw",
            train_jsonl=train_jsonl,
            val_jsonl=val_jsonl,
            tokenizer_path=vocab_path,
            init_checkpoint=None,
            checkpoint_dir=ckpt_multi,
            status_file=status_multi,
            seq_len=64,
            micro_batch=1,
            grad_accum=1,
            warmup_steps=0,
            max_steps=4,
            save_every_steps=1,
            eval_every_steps=4,
            seed=DEFAULT_SEED,
            device="cpu",
            supervise_all_turns=False,
        )
