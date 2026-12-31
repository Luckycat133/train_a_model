"""Tests for inkcat.colab_runner.

Pure-stdlib tests always run without torch.  Real PyTorch tests gate on
``pytest.importorskip("torch")`` and skip cleanly on torch-less environments.
"""
from __future__ import annotations

import array
import json
import math
import sys
from pathlib import Path
from typing import Optional

import pytest

from inkcat.colab_runner import (
    DEFAULT_CLASSICAL_EVAL_PANEL,
    DEFAULT_SEED,
    PackedTokenWindowIndex,
    UnicodeCharTokenizer,
    _load_sft_features,
    atomic_write_json,
    compute_generation_metrics,
    export_fp16_weights,
    find_latest_checkpoint,
    main,
    prune_old_checkpoints,
    run_eval_chat,
)
from inkcat.chat_template import Message, render_conversation


# ---------------------------------------------------------------------------
# Pure-stdlib tests (always run, no torch required)
# ---------------------------------------------------------------------------

def _write_vocab(tmp_path: Path, vocab, name: str = "vocab.json") -> Path:
    path = tmp_path / name
    path.write_text(
        json.dumps(
            {"type": "unicode_character", "vocab": vocab, "normalization": "NFC"},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


def test_tokenizer_encode_decode_roundtrip(tmp_path: Path) -> None:
    vocab = {
        "<pad>": 0,
        "<unk>": 1,
        "<bos>": 2,
        "<eos>": 3,
        "春": 4,
        "風": 5,
        "又": 6,
        "綠": 7,
        "江": 8,
        "南": 9,
        "岸": 10,
        "，": 11,
    }
    path = _write_vocab(tmp_path, vocab)
    tok = UnicodeCharTokenizer.from_file(path)
    assert tok.pad_id == 0
    assert tok.unk_id == 1
    assert tok.bos_id == 2
    assert tok.eos_id == 3
    assert tok.encode("春風") == [4, 5]
    assert tok.decode([4, 5]) == "春風"
    assert tok.encode("春風又綠江南岸，") == [4, 5, 6, 7, 8, 9, 10, 11]
    # unknown character maps to unk
    assert tok.encode("xyz") == [1, 1, 1]
    # decode skips unknown ids
    assert tok.decode([4, 999, 5]) == "春風"


def test_tokenizer_nfc_normalization(tmp_path: Path) -> None:
    vocab = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3, "\u00e9": 4}
    path = _write_vocab(tmp_path, vocab)
    tok = UnicodeCharTokenizer.from_file(path)
    precomposed = "\u00e9"           # é (U+00E9)
    decomposed = "e\u0301"           # e + combining acute (U+0065 U+0301)
    assert tok.encode(precomposed) == [4]
    assert tok.encode(decomposed) == [4]  # NFC folds decomposed to precomposed
    assert tok.decode([4]) == "\u00e9"


def test_tokenizer_special_token_aliases_and_slots(tmp_path: Path) -> None:
    base_vocab = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3}
    for i, ch in enumerate("abcdefghij"):
        base_vocab[ch] = 4 + i
    path = _write_vocab(tmp_path, base_vocab)
    tok = UnicodeCharTokenizer.from_file(path, target_vocab_size=16576)

    base_len = len(base_vocab)
    # aliases point to base ids
    assert tok.vocab["<|pad|>"] == 0
    assert tok.vocab["<|unk|>"] == 1
    assert tok.vocab["<|bos|>"] == 2
    assert tok.vocab["<|eos|>"] == 3
    # registered specials get free ids >= len(base_vocab) and < target_vocab_size
    for token in (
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
        "<|system|>",
    ):
        tid = tok.vocab[token]
        assert base_len <= tid < 16576, (token, tid)
    assert all(tid < 16576 for tid in tok.vocab.values())
    # special id set covers aliases via their base ids
    assert 0 in tok.special_ids and 1 in tok.special_ids
    assert tok.vocab["<|user|>"] in tok.special_ids


def test_tokenizer_encode_special_tokens_kept_intact(tmp_path: Path) -> None:
    vocab = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3, "a": 4, "b": 5}
    path = _write_vocab(tmp_path, vocab)
    tok = UnicodeCharTokenizer.from_file(path)
    # <|user|> is registered; it must not be split or normalized away
    ids = tok.encode("a<|user|>b")
    assert ids == [4, tok.vocab["<|user|>"], 5]
    assert tok.decode(ids) == "a<|user|>b"


def test_tokenizer_preserves_custom_control_ids_and_skips_predeclared_roles(tmp_path: Path) -> None:
    tokens = ["春", "风", "秋", "月", "<|pad|>", "<|unk|>", "<|bos|>", "<|eos|>",
              "<|user|>", "<|assistant|>", "<|system|>"]
    tok = UnicodeCharTokenizer.from_file(_write_vocab(tmp_path, tokens))
    assert (tok.pad_id, tok.unk_id, tok.bos_id, tok.eos_id) == (4, 5, 6, 7)
    assert tok.encode("<|eos|>") == [tok.eos_id]
    ids = tok.encode("<|system|><|user|>春风<|assistant|>秋月<|eos|>")
    assert tok.decode(ids, skip_special=True) == "春风秋月"
    assert tok.decode(ids) == "<|system|><|user|>春风<|assistant|>秋月<|eos|>"


def test_tokenizer_explicit_aliases_share_only_their_own_slot(tmp_path: Path) -> None:
    base = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3, "春": 4}
    tok = UnicodeCharTokenizer.from_file(_write_vocab(tmp_path, base), target_vocab_size=17)
    aliases = {"<|eos|>": 3, "<|bos|>": 2, "<|unk|>": 1, "<|pad|>": 0}
    explicit = UnicodeCharTokenizer.from_file(_write_vocab(tmp_path, {**aliases, **base}), target_vocab_size=17)
    assert explicit.vocab == tok.vocab
    assert explicit.decode([3]) == "<|eos|>"
    with pytest.raises(ValueError, match="duplicate vocab id"):
        UnicodeCharTokenizer.from_file(_write_vocab(tmp_path, {**base, "秋": 3}))
    with pytest.raises(ValueError, match="too small"):
        UnicodeCharTokenizer.from_file(_write_vocab(tmp_path, base), target_vocab_size=16)


@pytest.mark.parametrize("invalid", [4.7, True, "4", None])
def test_tokenizer_does_not_coerce_invalid_ids(tmp_path: Path, invalid) -> None:
    vocab = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3, "春": invalid}
    with pytest.raises(ValueError, match="integer"):
        UnicodeCharTokenizer.from_file(_write_vocab(tmp_path, vocab))


@pytest.mark.parametrize(("tokens", "message"), [
    (["春", "风", "秋", "月"], "missing"),
    (["<pad>", "<unk>", "<bos>", "<eos>", "<|eos|>"], "conflicting"),
    (["<pad>", "<unk>", "<bos>", "<eos>", "春", "春"], "duplicate"),
    (["<pad>", "<unk>", "<bos>", "<eos>", None], "token"),
])
def test_tokenizer_rejects_ambiguous_vocab_lists(tmp_path: Path, tokens, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        UnicodeCharTokenizer.from_file(_write_vocab(tmp_path, tokens))


def test_tokenizer_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    path = tmp_path / "vocab.json"
    path.write_text(
        '{"type":"unicode_character","vocab":{"<pad>":0,"<unk>":1,"<bos>":2,"<eos>":3,"春":4,"春":5}}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        UnicodeCharTokenizer.from_file(path)


def test_tokenizer_encode_chat_prompt_masking(tmp_path: Path) -> None:
    base_vocab = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3}
    for i, ch in enumerate("你好也吗，。"):
        base_vocab[ch] = 4 + i
    path = _write_vocab(tmp_path, base_vocab)
    tok = UnicodeCharTokenizer.from_file(path)

    messages = [
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "你好也"},
    ]
    enc = tok.encode_chat(
        [Message(role=m["role"], content=m["content"]) for m in messages],
        max_len=1024,
    )
    rendered = render_conversation(
        [Message(role=m["role"], content=m["content"]) for m in messages],
        enable_thinking=False,
        add_generation_prompt=False,
    )
    # SFT excludes the separator after the final EOS; it is not a reply token.
    assert enc["input_ids"] == tok.encode(rendered.removesuffix("\n"))
    assert enc["input_ids"][-1] == tok.eos_id
    # prompt (through the final <|assistant|>) is masked
    assert all(t == -100 for t in enc["labels"][: enc["prompt_len"]])
    assert all(t != -100 for t in enc["labels"][enc["prompt_len"] :])
    assert enc["num_trained_tokens"] == sum(1 for t in enc["labels"] if t != -100)
    assert enc["num_trained_tokens"] > 0
    # labels reconstruct input_ids outside the mask
    assert [
        t for t in enc["labels"] if t != -100
    ] == enc["input_ids"][enc["prompt_len"] :]


def test_tokenizer_encode_chat_truncation(tmp_path: Path) -> None:
    vocab = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3, "a": 4, "b": 5}
    path = _write_vocab(tmp_path, vocab)
    tok = UnicodeCharTokenizer.from_file(path)
    messages = [
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
    ]
    enc = tok.encode_chat(
        [Message(role=m["role"], content=m["content"]) for m in messages],
        max_len=2,
    )
    assert len(enc["input_ids"]) == 2
    assert enc["prompt_len"] <= len(enc["input_ids"])
    assert enc["num_trained_tokens"] > 0
    assert enc["labels"][-1] == enc["input_ids"][-1]


def test_sft_terminal_reply_boundary_and_shifted_targets(tmp_path: Path) -> None:
    vocab = ["<pad>", "<unk>", "<bos>", "<eos>", "\n", "春", "水", "秋", "月"]
    tok = UnicodeCharTokenizer.from_file(_write_vocab(tmp_path, vocab))
    history = [Message("user", "春"), Message("assistant", "水"), Message("user", "秋")]
    incomplete = tok.encode_chat(history)
    assert incomplete["labels"] == [-100] * len(incomplete["input_ids"])
    assert incomplete["num_trained_tokens"] == 0

    messages = [*history, Message("assistant", "月")]
    encoded = tok.encode_chat(messages)
    prefix = render_conversation(history, enable_thinking=False, add_generation_prompt=True)
    assert encoded["input_ids"] == tok.encode(prefix + "月<|eos|>")
    assert encoded["labels"] == [-100] * len(tok.encode(prefix)) + tok.encode("月<|eos|>")
    assert encoded["num_trained_tokens"] == 2
    shortened = tok.encode_chat(messages, max_len=2)
    assert shortened["input_ids"] == tok.encode("月<|eos|>")
    assert shortened["labels"] == [-100, tok.eos_id]
    assert shortened["num_trained_tokens"] == 1


@pytest.mark.parametrize("role", ["user", "assistant"])
def test_sft_rejects_embedded_control_tokens(tmp_path: Path, role: str) -> None:
    tok = UnicodeCharTokenizer.from_file(_write_vocab(tmp_path, ["<pad>", "<unk>", "<bos>", "<eos>", "春", "月"]))
    with pytest.raises(ValueError, match="control token"):
        tok.encode_chat([Message("user", "春"), Message(role, "春<|assistant|>月")])


@pytest.mark.parametrize("role", ["bos", "eos", "image_pad", "think", "tool_call", "tool_response_end"])
def test_sft_rejects_token_markers_as_message_roles(tmp_path: Path, monkeypatch, capsys, role: str) -> None:
    vocab = _write_vocab(tmp_path, ["<pad>", "<unk>", "<bos>", "<eos>", "春", "月"])
    tok = UnicodeCharTokenizer.from_file(vocab)
    messages = [Message("user", "春"), Message(role, "月"), Message("assistant", "月")]
    with pytest.raises(ValueError, match=rf"message 2 has unsupported role '{role}'"):
        tok.encode_chat(messages)
    train = tmp_path / "train.jsonl"
    train.write_text(json.dumps({"messages": [{"role": m.role, "content": m.content} for m in messages]}),
                     encoding="utf-8")
    monkeypatch.setattr("inkcat.colab_runner._require_torch", lambda: pytest.fail("reached torch"))
    assert main(["sft", "--train-jsonl", str(train), "--tokenizer-path", str(vocab),
                 "--checkpoint-dir", str(tmp_path / "checkpoints"), "--status-file", str(tmp_path / "status.json")]) == 2
    error = capsys.readouterr().err
    assert "train.jsonl:1" in error and f"message 2 has unsupported role '{role}'" in error
    assert not (tmp_path / "checkpoints").exists()


def test_sft_preserves_legacy_tool_response_role_as_context(tmp_path: Path) -> None:
    tok = UnicodeCharTokenizer.from_file(_write_vocab(tmp_path, ["<pad>", "<unk>", "<bos>", "<eos>", "春", "月"]))
    history = [Message("user", "春"), Message("assistant", "春"), Message("tool_response", "月")]
    result = tok.encode_chat([*history, Message("assistant", "春月")])
    prompt = tok.encode(render_conversation(history, enable_thinking=False, add_generation_prompt=True))
    assert result["input_ids"][:result["prompt_len"]] == prompt
    assert result["labels"] == [-100] * len(prompt) + tok.encode("春月<|eos|>")


@pytest.mark.parametrize(("messages", "expected"), [
    ([{"role": "user", "content": "春"}, {"role": "assistant", "content": "月"},
      {"role": "user", "content": "秋"}], "final assistant"),
    ([{"role": "user", "content": "春<|assistant|>月"}, {"role": "assistant", "content": "秋"}],
     "control token"),
    ([{"role": "user", "content": "春"}, {"role": "assistant", "content": " "}], "nonblank"),
    ([{"role": "user", "content": "春"}, {"role": "assistant", "content": 42}], "must be a string"),
])
@pytest.mark.parametrize("split", ["train", "val"])
def test_sft_cli_rejects_invalid_turn_before_torch(tmp_path: Path, monkeypatch, capsys,
                                                    messages, expected: str, split: str) -> None:
    monkeypatch.setattr("inkcat.colab_runner._require_torch", lambda: pytest.fail("reached torch"))
    vocab = _write_vocab(tmp_path, ["<pad>", "<unk>", "<bos>", "<eos>", "春", "月"])
    good = [{"role": "user", "content": "春"}, {"role": "assistant", "content": "月"}]
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    for name, path in (("train", train), ("val", val)):
        first = good if name == "train" else [{"role": "user", "content": "月"},
                                              {"role": "assistant", "content": "春"}]
        rows = [first, messages] if name == split else [first]
        path.write_text("\n".join(json.dumps({"messages": row}) for row in rows), encoding="utf-8")
    assert main(["sft", "--train-jsonl", str(train), "--val-jsonl", str(val), "--tokenizer-path", str(vocab),
                 "--checkpoint-dir", str(tmp_path / "checkpoints"), "--status-file", str(tmp_path / "status.json")]) == 2
    error = capsys.readouterr().err
    assert f"{split}.jsonl:2" in error and expected in error
    assert not (tmp_path / "checkpoints").exists()
    assert not (tmp_path / "status.json").exists()


def test_sft_preflight_preserves_valid_legacy_rows_and_validation_cap(tmp_path: Path) -> None:
    tok = UnicodeCharTokenizer.from_file(_write_vocab(
        tmp_path, ["<pad>", "<unk>", "<bos>", "<eos>", "\n", "春", "水", "秋", "月"]
    ))
    single = [Message("user", "春"), Message("assistant", "水\n月")]
    multi = [*single, Message("user", "秋"), Message("assistant", "月")]
    path = tmp_path / "old.jsonl"
    def row(messages: list[Message]) -> str:
        return json.dumps({"task": "compose_poem", "messages": [
            {"role": m.role, "content": m.content} for m in messages
        ]}, ensure_ascii=False)
    path.write_text(row(single) + "\n\n" + row(multi) + "\n", encoding="utf-8")
    assert _load_sft_features(path, tok, 128) == [tok.encode_chat(single), tok.encode_chat(multi)]
    first = _load_sft_features(path, tok, 128)[0]
    assert [tid for tid in first["labels"] if tid != -100] == tok.encode("水\n月<|eos|>")
    path.write_text((row(single) + "\n") * 64 + row(multi) + "\n", encoding="utf-8")
    assert len(_load_sft_features(path, tok, 128)) == 65
    assert _load_sft_features(path, tok, 128, limit=64) == [tok.encode_chat(single)] * 64
    with path.open("a", encoding="utf-8") as handle:
        handle.write(row([Message("user", "春")]))
    with pytest.raises(ValueError, match="old.jsonl:66.*final assistant"):
        _load_sft_features(path, tok, 128, limit=64)


def test_compute_generation_metrics_and_panel() -> None:
    empty = compute_generation_metrics("")
    assert empty == {
        "char_len": 0,
        "han_chars": 0,
        "han_ratio": 0.0,
        "rep4": 0.0,
        "rep8": 0.0,
        "non_empty": False,
    }
    short = compute_generation_metrics("春风")
    assert short["char_len"] == 2
    assert short["han_chars"] == 2
    assert short["han_ratio"] == pytest.approx(1.0)
    assert short["rep4"] == 0.0
    assert short["rep8"] == 0.0
    assert short["non_empty"] is True

    repeated = compute_generation_metrics("春风又绿春风又绿")
    assert repeated["rep4"] > 0.0
    assert repeated["rep8"] == 0.0

    categories = {item["category"] for item in DEFAULT_CLASSICAL_EVAL_PANEL}
    assert categories == {"chat", "compose_poem", "revise_poem", "classical_writing"}


def _make_train_bin(tmp_path: Path, seq_len: int, num_windows: int, vocab_size: Optional[int] = None) -> Path:
    count = num_windows * (seq_len + 1)
    if vocab_size is None:
        seed_tokens = list(range(count))
    else:
        seed_tokens = [i % vocab_size for i in range(count)]
    arr = array.array("H", seed_tokens)
    if sys.byteorder != "little":
        arr.byteswap()
    path = tmp_path / "train.bin"
    path.write_bytes(arr.tobytes())
    return path


def test_packed_window_index_exact_reads_and_val_split(tmp_path: Path) -> None:
    seq_len = 4
    path = _make_train_bin(tmp_path, seq_len=seq_len, num_windows=4)
    index = PackedTokenWindowIndex(path, seq_len=seq_len, val_windows=1, seed=11)
    assert index.total_tokens == 4 * (seq_len + 1)
    assert index.num_windows == 4
    assert index.num_train_windows == 3
    assert index.val_windows == 1

    x, y = index.read_window(0)
    assert x == [0, 1, 2, 3]
    assert y == [1, 2, 3, 4]
    # last window (absolute index 3) is the held-out validation window
    x, y = index.read_window(3)
    assert x == [15, 16, 17, 18]
    assert y == [16, 17, 18, 19]
    assert index.val_window_id(0) == 3

    with pytest.raises(IndexError):
        index.read_window(4)
    with pytest.raises(IndexError):
        index.val_window_id(1)


def test_packed_windows_validate_stream_and_last_target(tmp_path: Path) -> None:
    path = _make_train_bin(tmp_path, seq_len=2, num_windows=2)
    for seq_len in (0, -1):
        with pytest.raises(ValueError, match="seq_len"):
            PackedTokenWindowIndex(path, seq_len)
    with pytest.raises(ValueError, match="vocab_size"):
        PackedTokenWindowIndex(path, 2, vocab_size=0)
    index = PackedTokenWindowIndex(path, seq_len=2, vocab_size=5, val_windows=1)
    assert index.read_window(0) == ([0, 1], [1, 2])
    with pytest.raises(ValueError, match="window 1.*token id 5"):
        index.read_window(index.val_window_id(0))
    # A leftover whole token is valid; half a uint16 is corruption.
    path.write_bytes(path.read_bytes() + b"\x00\x00")
    assert PackedTokenWindowIndex(path, 2).num_windows == 2
    path.write_bytes(path.read_bytes() + b"\x00")
    with pytest.raises(ValueError, match="uint16"):
        PackedTokenWindowIndex(path, 2)


def test_packed_window_index_deterministic_shuffle_and_epoch_wrap(tmp_path: Path) -> None:
    seq_len = 2
    path = _make_train_bin(tmp_path, seq_len=seq_len, num_windows=6)
    # 6 windows -> 5 train windows (1 val), ids 0..4
    index_a = PackedTokenWindowIndex(path, seq_len=seq_len, val_windows=1, seed=7)
    index_b = PackedTokenWindowIndex(path, seq_len=seq_len, val_windows=1, seed=7)
    index_c = PackedTokenWindowIndex(path, seq_len=seq_len, val_windows=1, seed=8)

    n_train = index_a.num_train_windows
    seq_a = [index_a.train_window_id(i) for i in range(2 * n_train)]
    seq_b = [index_b.train_window_id(i) for i in range(2 * n_train)]
    assert seq_a == seq_b  # same seed -> deterministic
    assert all(0 <= w < n_train for w in seq_a)
    # wrap across epochs: the second epoch repeats the first permutation
    assert seq_a[:n_train] == seq_a[n_train:]
    # epoch = cursor // num_train_windows increments across the wrap
    assert n_train > 0
    assert (2 * n_train) // n_train == 2

    # different seed -> (almost certainly) a different permutation
    seq_c = [index_c.train_window_id(i) for i in range(2 * n_train)]
    assert seq_a[:n_train] != seq_c[:n_train]

    # read through the index: every train window reads exactly seq_len+1 tokens
    # from the packed stream (consecutive values differ by 1)
    for cursor in range(2 * index_a.num_train_windows):
        wid = index_a.train_window_id(cursor)
        x, y = index_a.read_window(wid)
        assert len(x) == seq_len and len(y) == seq_len
        assert y == [(v + 1) % 20 for v in x]


def test_find_latest_checkpoint_and_prune(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir()
    (ckpt_dir / "checkpoint_step_000100.pt").write_bytes(b"one")
    (ckpt_dir / "checkpoint_step_000050.pt").write_bytes(b"two")
    (ckpt_dir / "checkpoint_step_000200.pt").write_bytes(b"three")
    (ckpt_dir / "README.txt").write_text("ignore")

    latest = find_latest_checkpoint(ckpt_dir)
    assert latest == ckpt_dir / "checkpoint_step_000200.pt"
    assert find_latest_checkpoint(tmp_path / "no-such-dir") is None

    removed = prune_old_checkpoints(ckpt_dir, keep_last=1)
    assert removed == [ckpt_dir / "checkpoint_step_000050.pt", ckpt_dir / "checkpoint_step_000100.pt"]
    assert (ckpt_dir / "checkpoint_step_000200.pt").exists()
    assert not (ckpt_dir / "checkpoint_step_000100.pt").exists()

    # keep_last=2 keeps everything when only 2 remain
    removed_again = prune_old_checkpoints(ckpt_dir, keep_last=2)
    assert removed_again == []


def test_atomic_write_json(tmp_path: Path) -> None:
    out = tmp_path / "nested" / "status.json"
    payload = {"state": "running", "step": 3, "samples": ["春", "月"]}
    atomic_write_json(out, payload)
    assert out.exists()
    assert json.loads(out.read_text(encoding="utf-8")) == payload
    # no temp files left behind
    assert list(tmp_path.rglob("*.tmp")) == []


def test_atomic_write_json_overwrite(tmp_path: Path) -> None:
    out = tmp_path / "status.json"
    atomic_write_json(out, {"a": 1})
    atomic_write_json(out, {"b": 2})
    assert json.loads(out.read_text(encoding="utf-8")) == {"b": 2}


# CLI parser validation without torch.

def test_cli_help_exits_zero() -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])
    assert exc_info.value.code == 0


def test_cli_subcommand_help_exits_zero() -> None:
    for command in ("benchmark", "pretrain", "sft", "eval-chat", "export-fp16"):
        with pytest.raises(SystemExit) as exc_info:
            main([command, "--help"])
        assert exc_info.value.code == 0


def test_cli_no_command_exits_error() -> None:
    assert main([]) == 2


@pytest.mark.parametrize("command", ["pretrain", "sft"])
@pytest.mark.parametrize(("option", "value"), [("--grad-accum", "0"), ("--grad-accum", "-1"), ("--micro-batch", "0")])
def test_training_rejects_nonprogressing_batches_before_torch(
    tmp_path: Path, monkeypatch, capsys, command: str, option: str, value: str
) -> None:
    monkeypatch.setattr("inkcat.colab_runner._require_torch", lambda: pytest.fail("reached torch"))
    inputs = ["--train-bin", "unused"] if command == "pretrain" else [
        "--train-jsonl", "unused", "--tokenizer-path", "unused"
    ]
    assert main([command, *inputs, option, value, "--checkpoint-dir", str(tmp_path / "checkpoints"),
                 "--status-file", str(tmp_path / "status.json")]) == 2
    assert option in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_cli_rejects_empty_train_split_and_unusable_sft_length(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr("inkcat.colab_runner._require_torch", lambda: pytest.fail("reached torch"))
    outputs = ["--checkpoint-dir", str(tmp_path / "checkpoints"), "--status-file", str(tmp_path / "status.json")]
    path = _make_train_bin(tmp_path, seq_len=2, num_windows=1)
    assert main(["pretrain", "--train-bin", str(path), "--seq-len", "2", "--val-windows", "1", *outputs]) == 2
    assert "no train windows" in capsys.readouterr().err
    assert main(["sft", "--train-jsonl", "unused", "--tokenizer-path", "unused", "--seq-len", "1", *outputs]) == 2
    assert "--seq-len" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("command", ["pretrain", "sft", "eval-chat"])
def test_cli_checks_vocab_against_selected_model_before_torch(tmp_path: Path, monkeypatch, capsys, command: str) -> None:
    monkeypatch.setattr("inkcat.colab_runner._require_torch", lambda: pytest.fail("reached torch"))
    vocab = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3, "春": 65536}
    args = [command, "--tokenizer-path", str(_write_vocab(tmp_path, vocab)), "--preset", "inkcat-0.2-3b"]
    if command == "eval-chat":
        args.extend(["--checkpoint", "unused"])
    else:
        args.extend(["--checkpoint-dir", str(tmp_path / "checkpoints"), "--status-file", str(tmp_path / "status.json")])
        if command == "pretrain":
            args.extend(["--train-bin", str(_make_train_bin(tmp_path, 2, 2)), "--seq-len", "2", "--val-windows", "1"])
        else:
            args.extend(["--train-jsonl", "unused"])
    assert main(args) == 2
    assert "[0, 65536)" in capsys.readouterr().err
    assert not (tmp_path / "checkpoints").exists()
    assert not (tmp_path / "status.json").exists()


def test_cli_benchmark_presets_invalid() -> None:
    # Invalid --presets entry (wrong number of fields) -> error exit code
    assert main(["benchmark", "--presets", "badentry"]) == 2
    # Unknown preset -> error exit code
    assert main(["benchmark", "--presets", "nope:adamw:64:1"]) == 2


def test_cli_benchmark_presets_valid(tmp_path: Path) -> None:
    pytest.importorskip("torch")

    out = tmp_path / "bench.json"
    assert (
        main(
            [
                "benchmark",
                "--presets",
                "inkcat-0.2-t4-500m:adamw:16:1",
                "--steps",
                "2",
                "--device",
                "cpu",
                "--output",
                str(out),
            ]
        )
        == 0
    )
    assert out.exists()
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["num_entries"] == 1
    assert result["results"][0]["preset"] == "inkcat-0.2-t4-500m"
    assert result["results"][0]["optimizer"] == "adamw"
    assert result["results"][0]["seq_len"] == 16
    assert result["results"][0]["micro_batch"] == 1


def test_cli_benchmark_tiny_preset_real_update_metrics(tmp_path: Path, monkeypatch) -> None:
    pytest.importorskip("torch")
    from dataclasses import replace
    from inkcat.config import MODEL_PRESETS

    name = "inkcat-0.2-bench-cli-tiny"
    monkeypatch.setitem(MODEL_PRESETS, name, replace(
        MODEL_PRESETS["inkcat-0.2-t4-500m"], name=name, vocab_size=32, hidden_size=16, num_layers=1,
        num_attention_heads=2, num_key_value_heads=1, intermediate_size=32, max_position_embeddings=64,
    ))
    out = tmp_path / "tiny_bench.json"
    assert main(["benchmark", "--presets", f"{name}:adamw:16:1", "--steps", "2",
                 "--grad-accum", "2", "--device", "cpu", "--output", str(out)]) == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    item = result["results"][0]
    assert item["preset"] == name and item["finite"] is True and item["param_count"] < 10000
    assert item["optimizer_updates"] == 1 and item["skipped_update_windows"] == 0
    assert item["pending_micro_batches"] == 0 and item["measured_micro_batches"] == 2


# ---------------------------------------------------------------------------
# Real PyTorch tests (skipped without torch)
# ---------------------------------------------------------------------------

def test_init_weights_initial_loss_near_log_vocab() -> None:
    torch = pytest.importorskip("torch")
    from inkcat.config import ModelSpec
    from inkcat.model import InkcatForCausalLM

    spec = ModelSpec(
        name="inkcat-0.2-test-tiny",
        vocab_size=64,
        hidden_size=32,
        num_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        vision_enabled=False,
    )
    torch.manual_seed(0)
    model = InkcatForCausalLM(spec)
    model.eval()
    input_ids = torch.randint(0, spec.vocab_size, (2, 16))
    labels = torch.randint(0, spec.vocab_size, (2, 16))
    with torch.no_grad():
        loss, _ = model(input_ids, labels=labels)
    assert torch.isfinite(loss)
    assert abs(loss.item() - math.log(spec.vocab_size)) <= 2.5, loss.item()


def test_trainer_warmup_step1_nonzero_reaches_peak() -> None:
    torch = pytest.importorskip("torch")
    from inkcat.config import ModelSpec
    from inkcat.model import InkcatForCausalLM
    from inkcat.trainer_t4 import T4TrainConfig, T4Trainer

    spec = ModelSpec(
        name="inkcat-0.2-test-tiny-lr",
        vocab_size=32,
        hidden_size=16,
        num_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=32,
        max_position_embeddings=32,
        tie_word_embeddings=True,
        vision_enabled=False,
    )
    torch.manual_seed(1)
    model = InkcatForCausalLM(spec)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    config = T4TrainConfig(
        model_preset="inkcat-0.2-t4-500m",
        stage="pretrain",
        optimizer="adamw",
        lr=1e-3,
        min_lr=1e-5,
        warmup_steps=4,
        max_steps=20,
        micro_batch_size=1,
        grad_accum_steps=1,
        seq_len=8,
    )
    trainer = T4Trainer(config, model, optimizer=optimizer, device="cpu")
    batch = {
        "input_ids": torch.randint(0, spec.vocab_size, (1, 8)),
        "labels": torch.randint(0, spec.vocab_size, (1, 8)),
    }
    lrs: list[float] = []
    for _ in range(4):
        metrics = trainer.train_step(batch)
        lrs.append(metrics["lr"])
    assert trainer.global_step == 4
    # step 1 gets nonzero LR (peak / warmup_steps)
    assert lrs[0] > 0.0
    assert lrs[0] == pytest.approx(1e-3 / 4, rel=1e-6)
    # step warmup_steps (4th call uses global_step + 1 == 4) reaches peak_lr
    assert lrs[-1] == pytest.approx(1e-3, rel=1e-6)


def test_run_benchmark_entries_finite_metrics(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from inkcat.colab_runner import run_benchmark_entries
    from inkcat.config import ModelSpec

    spec = ModelSpec(
        name="inkcat-0.2-bench-tiny",
        vocab_size=32,
        hidden_size=16,
        num_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=32,
        max_position_embeddings=32,
        tie_word_embeddings=True,
        vision_enabled=False,
    )
    result = run_benchmark_entries(
        [{"spec": spec, "optimizer": "adamw", "seq_len": 8, "micro_batch": 1}],
        steps=3,
        grad_accum=1,
        device="cpu",
    )
    assert result["device"] == "cpu"
    assert result["num_entries"] == 1
    entry = result["results"][0]
    assert entry["oom"] is False
    assert entry["finite"] is True
    assert entry["tok_s"] > 0
    assert entry["sec_per_step"] > 0
    assert entry["param_count"] > 0
    assert entry["optimizer"] == "adamw" and entry["optimizer_impl"] == "AdamW"
    assert entry["optimizer_fused"] is False
    assert math.isfinite(entry["initial_loss"])
    assert math.isfinite(entry["final_loss"])
    assert entry["error"] is None


def _make_pretrain_train_bin(
    tmp_path: Path, seq_len: int = 4, num_windows: int = 8, vocab_size: int = 32
) -> Path:
    return _make_train_bin(
        tmp_path, seq_len=seq_len, num_windows=num_windows, vocab_size=vocab_size
    )


def test_run_pretrain_resume_pruning_and_status(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from inkcat.colab_runner import run_pretrain
    from inkcat.config import ModelSpec

    spec = ModelSpec(
        name="inkcat-0.2-pt-tiny",
        vocab_size=32,
        hidden_size=16,
        num_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=32,
        max_position_embeddings=32,
        tie_word_embeddings=True,
        vision_enabled=False,
    )
    # 10 windows total, 2 held out for validation -> 8 train windows
    train_bin = _make_pretrain_train_bin(
        tmp_path, seq_len=4, num_windows=10, vocab_size=spec.vocab_size
    )
    ckpt_dir = tmp_path / "ckpts"
    status_file = tmp_path / "status.json"

    result1 = run_pretrain(
        spec,
        optimizer="adamw",
        train_bin=train_bin,
        tokenizer_path=None,
        checkpoint_dir=ckpt_dir,
        status_file=status_file,
        seq_len=4,
        micro_batch=2,
        grad_accum=1,
        warmup_steps=0,
        max_steps=2,
        save_every_steps=1,
        eval_every_steps=1,
        val_windows=2,
        keep_checkpoints=2,
        seed=DEFAULT_SEED,
        device="cpu",
    )
    assert result1["step"] == 2
    assert result1["window_cursor"] == 4
    assert (ckpt_dir / "checkpoint_step_000002.pt").exists()
    status1 = json.loads(status_file.read_text(encoding="utf-8"))
    assert status1["state"] == "completed"
    assert status1["quality_passed"] is False
    assert status1["step"] == 2
    assert status1["preset"] == spec.name
    assert status1["optimizer"] == "adamw"
    assert status1["optimizer_impl"] == "AdamW" and status1["optimizer_fused"] is False
    # evaluate() ran (val_windows > 0): val_nll / val_ppl are present
    assert status1["val_nll"] is not None
    assert math.isfinite(status1["val_nll"])
    assert status1["val_ppl"] is not None
    assert math.isfinite(status1["val_ppl"])

    # Resume: must restore step + window_cursor from the latest checkpoint meta
    result2 = run_pretrain(
        spec,
        optimizer="adamw",
        train_bin=train_bin,
        tokenizer_path=None,
        checkpoint_dir=ckpt_dir,
        status_file=status_file,
        seq_len=4,
        micro_batch=2,
        grad_accum=1,
        warmup_steps=0,
        max_steps=4,
        save_every_steps=1,
        eval_every_steps=1,
        val_windows=2,
        keep_checkpoints=2,
        seed=DEFAULT_SEED,
        device="cpu",
    )
    assert result2["step"] == 4
    status2 = json.loads(status_file.read_text(encoding="utf-8"))
    assert status2["optimizer_impl"] == "AdamW" and status2["optimizer_fused"] is False
    assert status2["window_cursor"] == 8, status2
    # 8 train windows (val_windows=2): cursor 8 is exactly epoch 1
    assert status2["epoch"] == 8 // 8
    assert status2["quality_passed"] is False
    assert status2["latest_checkpoint"] is not None
    assert status2["val_nll"] is not None
    assert math.isfinite(status2["val_nll"])

    # Pruning: only keep_checkpoints=2 checkpoints remain
    checkpoints = sorted(ckpt_dir.glob("checkpoint_step_*.pt"))
    assert len(checkpoints) <= 2
    assert checkpoints[-1] == ckpt_dir / "checkpoint_step_000004.pt"


def test_run_sft_loads_pretrain_checkpoint_and_writes_status(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from inkcat.colab_runner import run_pretrain, run_sft
    from inkcat.config import ModelSpec

    spec = ModelSpec(
        name="inkcat-0.2-sft-tiny",
        vocab_size=64,
        hidden_size=16,
        num_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=32,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        vision_enabled=False,
    )
    train_bin = _make_pretrain_train_bin(tmp_path, seq_len=4, num_windows=4)
    ckpt_dir = tmp_path / "pt_ckpts"
    pt_status = tmp_path / "pt_status.json"
    run_pretrain(
        spec,
        optimizer="adamw",
        train_bin=train_bin,
        tokenizer_path=None,
        checkpoint_dir=ckpt_dir,
        status_file=pt_status,
        seq_len=4,
        micro_batch=1,
        grad_accum=1,
        warmup_steps=0,
        max_steps=2,
        save_every_steps=1,
        eval_every_steps=1000,
        val_windows=0,
        keep_checkpoints=2,
        seed=DEFAULT_SEED,
        device="cpu",
    )
    init_checkpoint = ckpt_dir / "checkpoint_step_000002.pt"
    assert init_checkpoint.exists()

    vocab = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3}
    for i, ch in enumerate("春江花月夜子曰学而时习之，。？"):
        vocab[ch] = 4 + i
    vocab_path = tmp_path / "vocab.json"
    vocab_path.write_text(
        json.dumps(
            {"type": "unicode_character", "vocab": vocab, "normalization": "NFC"},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text(
        '{"messages": [{"role": "user", "content": "春江花月夜"}, {"role": "assistant", "content": "春风习习"}]}\n'
        '{"messages": [{"role": "user", "content": "子曰："}, {"role": "assistant", "content": "学而时习之"}]}\n'
        '{"messages": [{"role": "user", "content": "月落"}, {"role": "assistant", "content": "乌啼"}]}\n'
        '{"messages": [{"role": "user", "content": "江南"}, {"role": "assistant", "content": "好风景"}]}\n',
        encoding="utf-8",
    )
    val_jsonl = tmp_path / "val.jsonl"
    val_jsonl.write_text(
        '{"messages": [{"role": "user", "content": "寒山"}, {"role": "assistant", "content": "暮色"}]}\n',
        encoding="utf-8",
    )

    sft_dir = tmp_path / "sft_ckpts"
    sft_status = tmp_path / "sft_status.json"
    result = run_sft(
        spec,
        optimizer="adamw",
        train_jsonl=train_jsonl,
        val_jsonl=val_jsonl,
        tokenizer_path=vocab_path,
        init_checkpoint=init_checkpoint,
        checkpoint_dir=sft_dir,
        status_file=sft_status,
        seq_len=16,
        micro_batch=1,
        grad_accum=1,
        warmup_steps=0,
        max_steps=2,
        save_every_steps=1,
        eval_every_steps=1000,
        keep_checkpoints=2,
        seed=DEFAULT_SEED,
        device="cpu",
    )
    assert result["step"] == 2
    status = json.loads(sft_status.read_text(encoding="utf-8"))
    assert status["state"] == "completed"
    assert status["optimizer_impl"] == "AdamW" and status["optimizer_fused"] is False
    assert status["quality_passed"] is False
    assert status["val_nll"] is not None
    assert math.isfinite(status["val_nll"])
    assert status["val_ppl"] is not None
    assert math.isfinite(status["val_ppl"])
    assert isinstance(status["samples"], list)
    assert len(status["samples"]) == 4
    assert all(isinstance(sample, str) for sample in status["samples"])


def test_run_eval_chat_and_export_fp16_end_to_end(tmp_path: Path, monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    import inkcat.colab_runner as cr_mod
    from inkcat.config import ModelSpec
    from inkcat.model import InkcatForCausalLM

    spec = ModelSpec(
        name="inkcat-0.2-eval-tiny",
        vocab_size=64,
        hidden_size=16,
        num_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=32,
        max_position_embeddings=64,
        tie_word_embeddings=True,
        vision_enabled=False,
    )
    monkeypatch.setitem(cr_mod.MODEL_PRESETS, spec.name, spec)

    vocab = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3}
    for i, ch in enumerate("春江花月夜子曰学而时习之，。？"):
        vocab[ch] = 4 + i
    vocab_path = _write_vocab(tmp_path, vocab)

    torch.manual_seed(7)
    model = InkcatForCausalLM(spec)
    ckpt_path = tmp_path / "sft_ckpt.pt"
    torch.save(
        {
            "schema_version": "inkcat-t4-checkpoint-v1",
            "step": 12,
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer_state_dict": {"state": {}, "param_groups": []},
            "scaler_state_dict": {"scale": 1.0},
        },
        ckpt_path,
    )

    eval_out = tmp_path / "eval_report.json"
    report = run_eval_chat(
        checkpoint=ckpt_path,
        tokenizer_path=vocab_path,
        preset=spec.name,
        output=eval_out,
        max_new_tokens=6,
        temperature=0.7,
        top_k=8,
        top_p=0.9,
        repetition_penalty=1.15,
        seed=123,
        device="cpu",
    )
    assert eval_out.exists()
    assert report["quality_passed"] is False
    assert report["summary"]["num_prompts"] == 4
    assert len(report["items"]) == 4

    fp16_out = tmp_path / "model_fp16.pt"
    cfg_out = tmp_path / "model_config.json"
    export_summary = export_fp16_weights(
        checkpoint=ckpt_path,
        output=fp16_out,
        preset=spec.name,
        config_output=cfg_out,
    )
    assert fp16_out.exists()
    assert cfg_out.exists()
    assert export_summary["step"] == 12
    assert export_summary["num_tensors"] > 0
    assert export_summary["param_count"] > 0
    assert export_summary["bytes"] > 0

    exported = torch.load(fp16_out, map_location="cpu", weights_only=True)
    assert exported["schema_version"] == "inkcat-0.2-fp16-v1"
    assert "optimizer_state_dict" not in exported
    assert "scaler_state_dict" not in exported
    for v in exported["model_state_dict"].values():
        if v.is_floating_point():
            assert v.dtype == torch.float16

    reloaded = InkcatForCausalLM(spec)
    reloaded.load_state_dict(exported["model_state_dict"], strict=False)
    cfg = json.loads(cfg_out.read_text(encoding="utf-8"))
    assert cfg["dtype"] == "float16"
    assert cfg["vocab_size"] == spec.vocab_size

    prompts_jsonl = tmp_path / "prompts.jsonl"
    prompts_jsonl.write_text(
        '{"task": "compose_poem", "prompt": "春江花月夜"}\n'
        '{"task": "revise_poem", "prompt": "润色此句"}\n',
        encoding="utf-8",
    )
    task_report = run_eval_chat(
        checkpoint=ckpt_path,
        tokenizer_path=vocab_path,
        preset=spec.name,
        prompts_jsonl=prompts_jsonl,
        max_new_tokens=3,
        device="cpu",
    )
    assert [item["category"] for item in task_report["items"]] == [
        "compose_poem",
        "revise_poem",
    ]
