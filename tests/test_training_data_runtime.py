"""Data snapshot, partition and preflight regressions without torch/training."""
from __future__ import annotations

import json
import hashlib
import os
from pathlib import Path

import pytest

from inkcat import colab_runner as runner
from inkcat.config import MODEL_PRESETS


def _packed(path: Path, tokens: list[int]) -> Path:
    path.write_bytes(b"".join(token.to_bytes(2, "little") for token in tokens))
    return path


def _vocab(tmp_path: Path) -> Path:
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps({"type": "unicode_character", "normalization": "NFC", "vocab": [
        "<pad>", "<unk>", "<bos>", "<eos>", "\n", "春", "月", "秋", "水", "山", "é",
    ]}), encoding="utf-8")
    return path


def _chat(prompt="春", reply="月"):
    return {"messages": [{"role": "user", "content": prompt},
                         {"role": "assistant", "content": reply}]}


def _rows(path: Path, records) -> Path:
    path.write_text("".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in records), encoding="utf-8")
    return path


def test_packed_index_refuses_same_size_replacement_and_inplace_mutation(tmp_path):
    data = _packed(tmp_path / "train.bin", [1, 2, 3, 4, 5, 6])
    index = runner.PackedTokenWindowIndex(data, 2, vocab_size=32)
    assert index.read_window(0) == ([1, 2], [2, 3])
    alternate = _packed(tmp_path / "other.bin", [9, 8, 7, 6, 5, 4])
    os.replace(alternate, data)
    with pytest.raises(ValueError, match="changed"):
        index.read_window(0)
    fresh = runner.PackedTokenWindowIndex(data, 2)
    with data.open("r+b") as handle:
        handle.write(b"\x01\x00")
    with pytest.raises(ValueError, match="changed"):
        fresh.read_window(0)


def test_packed_cursor_and_window_indices_cannot_be_silently_coerced(tmp_path):
    path = _packed(tmp_path / "train.bin", list(range(12)))
    index = runner.PackedTokenWindowIndex(path, 2, val_windows=1)
    for cursor in (-1, 1.5, True):
        with pytest.raises((ValueError, IndexError), match="cursor"):
            index.train_window_id(cursor)
    with pytest.raises((ValueError, IndexError), match="window"):
        index.read_window(1.5)
    with pytest.raises((ValueError, IndexError), match="val index"):
        index.val_window_id(True)
    with pytest.raises(ValueError, match="seq_len"):
        runner.PackedTokenWindowIndex(path, 2.5)


@pytest.mark.parametrize(("tokens", "message"), [
    ([1, 2, 3, 4, 5, 6, 1, 2, 3], "overlap"),
    ([1, 2, 3, 4, 5, 6, 65535], "token id 65535"),
    ([1, 2, 3, 65535, 5, 6, 7, 8, 9], "token id 65535"),
])
def test_pretrain_preflights_all_tokens_and_held_out_overlap_before_torch(tmp_path, monkeypatch, tokens, message):
    data = _packed(tmp_path / "train.bin", tokens)
    monkeypatch.setattr(runner, "_require_torch", lambda: pytest.fail("reached torch"))
    with pytest.raises(ValueError, match=message):
        runner.run_pretrain(
            MODEL_PRESETS["inkcat-0.2-t4-500m"], optimizer="adamw", train_bin=data,
            checkpoint_dir=tmp_path / "ckpts", status_file=tmp_path / "status.json",
            seq_len=2, val_windows=1,
        )
    assert not (tmp_path / "ckpts").exists() and not (tmp_path / "status.json").exists()


@pytest.mark.parametrize("mode", ["same_path", "hardlink", "separate", "after_cap", "effective_collision"])
def test_sft_split_rejects_train_validation_overlap_before_torch(tmp_path, monkeypatch, mode):
    vocab = _vocab(tmp_path)
    if mode == "effective_collision":
        # Distinct text, identical tokenized and supervised content.
        train = _rows(tmp_path / "train.jsonl", [_chat("甲", "乙")])
        val = _rows(tmp_path / "val.jsonl", [_chat("丙", "丁")])
    else:
        train = _rows(tmp_path / "train.jsonl", [_chat()])
        val = tmp_path / "val.jsonl"
        if mode == "same_path":
            val = train
        elif mode == "hardlink":
            os.link(train, val)
        elif mode == "separate":
            _rows(val, [{"id": "different-metadata", **_chat()}])
        else:
            _rows(val, [_chat("山", "秋")] * 64 + [_chat()])
    monkeypatch.setattr(runner, "_require_torch", lambda: pytest.fail("reached torch"))
    with pytest.raises(ValueError, match="overlap|same (file|source)"):
        runner.run_sft(
            MODEL_PRESETS["inkcat-0.2-t4-500m"], optimizer="adamw", train_jsonl=train,
            val_jsonl=val, tokenizer_path=vocab, init_checkpoint=None,
            checkpoint_dir=tmp_path / "ckpts", status_file=tmp_path / "status.json", seq_len=32,
        )
    assert not (tmp_path / "ckpts").exists() and not (tmp_path / "status.json").exists()


@pytest.mark.parametrize(("bad", "message"), [
    (b'{"messages":[],"messages":[{"role":"user","content":"a"},{"role":"assistant","content":"b"}]}', "duplicate"),
    (b'{"messages":[{"role":"user","content":"a"},{"role":"assistant","content":"b"}],"meta":1e999}', "non-finite"),
    (b'{"messages":[{"role":"user","content":"a"},{"role":"assistant","content":"\xff"}]}', "UTF-8"),
])
def test_sft_jsonl_rejects_ambiguous_or_malformed_record_at_line_number(tmp_path, bad, message):
    tokenizer = runner.UnicodeCharTokenizer.from_file(_vocab(tmp_path))
    data = tmp_path / "train.jsonl"
    good = json.dumps(_chat(), ensure_ascii=False).encode("utf-8")
    data.write_bytes(good + b"\r\n\r\n" + bad + b"\n")
    with pytest.raises(ValueError, match=rf"train.jsonl:3.*{message}"):
        runner._load_sft_features(data, tokenizer, 32)


def test_sft_loader_refuses_source_changed_while_encoding(tmp_path, monkeypatch):
    tokenizer = runner.UnicodeCharTokenizer.from_file(_vocab(tmp_path))
    data = _rows(tmp_path / "train.jsonl", [_chat(), _chat("秋", "水")])
    original = tokenizer.encode_chat
    mutated = False
    def changing_encode(*args, **kwargs):
        nonlocal mutated
        if not mutated:
            mutated = True
            _rows(data, [_chat("月", "春"), _chat("秋", "水")])
        return original(*args, **kwargs)
    monkeypatch.setattr(tokenizer, "encode_chat", changing_encode)
    with pytest.raises(ValueError, match="changed"):
        runner._load_sft_features(data, tokenizer, 32)


def test_tokenizer_declared_normalization_and_public_id_maps_are_guarded(tmp_path):
    path = _vocab(tmp_path)
    tokenizer = runner.UnicodeCharTokenizer.from_file(path)
    spring = tokenizer.encode("春")
    tokenizer.vocab["春"] = 999
    tokenizer.id_to_token[spring[0]] = "坏"
    assert tokenizer.encode("春") == spring
    assert tokenizer.decode(spring) == "春"
    payload = json.loads(path.read_text())
    payload["normalization"] = "NFD"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="normalization"):
        runner.UnicodeCharTokenizer.from_file(path)


def test_packed_preflight_cli_preserves_layout_hash_and_reports_unused_tail(tmp_path, monkeypatch, capsys):
    data = _packed(tmp_path / "train.bin", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    monkeypatch.setattr(runner, "_require_torch", lambda: pytest.fail("reached torch"))
    assert runner.main(["preflight-data", "--train-bin", str(data), "--seq-len", "2", "--val-windows", "1"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["quality_passed"] is False
    assert report["sha256"] == hashlib.sha256(data.read_bytes()).hexdigest()
    assert report["train_windows"] == 2 and report["validation_windows"] == 1
    assert report["unused_tail_tokens"] == 1 and report["unused_transitions"] == 3
    assert report["train_targets_per_epoch"] == 4 and report["validation_targets"] == 2
    assert report["exact_window_overlap_checked"] is True and report["document_disjoint_verified"] is False
    index = runner.PackedTokenWindowIndex(data, 2, val_windows=1, seed=7)
    assert [index.read_window(i) for i in range(index.num_windows)] == [
        ([1, 2], [2, 3]), ([4, 5], [5, 6]), ([7, 8], [8, 9])
    ]
    original = data.read_bytes()
    assert runner.main(["preflight-data", "--train-bin", str(data), "--seq-len", "2", "--val-windows", "1",
                        "--output", str(data)]) == 2
    assert data.read_bytes() == original


def test_packed_preflight_rejects_padded_unmapped_id_when_tokenizer_is_supplied(tmp_path, monkeypatch):
    vocab = _vocab(tmp_path)
    data = _packed(tmp_path / "train.bin", [5, 6, 7, 8, 9, 10, 99])
    monkeypatch.setattr(runner, "_require_torch", lambda: pytest.fail("reached torch"))
    with pytest.raises(ValueError, match="tail token id 99.*tokenizer vocabulary"):
        runner.run_pretrain(MODEL_PRESETS["inkcat-0.2-t4-500m"], optimizer="adamw", train_bin=data,
                            tokenizer_path=vocab, checkpoint_dir=tmp_path / "ckpts",
                            status_file=tmp_path / "status.json", seq_len=2, val_windows=1)


def test_sft_preflight_cli_reports_truncation_unknowns_and_validation_cap_without_changing_features(
    tmp_path, monkeypatch
):
    from inkcat.checkpoints import json_sha256, sft_feature_sha256
    vocab = _vocab(tmp_path)
    train = _rows(tmp_path / "train.jsonl", [_chat("春月秋水山" * 3, "春月秋水山"), _chat("山", "甲")])
    validation = _rows(tmp_path / "val.jsonl", [_chat("春", "月月月月")] * 65)
    output = tmp_path / "report.json"
    monkeypatch.setattr(runner, "_require_torch", lambda: pytest.fail("reached torch"))
    assert runner.main(["preflight-data", "--train-jsonl", str(train), "--val-jsonl", str(validation),
                        "--tokenizer-path", str(vocab), "--seq-len", "4", "--output", str(output)]) == 0
    report = json.loads(output.read_text())
    tokenizer = runner.UnicodeCharTokenizer.from_file(vocab)
    features = runner._load_sft_features(train, tokenizer, 4)
    assert report["train"]["feature_sha256"] == sft_feature_sha256(features)
    assert report["tokenizer"]["tokenizer_sha256"] == json_sha256(tokenizer.vocab)
    assert report["train"]["truncated_examples"] == 2
    assert report["train"]["dropped_supervised_targets"] > 0
    assert report["train"]["all_unknown_reply_examples"] == 1
    assert report["validation"]["total_examples"] == 65
    assert report["validation"]["selected_examples"] == 64 and report["validation"]["excluded_examples"] == 1
    assert report["validation"]["duplicate_examples"] == 64
    assert report["validation"]["selected_supervised_targets"] < report["validation"]["supervised_targets"]
    assert report["exact_encoded_overlap_checked"] is True and report["quality_passed"] is False


def test_generic_jsonl_audit_counts_duplicate_keys_and_bad_utf8_without_losing_byte_hash(tmp_path):
    from inkcat.data import audit_jsonl_dataset
    path = tmp_path / "generic.jsonl"
    payload = (b'{"id":1,"domain":"classical","content":"ok"}\r\n'
               b'{"id":2,"id":3,"domain":"classical","content":"shadowed"}\r'
               b'{"id":4,"domain":"classical","content":"\xff"}\n')
    path.write_bytes(payload)
    report = audit_jsonl_dataset(path)
    assert report["sha256"] == hashlib.sha256(payload).hexdigest()
    assert report["total_records"] == 3 and report["valid_records"] == 1 and report["error_records"] == 2
    assert "line 2" in report["errors"][0] and "duplicate" in report["errors"][0]
    assert "line 3" in report["errors"][1] and "UTF-8" in report["errors"][1]
