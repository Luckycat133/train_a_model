"""Dataset-source identity, bounded physical lines, and real CPU packed batches."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import random
import subprocess
import sys

import pytest

from inkcat import colab_runner as runner
from inkcat import evaluation
from inkcat import training_data as td
from inkcat.data import _hashing_lines, audit_jsonl_dataset


def _packed(path, tokens):
    path.write_bytes(b"".join(int(i).to_bytes(2, "little") for i in tokens))
    return path


def _vocab(path, chars="春月秋水山"):
    path.write_text(json.dumps({"type": "unicode_character",
                                "vocab": ["<pad>", "<unk>", "<bos>", "<eos>", *chars, "\n"]},
                               ensure_ascii=False), encoding="utf-8")
    return path


def _row(user, assistant):
    return json.dumps({"messages": [{"role": "user", "content": user},
                                    {"role": "assistant", "content": assistant}]}, ensure_ascii=False)


@pytest.mark.skipif(not hasattr(os, "mkfifo") or not hasattr(os, "O_NONBLOCK"), reason="POSIX FIFO race")
def test_regular_source_replaced_by_fifo_never_hangs_open(tmp_path):
    path = _packed(tmp_path / "train.bin", [1, 2, 3])
    code = r"""
from pathlib import Path
import os, sys
from inkcat.training_data import PackedTokenWindowIndex
path = Path(sys.argv[1])
index = PackedTokenWindowIndex(path, 2)
original = index._snapshot.check
changed = False
def race(info=None):
    global changed
    original(info)
    if info is None and not changed:
        changed = True
        path.rename(path.with_suffix(".original"))
        os.mkfifo(path)
index._snapshot.check = race
try:
    index.read_window(0)
except ValueError as exc:
    assert "changed" in str(exc)
    print("rejected without waiting")
else:
    raise AssertionError("source was accepted")
"""
    # Baseline blocks opening the FIFO; process timeout is only a test guard.
    result = subprocess.run([sys.executable, "-c", code, str(path)], text=True,
                            capture_output=True, timeout=2, check=True)
    assert "rejected without waiting" in result.stdout


class _BoundedOnlyReader(io.BytesIO):
    """Force arbitrary block boundaries, including CRLF split across reads."""
    def __init__(self, content, maximum=7):
        super().__init__(content)
        self.maximum = maximum
        self.read_sizes = []

    def __iter__(self):
        raise AssertionError("newline iteration can load an entire CR-only corpus")

    def read(self, size=-1):
        assert 0 < size <= 1024 * 1024, "read must be bounded"
        self.read_sizes.append(size)
        return super().read(min(size, self.maximum))


@pytest.mark.parametrize("block", [1, 2, 7, 63])
def test_physical_lines_stream_cr_lf_crlf_and_hash_exact_bytes(block):
    payload = b"abc\r\n\rdef\n\n" + b"x" * 2000 + b"\r\nend\r"
    handle = _BoundedOnlyReader(payload, maximum=block)
    digest = hashlib.sha256()
    assert list(_hashing_lines(handle, digest)) == [b"abc", b"", b"def", b"", b"x" * 2000, b"end"]
    assert digest.hexdigest() == hashlib.sha256(payload).hexdigest()
    assert len(handle.read_sizes) > 1


def test_mixed_cr_only_sft_keeps_line_numbers_and_exact_source_hash(tmp_path, monkeypatch):
    vocab = runner.UnicodeCharTokenizer.from_file(_vocab(tmp_path / "vocab.json"))
    path = tmp_path / "train.jsonl"
    payload = (_row("春", "月") + "\r\r" + _row("秋", "水") + "\r\n" + _row("山", "春")).encode()
    path.write_bytes(payload)
    part = td.load_sft_partition(path, vocab, 32)
    assert part.report["source_sha256"] == hashlib.sha256(payload).hexdigest()
    assert part.report["total_examples"] == 3
    path.write_bytes(payload + b"\r{bad}")
    with pytest.raises(ValueError, match=r"train.jsonl:5"):
        td.load_sft_partition(path, vocab, 32)


@pytest.mark.parametrize("target", ["train_during_val", "val_during_train"])
def test_joint_sft_source_identity_rechecked_across_partitions(tmp_path, monkeypatch, target):
    tok = runner.UnicodeCharTokenizer.from_file(_vocab(tmp_path / "vocab.json"))
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    train.write_text(_row("春", "月"), encoding="utf-8")
    val.write_text(_row("秋", "水"), encoding="utf-8")
    original = tok.encode_chat
    changed = False

    def encode(messages, **kwargs):
        nonlocal changed
        trigger = "秋" if target == "train_during_val" else "春"
        if not changed and messages[0].content == trigger:
            changed = True
            path = train if target == "train_during_val" else val
            replacement = path.with_suffix(".new")
            replacement.write_text(_row("山", "秋"), encoding="utf-8")
            os.replace(replacement, path)
        return original(messages, **kwargs)

    monkeypatch.setattr(tok, "encode_chat", encode)
    with pytest.raises(ValueError, match="changed"):
        td.prepare_sft_partitions(train, val, tok, 32)


def test_vocab_change_during_packed_preflight_is_rejected(tmp_path, monkeypatch):
    vocab = _vocab(tmp_path / "vocab.json")
    packed = _packed(tmp_path / "train.bin", [4, 5, 6, 7, 8, 4])
    old_preflight = runner.PackedTokenWindowIndex.preflight

    def change_vocab(self, *args, **kwargs):
        result = old_preflight(self, *args, **kwargs)
        _vocab(vocab, "月春秋水山")
        return result

    monkeypatch.setattr(runner.PackedTokenWindowIndex, "preflight", change_vocab)
    with pytest.raises(ValueError, match="changed"):
        runner._prepare_packed_data(runner.MODEL_PRESETS["inkcat-0.2-t4-500m"], packed, 2, 0, 7, vocab)


def test_eval_panel_snapshot_refuses_source_changed_during_parse(tmp_path, monkeypatch):
    path = tmp_path / "eval.jsonl"
    path.write_text('{"prompt":"春"}\n{"prompt":"月"}\n', encoding="utf-8")
    old = evaluation._panel_row
    changed = False

    def change(row):
        nonlocal changed
        if not changed:
            changed = True
            new = path.with_suffix(".new")
            new.write_text('{"prompt":"秋"}\n', encoding="utf-8")
            os.replace(new, path)
        return old(row)

    monkeypatch.setattr(evaluation, "_panel_row", change)
    with pytest.raises(ValueError, match="changed"):
        evaluation.load_evaluation_panel(path, [])


def test_packed_batch_preserves_historic_seed_order_and_reads_one_snapshot(tmp_path, monkeypatch):
    path = _packed(tmp_path / "train.bin", list(range(30)))
    index = td.PackedTokenWindowIndex(path, 2, val_windows=2, seed=19)
    opened = []
    original = index._snapshot.open

    @contextlib.contextmanager
    def observe():
        opened.append(True)
        with original() as handle:
            yield handle

    monkeypatch.setattr(index._snapshot, "open", observe)
    order = list(range(8))
    random.Random(19).shuffle(order)
    ids = [index.train_window_id(i) for i in range(6, 11)]
    assert ids == [order[i % 8] for i in range(6, 11)]
    assert index.read_sequences(ids) == [list(range(i * 3, i * 3 + 3)) for i in ids]
    assert len(opened) == 1
    with pytest.raises(IndexError, match="window"):
        index.read_sequences([ids[0], 999])
    assert len(opened) == 1


def test_packed_batch_source_replaced_between_windows_never_returns_partial_data(tmp_path, monkeypatch):
    path = _packed(tmp_path / "train.bin", list(range(12)))
    index = td.PackedTokenWindowIndex(path, 2)
    original = index._read_raw_window
    changed = False

    def race(handle, window):
        nonlocal changed
        result = original(handle, window)
        if not changed:
            changed = True
            other = _packed(tmp_path / "other.bin", list(range(12, 24)))
            os.replace(other, path)
        return result

    monkeypatch.setattr(index, "_read_raw_window", race)
    with pytest.raises(ValueError, match="changed"):
        index.read_sequences([0, 1])


def test_regular_symlink_training_inputs_still_supported_but_audit_refuses(tmp_path):
    packed = _packed(tmp_path / "real.bin", [4, 5, 6, 7, 8, 4])
    link = tmp_path / "train.bin"
    link.symlink_to(packed)
    assert td.PackedTokenWindowIndex(link, 2).read_window(0) == ([4, 5], [5, 6])
    vocab = _vocab(tmp_path / "real.json")
    vocab_link = tmp_path / "vocab.json"
    vocab_link.symlink_to(vocab)
    assert runner.UnicodeCharTokenizer.from_file(vocab_link).encode("春")
    source = tmp_path / "raw.jsonl"
    source.write_text('{"id":1,"domain":"classical","content":"春"}\n', encoding="utf-8")
    alias = tmp_path / "alias.jsonl"
    alias.symlink_to(source)
    with pytest.raises(ValueError, match="symlink"):
        audit_jsonl_dataset(alias)


def test_real_packed_runner_reads_per_batch_not_per_window_and_shares_tokens(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from inkcat.config import ModelSpec
    from inkcat.model import InkcatForCausalLM

    spec = ModelSpec("source-batch-tiny", 64, 8, 1, 2, 1, 16, 32, True, False)
    # 10 disjoint four-token windows; real one-step training and two-window eval.
    packed = _packed(tmp_path / "train.bin", range(40))
    open_count = []
    original_open = td._FileSnapshot.open

    @contextlib.contextmanager
    def observed_open(self):
        if self.path == packed:
            open_count.append(True)
        with original_open(self) as handle:
            yield handle

    monkeypatch.setattr(td._FileSnapshot, "open", observed_open)
    actual = InkcatForCausalLM.forward
    arrivals = []

    def observe(self, input_ids, *args, **kwargs):
        labels = kwargs.get("labels")
        if labels is not None:
            arrivals.append((input_ids.detach().clone(), input_ids.data_ptr() == labels.data_ptr()))
        return actual(self, input_ids, *args, **kwargs)

    monkeypatch.setattr(InkcatForCausalLM, "forward", observe)
    result = runner.run_pretrain(spec, optimizer="sgd", train_bin=packed,
                                 checkpoint_dir=tmp_path / "ckpts", status_file=tmp_path / "status.json",
                                 seq_len=3, micro_batch=3, grad_accum=2, max_steps=1,
                                 warmup_steps=0, eval_every_steps=1, val_windows=2, device="cpu")
    index = td.PackedTokenWindowIndex(packed, 3, val_windows=2)
    expected_windows = [index.train_window_id(i) for i in range(6)]
    expected = torch.tensor([[wid*4+j for j in range(4)] for wid in expected_windows])
    torch.testing.assert_close(torch.cat([r[0] for r in arrivals[:2]]), expected)
    # Preflight + two train batches + one val stream; source tensor shared.
    assert (len(arrivals), len(open_count), all(shared for _, shared in arrivals)) == (4, 4, True)
    assert result["tokens_seen"] == 18 and result["step"] == 1


@pytest.mark.parametrize("bad,expected", [
    ('{"id":1,"domain":"classical","content":"\\ud800"}', "valid Unicode"),
    ('{"id":true,"domain":"classical","content":"春"}', "string or integer"),
    ('{"id":1,"domain":"classical","content":"春","meta":{"\\ud800":2}}', "valid Unicode"),
])
def test_audit_rejects_unusable_identifiers_and_invalid_unicode_in_json(tmp_path, bad, expected):
    path = tmp_path / "audit.jsonl"
    path.write_text(bad + '\r{"id":2,"domain":"classical","content":"月"}', encoding="utf-8")
    report = audit_jsonl_dataset(path)
    assert report["total_records"] == 2
    assert report["valid_records"] == 1 and report["error_records"] == 1
    assert "line 1" in report["errors"][0] and expected in report["errors"][0]


@pytest.mark.parametrize("depth", [600, sys.getrecursionlimit() + 20])
def test_deep_json_record_has_physical_line_diagnostic_not_recursion_failure(tmp_path, depth):
    path = tmp_path / "train.jsonl"
    tok = runner.UnicodeCharTokenizer.from_file(_vocab(tmp_path / "vocab.json"))
    path.write_text(_row("春", "月") + '\r\n{"messages":[],"meta":' + '[' * depth + '0' + ']' * depth + '}',
                    encoding="utf-8")
    with pytest.raises(ValueError, match="train.jsonl:2.*nesting"):
        td.load_sft_partition(path, tok, 32)
