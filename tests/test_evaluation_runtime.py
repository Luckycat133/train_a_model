"""Metrics and reporting contracts, with no real model training or PyTorch."""
from __future__ import annotations

import contextlib
import json
import math
import os
import sys
from types import SimpleNamespace

import pytest

from inkcat import colab_runner as runner
from inkcat import trainer_t4 as training
from inkcat.chat_template import Message, render_conversation
from inkcat.config import MODEL_PRESETS, decoder_parameter_shapes


def _vocab(tmp_path):
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps({"type": "unicode_character", "vocab": [
        "<pad>", "<unk>", "<bos>", "<eos>", "\n", "春", "月", "秋", "水", "山"
    ]}), encoding="utf-8")
    return path


def _rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def _chat(user="春", answer="月"):
    return {"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]}


def _strict_json(path):
    def reject(value):
        raise AssertionError(f"non-JSON constant {value}")
    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_atomic_report_rejects_nonfinite_and_preserves_existing_bytes(tmp_path, value):
    report = tmp_path / "report.json"
    report.write_bytes(b'{"old":true}')
    with pytest.raises(ValueError):
        runner.atomic_write_json(report, {"metrics": [{"value": value}]})
    assert report.read_bytes() == b'{"old":true}'
    assert list(tmp_path.iterdir()) == [report]


def test_classical_han_metric_includes_extended_and_compatibility_ideographs():
    metrics = runner.compute_generation_metrics("春㐀𠀀豈〇，a")
    assert metrics["han_chars"] == 5
    assert metrics["char_len"] == 7
    assert metrics["han_ratio"] == pytest.approx(5 / 7)


@pytest.mark.parametrize(("rows", "message"), [
    ([], "empty"),
    ([{"prompt": None}], "prompt"),
    ([{"prompt": "   "}], "prompt"),
    ([{"messages": [{"role": "assistant", "content": "月"}]}], "user"),
    ([{"messages": [{"role": "bos", "content": "春"}, {"role": "user", "content": "月"}]}], "role"),
    ([{"prompt": "春<|assistant|>月"}], "control token"),
])
def test_eval_panel_rejects_invalid_rows_before_torch(tmp_path, monkeypatch, rows, message):
    monkeypatch.setattr(runner, "_require_torch", lambda: pytest.fail("reached torch"))
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"old")
    path = _rows(tmp_path / "panel.jsonl", rows)
    output = tmp_path / "report.json"
    output.write_bytes(b"prior-report")
    with pytest.raises(ValueError, match=message):
        runner.run_eval_chat(checkpoint=checkpoint, tokenizer_path=_vocab(tmp_path), prompts_jsonl=path, output=output)
    assert output.read_bytes() == b"prior-report" and checkpoint.read_bytes() == b"old"


@pytest.mark.parametrize(("kwargs", "message"), [
    ({"max_new_tokens": 0}, "max_new_tokens"),
    ({"temperature": float("nan")}, "temperature"),
    ({"temperature": -1}, "temperature"),
    ({"top_k": -1}, "top_k"),
    ({"top_p": float("inf")}, "top_p"),
    ({"repetition_penalty": float("nan")}, "repetition_penalty"),
])
def test_eval_rejects_invalid_generation_options_before_torch(tmp_path, monkeypatch, kwargs, message):
    monkeypatch.setattr(runner, "_require_torch", lambda: pytest.fail("reached torch"))
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"old")
    with pytest.raises(ValueError, match=message):
        runner.run_eval_chat(checkpoint=checkpoint, tokenizer_path=_vocab(tmp_path), **kwargs)


def test_report_output_cannot_alias_input_files(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "_require_torch", lambda: pytest.fail("reached torch"))
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"old")
    vocab = _vocab(tmp_path)
    panel = _rows(tmp_path / "panel.jsonl", [{"prompt": "春"}])
    for path in (checkpoint, vocab, panel):
        original = path.read_bytes()
        with pytest.raises(ValueError, match="output.*input"):
            runner.run_eval_chat(checkpoint=checkpoint, tokenizer_path=vocab, prompts_jsonl=panel, output=path)
        assert path.read_bytes() == original
    hardlink = tmp_path / "alias.json"
    os.link(vocab, hardlink)
    with pytest.raises(ValueError, match="output.*input"):
        runner.run_eval_chat(checkpoint=checkpoint, tokenizer_path=vocab, prompts_jsonl=panel, output=hardlink)
    with pytest.raises(ValueError, match="output.*input"):
        runner.export_fp16_weights(checkpoint=checkpoint, output=tmp_path / "export.pt", config_output=checkpoint)
    assert checkpoint.read_bytes() == b"old"
    train = tmp_path / "train.bin"
    train.write_bytes(b"\x01\x00" * 30)
    with pytest.raises(ValueError, match="output.*input"):
        runner.run_pretrain(MODEL_PRESETS["inkcat-0.2-t4-500m"], optimizer="adamw",
                            train_bin=train, checkpoint_dir=tmp_path / "ckpts", status_file=train,
                            seq_len=4, val_windows=1)
    assert train.read_bytes() == b"\x01\x00" * 30


class _Tokens:
    def __init__(self, ids):
        self.ids = ids

    def tolist(self):
        return list(self.ids)


class _Generated:
    def __init__(self, ids):
        self.ids = ids
        self.shape = (1, len(ids))

    def __getitem__(self, index):
        if isinstance(index, tuple):
            row, slc = index
            assert row == 0
            return _Tokens(self.ids[slc])
        assert index == 0
        return _Tokens(self.ids)


class _Loss:
    def __init__(self, value, backward=None):
        self.value = value
        self.record_backward = backward

    def detach(self):
        return self

    def __float__(self):
        return float(self.value)

    def __truediv__(self, divisor):
        return _Loss(self.value / divisor, self.record_backward)

    def __mul__(self, factor):
        return _Loss(self.value * factor, self.record_backward)

    def backward(self):
        self.record_backward.append(self.value)


@pytest.fixture
def offline_runner(monkeypatch, tmp_path):
    """Run actual orchestration using only injected numerical-boundary responses."""
    vocab_path = _vocab(tmp_path)
    tokenizer = runner.UnicodeCharTokenizer.from_file(vocab_path)
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"placeholder")
    # Stub the exact model tensor layout without allocating production weights.
    state = {name: SimpleNamespace(shape=shape) for name, shape in
             decoder_parameter_shapes(MODEL_PRESETS["inkcat-0.2-t4-500m"]).items()}
    records = SimpleNamespace(
        state=state, payload={"model_state_dict": state},
        loaded=[], generated=[], losses=[], train_loss=1.0, validation_loss=lambda tokens: float(tokens),
        output_ids=[tokenizer.vocab["春"], tokenizer.unk_id, 16384, tokenizer.vocab["<|assistant|>"], tokenizer.eos_id],
    )
    torch = SimpleNamespace(manual_seed=lambda *a: None, tensor=lambda seq, **k: seq,
                            long=object(), no_grad=contextlib.nullcontext,
                            load=lambda *a, **k: records.payload)
    def load(handle, *, map_location, weights_only, mmap):
        assert mmap is False and handle.tell() == 0
        assert os.path.samestat(os.fstat(handle.fileno()), checkpoint.stat())
        assert handle.read() == b"placeholder"
        records.loaded.append((handle, map_location, weights_only))
        return records.payload
    torch.load = load

    class Model:
        def __init__(self, spec):
            self.training = True

        def to(self, device):
            return self

        def state_dict(self):
            return records.state

        def load_state_dict(self, state, *, strict):
            records.loaded.append(strict)
            return [], []

        def eval(self):
            self.training = False

        def train(self):
            self.training = True

        def __call__(self, input_ids, *, labels, chunk_size):
            tokens = sum(value != -100 for row in labels for value in row[1:])
            loss = records.validation_loss(tokens)
            records.losses.append((tokens, loss))
            return _Loss(loss), None

        def generate(self, inputs, **kwargs):
            prompt = list(inputs[0])
            records.generated.append(prompt)
            return _Generated(prompt + list(records.output_ids))

    class Trainer:
        def __init__(self, config, model, optimizer, device):
            self.global_step = 0
            self.optimizer = optimizer

        def train_step(self, batch):
            self.global_step += 1
            rows = batch["labels"] if isinstance(batch, dict) else [feature["labels"] for feature in batch]
            tokens = sum(label != -100 for row in rows for label in row[1:])
            return {"loss": records.train_loss, "tok_s": 1., "peak_vram_mb": 0., "tokens": tokens, "stepped": True}

        def save_checkpoint(self, path, *, step, meta, exclusive=False):
            assert exclusive is True
            path.write_bytes(b"published")
            return path

    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "inkcat.model", SimpleNamespace(InkcatForCausalLM=Model))
    monkeypatch.setattr(runner, "torch", torch)
    monkeypatch.setattr(runner, "_HAS_TORCH", True)
    # Numeric value validation is exercised by the real CPU artifact suite;
    # this fixture continues to test orchestration and exact structural checks.
    monkeypatch.setattr(runner, "validate_weight_tensors", lambda *a, **k: None)
    monkeypatch.setattr(runner, "T4Trainer", Trainer)
    monkeypatch.setattr(runner, "build_t4_optimizer", lambda *a, **k: SimpleNamespace(param_groups=[{"lr": .001}]))
    monkeypatch.setattr(runner, "ChatSFTBatchCollator", lambda **k: lambda x: x)
    status, ckpts = tmp_path / "status.json", tmp_path / "ckpts"
    train = _rows(tmp_path / "train.jsonl", [_chat("山", "秋")])
    val = _rows(tmp_path / "val.jsonl", [_chat(answer="月"), _chat(answer="月秋水山")])
    packed = tmp_path / "train.bin"
    packed.write_bytes(b"".join(i.to_bytes(2, "little") for i in range(1, 31)))
    spec = MODEL_PRESETS["inkcat-0.2-t4-500m"]

    def session(stage):
        settings = dict(optimizer="adamw", checkpoint_dir=ckpts, status_file=status, seq_len=32 if stage == "sft" else 4,
                        micro_batch=1, grad_accum=1, max_steps=1, eval_every_steps=1, device="cpu")
        if stage == "sft":
            return runner.run_sft(spec, train_jsonl=train, val_jsonl=val, tokenizer_path=vocab_path,
                                  init_checkpoint=None, **settings)
        return runner.run_pretrain(spec, train_bin=packed, val_windows=2, **settings)

    return records, tokenizer, vocab_path, checkpoint, status, ckpts, session


def test_eval_uses_multiturn_context_not_reference_and_counts_hidden_tokens(offline_runner, tmp_path):
    records, tokenizer, vocab, checkpoint, _, _, _ = offline_runner
    messages = [
        {"role": "user", "content": "春"}, {"role": "assistant", "content": "月"},
        {"role": "user", "content": "秋"}, {"role": "assistant", "content": "水山"},
    ]
    panel = _rows(tmp_path / "panel.jsonl", [{"task": "chat", "messages": messages}])
    output = tmp_path / "report.json"
    result = runner.run_eval_chat(checkpoint=checkpoint, tokenizer_path=vocab, prompts_jsonl=panel,
                                  output=output, max_new_tokens=8, device="cpu")
    expected_prompt = render_conversation([Message(**m) for m in messages[:-1]], enable_thinking=False,
                                          add_generation_prompt=True)
    assert records.generated == [tokenizer.encode(expected_prompt)]
    assert records.loaded[0][1:] == ("cpu", True) and records.loaded[1] is True
    item = result["items"][0]
    assert item["prompt"] == "秋" and item["response"] == "春"
    assert item["han_ratio"] == 1.0
    assert item["generated_tokens"] == 5 and item["decoded_tokens"] == 1
    assert item["unknown_tokens"] == 2 and item["control_tokens"] == 1
    assert item["text_token_ratio"] == pytest.approx(.25)
    assert result["summary"]["text_token_ratio"] == pytest.approx(.25)
    assert result["quality_passed"] is False
    assert _strict_json(output) == result


def test_eval_rejects_partial_checkpoint_before_generation(offline_runner, tmp_path):
    records, _, vocab, checkpoint, _, _, _ = offline_runner
    records.payload = {"model_state_dict": {}}
    output = tmp_path / "report.json"
    output.write_bytes(b"prior")
    with pytest.raises(ValueError, match="model state"):
        runner.run_eval_chat(checkpoint=checkpoint, tokenizer_path=vocab, output=output, device="cpu")
    assert records.generated == [] and output.read_bytes() == b"prior"


def test_sft_validation_weights_actual_next_token_targets(offline_runner):
    records, _, _, _, status, _, session = offline_runner
    records.validation_loss = lambda tokens: 1.0 if tokens == 2 else 3.0
    result = session("sft")
    assert records.losses == [(2, 1.), (5, 3.)]
    expected = (2 * 1.0 + 5 * 3.0) / 7
    assert result["val_nll"] == pytest.approx(expected)
    assert result["val_ppl"] == pytest.approx(math.exp(expected))
    report = _strict_json(status)
    assert report["val_tokens"] == 7 and report["val_examples"] == 2
    assert report["val_step"] == 1
    assert report["quality_passed"] is False
    assert report["samples_step"] == 1 and len(report["samples_metrics"]) == 4
    assert all(item["unknown_tokens"] == 2 for item in report["samples_metrics"])
    assert report["tokens_seen_basis"] == "shifted_targets" and report["session_target_tokens"] == 2


@pytest.mark.parametrize(("loss", "expected"), [(25.0, math.exp(25.0)), (1000.0, None)])
def test_perplexity_is_not_silently_capped(offline_runner, loss, expected):
    records, _, _, _, status, _, session = offline_runner
    records.validation_loss = lambda _: loss
    result = session("pretrain")
    assert result["val_nll"] == loss
    if expected is None:
        assert result["val_ppl"] is None
        assert _strict_json(status)["val_ppl_overflow"] is True
    else:
        assert result["val_ppl"] == pytest.approx(expected)
        assert _strict_json(status)["val_ppl_overflow"] is False


@pytest.mark.parametrize("stage", ["pretrain", "sft"])
def test_nonfinite_validation_records_failed_status_with_durable_checkpoint(offline_runner, stage):
    records, _, _, _, status, ckpts, session = offline_runner
    records.validation_loss = lambda _: float("nan")
    with pytest.raises((ValueError, RuntimeError), match="non-finite"):
        session(stage)
    report = _strict_json(status)
    assert report["state"] == "failed" and report["val_nll"] is None
    assert report["checkpoint_step"] == 1
    assert (ckpts / "checkpoint_step_000001.pt").exists()


def test_nonfinite_training_metrics_do_not_publish_a_new_checkpoint(offline_runner):
    records, _, _, _, status, ckpts, session = offline_runner
    records.train_loss = float("inf")
    with pytest.raises((ValueError, RuntimeError), match="non-finite"):
        session("pretrain")
    report = _strict_json(status)
    assert report["state"] == "failed" and report["train_loss"] is None
    assert report["checkpoint_step"] is None
    assert not list(ckpts.glob("*.pt"))


class _Labels:
    """Tiny shape/count substitute, not an ML tensor or numerical backend."""
    def __init__(self, rows):
        self.rows = rows

    def to(self, device):
        return self

    @property
    def shape(self):
        return (len(self.rows), len(self.rows[0]))

    def __getitem__(self, index):
        row, columns = index
        return _Labels([values[columns] for values in self.rows[row]])

    def __ne__(self, ignored):
        count = sum(value != ignored for row in self.rows for value in row)
        return SimpleNamespace(sum=lambda: SimpleNamespace(item=lambda: count))


def test_trainer_metrics_and_backward_scaling_both_weight_shifted_targets(monkeypatch):
    backward = []
    losses = iter([1., 3.])
    trainer = object.__new__(training.T4Trainer)
    trainer.config = training.T4TrainConfig(model_preset="inkcat-0.2-t4-500m", grad_accum_steps=2)
    trainer.device = "cpu"
    trainer.is_cuda = False
    trainer.scaler = None
    trainer.global_step = trainer._micro_step = trainer._running_tokens = trainer._step_tokens = 0
    trainer._pending_micro_steps = trainer._update_attempts = trainer._skipped_updates = 0
    trainer._loss_normalizer = 1
    trainer._running_loss_sum = trainer._step_loss_sum = 0.
    trainer._start_time = 0.
    trainer._checkpoint_restore_failed = False
    trainer._training_step_failed = False
    normalized = []
    parameter = SimpleNamespace(grad=SimpleNamespace(mul_=lambda factor: normalized.append(factor)))

    class Model:
        def train(self):
            pass

        def __call__(self, *args, **kwargs):
            return _Loss(next(losses), backward), None

        def parameters(self):
            return [parameter]

    trainer.model = Model()
    trainer.optimizer = SimpleNamespace(param_groups=[{"lr": .001, "params": [parameter]}], step=lambda: None,
                                        zero_grad=lambda **k: None)
    monkeypatch.setattr(training, "torch", SimpleNamespace(
        no_grad=contextlib.nullcontext, nn=SimpleNamespace(utils=SimpleNamespace(clip_grad_norm_=lambda *a: 1.0))
    ))
    first = _Labels([[5, 1, 2]])
    second = _Labels([[3, 4, 5, 6, 7]])
    one = trainer.train_step({"input_ids": first, "labels": first})
    two = trainer.train_step({"input_ids": second, "labels": second})
    assert one["tokens"] == 2 and two["tokens"] == 4
    assert two["loss"] == two["avg_loss"] == pytest.approx((2 * 1. + 4 * 3.) / 6)
    normalizer = trainer.config.micro_batch_size * trainer.config.seq_len * trainer.config.grad_accum_steps
    assert backward == pytest.approx([2. / normalizer, 12. / normalizer])
    assert normalized == pytest.approx([normalizer / 6])
    assert two["applied_tokens"] == 6


def test_legacy_token_counter_migration_is_explicit():
    from inkcat.evaluation import resume_token_accounting
    assert resume_token_accounting({}, stage="pretrain", cursor=3, seq_len=4, tokens_seen=15) == (12, "shifted_targets")
    assert resume_token_accounting({}, stage="pretrain", cursor=3, seq_len=4, tokens_seen=14) == (14, "legacy_plus_shifted_targets")
    assert resume_token_accounting({"tokens_seen_basis": "shifted_targets"}, stage="pretrain",
                                   cursor=3, seq_len=4, tokens_seen=12) == (12, "shifted_targets")
    assert resume_token_accounting({"resume_context": {}}, stage="sft", cursor=3, seq_len=4,
                                   tokens_seen=7) == (7, "shifted_targets")
    assert resume_token_accounting({}, stage="sft", cursor=3, seq_len=4,
                                   tokens_seen=7) == (7, "legacy_plus_shifted_targets")


def test_validation_zero_targets_do_not_fabricate_zero_loss():
    from inkcat.evaluation import validation_metrics
    empty = validation_metrics([(0.0, 0)])
    assert empty == {"val_nll": None, "val_ppl": None, "val_tokens": 0,
                     "val_examples": 0, "val_ppl_overflow": False}
    valid = validation_metrics([(0.0, 0), (3.0, 2)])
    assert valid["val_nll"] == 3 and valid["val_tokens"] == 2 and valid["val_examples"] == 1


def test_eval_preserves_legacy_single_content_prompt_and_category_aggregation(offline_runner, tmp_path):
    records, _, vocab, checkpoint, _, _, _ = offline_runner
    panel = _rows(tmp_path / "panel.jsonl", [
        {"task": "compose_poem", "messages": [{"content": "春"}]},
        {"category": "chat", "prompt": "月"},
    ])
    report = runner.run_eval_chat(checkpoint=checkpoint, tokenizer_path=vocab, prompts_jsonl=panel,
                                  max_new_tokens=8, device="cpu")
    assert len(records.generated) == 2
    assert [item["prompt"] for item in report["items"]] == ["春", "月"]
    assert report["by_category"]["chat"]["num_prompts"] == 1
    assert report["by_category"]["compose_poem"]["num_prompts"] == 1
    assert report["summary"]["unknown_tokens"] == 4


def test_eval_context_budget_checked_before_torch(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "_require_torch", lambda: pytest.fail("reached torch"))
    panel = _rows(tmp_path / "panel.jsonl", [{"prompt": "春"}])
    with pytest.raises(ValueError, match="context limit"):
        runner.run_eval_chat(checkpoint=tmp_path / "unused.pt", tokenizer_path=_vocab(tmp_path),
                             prompts_jsonl=panel, max_new_tokens=2048)


def test_benchmark_nonfinite_result_is_explicit_and_serializable(monkeypatch, tmp_path):
    torch = SimpleNamespace(cuda=SimpleNamespace(), __version__="stub", version=SimpleNamespace(cuda=None))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(runner, "torch", torch)
    monkeypatch.setattr(runner, "_HAS_TORCH", True)
    monkeypatch.setattr(runner, "_benchmark_one", lambda **kwargs: {
        "initial_loss": float("nan"), "final_loss": float("inf"), "tok_s": 2.0,
        "finite": False, "oom": False,
    })
    result = runner.run_benchmark_entries([{"spec": MODEL_PRESETS["inkcat-0.2-t4-500m"]}], device="cpu")
    item = result["results"][0]
    assert item["initial_loss"] is None and item["final_loss"] is None
    assert item["finite"] is False and "non-finite" in item["error"]
    assert result["num_finite_entries"] == 0 and result["quality_passed"] is False
    output = tmp_path / "benchmark.json"
    runner.atomic_write_json(output, result)
    assert _strict_json(output) == result


@pytest.mark.parametrize("kwargs", [{"steps": 0}, {"grad_accum": 0}, {"chunk_size": 0}])
def test_benchmark_bad_measurement_budget_fails_before_torch(monkeypatch, kwargs):
    monkeypatch.setattr(runner, "_require_torch", lambda: pytest.fail("reached torch"))
    with pytest.raises(ValueError, match="benchmark"):
        runner.run_benchmark_entries([{"spec": MODEL_PRESETS["inkcat-0.2-t4-500m"]}], **kwargs)


@pytest.mark.parametrize("bad_ids",[[],[-1],[16576],[4.5]])
def test_eval_invalid_generated_suffix_preserves_prior_report(offline_runner,tmp_path,bad_ids):
    records, _, vocab, checkpoint, _, _, _ = offline_runner
    records.output_ids=bad_ids
    output=tmp_path/"prior-report.json"
    output.write_bytes(b"prior report")
    with pytest.raises(RuntimeError,match="generation output"):
        runner.run_eval_chat(checkpoint=checkpoint,tokenizer_path=vocab,output=output,
                             max_new_tokens=8,device="cpu")
    assert output.read_bytes()==b"prior report"
