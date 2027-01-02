"""Tiny real CPU model materialization and seeded checkpoint setup."""
from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from inkcat import colab_runner as runner
from inkcat.chat_cli import ClassicalChatEngine
from inkcat.config import ModelSpec, decoder_parameter_shapes
from inkcat.model import InkcatForCausalLM
from inkcat.trainer_t4 import T4TrainConfig, T4Trainer

SPEC = ModelSpec("inkcat-materialization-tiny", 64, 16, 1, 2, 1, 32, 128, True, False)
BATCH = {"input_ids": torch.tensor([[4, 5, 6, 7]]), "labels": torch.tensor([[4, 5, 6, 7]])}


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.setitem(runner.MODEL_PRESETS, SPEC.name, SPEC)
    vocab = tmp_path / "vocab.json"
    vocab.write_text(json.dumps({"type": "unicode_character", "vocab": [
        "<pad>", "<unk>", "<bos>", "<eos>", "春", "月", "秋", "山"
    ]}, ensure_ascii=False), encoding="utf-8")
    weights = tmp_path / "weights.pt"
    torch.manual_seed(17)
    torch.save(InkcatForCausalLM(SPEC).state_dict(), weights)
    panel = tmp_path / "panel.jsonl"
    panel.write_text('{"prompt":"春"}\n', encoding="utf-8")
    packed = tmp_path / "train.bin"
    packed.write_bytes(b"".join(i.to_bytes(2, "little") for i in [4, 5, 6, 7, 4] * 4))
    sft = tmp_path / "train.jsonl"
    sft.write_text('{"messages":[{"role":"user","content":"春"},{"role":"assistant","content":"月"}]}\n',
                   encoding="utf-8")
    def run(stage, name, **overrides):
        root = tmp_path / name
        kw = dict(optimizer="sgd", checkpoint_dir=root, status_file=root / "status.json",
                  micro_batch=1, grad_accum=1, seed=123, device="cpu", max_steps=2,
                  save_every_steps=1, eval_every_steps=0, warmup_steps=0)
        kw.update(overrides)
        if stage == "pretrain":
            return runner.run_pretrain(SPEC, train_bin=packed, tokenizer_path=vocab,
                                       seq_len=4, val_windows=0, **kw)
        kw.setdefault("init_checkpoint", None)
        return runner.run_sft(SPEC, train_jsonl=sft, val_jsonl=None, tokenizer_path=vocab,
                              seq_len=32, **kw)
    return vocab, weights, panel, run


@pytest.mark.parametrize("route", ["chat", "eval"])
def test_weight_loaded_inference_never_initializes_discarded_real_parameters(inputs, monkeypatch, route):
    vocab, weights, panel, _ = inputs
    initialized = []
    real_init = InkcatForCausalLM._init_weights
    def init(self):
        initialized.append(self.embed_tokens.weight.device.type)
        return real_init(self)
    monkeypatch.setattr(InkcatForCausalLM, "_init_weights", init)
    real_normal, real_uniform, real_kaiming = torch.nn.init.normal_, torch.nn.init.uniform_, torch.nn.init.kaiming_uniform_
    writes = []
    def watch(fn):
        def op(tensor, *args, **kwargs):
            if not tensor.is_meta:
                writes.append(tensor.numel())
            return fn(tensor, *args, **kwargs)
        return op
    for name, fn in (("normal_", real_normal), ("uniform_", real_uniform), ("kaiming_uniform_", real_kaiming)):
        monkeypatch.setattr(torch.nn.init, name, watch(fn))
    torch.manual_seed(71); random.seed(29)
    rng = torch.get_rng_state().clone(); py = random.getstate()
    if route == "chat":
        engine = ClassicalChatEngine(checkpoint=weights, tokenizer_path=vocab, spec=SPEC, device="cpu")
        expected = torch.load(weights, weights_only=True, map_location="cpu")
        assert all(torch.equal(value, expected[name]) for name, value in engine.model.state_dict().items())
        assert engine.reply("春", max_new_tokens=2, seed=19)["metrics"]["generated_tokens"] > 0
    else:
        result = runner.run_eval_chat(checkpoint=weights, tokenizer_path=vocab, preset=SPEC.name,
                                      prompts_jsonl=panel, max_new_tokens=2, device="cpu")
        assert result["quality_passed"] is False
    assert initialized == [] and sum(writes) == 0
    assert torch.equal(torch.get_rng_state(), rng) and random.getstate() == py


@pytest.mark.parametrize("ambient", [torch.float16, torch.float64])
def test_runtime_chat_weight_storage_stays_fp32_even_with_ambient_dtype(inputs, ambient):
    vocab, weights, _, _ = inputs
    source = torch.load(weights, weights_only=True, map_location="cpu")
    source["norm.weight"].fill_(100000.)
    torch.save(source, weights)
    old = torch.get_default_dtype()
    try:
        torch.set_default_dtype(ambient)
        engine = ClassicalChatEngine(checkpoint=weights, tokenizer_path=vocab, spec=SPEC, device="cpu")
        assert torch.get_default_dtype() == ambient
    finally:
        torch.set_default_dtype(old)
    assert engine.model.norm.weight.isfinite().all()
    assert engine.model.norm.weight[0].item() == 100000.
    for name, value in engine.model.state_dict().items():
        assert value.dtype == torch.float32
        assert torch.equal(value, source[name]) and torch.isfinite(value).all()


@pytest.mark.parametrize("stage", ["pretrain", "sft"])
def test_fresh_runtime_training_uses_fp32_parameter_storage(inputs, stage):
    _, _, _, run = inputs
    old = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        result = run(stage, "fresh", max_steps=1)
        assert torch.get_default_dtype() == torch.float64
    finally:
        torch.set_default_dtype(old)
    payload = torch.load(result["latest_checkpoint"], weights_only=True, map_location="cpu")
    assert all(value.dtype == torch.float32 for value in payload["model_state_dict"].values())


@pytest.mark.parametrize("stage", ["pretrain", "sft"])
def test_full_current_resume_does_not_reinitialize_and_matches_uninterrupted(inputs, monkeypatch, stage):
    _, _, _, run = inputs
    whole = run(stage, "whole")
    first = run(stage, "split", session_steps=1)
    source = Path(first["latest_checkpoint"])
    before = source.read_bytes()
    def forbidden(self):
        pytest.fail("full validated resume initialized overwritten weights")
    monkeypatch.setattr(InkcatForCausalLM, "_init_weights", forbidden)
    resumed = run(stage, "split", session_steps=1)
    a = torch.load(whole["latest_checkpoint"], weights_only=True, map_location="cpu")
    b = torch.load(resumed["latest_checkpoint"], weights_only=True, map_location="cpu")
    assert resumed["rng_resume_basis"] == "restored_cpu_python"
    assert all(torch.equal(value, b["model_state_dict"][name]) for name, value in a["model_state_dict"].items())
    assert torch.equal(a["rng_state_dict"]["torch_cpu"], b["rng_state_dict"]["torch_cpu"])
    assert source.read_bytes() == before


@pytest.mark.parametrize("stage", ["pretrain", "sft"])
def test_legacy_resume_without_rng_keeps_seeded_initialization(inputs, monkeypatch, stage):
    _, _, _, run = inputs
    first = run(stage, "legacy", session_steps=1)
    source = Path(first["latest_checkpoint"])
    saved = torch.load(source, weights_only=True, map_location="cpu")
    saved.pop("rng_state_dict")
    torch.save(saved, source)
    calls = []
    real_init = InkcatForCausalLM._init_weights
    def init(self):
        calls.append(self.embed_tokens.weight.device.type)
        return real_init(self)
    monkeypatch.setattr(InkcatForCausalLM, "_init_weights", init)
    with pytest.warns(RuntimeWarning, match="legacy checkpoint.*RNG"):
        resumed = run(stage, "legacy", session_steps=1)
    assert resumed["rng_resume_basis"] == "legacy_rng_unavailable"
    assert calls == ["cpu"]


@pytest.mark.parametrize("stage", ["pretrain", "sft"])
def test_weight_only_training_keeps_fresh_seed_rng_sequence(inputs, monkeypatch, stage):
    _, weights, _, run = inputs
    torch.manual_seed(123)
    InkcatForCausalLM(SPEC)
    expected_rng = torch.get_rng_state().clone()
    calls = []
    real_init = InkcatForCausalLM._init_weights
    def init(self):
        real_init(self)
        calls.append(torch.get_rng_state().clone())
    monkeypatch.setattr(InkcatForCausalLM, "_init_weights", init)
    result = run(stage, "init", max_steps=1, init_checkpoint=weights)
    assert result["rng_resume_basis"] == "fresh_seed"
    assert len(calls) == 1 and torch.equal(calls[0], expected_rng)


@pytest.mark.parametrize("tied", [True, False])
def test_blank_target_requires_complete_strict_copy_and_retains_parameter_ids(tmp_path, tied):
    from dataclasses import replace
    spec = replace(SPEC, tie_word_embeddings=tied)
    original = InkcatForCausalLM(spec)
    constructor = getattr(InkcatForCausalLM, "_for_runtime", None)
    assert callable(constructor)
    torch.manual_seed(9)
    before = torch.get_rng_state().clone()
    model = constructor(spec, "cpu", checkpoint_layout=True)
    assert torch.equal(torch.get_rng_state(), before)
    assert {name: tuple(value.shape) for name, value in model.state_dict().items()} == decoder_parameter_shapes(spec)
    assert all(p.device.type == "cpu" and p.dtype == torch.float32 and not p.is_meta for p in model.parameters())
    trainer = T4Trainer(T4TrainConfig(spec.name, model_spec=spec, optimizer="sgd", seq_len=4,
                                      micro_batch_size=1, grad_accum_steps=1, use_amp=False), model, device="cpu")
    params = [id(p) for p in model.parameters()]
    with pytest.raises(RuntimeError, match="checkpoint.*weights"):
        model(BATCH["input_ids"])
    with pytest.raises(RuntimeError, match="checkpoint.*weights"):
        model.generate(BATCH["input_ids"], max_new_tokens=0)
    with pytest.raises(RuntimeError, match="checkpoint.*weights"):
        trainer.train_step(BATCH)
    with pytest.raises(RuntimeError, match="checkpoint.*weights"):
        trainer.save_checkpoint(tmp_path / "must-not-exist.pt")
    assert not (tmp_path / "must-not-exist.pt").exists()
    state = original.state_dict()
    missing = dict(state); missing.pop("norm.weight")
    with pytest.raises(ValueError, match="strict"):
        model.load_state_dict(missing, strict=False)
    with pytest.raises(ValueError, match="strict"):
        model.load_state_dict(state, assign=True)
    with pytest.raises(ValueError, match="missing"):
        model.load_state_dict(missing, strict=True)
    with pytest.raises(RuntimeError, match="checkpoint.*weights"):
        model(BATCH["input_ids"])
    model.load_state_dict(state, strict=True)
    assert params == [id(p) for p in model.parameters()]
    assert set(params) == {id(p) for group in trainer.optimizer.param_groups for p in group["params"]}
    for name, value in model.state_dict().items():
        assert torch.equal(value, state[name])
        assert value.untyped_storage().data_ptr() != state[name].untyped_storage().data_ptr()
    assert trainer.train_step(BATCH)["stepped"]


def test_public_constructor_still_respects_callers_dtype():
    old = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        model = InkcatForCausalLM(SPEC)
        assert all(p.dtype == torch.float64 for p in model.parameters())
    finally:
        torch.set_default_dtype(old)


def test_failed_partial_native_copy_keeps_layout_blocked_until_complete_retry(monkeypatch):
    model = InkcatForCausalLM._for_runtime(SPEC, "cpu", checkpoint_layout=True)
    source = InkcatForCausalLM(SPEC).state_dict()
    pointer = model.norm.weight.data_ptr()
    real_copy = torch.Tensor.copy_
    def fail(tensor, *args, **kwargs):
        if tensor.data_ptr() == pointer:
            raise RuntimeError("injected incomplete parameter copy")
        return real_copy(tensor, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, "copy_", fail)
    with pytest.raises(RuntimeError, match="incomplete parameter copy"):
        model.load_state_dict(source, strict=True)
    # Earlier parameters really were copied, not a preflight-only failure.
    assert torch.equal(model.embed_tokens.weight, source["embed_tokens.weight"])
    with pytest.raises(RuntimeError, match="checkpoint.*weights"):
        model(BATCH["input_ids"])
    monkeypatch.setattr(torch.Tensor, "copy_", real_copy)
    model.load_state_dict(source, strict=True)
    assert all(torch.equal(value, source[name]) for name, value in model.state_dict().items())


def test_alternate_narrow_weight_destination_rejects_before_mutating(inputs):
    from inkcat.model_loading import install_validated_weights
    from inkcat.weight_artifacts import load_weight_artifact, validate_weight_tensors

    _, weights, _, _ = inputs
    state = torch.load(weights, weights_only=True, map_location="cpu")
    state["norm.weight"].fill_(100000.)
    torch.save(state, weights)
    prior = weights.read_bytes()
    artifact = load_weight_artifact(weights, SPEC, torch)
    validate_weight_tensors(artifact.state, torch)
    alternate = InkcatForCausalLM(SPEC).half()
    before = {name: value.clone() for name, value in alternate.state_dict().items()}
    with pytest.raises(ValueError, match="finite torch.float16 range"):
        install_validated_weights(artifact, alternate, torch)
    assert all(torch.equal(value, before[name]) for name, value in alternate.state_dict().items())
    assert weights.read_bytes() == prior
