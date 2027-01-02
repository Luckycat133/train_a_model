"""Tiny CPU checkpoints: validate weights, provenance and publication without training."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from inkcat import colab_runner as runner
from inkcat.config import ModelSpec
from inkcat.model import InkcatForCausalLM
from inkcat.training_data import tokenizer_data_report


SPEC = ModelSpec("inkcat-artifact-tiny", 64, 16, 1, 2, 1, 32, 64, True, False)


@pytest.fixture
def artifact(monkeypatch, tmp_path):
    monkeypatch.setitem(runner.MODEL_PRESETS, SPEC.name, SPEC)
    model = InkcatForCausalLM(SPEC)
    state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    source = tmp_path / "checkpoint_step_000007.pt"
    payload = {"schema_version": "inkcat-t4-checkpoint-v1", "step": 7,
               "config": {"model_preset": SPEC.name}, "model_state_dict": state}
    torch.save(payload, source)
    output = tmp_path / "model_fp16.pt"
    config = tmp_path / "model_config.json"
    output.write_bytes(b"prior-weights")
    config.write_bytes(b"prior-config")
    vocab = tmp_path / "vocab.json"
    vocab.write_text(json.dumps({"type": "unicode_character", "vocab": [
        "<pad>", "<unk>", "<bos>", "<eos>", "春", "月", "秋", "山"
    ]}, ensure_ascii=False), encoding="utf-8")
    return source, output, config, payload, vocab


def _export(source, output, config):
    return runner.export_fp16_weights(checkpoint=source, output=output, preset=SPEC.name, config_output=config)


@pytest.mark.parametrize("corruption,message", [
    ("preset", "preset"), ("partial", "model state"), ("extra", "model state"),
    ("shape", "shape"), ("integer", "floating"), ("nan", "finite"),
    ("overflow", "FP16"), ("step", "step"), ("filename", "step"),
    ("schema", "schema"), ("model_spec", "spec"),
])
def test_export_rejects_invalid_artifact_without_replacing_prior_pair(artifact, corruption, message):
    source, out, cfg, payload, _ = artifact
    state = payload["model_state_dict"]
    name = "embed_tokens.weight"
    if corruption == "preset":
        payload["config"]["model_preset"] = "other-preset"
    elif corruption == "partial":
        state.pop("norm.weight")
    elif corruption == "extra":
        state["invented.weight"] = torch.ones(2)
    elif corruption == "shape":
        state[name] = state[name][:-1]
    elif corruption == "integer":
        state[name] = state[name].long()
    elif corruption == "nan":
        state[name][0, 0] = float("nan")
    elif corruption == "overflow":
        state[name][0, 0] = 1e10
    elif corruption == "step":
        payload["step"] = 7.5
    elif corruption == "filename":
        payload["step"] = 8
    elif corruption == "schema":
        payload["schema_version"] = "unrelated-artifact-v1"
    else:
        payload["model_spec"] = {"name": SPEC.name, "hidden_size": SPEC.hidden_size, "max_position_embeddings": 8}
    torch.save(payload, source)
    prior = source.read_bytes()
    with pytest.raises(ValueError, match=message):
        _export(source, out, cfg)
    assert out.read_bytes() == b"prior-weights" and cfg.read_bytes() == b"prior-config"
    assert source.read_bytes() == prior
    assert not list(source.parent.glob("*.tmp"))


def test_export_sidecar_staging_failure_preserves_existing_weights(artifact):
    source, out, cfg, _, _ = artifact
    cfg.unlink()
    cfg.mkdir()
    with pytest.raises((ValueError, OSError)):
        _export(source, out, cfg)
    assert out.read_bytes() == b"prior-weights" and cfg.is_dir()
    assert not list(source.parent.glob("*.tmp"))


def test_export_sidecar_final_weights_failure_rolls_back_prior_pair(artifact, monkeypatch):
    source, out, cfg, _, _ = artifact
    original = os.replace
    calls = []
    def replace(src, dst):
        calls.append(Path(dst))
        if Path(dst) == out:
            raise OSError("injected weights publish failure")
        return original(src, dst)
    monkeypatch.setattr(os, "replace", replace)
    with pytest.raises(OSError, match="publish failure"):
        _export(source, out, cfg)
    assert cfg in calls and out in calls and calls.index(cfg) < calls.index(out)
    assert out.read_bytes() == b"prior-weights" and cfg.read_bytes() == b"prior-config"
    assert not list(source.parent.glob("*.tmp"))


def test_raw_and_legacy_wrapped_weights_remain_supported(artifact, legacy_safe_load_supported):
    source, out, cfg, payload, _ = artifact
    raw = source.parent / "raw.pt"
    torch.save(payload["model_state_dict"], raw)
    report = _export(raw, out, cfg)
    assert report["step"] == 0 and report["source_step"] is None
    assert report["source_format"] == "raw_state_dict"
    assert report["quality_passed"] is False
    # Raw state dict is a logical format independent of the ZIP container.
    # Verify it on every runtime, then check genuine pre-ZIP compatibility.
    pre_zip = source.parent / "raw_pre_zip.pt"
    torch.save(payload["model_state_dict"], pre_zip, _use_new_zipfile_serialization=False)
    if legacy_safe_load_supported(pre_zip, torch):
        legacy_report = _export(pre_zip, out, cfg)
        assert legacy_report["step"] == 0 and legacy_report["source_step"] is None
        assert legacy_report["source_format"] == "raw_state_dict"
        assert legacy_report["quality_passed"] is False
    else:
        from inkcat.artifact_io import LegacyCheckpointFormatError
        prior = out.read_bytes(), cfg.read_bytes(), pre_zip.read_bytes()
        with pytest.raises(LegacyCheckpointFormatError, match="legacy non-ZIP.*weights_only=True.*ZIP-format"):
            _export(pre_zip, out, cfg)
        assert prior == (out.read_bytes(), cfg.read_bytes(), pre_zip.read_bytes())
    legacy = source.parent / "legacy_wrapped.pt"
    torch.save({"model_state_dict": payload["model_state_dict"], "step": 3}, legacy)
    result = _export(legacy, out, cfg)
    assert result["step"] == result["source_step"] == 3
    assert result["source_format"] == "legacy_wrapper"
    exported = torch.load(out, map_location="cpu", weights_only=True)
    assert all(value.dtype == torch.float16 for value in exported["model_state_dict"].values())
    InkcatForCausalLM(SPEC).load_state_dict(exported["model_state_dict"], strict=True)


def test_zip_checkpoint_uses_mmap_and_strict_safe_loader(artifact, monkeypatch, private_mmap_expected):
    source, out, cfg, _, _ = artifact
    original = torch.load
    seen = []
    def load(*args, **kwargs):
        seen.append(kwargs.copy())
        return original(*args, **kwargs)
    monkeypatch.setattr(torch, "load", load)
    _export(source, out, cfg)
    assert seen == [{"map_location": "cpu", "weights_only": True, "mmap": private_mmap_expected}]


def test_export_detects_source_replacement_before_publication(artifact, monkeypatch):
    source, out, cfg, _, _ = artifact
    original = torch.load
    def load(*args, **kwargs):
        payload = original(*args, **kwargs)
        replacement = source.with_suffix(".new")
        replacement.write_bytes(b"changed")
        os.replace(replacement, source)
        return payload
    monkeypatch.setattr(torch, "load", load)
    with pytest.raises(ValueError, match="changed"):
        _export(source, out, cfg)
    assert out.read_bytes() == b"prior-weights" and cfg.read_bytes() == b"prior-config"


def test_export_binds_sidecar_digest_and_tokenizer_and_eval_rejects_wrong_vocab(artifact, tmp_path):
    import hashlib
    source, out, cfg, payload, vocab = artifact
    tokenizer = runner.UnicodeCharTokenizer.from_file(vocab, target_vocab_size=SPEC.vocab_size)
    digest = tokenizer_data_report(tokenizer)["tokenizer_sha256"]
    payload["meta"] = {"resume_context": {"tokenizer_sha256": digest}}
    torch.save(payload, source)
    report = _export(source, out, cfg)
    sidecar = json.loads(cfg.read_text())
    expected = hashlib.sha256(out.read_bytes()).hexdigest()
    assert report["sha256"] == sidecar["weights_sha256"] == expected
    assert sidecar["tokenizer_sha256"] == digest == report["tokenizer_sha256"]
    contents = json.loads(vocab.read_text())
    contents["vocab"][4], contents["vocab"][5] = contents["vocab"][5], contents["vocab"][4]
    other = tmp_path / "other_vocab.json"
    other.write_text(json.dumps(contents), encoding="utf-8")
    panel = tmp_path / "panel.jsonl"
    panel.write_text('{"prompt":"春"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="tokenizer"):
        runner.run_eval_chat(checkpoint=out, tokenizer_path=other, preset=SPEC.name,
                             prompts_jsonl=panel, max_new_tokens=1, device="cpu")
    result = runner.run_eval_chat(checkpoint=out, tokenizer_path=vocab, preset=SPEC.name,
                                  prompts_jsonl=panel, max_new_tokens=1, device="cpu")
    assert result["checkpoint_step"] == 7 and result["tokenizer_verified"] is True
    assert result["quality_passed"] is False


def test_sft_initialization_rejects_wrong_declared_preset_even_when_shapes_match(artifact, tmp_path):
    source, _, _, payload, vocab = artifact
    payload["config"]["model_preset"] = "wrong-but-same-shape"
    torch.save(payload, source)
    train = tmp_path / "train.jsonl"
    train.write_text('{"messages":[{"role":"user","content":"春"},{"role":"assistant","content":"月"}]}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="preset"):
        runner.run_sft(SPEC, optimizer="sgd", train_jsonl=train, val_jsonl=None, tokenizer_path=vocab,
                       init_checkpoint=source, checkpoint_dir=tmp_path / "sft", status_file=tmp_path / "status.json",
                       seq_len=16, micro_batch=1, grad_accum=1, max_steps=0, device="cpu")
    assert not (tmp_path / "status.json").exists()


@pytest.mark.parametrize("tied", [True, False])
def test_pure_named_tensor_layout_matches_real_decoder(tied):
    from dataclasses import replace
    from inkcat.config import decoder_parameter_shapes
    spec = replace(SPEC, tie_word_embeddings=tied)
    model = InkcatForCausalLM(spec)
    assert decoder_parameter_shapes(spec) == {name: tuple(value.shape) for name, value in model.state_dict().items()}


def test_fp16_export_compacts_views_and_preserves_original_identity_limit(artifact):
    source, out, cfg, payload, _ = artifact
    raw = source.parent / "raw.pt"
    state = {name: value.half() for name, value in payload["model_state_dict"].items()}
    backing = torch.ones(65536, dtype=torch.float16)
    name = "norm.weight"
    backing[:SPEC.hidden_size].copy_(state[name])
    state[name] = backing[:SPEC.hidden_size]
    assert state[name].untyped_storage().nbytes() > state[name].numel() * 2
    torch.save(state, raw)
    first = _export(raw, out, cfg)
    exported = torch.load(out, weights_only=True, map_location="cpu")
    assert first["origin_identity_basis"] == "shape_only_legacy"
    assert first["origin_format"] == "raw_state_dict"
    assert exported["model_state_dict"][name].untyped_storage().nbytes() == SPEC.hidden_size * 2
    again = _export(out, source.parent / "reexport.pt", None)
    assert again["source_step"] is None and again["origin_identity_basis"] == "shape_only_legacy"
    assert again["origin_format"] == "raw_state_dict"


def test_export_rejects_false_fp16_schema(artifact):
    source, out, cfg, payload, _ = artifact
    payload.update(schema_version="inkcat-0.2-fp16-v1", preset=SPEC.name)
    torch.save(payload, source)
    with pytest.raises(ValueError, match="FP16 artifact dtype"):
        _export(source, out, cfg)
    assert out.read_bytes() == b"prior-weights"


def test_export_config_write_failure_preserves_prior_pair(artifact, monkeypatch):
    import inkcat.weight_artifacts as weights
    source, out, cfg, _, _ = artifact
    def fail(*args, **kwargs):
        raise OSError("injected config staging failure")
    monkeypatch.setattr(weights.json, "dump", fail)
    with pytest.raises(OSError, match="staging failure"):
        _export(source, out, cfg)
    assert out.read_bytes() == b"prior-weights" and cfg.read_bytes() == b"prior-config"
    assert not list(source.parent.glob("*.tmp"))


def test_pretrain_tokenizer_hash_survives_resume_without_tokenizer(artifact, tmp_path):
    _, _, _, _, vocab = artifact
    train = tmp_path / "train.bin"
    train.write_bytes(b"".join(i.to_bytes(2, "little") for i in [4, 5, 6, 7, 5, 6, 7, 4]))
    kwargs = dict(optimizer="sgd", train_bin=train, checkpoint_dir=tmp_path / "ckpts", status_file=tmp_path / "status.json",
                  seq_len=3, micro_batch=1, grad_accum=1, val_windows=0, eval_every_steps=0, device="cpu")
    first = runner.run_pretrain(SPEC, tokenizer_path=vocab, max_steps=1, **kwargs)
    payload = torch.load(first["latest_checkpoint"], map_location="cpu", weights_only=True)
    digest = tokenizer_data_report(runner.UnicodeCharTokenizer.from_file(vocab, target_vocab_size=SPEC.vocab_size))["tokenizer_sha256"]
    assert payload["meta"]["tokenizer_sha256"] == digest
    assert payload["config"]["model_preset"] == SPEC.name and payload["model_spec"]["name"] == SPEC.name
    resumed = runner.run_pretrain(SPEC, tokenizer_path=None, max_steps=2, **kwargs)
    new_payload = torch.load(resumed["latest_checkpoint"], map_location="cpu", weights_only=True)
    assert new_payload["meta"]["tokenizer_sha256"] == digest


def test_resume_rejects_same_shape_model_spec_context_change_before_state_copy(tmp_path):
    from dataclasses import replace
    from inkcat.trainer_t4 import T4TrainConfig, T4Trainer
    model = InkcatForCausalLM(SPEC)
    config = T4TrainConfig(SPEC.name, model_spec=SPEC)
    path = T4Trainer(config, model).save_checkpoint(tmp_path / "original.pt")
    changed = replace(SPEC, max_position_embeddings=SPEC.max_position_embeddings * 2)
    target = InkcatForCausalLM(changed)
    trainer = T4Trainer(T4TrainConfig(changed.name, model_spec=changed), target)
    before = {name: value.clone() for name, value in target.state_dict().items()}
    with pytest.raises(ValueError, match="model spec.*max_position_embeddings"):
        trainer.load_checkpoint(path)
    assert all(torch.equal(value, before[name]) for name, value in target.state_dict().items())


def test_resume_rejects_nonfinite_inkcat_weight_before_model_mutation(tmp_path):
    from inkcat.trainer_t4 import T4TrainConfig, T4Trainer
    config = T4TrainConfig(SPEC.name, model_spec=SPEC)
    trainer = T4Trainer(config, InkcatForCausalLM(SPEC))
    path = trainer.save_checkpoint(tmp_path / "corrupt.pt")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["model_state_dict"]["embed_tokens.weight"][0, 0] = float("inf")
    torch.save(payload, path)
    target = InkcatForCausalLM(SPEC)
    before = {name: value.clone() for name, value in target.state_dict().items()}
    with pytest.raises(ValueError, match="finite"):
        T4Trainer(config, target).load_checkpoint(path)
    assert all(torch.equal(value, before[name]) for name, value in target.state_dict().items())


def test_legacy_custom_preset_alias_is_shape_only_and_warned(artifact):
    source, out, cfg, payload, _ = artifact
    payload["config"]["model_preset"] = "inkcat-0.2-t4-500m"
    torch.save(payload, source)
    with pytest.warns(RuntimeWarning, match="legacy custom checkpoint"):
        report = _export(source, out, cfg)
    assert report["source_identity_basis"] == "shape_only_legacy"
    assert report["origin_identity_basis"] == "shape_only_legacy"


def test_old_fp16_zero_step_is_not_claimed_as_verified_step_zero(artifact):
    source, out, cfg, payload, _ = artifact
    legacy = source.parent / "old_fp16.pt"
    payload.update(schema_version="inkcat-0.2-fp16-v1", preset=SPEC.name, step=0,
                   model_state_dict={name: value.half() for name, value in payload["model_state_dict"].items()})
    torch.save(payload, legacy)
    result = _export(legacy, out, cfg)
    assert result["source_step"] is None and result["origin_identity_basis"] == "shape_only_legacy"
