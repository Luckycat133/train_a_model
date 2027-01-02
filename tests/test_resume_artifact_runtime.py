"""Full checkpoint IO and allocation-free resume preflight on tiny CPU tensors."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from inkcat import colab_runner as runner
from inkcat import model as model_module
from inkcat.config import ModelSpec
from inkcat.trainer_t4 import T4TrainConfig, T4Trainer

SPEC = ModelSpec("inkcat-resume-tiny", 64, 16, 1, 2, 1, 32, 64, True, False)


def _trainer(optimizer="sgd"):
    return T4Trainer(T4TrainConfig(SPEC.name, model_spec=SPEC, optimizer=optimizer,
                                  micro_batch_size=1, grad_accum_steps=1, seq_len=4, use_amp=False),
                     model_module.InkcatForCausalLM(SPEC), device="cpu")


@pytest.fixture
def session(tmp_path):
    train_bin = tmp_path / "train.bin"
    train_bin.write_bytes(b"".join(i.to_bytes(2, "little") for i in [4, 5] * 8))
    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text(json.dumps({"messages": [
        {"role": "user", "content": "春"}, {"role": "assistant", "content": "月"}
    ]}), encoding="utf-8")
    vocab = tmp_path / "vocab.json"
    vocab.write_text(json.dumps({"type": "unicode_character", "vocab": [
        "<pad>", "<unk>", "<bos>", "<eos>", "春", "月"
    ]}), encoding="utf-8")
    ckpts, status = tmp_path / "ckpts", tmp_path / "status.json"
    def run(stage, **overrides):
        kwargs = dict(optimizer="sgd", checkpoint_dir=ckpts, status_file=status,
                      micro_batch=1, grad_accum=1, seq_len=4, eval_every_steps=0,
                      max_steps=1, device="cpu", seed=7)
        kwargs.update(overrides)
        if stage == "pretrain":
            return runner.run_pretrain(SPEC, train_bin=train_bin, tokenizer_path=vocab,
                                       val_windows=0, **kwargs)
        return runner.run_sft(SPEC, train_jsonl=train_jsonl, val_jsonl=None, tokenizer_path=vocab,
                              init_checkpoint=None, **kwargs)
    return run, ckpts, status


@pytest.mark.parametrize("stage", ["pretrain", "sft"])
@pytest.mark.parametrize("bad", ["seed", "data", "ledger", "tokenizer", "shape", "stage", "rng", "settings"])
def test_invalid_resume_is_refused_without_constructing_model(session, monkeypatch, stage, bad):
    run, ckpts, status = session
    first = run(stage)
    source = Path(first["latest_checkpoint"])
    before = status.read_bytes()
    payload = torch.load(source, weights_only=True, map_location="cpu")
    kwargs = {}
    if bad == "seed":
        kwargs["seed"] = 9
        match = "checkpoint seed"
    elif bad == "data":
        payload["meta"]["resume_context"]["train_sha256"] = "0" * 64
        match = "resume data"
    elif bad == "ledger":
        key = "window_cursor" if stage == "pretrain" else "example_cursor"
        payload["meta"][key] += 1
        match = "cursor"
    elif bad == "tokenizer":
        # All known declarations must agree even if resume_context is correct.
        payload["tokenizer_sha256"] = "0" * 64
        match = "tokenizer"
    elif bad == "shape":
        payload["model_state_dict"]["norm.weight"] = torch.ones(1)
        match = "shape"
    elif bad == "rng":
        payload["rng_state_dict"]["torch_cpu"] = torch.ones(1, dtype=torch.uint8)
        match = "RNG"
    elif bad == "settings":
        payload["config"]["update_settings"]["lr"] = -1
        match = "update_settings"
    else:
        payload["config"]["stage"] = "sft" if stage == "pretrain" else "pretrain"
        match = "stage"
    torch.save(payload, source)
    def fail_allocate(*args, **kwargs):
        pytest.fail("invalid checkpoint reached model allocation")
    monkeypatch.setattr(model_module, "InkcatForCausalLM", fail_allocate)
    with pytest.raises(ValueError, match=match):
        run(stage, max_steps=2, **kwargs)
    assert before == status.read_bytes()
    assert list(ckpts.glob("*.pt")) == [source]


def test_full_zip_resume_maps_once_and_legacy_still_loads(
    tmp_path, monkeypatch, legacy_safe_load_supported, private_mmap_expected,
):
    original = _trainer()
    source = original.save_checkpoint(tmp_path / "current.pt")
    legacy = tmp_path / "legacy.pt"
    payload = torch.load(source, weights_only=True, map_location="cpu")
    torch.save(payload, legacy, _use_new_zipfile_serialization=False)
    supported = legacy_safe_load_supported(legacy, torch)
    real_load = torch.load
    calls = []
    def load(*args, **kwargs):
        calls.append(kwargs.copy())
        return real_load(*args, **kwargs)
    monkeypatch.setattr(torch, "load", load)
    target = _trainer()
    result = target.load_checkpoint(source)
    assert result["step"] == 0
    assert result["checkpoint_read_basis"] == ("private_mmap" if private_mmap_expected else "eager_cpu")
    if supported:
        restored = target.load_checkpoint(legacy)
        assert restored["step"] == 0 and restored["checkpoint_read_basis"] == "eager_cpu"
        assert all(torch.equal(value, target.model.state_dict()[name]) for name, value in original.model.state_dict().items())
    else:
        from inkcat.artifact_io import LegacyCheckpointFormatError
        before = {name: value.clone() for name, value in target.model.state_dict().items()}
        with pytest.raises(LegacyCheckpointFormatError, match="legacy non-ZIP.*weights_only=True.*ZIP-format"):
            target.load_checkpoint(legacy)
        assert not target._checkpoint_restore_failed
        assert all(torch.equal(value, target.model.state_dict()[name]) for name, value in before.items())
    assert calls == [{"map_location": "cpu", "weights_only": True, "mmap": private_mmap_expected},
                     {"map_location": "cpu", "weights_only": True, "mmap": False}]


def test_resume_refuses_source_replacement_before_live_mutation(tmp_path, monkeypatch):
    source = _trainer().save_checkpoint(tmp_path / "current.pt")
    target = _trainer()
    before = {name: value.clone() for name, value in target.model.state_dict().items()}
    real_load = torch.load
    def load(*args, **kwargs):
        result = real_load(*args, **kwargs)
        replacement = source.with_suffix(".new")
        replacement.write_bytes(b"replacement")
        os.replace(replacement, source)
        return result
    monkeypatch.setattr(torch, "load", load)
    with pytest.raises(ValueError, match="changed"):
        target.load_checkpoint(source)
    assert all(torch.equal(value, before[name]) for name, value in target.model.state_dict().items())
    assert not target._checkpoint_restore_failed


def test_unsafe_pickle_flag_is_rejected_before_loader(tmp_path, monkeypatch):
    source = _trainer().save_checkpoint(tmp_path / "current.pt")
    target = _trainer()
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("unsafe flag reached deserializer"))
    with pytest.raises(ValueError, match="weights_only"):
        target.load_checkpoint(source, weights_only=False)


@pytest.mark.skipif(os.name == "nt", reason="shared mmap configuration is unsupported by Torch on Windows")
def test_ambient_shared_mapping_cannot_mutate_checkpoint_on_cpu_resume(tmp_path, monkeypatch, ambient_mmap_enabled):
    import mmap
    original = _trainer("adamw")
    batch = {"input_ids": torch.tensor([[4,5,6,7]]), "labels": torch.tensor([[4,5,6,7]])}
    original.train_step(batch)
    source = original.save_checkpoint(tmp_path / "current.pt")
    digest = hashlib.sha256(source.read_bytes()).digest()
    target = _trainer("adamw")
    real_load = torch.load
    calls = []
    def load(*args, **kwargs):
        calls.append(kwargs.copy())
        return real_load(*args, **kwargs)
    monkeypatch.setattr(torch, "load", load)
    from torch.utils.serialization import config
    previous = config.load.mmap
    with ambient_mmap_enabled(config), torch.serialization.set_default_mmap_options(mmap.MAP_SHARED):
        result = target.load_checkpoint(source)
        assert torch.serialization.get_default_mmap_options() == mmap.MAP_SHARED
        target.train_step(batch)
        assert config.load.mmap is True
    assert calls == [{"map_location": "cpu", "weights_only": True, "mmap": False}]
    assert result["checkpoint_read_basis"] == "eager_cpu"
    assert config.load.mmap == previous
    assert hashlib.sha256(source.read_bytes()).digest() == digest


def test_optimizer_state_detaches_from_private_mapped_file(tmp_path):
    original = _trainer("adamw")
    batch = {"input_ids": torch.tensor([[4,5,6,7]]), "labels": torch.tensor([[4,5,6,7]])}
    original.train_step(batch)
    source = original.save_checkpoint(tmp_path / "current.pt")
    target = _trainer("adamw")
    target.load_checkpoint(source)
    moments = [state["exp_avg"] for state in target.optimizer.state.values()]
    before = [moment.clone() for moment in moments]
    # An external in-place rewrite must not be able to change already-restored
    # host optimizer tensors. MAP_PRIVATE alone is NOT isolation until a page
    # is written; this is a true real-Torch mapped-storage regression.
    replacement = torch.load(source, weights_only=True, map_location="cpu")
    for state in replacement["optimizer_state_dict"]["state"].values():
        state["exp_avg"].fill_(999)
    torch.save(replacement, source)
    assert all(torch.equal(moment, expected) for moment, expected in zip(moments, before))


def test_source_changed_during_apply_blocks_trainer(tmp_path, monkeypatch):
    source = _trainer().save_checkpoint(tmp_path / "current.pt")
    target = _trainer()
    load_optimizer = target.optimizer.load_state_dict
    def replace_after_load(state):
        load_optimizer(state)
        replacement = source.with_suffix(".new")
        replacement.write_bytes(b"replacement")
        os.replace(replacement, source)
    monkeypatch.setattr(target.optimizer, "load_state_dict", replace_after_load)
    with pytest.raises(ValueError, match="changed"):
        target.load_checkpoint(source)
    assert target._checkpoint_restore_failed
    with pytest.raises(RuntimeError, match="restore"):
        target.save_checkpoint(tmp_path / "must-not-publish.pt")


@pytest.mark.parametrize("stage", ["pretrain", "sft"])
def test_runner_reads_resume_artifact_once_and_rechecks_after_model_allocation(
    session, monkeypatch, stage, private_mmap_expected,
):
    run, _, status = session
    first = run(stage)
    source = Path(first["latest_checkpoint"])
    before = status.read_bytes()
    real_model, real_load = model_module.InkcatForCausalLM, torch.load
    calls = []
    def load(*args, **kwargs):
        calls.append(kwargs.copy())
        return real_load(*args, **kwargs)
    def replace_after_allocate(spec):
        model = real_model(spec)
        replacement = source.with_suffix(".new")
        replacement.write_bytes(b"changed")
        os.replace(replacement, source)
        return model
    monkeypatch.setattr(torch, "load", load)
    monkeypatch.setattr(model_module, "InkcatForCausalLM", replace_after_allocate)
    with pytest.raises(ValueError, match="changed"):
        run(stage, max_steps=2)
    assert calls == [{"map_location": "cpu", "weights_only": True, "mmap": private_mmap_expected}]
    assert status.read_bytes() == before


@pytest.mark.parametrize("stage", ["pretrain", "sft"])
def test_successful_resume_reports_read_basis_and_preserves_checkpoint(session, stage, private_mmap_expected):
    run, _, status = session
    first = run(stage)
    source = Path(first["latest_checkpoint"])
    previous = source.read_bytes()
    result = run(stage, max_steps=2)
    expected_basis = "private_mmap" if private_mmap_expected else "eager_cpu"
    assert result["step"] == 2 and result["checkpoint_read_basis"] == expected_basis
    report = json.loads(status.read_text())
    assert report["checkpoint_read_basis"] == expected_basis and report["quality_passed"] is False
    assert source.read_bytes() == previous
