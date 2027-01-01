"""Real tiny CPU RNG continuation, independent sampling, and session isolation."""
from __future__ import annotations

import json
import random

import pytest

torch = pytest.importorskip("torch")

from inkcat import colab_runner as runner
from inkcat.config import ModelSpec
from inkcat.model import InkcatForCausalLM
from inkcat.trainer_t4 import T4TrainConfig, T4Trainer


SPEC = ModelSpec("inkcat-rng-tiny", 64, 16, 1, 2, 1, 32, 64, True, False)
BATCH = {"input_ids": torch.tensor([[1, 2, 3]]), "labels": torch.tensor([[1, 2, 3]])}


class RandomObjective(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(8))
        self.draws = []

    def forward(self, input_ids, labels, chunk_size):
        py_draw = random.random()
        noise = torch.rand_like(self.weight)
        self.draws.append((py_draw, noise.detach().clone()))
        return (self.weight * noise * py_draw).square().mean(), None


def _trainer(model=None, accum=1, **kwargs):
    config = T4TrainConfig("inkcat-0.2-t4-500m", optimizer="sgd", micro_batch_size=1,
                           grad_accum_steps=accum, seq_len=3, lr=.03, min_lr=.03,
                           warmup_steps=0, max_steps=4, **kwargs)
    return T4Trainer(config, RandomObjective() if model is None else model, device="cpu")


def test_checkpoint_resume_restores_python_and_torch_rng_and_exact_next_update(tmp_path):
    random.seed(42); torch.manual_seed(19)
    trainer = _trainer()
    trainer.train_step(BATCH)
    path = trainer.save_checkpoint(tmp_path / "step.pt")
    expected_rng = torch.get_rng_state().clone()
    expected_py_rng = random.getstate()
    expected_result = trainer.train_step(BATCH)
    expected_weight = trainer.model.weight.detach().clone()
    expected_draw = trainer.model.draws[-1]
    # Perturb both generators, just as a new training process/init can do.
    torch.manual_seed(831); random.seed(112)
    resumed = _trainer()
    loaded = resumed.load_checkpoint(path)
    assert loaded["rng_resume_basis"] == "restored_cpu_python"
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert random.getstate() == expected_py_rng
    result = resumed.train_step(BATCH)
    assert result["loss"] == expected_result["loss"]
    assert torch.equal(resumed.model.weight, expected_weight)
    py, noise = resumed.model.draws[-1]
    assert py == expected_draw[0] and torch.equal(noise, expected_draw[1])


@pytest.mark.parametrize("corruption", ["cpu_dtype", "cpu_size", "python", "device"])
def test_invalid_rng_checkpoint_is_rejected_before_model_optimizer_or_rng_mutation(tmp_path, corruption):
    trainer = _trainer()
    trainer.train_step(BATCH)
    path = trainer.save_checkpoint(tmp_path / "bad.pt")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    rng = payload["rng_state_dict"]
    if corruption == "cpu_dtype":
        rng["torch_cpu"] = rng["torch_cpu"].float()
    elif corruption == "cpu_size":
        rng["torch_cpu"] = torch.zeros(4, dtype=torch.uint8)
    elif corruption == "python":
        rng["python"] = (3, (), None)
    else:
        rng["device"] = "cuda:1"
    torch.save(payload, path)
    target = _trainer()
    before = target.model.weight.detach().clone()
    torch_before = torch.get_rng_state().clone(); py_before = random.getstate()
    with pytest.raises(ValueError, match="RNG"):
        target.load_checkpoint(path)
    assert torch.equal(target.model.weight, before) and not target.optimizer.state
    assert torch.equal(torch.get_rng_state(), torch_before) and random.getstate() == py_before


def test_legacy_checkpoint_without_rng_is_explicit_and_does_not_guess(tmp_path):
    trainer = _trainer()
    path = trainer.save_checkpoint(tmp_path / "legacy.pt")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload.pop("rng_state_dict")
    torch.save(payload, path)
    before = torch.get_rng_state().clone(); py_before = random.getstate()
    with pytest.warns(RuntimeWarning, match="legacy checkpoint.*RNG"):
        restored = trainer.load_checkpoint(path)
    assert restored["rng_resume_basis"] == "legacy_rng_unavailable"
    assert torch.equal(torch.get_rng_state(), before) and random.getstate() == py_before


def test_amp_overflow_replays_same_stochastic_window_and_preserves_rng(tmp_path):
    if not hasattr(torch.amp, "GradScaler"):
        pytest.skip("public CPU GradScaler requires newer Torch")
    random.seed(27); torch.manual_seed(13)
    trainer = _trainer(accum=2)
    trainer.scaler = torch.amp.GradScaler("cpu", init_scale=8., growth_interval=1000)
    before = torch.get_rng_state().clone(); py_before = random.getstate()
    hook = trainer.model.weight.register_hook(lambda value: torch.full_like(value, float("inf")))
    trainer.train_step(BATCH)
    skipped = trainer.train_step(BATCH)
    hook.remove()
    assert skipped["skip_reason"] == "amp_overflow" and trainer.global_step == 0
    assert skipped["rng_replayed"] is True
    assert torch.equal(torch.get_rng_state(), before) and random.getstate() == py_before
    trainer.train_step(BATCH)
    completed = trainer.train_step(BATCH)
    assert completed["stepped"]
    for first, second in zip(trainer.model.draws[:2], trainer.model.draws[2:]):
        assert first[0] == second[0] and torch.equal(first[1], second[1])


def test_generation_explicit_generator_does_not_consume_global_rng():
    torch.manual_seed(10)
    model = InkcatForCausalLM(SPEC)
    x = torch.tensor([[1, 2, 3]])
    before = torch.get_rng_state().clone()
    a = model.generate(x, max_new_tokens=8, temperature=1., top_k=0,
                       generator=torch.Generator().manual_seed(99))
    b = model.generate(x, max_new_tokens=8, temperature=1., top_k=0,
                       generator=torch.Generator().manual_seed(99))
    assert torch.equal(a, b) and torch.equal(torch.get_rng_state(), before)


def test_checkpoint_reports_changed_update_settings_without_refusing_valid_resume(tmp_path):
    trainer = _trainer(accum=2)
    path = trainer.save_checkpoint(tmp_path / "step.pt")
    changed = _trainer(accum=3)
    changed.config.max_steps = 9
    result = changed.load_checkpoint(path)
    assert result["rng_resume_basis"] == "restored_cpu_python"
    assert result["resume_settings_basis"] == "saved_update_settings"
    assert set(result["resume_settings_changes"]) == {"grad_accum_steps", "max_steps"}


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    monkeypatch.setitem(runner.MODEL_PRESETS, SPEC.name, SPEC)
    vocab = tmp_path / "vocab.json"
    vocab.write_text(json.dumps({"type": "unicode_character", "vocab": [
        "<pad>", "<unk>", "<bos>", "<eos>", "春", "月", "秋", "山"
    ]}, ensure_ascii=False), encoding="utf-8")
    checkpoint = tmp_path / "weights.pt"
    torch.save(InkcatForCausalLM(SPEC).state_dict(), checkpoint)
    return vocab, checkpoint


def test_eval_prompt_sampling_is_order_independent_and_restores_ambient_rng(artifacts, tmp_path):
    vocab, checkpoint = artifacts
    a = tmp_path / "a.jsonl"; b = tmp_path / "b.jsonl"
    a.write_text('{"prompt":"春"}\n{"prompt":"秋"}\n', encoding="utf-8")
    b.write_text('{"prompt":"秋"}\n{"prompt":"春"}\n', encoding="utf-8")
    torch.manual_seed(621); random.seed(513)
    before = torch.get_rng_state().clone(); py_before = random.getstate()
    kwargs = dict(checkpoint=checkpoint, tokenizer_path=vocab, preset=SPEC.name,
                  max_new_tokens=8, top_k=0, top_p=1., temperature=1., seed=91, device="cpu")
    first = runner.run_eval_chat(prompts_jsonl=a, **kwargs)
    second = runner.run_eval_chat(prompts_jsonl=b, **kwargs)
    def by_prompt(report):
        return {item["prompt"]: (item["response"], item["sampling_seed_hex"], item["generated_tokens"])
                for item in report["items"]}
    assert by_prompt(first) == by_prompt(second)
    assert torch.equal(torch.get_rng_state(), before) and random.getstate() == py_before
    assert first["quality_passed"] is second["quality_passed"] is False


def test_pretrain_split_sessions_reproduce_final_samples_and_weights(artifacts, tmp_path):
    vocab, _ = artifacts
    train = tmp_path / "train.bin"
    train.write_bytes(b"".join(i.to_bytes(2,"little") for i in [4,5,6,7,5,6,7,4,6,7,4,5]))
    common = dict(optimizer="sgd", train_bin=train, tokenizer_path=vocab, seq_len=3,
                  micro_batch=1, grad_accum=1, max_steps=2, warmup_steps=0,
                  val_windows=0, seed=724, device="cpu", save_every_steps=1)
    torch.manual_seed(124); random.seed(763)
    torch_before = torch.get_rng_state().clone(); py_before = random.getstate()
    uninterrupted = runner.run_pretrain(SPEC, checkpoint_dir=tmp_path / "full", status_file=tmp_path / "full.json",
                                       eval_every_steps=2, **common)
    runner.run_pretrain(SPEC, checkpoint_dir=tmp_path / "split", status_file=tmp_path / "split.json",
                        eval_every_steps=1, session_steps=1, **common)
    resumed = runner.run_pretrain(SPEC, checkpoint_dir=tmp_path / "split", status_file=tmp_path / "split.json",
                                  eval_every_steps=1, session_steps=1, **common)
    a = torch.load(uninterrupted["latest_checkpoint"], weights_only=True, map_location="cpu")
    b = torch.load(resumed["latest_checkpoint"], weights_only=True, map_location="cpu")
    assert all(torch.equal(v, b["model_state_dict"][k]) for k,v in a["model_state_dict"].items())
    assert uninterrupted["samples"] == resumed["samples"] and uninterrupted["samples_metrics"] == resumed["samples_metrics"]
    assert resumed["rng_resume_basis"] == "restored_cpu_python"
    assert not resumed["resume_settings_changes"]
    assert torch.equal(torch.get_rng_state(), torch_before) and random.getstate() == py_before


def test_benchmark_does_not_reseed_caller_rng():
    torch.manual_seed(192); random.seed(277)
    before = torch.get_rng_state().clone(); py_before = random.getstate()
    result = runner.run_benchmark_entries([{"spec": SPEC, "optimizer": "sgd", "seq_len": 3}],
                                          device="cpu", steps=1, grad_accum=1)
    assert result["results"][0]["finite"]
    assert torch.equal(torch.get_rng_state(), before) and random.getstate() == py_before


def test_eval_failure_restores_caller_rng_even_when_model_draws_randomness(artifacts, tmp_path, monkeypatch):
    vocab, checkpoint = artifacts
    panel = tmp_path / "panel.jsonl"
    panel.write_text('{"prompt":"春"}\n', encoding="utf-8")
    def fail(*args, **kwargs):
        torch.rand(10)
        random.random()
        raise RuntimeError("injected generation failure")
    monkeypatch.setattr(InkcatForCausalLM, "generate", fail)
    torch.manual_seed(813); random.seed(426)
    before = torch.get_rng_state().clone(); py_before = random.getstate()
    with pytest.raises(RuntimeError, match="generation failure"):
        runner.run_eval_chat(checkpoint=checkpoint, tokenizer_path=vocab, preset=SPEC.name,
                             prompts_jsonl=panel, device="cpu", max_new_tokens=2)
    assert torch.equal(torch.get_rng_state(), before) and random.getstate() == py_before


def test_valid_rng_from_other_torch_version_is_restored_but_marked(tmp_path):
    trainer = _trainer()
    path = trainer.save_checkpoint(tmp_path / "old-version.pt")
    payload = torch.load(path, weights_only=True, map_location="cpu")
    payload["rng_state_dict"]["torch_version"] = "synthetic-other-version"
    saved = payload["rng_state_dict"]["torch_cpu"].clone()
    torch.save(payload, path)
    torch.manual_seed(127)
    with pytest.warns(RuntimeWarning, match="runtime/device change"):
        restored = trainer.load_checkpoint(path)
    assert restored["rng_resume_basis"] == "restored_rng_runtime_version_changed"
    assert torch.equal(torch.get_rng_state(), saved)


def test_corrupt_resume_update_settings_fail_before_state_mutation(tmp_path):
    original = _trainer()
    original.train_step(BATCH)
    path = original.save_checkpoint(tmp_path / "config.pt")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["config"]["update_settings"]["grad_accum_steps"] = 0
    torch.save(payload, path)
    target = _trainer()
    before = target.model.weight.detach().clone()
    with pytest.raises(ValueError, match="update_settings.*grad_accum_steps"):
        target.load_checkpoint(path)
    assert torch.equal(target.model.weight, before)
