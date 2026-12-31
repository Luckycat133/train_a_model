"""Real small CPU tensor and optimizer checks; CUDA routing is separately mocked."""
from __future__ import annotations

import contextlib

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

from inkcat.config import ModelSpec
from inkcat.kernels import FusedRMSNorm
from inkcat.model import InkcatForCausalLM
from inkcat.trainer_t4 import T4TrainConfig, T4Trainer


SPEC = ModelSpec("tiny-precision", 32, 16, 1, 2, 1, 32, 64, True, False)


class TinyObjective(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 3)
        self.seen = []

    def forward(self, input_ids, labels, chunk_size):
        output = self.linear(torch.ones(1, 3))
        self.seen.append(output.dtype)
        return output.square().mean(), None


def test_cpu_trainer_declared_fp32_disables_ambient_autocast():
    model = TinyObjective()
    config = T4TrainConfig("inkcat-0.2-t4-500m", optimizer="sgd", grad_accum_steps=1, use_amp=False)
    trainer = T4Trainer(config, model, device="cpu")
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = trainer.train_step({"input_ids": torch.tensor([[1, 2]]), "labels": torch.tensor([[1, 2]])})
    assert model.seen == [torch.float32]
    assert result["compute_precision"] == "fp32" and not result["peak_vram_measured"]


def test_fp32_generation_disables_ambient_cpu_autocast_and_preserves_outer_mode():
    class Observed(InkcatForCausalLM):
        def __init__(self):
            super().__init__(SPEC)
            self.seen = []
        def forward(self, *args, **kwargs):
            logits, cache = super().forward(*args, **kwargs)
            self.seen.append(logits.dtype)
            return logits, cache
    model = Observed()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = model.generate(torch.tensor([[1, 2]]), max_new_tokens=2, temperature=0, use_amp=False)
        # Outside generation the caller's ambient AMP remains active.
        assert (torch.ones(2, 2) @ torch.ones(2, 2)).dtype == torch.bfloat16
    assert result.shape == (1, 4) and model.seen == [torch.float32, torch.float32]
    assert model.training


def test_generation_opens_one_precision_context_per_call(monkeypatch):
    import inkcat.model as model_module
    seen = []
    @contextlib.contextmanager
    def amp(*args, **kwargs):
        seen.append("enter")
        yield
        seen.append("exit")
    monkeypatch.setattr(model_module, "autocast_context", amp)
    model = InkcatForCausalLM(SPEC)
    model.generate(torch.tensor([[1, 2]]), max_new_tokens=4, temperature=0)
    assert seen == ["enter", "exit"]


def test_adafactor_or_adamw_device_dispatch_flags_preserved_on_resume(tmp_path):
    model = TinyObjective()
    config = T4TrainConfig("inkcat-0.2-t4-500m", optimizer="adamw", grad_accum_steps=1, use_amp=False)
    trainer = T4Trainer(config, model, device=torch.device("cpu"))
    batch = {"input_ids": torch.tensor([[1, 2]]), "labels": torch.tensor([[1, 2]])}
    trainer.train_step(batch)
    path = trainer.save_checkpoint(tmp_path / "checkpoint.pt")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    # Synthetic checkpoint from different dispatch policy; moments are real CPU tensors.
    for saved_group in payload["optimizer_state_dict"]["param_groups"]:
        saved_group["fused"] = True
        saved_group["foreach"] = True
        saved_group["capturable"] = True
    torch.save(payload, path)
    live_opts = [(g["fused"], g["foreach"], g["capturable"]) for g in trainer.optimizer.param_groups]
    trainer.load_checkpoint(path)
    assert [(g["fused"], g["foreach"], g["capturable"]) for g in trainer.optimizer.param_groups] == live_opts
    assert trainer.train_step(batch)["stepped"]


def test_external_optimizer_must_bind_moved_model_before_training():
    a, b = TinyObjective(), TinyObjective()
    config = T4TrainConfig("inkcat-0.2-t4-500m", optimizer="sgd")
    wrong = torch.optim.SGD(b.parameters(), lr=.1)
    with pytest.raises(ValueError, match="optimizer parameter"):
        T4Trainer(config, a, optimizer=wrong, device="cpu")


def test_trainer_cannot_change_amp_policy_after_construction():
    config = T4TrainConfig("inkcat-0.2-t4-500m", optimizer="sgd", use_amp=False)
    trainer = T4Trainer(config, TinyObjective(), device="cpu")
    config.use_amp = True
    with pytest.raises(RuntimeError, match="precision|AMP"):
        trainer.train_step({"input_ids": torch.tensor([[1, 2]]), "labels": torch.tensor([[1, 2]])})


def test_legacy_rmsnorm_path_keeps_float64_accumulation(monkeypatch):
    norm = FusedRMSNorm(4).double()
    x = torch.tensor([[1e80, -2e80, 3e80, -4e80]], dtype=torch.float64, requires_grad=True)
    expected = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + norm.eps) * norm.weight
    if hasattr(F, "rms_norm"):
        monkeypatch.delattr(F, "rms_norm")
    actual = norm(x)
    torch.testing.assert_close(actual, expected, atol=0, rtol=1e-14)
    actual.sum().backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().max() > 0


def test_real_tiny_cpu_benchmark_explicit_fp32_reports_no_gpu_measurement():
    from inkcat.colab_runner import run_benchmark_entries
    result = run_benchmark_entries([{"spec": SPEC, "optimizer": "sgd", "seq_len": 4, "micro_batch": 1}],
                                   steps=2, grad_accum=1, device="cpu", precision="fp32")
    item = result["results"][0]
    assert item["finite"] and item["optimizer_updates"] == 2
    assert item["warmup_update_attempts"] == 1 and item["warmup_skipped_updates"] == 0
    assert item["compute_precision"] == "fp32" and item["amp_enabled"] is False
    assert item["peak_vram_mb"] == item["warmup_peak_vram_mb"] == item["timed_peak_vram_mb"] == 0
    assert item["peak_vram_measured"] is False and item["device_total_memory_mb"] is None


def test_external_optimizer_moment_on_another_device_is_refused_early():
    model = TinyObjective()
    optimizer = torch.optim.AdamW(model.parameters())
    param = next(model.parameters())
    optimizer.state[param]["exp_avg"] = torch.ones(param.shape, device="meta")
    with pytest.raises(ValueError, match="optimizer state.*different device"):
        T4Trainer(T4TrainConfig("inkcat-0.2-t4-500m"), model, optimizer=optimizer, device="cpu")


def test_checkpoint_restores_construction_dispatch_after_live_group_corruption(tmp_path):
    model = TinyObjective()
    trainer = T4Trainer(T4TrainConfig("inkcat-0.2-t4-500m"), model, device="cpu")
    path = trainer.save_checkpoint(tmp_path / "clean.pt")
    trainer.optimizer.param_groups[0]["fused"] = True
    trainer._training_step_failed = True
    trainer.load_checkpoint(path)
    assert trainer.optimizer.param_groups[0]["fused"] is False
