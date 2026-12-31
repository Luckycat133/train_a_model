"""Offline device routing/benchmark tests with synthetic CUDA boundaries, not GPU execution."""
from __future__ import annotations

import contextlib
import sys
from types import SimpleNamespace

import pytest

from inkcat import colab_runner as runner
from inkcat.config import MODEL_PRESETS
from inkcat.kernels import detect_t4_kernel_policy


@pytest.fixture
def fake_cuda(monkeypatch):
    calls = []
    cuda = SimpleNamespace(
        is_available=lambda: True, current_device=lambda: 1, device_count=lambda: 2,
        get_device_name=lambda device: f"GPU {device}", get_device_capability=lambda device: (7, 5),
        get_device_properties=lambda device: SimpleNamespace(total_memory=16 * 1024**3),
        synchronize=lambda device: calls.append(("sync", device)),
        reset_peak_memory_stats=lambda device: calls.append(("reset", device)),
        max_memory_allocated=lambda device: (calls.append(("peak", device)) or 32 * 1024**2),
        memory_allocated=lambda device: (calls.append(("allocated", device)) or 4 * 1024**2),
        empty_cache=lambda: calls.append(("empty", None)),
        device=lambda device: (calls.append(("context", device)) or contextlib.nullcontext()),
    )
    def autocast(device_type, **kwargs):
        calls.append(("autocast", device_type, kwargs))
        return contextlib.nullcontext()
    fake = SimpleNamespace(cuda=cuda, amp=SimpleNamespace(autocast=autocast), autocast=autocast,
                           float16="float16", __version__="stub", version=SimpleNamespace(cuda="stub"))
    monkeypatch.setattr(runner, "torch", fake)
    monkeypatch.setattr(runner, "_HAS_TORCH", True)
    monkeypatch.setitem(sys.modules, "torch", fake)
    return fake, calls


def test_auto_and_unindexed_cuda_resolve_actual_current_device(fake_cuda):
    fake, _ = fake_cuda
    assert runner._resolve_device("auto") == "cuda:1"
    assert runner._resolve_device("cuda") == "cuda:1"
    assert runner._resolve_device("cuda:0") == "cuda:0"
    assert runner._resolve_device("cpu") == "cpu"
    assert runner._resolve_device("cpu:0") == "cpu"
    fake.cuda.is_available = lambda: False
    assert runner._resolve_device("auto") == "cpu"
    with pytest.raises(RuntimeError, match="CUDA"):
        runner._resolve_device("cuda:0")


@pytest.mark.parametrize("device", ["cuda:2", "cuda:-1", "cuda:01", "cuda:x", "mps", "meta", "foo", "cpu:2"])
def test_invalid_or_unsupported_device_fails_before_model_allocation(fake_cuda, device):
    with pytest.raises((ValueError, RuntimeError), match="device|CUDA"):
        runner._resolve_device(device)


def test_indexed_cuda_amp_and_explicit_fp32_route_to_correct_context(fake_cuda):
    _, calls = fake_cuda
    with runner._cuda_amp_ctx("cuda:1"):
        pass
    assert calls[-1] == ("autocast", "cuda", {"dtype": "float16", "enabled": True})
    with runner._cuda_amp_ctx("cuda:1", use_amp=False):
        pass
    assert calls[-1] == ("autocast", "cuda", {"enabled": False})
    with runner._cuda_amp_ctx("cpu", use_amp=False):
        pass
    assert calls[-1] == ("autocast", "cpu", {"enabled": False})


@pytest.mark.parametrize("value", [True, -1, float("nan"), float("inf"), 7.55, "7.5.9", "7.55", (7,), (7,5,9), (7.9,5), (7,True)])
def test_invalid_compute_capability_is_not_silently_coerced(value):
    with pytest.raises(ValueError, match="compute capability"):
        detect_t4_kernel_policy("Tesla T4", value)


def test_device_name_and_turing_classifier_distinguish_t400_and_volta():
    assert detect_t4_kernel_policy("NVIDIA Tesla T4", (7, 5))["is_t4"] is True
    assert detect_t4_kernel_policy("NVIDIA RTX T400", (7, 5))["is_t4"] is False
    assert detect_t4_kernel_policy("not4", (7, 5))["is_t4"] is False
    volta = detect_t4_kernel_policy("Tesla V100", (7, 0))
    assert volta["is_turing_or_later"] is False and volta["recommended_precision"] == "fp16"


def test_benchmark_failure_keeps_correct_indexed_device_name_and_peak(fake_cuda, monkeypatch):
    _, calls = fake_cuda
    def fail(**kwargs):
        assert kwargs["device"] == "cuda:1" and kwargs["precision"] == "fp32"
        raise RuntimeError("CUDA out of memory (simulated)")
    monkeypatch.setattr(runner, "_benchmark_one", fail)
    result = runner.run_benchmark_entries([{"spec": MODEL_PRESETS["inkcat-0.2-t4-500m"]}],
                                          device="cuda:1", precision="fp32")
    item = result["results"][0]
    assert item["device"] == "cuda:1" and item["gpu_name"] == "GPU cuda:1"
    assert item["precision"] == "fp32" and item["amp_enabled"] is False
    assert item["oom"] and item["peak_vram_mb"] == 32 and item["peak_vram_measured"]
    assert ("peak", "cuda:1") in calls and ("context", "cuda:1") in calls
    assert ("empty", None) in calls
    assert result["quality_passed"] is False


def test_benchmark_invalid_entry_does_not_abort_remaining_entries(fake_cuda, monkeypatch):
    monkeypatch.setattr(runner, "_benchmark_one", lambda **k: {"finite": True, "peak_vram_mb": 1.0})
    spec = MODEL_PRESETS["inkcat-0.2-t4-500m"]
    report = runner.run_benchmark_entries([
        {"spec": spec, "seq_len": True}, {"spec": spec, "seq_len": 8.9},
        {"spec": spec, "micro_batch": "nonsense"}, {"spec": spec, "seq_len": 8},
    ], device="cuda:0")
    assert [item["finite"] for item in report["results"]] == [False, False, False, True]
    assert all(item["error"] for item in report["results"][:3])


def test_cpu_runtime_refuses_requested_fp16_before_model_allocation(monkeypatch):
    stub = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setattr(runner, "torch", stub)
    monkeypatch.setattr(runner, "_HAS_TORCH", True)
    monkeypatch.setitem(sys.modules, "torch", stub)
    monkeypatch.setattr(runner, "_benchmark_one", lambda **k: pytest.fail("reached model"))
    with pytest.raises(ValueError, match="fp16.*CPU"):
        runner.run_benchmark_entries([{"spec": MODEL_PRESETS["inkcat-0.2-t4-500m"]}], device="cpu", precision="fp16")


@pytest.mark.parametrize("fail_timed", [False, True])
def test_benchmark_reports_setup_warmup_peak_and_timed_peak_on_selected_device(fake_cuda, monkeypatch, fail_timed):
    fake, calls = fake_cuda
    peak_values = iter([64 * 1024**2, 32 * 1024**2])
    fake.cuda.max_memory_allocated = lambda device: (calls.append(("peak", device)) or next(peak_values))
    fake.manual_seed = lambda seed: calls.append(("seed", seed))
    fake.randint = lambda *a, **kwargs: [1, 2, 3]
    class Model:
        def __init__(self, spec):
            pass
        def to(self, device):
            assert device == "cuda:1"
            return self
        def parameters(self):
            return [SimpleNamespace(numel=lambda: 10)]
    optimizer = SimpleNamespace(param_groups=[{"fused": True}])
    def build(model, **kwargs):
        assert kwargs["is_cuda"] is True
        return optimizer
    class Trainer:
        def __init__(self, config, model, optimizer, device):
            assert config.use_amp is True and device == "cuda:1"
            self.global_step = 0
            self.calls = 0
        def train_step(self, batch, *, flush=False):
            self.calls += 1
            if self.calls == 1:
                assert flush
                return {"stepped": False, "skip_reason": "amp_overflow"}
            if self.calls == 2:
                assert flush
                self.global_step += 1
                return {"stepped": True}
            assert not flush
            if fail_timed:
                raise RuntimeError("injected timed failure")
            self.global_step += 1
            return {"micro_loss": 1., "tokens": 2, "boundary": True, "stepped": True, "pending_micro_steps": 0}
    monkeypatch.setitem(sys.modules, "inkcat.model", SimpleNamespace(InkcatForCausalLM=Model))
    monkeypatch.setitem(sys.modules, "inkcat.trainer_t4", SimpleNamespace(T4Trainer=Trainer, T4TrainConfig=SimpleNamespace))
    monkeypatch.setattr(runner, "build_t4_optimizer", build)
    spec = MODEL_PRESETS["inkcat-0.2-t4-500m"]
    report = runner.run_benchmark_entries([{"spec": spec, "seq_len": 4}], device="cuda:1", steps=1, grad_accum=1)
    item = report["results"][0]
    assert item["baseline_vram_mb"] == 4 and item["warmup_peak_vram_mb"] == 64
    assert item["timed_peak_vram_mb"] == 32 and item["peak_vram_mb"] == 64
    assert item["device_total_memory_mb"] == 16 * 1024
    assert item["warmup_update_attempts"] == 2 and item["warmup_skipped_updates"] == 1
    assert item["finite"] is (not fail_timed)
    assert item["measurement_phase"] == ("timed" if fail_timed else "completed")
    assert all(call[1] == "cuda:1" for call in calls if call[0] in ("sync", "reset", "peak", "allocated"))
    assert calls.count(("reset", "cuda:1")) == 2


def test_t4_trainer_constructs_amp_and_optimizer_on_explicit_index(fake_cuda, monkeypatch):
    from inkcat import trainer_t4 as training
    fake, calls = fake_cuda
    optimizer = SimpleNamespace(param_groups=[{"params": []}], zero_grad=lambda **k: None)
    class Model:
        def to(self, device):
            calls.append(("model_to", device))
            return self
        def zero_grad(self, **kwargs):
            pass
    model = Model()
    def build(moved, **kwargs):
        assert moved is model and kwargs["is_cuda"] is True
        return optimizer
    fake.amp.GradScaler = lambda device: (calls.append(("scaler", device)) or object())
    monkeypatch.setattr(training, "torch", fake)
    monkeypatch.setattr(training, "_HAS_TORCH", True)
    monkeypatch.setattr(training, "build_t4_optimizer", build)
    trainer = training.T4Trainer(training.T4TrainConfig("inkcat-0.2-t4-500m"), model, device="cuda:1")
    assert trainer.device == "cuda:1" and trainer.is_cuda and trainer.compute_precision == "fp16"
    assert trainer.scaler is not None
    assert ("model_to", "cuda:1") in calls and ("scaler", "cuda") in calls
