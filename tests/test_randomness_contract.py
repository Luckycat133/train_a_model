"""Pure seed/device routing probes; no actual CUDA allocation."""
from __future__ import annotations

import pytest

from inkcat import colab_runner as runner
from inkcat.config import MODEL_PRESETS


@pytest.mark.parametrize("seed", [True, 1.5, "7", -(2**63)-1, 2**64])
def test_seed_validation_before_torch_or_packed_file_access(tmp_path, monkeypatch, seed):
    monkeypatch.setattr(runner, "_require_torch", lambda: pytest.fail("invalid seed reached torch"))
    with pytest.raises(ValueError, match="seed"):
        runner.run_pretrain(MODEL_PRESETS["inkcat-0.2-t4-500m"], optimizer="sgd", train_bin=tmp_path / "missing.bin",
                            checkpoint_dir=tmp_path / "ckpts", status_file=tmp_path / "status.json", seed=seed)


class _ByteState:
    dtype = "uint8"
    layout = "strided"
    ndim = 1
    device = type("CPU", (), {"type": "cpu"})()

    def __init__(self, value):
        self.value = value

    def clone(self):
        return _ByteState(self.value)

    def is_contiguous(self):
        return True

    def numel(self):
        return 16


class _FakeRngTorch:
    """Records routing only: never imports Torch or executes CUDA."""
    Tensor = _ByteState
    uint8 = "uint8"
    strided = "strided"
    __version__ = "synthetic"

    def __init__(self):
        from types import SimpleNamespace
        self.states = {"cpu": _ByteState(10), "cuda:0": _ByteState(20), "cuda:1": _ByteState(30)}
        self.calls = []
        self.fail_next_cuda_set = False
        self.cuda = SimpleNamespace(get_rng_state=self._get_cuda, set_rng_state=self._set_cuda)

    def get_rng_state(self):
        self.calls.append(("get", "cpu"))
        return self.states["cpu"]

    def set_rng_state(self, value):
        self.calls.append(("set", "cpu"))
        self.states["cpu"] = value.clone()

    def _get_cuda(self, device):
        self.calls.append(("get", device))
        return self.states[device]

    def _set_cuda(self, value, *, device):
        self.calls.append(("set", device))
        if self.fail_next_cuda_set:
            self.fail_next_cuda_set = False
            raise RuntimeError("injected CUDA RNG restore fault")
        self.states[device] = value.clone()

    def Generator(self, *, device):
        owner = self
        class Generator:
            def __init__(self):
                self.state = _ByteState(0)
            def manual_seed(self, seed):
                owner.calls.append(("seed_local", device))
                self.state = _ByteState(seed)
                return self
            def get_state(self):
                return self.state.clone()
            def set_state(self, value):
                owner.calls.append(("validate_local", device))
                self.state = value.clone()
                return self
        return Generator()

    def manual_seed(self, seed):
        pytest.fail("real-policy path must not seed every CUDA device")


def test_selected_cuda_rng_scope_seeds_and_restores_only_requested_index_even_on_failure():
    import random
    from inkcat.randomness import seeded_rng_scope
    fake = _FakeRngTorch()
    py_before = random.getstate()
    with pytest.raises(RuntimeError, match="body failure"):
        with seeded_rng_scope(fake, "cuda:1", 91):
            assert {key: value.value for key, value in fake.states.items()} == {"cpu": 91, "cuda:0": 20, "cuda:1": 91}
            assert random.random() == random.Random(91).random()
            raise RuntimeError("body failure")
    assert {key: value.value for key, value in fake.states.items()} == {"cpu": 10, "cuda:0": 20, "cuda:1": 30}
    assert random.getstate() == py_before
    assert all(device != "cuda:0" for _, device in fake.calls)
    assert ("seed_local", "cuda:1") in fake.calls and ("set", "cuda:1") in fake.calls


def test_cross_device_rng_is_explicit_and_restore_never_changes_unselected_index():
    import random
    from inkcat.randomness import capture_rng_state, restore_rng_state, validate_rng_state
    fake = _FakeRngTorch()
    saved = capture_rng_state(fake, "cuda:1")
    py_before = random.getstate()
    fake.calls.clear()
    assert validate_rng_state(saved, fake, "cuda:0") == "restored_cuda_index_changed"
    assert ("validate_local", "cuda:0") in fake.calls
    assert fake.states["cuda:0"].value == 20  # validation did not mutate live state
    restore_rng_state(saved, fake, "cuda:0")
    assert fake.states["cuda:0"].value == 30
    assert fake.states["cuda:1"].value == 30
    assert all(dev != "cuda:1" for _, dev in fake.calls)
    assert random.getstate() == py_before
    assert validate_rng_state(saved, fake, "cpu") == "partial_rng_cross_device"
    cpu = capture_rng_state(fake, "cpu")
    assert validate_rng_state(cpu, fake, "cuda:0") == "partial_rng_cross_device"


def test_rng_application_failure_restores_prior_python_cpu_and_selected_cuda():
    import random
    from inkcat.randomness import capture_rng_state, restore_rng_state
    fake = _FakeRngTorch()
    state = capture_rng_state(fake, "cuda:1")
    state["torch_cpu"] = _ByteState(999)
    state["torch_cuda"] = _ByteState(888)
    state["python"] = random.Random(2).getstate()
    before = random.getstate()
    fake.fail_next_cuda_set = True
    with pytest.raises(RuntimeError, match="injected CUDA"):
        restore_rng_state(state, fake, "cuda:1")
    assert {key: value.value for key, value in fake.states.items()} == {"cpu": 10, "cuda:0": 20, "cuda:1": 30}
    assert random.getstate() == before


def test_seed_derivation_is_stable_and_namespace_step_sensitive():
    from inkcat.randomness import derive_seed
    a = derive_seed(91, "pretrain-samples", 7, [1, 2, 3])
    assert a == derive_seed(91, "pretrain-samples", 7, [1, 2, 3])
    assert a != derive_seed(91, "pretrain-samples", 8, [1, 2, 3])
    assert a != derive_seed(91, "sft-samples", 7, [1, 2, 3])
    assert 0 <= a < 2**64
