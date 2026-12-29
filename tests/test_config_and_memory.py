"""Tests for inkcat.config: hardware presets, model specs, parameter and memory estimation."""
from __future__ import annotations

from inkcat.config import (
    HardwareProfile,
    HARDWARE_PRESETS,
    ModelSpec,
    MODEL_PRESETS,
    estimate_parameter_count,
    estimate_training_memory_gb,
)


def test_hardware_presets_exist() -> None:
    for name in ("m5p-64g", "m2u-192g", "colab-t4-16g", "cpu-dev"):
        assert name in HARDWARE_PRESETS
        profile = HARDWARE_PRESETS[name]
        assert isinstance(profile, HardwareProfile)
        assert profile.unified_memory_gb > 0
        assert 0 < profile.usable_memory_fraction <= 1.0


def test_hardware_preset_values() -> None:
    m5p = HARDWARE_PRESETS["m5p-64g"]
    assert m5p.display_name == "Mac mini M5 Pro 64 GB"
    assert m5p.unified_memory_gb == 64.0
    assert m5p.recommended_backend == "mlx"
    assert m5p.usable_memory_fraction == 0.75
    assert m5p.supports_bf16 is True
    assert m5p.supports_mps is True

    m2u = HARDWARE_PRESETS["m2u-192g"]
    assert m2u.unified_memory_gb == 192.0
    assert m2u.usable_memory_fraction == 0.80

    t4 = HARDWARE_PRESETS["colab-t4-16g"]
    assert t4.recommended_backend == "torch-cuda"
    assert t4.supports_bf16 is False
    assert t4.supports_mps is False

    cpu = HARDWARE_PRESETS["cpu-dev"]
    assert cpu.recommended_backend == "torch-cpu"
    assert cpu.usable_memory_fraction == 0.50


def test_model_presets_exist() -> None:
    for name in (
        "inkcat-0.2-nano",
        "inkcat-0.2-mini",
        "inkcat-0.2-base",
        "inkcat-0.2-pro",
    ):
        assert name in MODEL_PRESETS
        spec = MODEL_PRESETS[name]
        assert isinstance(spec, ModelSpec)
        assert spec.vocab_size > 0
        assert spec.hidden_size > 0
        assert spec.num_layers > 0
        assert spec.num_attention_heads > 0
        assert spec.num_key_value_heads > 0
        assert spec.intermediate_size > 0


def test_model_preset_parameter_ranges() -> None:
    nano = estimate_parameter_count(MODEL_PRESETS["inkcat-0.2-nano"])
    mini = estimate_parameter_count(MODEL_PRESETS["inkcat-0.2-mini"])
    base = estimate_parameter_count(MODEL_PRESETS["inkcat-0.2-base"])
    pro = estimate_parameter_count(MODEL_PRESETS["inkcat-0.2-pro"])
    assert 150_000_000 <= nano <= 200_000_000, nano
    assert 600_000_000 <= mini <= 700_000_000, mini
    assert 1_600_000_000 <= base <= 2_000_000_000, base
    assert 3_800_000_000 <= pro <= 4_500_000_000, pro
    assert nano < mini < base < pro


def test_estimate_parameter_count_types() -> None:
    spec = MODEL_PRESETS["inkcat-0.2-nano"]
    assert isinstance(estimate_parameter_count(spec), int)
    try:
        estimate_parameter_count("not-a-spec")  # type: ignore[arg-type]
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError for non-ModelSpec")


def test_memory_estimate_keys_and_values() -> None:
    spec = MODEL_PRESETS["inkcat-0.2-mini"]
    hardware = HARDWARE_PRESETS["m5p-64g"]
    result = estimate_training_memory_gb(spec, hardware)
    expected_keys = {
        "weights_gb",
        "grads_gb",
        "optimizer_gb",
        "activations_gb",
        "total_gb",
        "usable_budget_gb",
        "fits_hardware",
        "headroom_gb",
    }
    assert set(result) == expected_keys
    assert result["usable_budget_gb"] == 64.0 * 0.75
    assert result["total_gb"] == (
        result["weights_gb"] + result["grads_gb"]
        + result["optimizer_gb"] + result["activations_gb"]
    )
    assert result["headroom_gb"] == result["usable_budget_gb"] - result["total_gb"]
    assert result["fits_hardware"] is (result["total_gb"] <= result["usable_budget_gb"])
    assert result["fits_hardware"] is True


def test_memory_estimate_preset_string() -> None:
    spec = MODEL_PRESETS["inkcat-0.2-pro"]
    result = estimate_training_memory_gb(spec, "m2u-192g")
    assert result["usable_budget_gb"] == 192.0 * 0.80
    assert result["fits_hardware"] is True


def test_memory_estimate_validation() -> None:
    spec = MODEL_PRESETS["inkcat-0.2-mini"]
    hardware = HARDWARE_PRESETS["m5p-64g"]

    def call(**kwargs) -> None:
        estimate_training_memory_gb(spec, hardware, **kwargs)

    # booleans rejected where ints expected
    for bad in (True, False):
        try:
            call(batch_size=bad)  # type: ignore[arg-type]
        except TypeError:
            pass
        else:
            raise AssertionError(f"expected TypeError for batch_size={bad}")
        try:
            call(seq_len=bad)  # type: ignore[arg-type]
        except TypeError:
            pass
        else:
            raise AssertionError(f"expected TypeError for seq_len={bad}")
        try:
            call(lora_rank=bad)  # type: ignore[arg-type]
        except TypeError:
            pass
        else:
            raise AssertionError(f"expected TypeError for lora_rank={bad}")

    # <= 0 rejected (lora_rank=0 is valid full training)
    for bad in (0, -1):
        for kw in ("batch_size", "seq_len"):
            try:
                call(**{kw: bad})
            except ValueError:
                pass
            else:
                raise AssertionError(f"expected ValueError for {kw}={bad}")
    for bad in (-1, -8):
        try:
            call(lora_rank=bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for lora_rank={bad}")

    # non-finite hardware rejected
    import math

    bad_hw = HardwareProfile(
        name="bad",
        display_name="bad",
        unified_memory_gb=math.inf,
        recommended_backend="cpu",
        usable_memory_fraction=0.5,
        supports_bf16=False,
        supports_mps=False,
    )
    try:
        estimate_training_memory_gb(spec, bad_hw)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for non-finite unified_memory_gb")

    # unknown precision / optimizer rejected
    try:
        call(precision="half")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for unknown precision")
    try:
        call(optimizer="unknown")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for unknown optimizer")

    # gradient_checkpointing must be bool
    try:
        call(gradient_checkpointing=1)  # type: ignore[arg-type]
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError for non-bool gradient_checkpointing")

    # float batch_size rejected (strictly ints)
    try:
        call(batch_size=2.0)  # type: ignore[arg-type]
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError for float batch_size")


def test_memory_estimate_lora() -> None:
    spec = MODEL_PRESETS["inkcat-0.2-mini"]
    full = estimate_training_memory_gb(spec, "m5p-64g", lora_rank=0)
    lora = estimate_training_memory_gb(spec, "m5p-64g", lora_rank=8)
    assert lora["optimizer_gb"] < full["optimizer_gb"]
    assert lora["grads_gb"] < full["grads_gb"]


def test_memory_estimate_gradient_checkpointing() -> None:
    spec = MODEL_PRESETS["inkcat-0.2-mini"]
    on = estimate_training_memory_gb(spec, "m5p-64g", gradient_checkpointing=True)
    off = estimate_training_memory_gb(spec, "m5p-64g", gradient_checkpointing=False)
    assert on["activations_gb"] <= off["activations_gb"]
