"""Tests for inkcat.config: hardware presets, model specs, parameter and memory estimation."""
from __future__ import annotations

import math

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
        "inkcat-0.2-t4-500m",
        "inkcat-0.2-t4-1b",
        "inkcat-0.2-3b",
        "inkcat-0.2-7b",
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
        # Tensor Core alignment: dimensions are multiples of 64/128/256.
        assert spec.hidden_size % 64 == 0
        assert spec.intermediate_size % 256 == 0 or spec.intermediate_size % 128 == 0


def test_t4_500m_spec() -> None:
    spec = MODEL_PRESETS["inkcat-0.2-t4-500m"]
    assert spec.vocab_size == 16576
    assert spec.hidden_size == 1536
    assert spec.num_layers == 20
    assert spec.num_attention_heads == 24
    assert spec.num_key_value_heads == 4  # 6:1 GQA
    assert spec.intermediate_size == 4096
    assert spec.max_position_embeddings == 2048
    assert spec.tie_word_embeddings is True
    assert spec.vision_enabled is False
    assert spec.languages == ("zh-classical", "zh")


def test_t4_1b_spec() -> None:
    spec = MODEL_PRESETS["inkcat-0.2-t4-1b"]
    assert spec.vocab_size == 16576
    assert spec.hidden_size == 2048
    assert spec.num_layers == 24
    assert spec.num_attention_heads == 32
    assert spec.num_key_value_heads == 4  # 8:1 GQA
    assert spec.intermediate_size == 5504
    assert spec.tie_word_embeddings is True
    assert spec.vision_enabled is False


def test_future_presets_spec() -> None:
    spec_3b = MODEL_PRESETS["inkcat-0.2-3b"]
    assert spec_3b.vocab_size == 65536
    assert spec_3b.hidden_size == 3072
    assert spec_3b.num_layers == 28
    assert spec_3b.tie_word_embeddings is True
    assert spec_3b.vision_enabled is True
    assert spec_3b.languages == ("zh-classical", "zh", "en", "ja")

    spec_7b = MODEL_PRESETS["inkcat-0.2-7b"]
    assert spec_7b.vocab_size == 65536
    assert spec_7b.hidden_size == 4096
    assert spec_7b.num_layers == 32
    assert spec_7b.num_attention_heads == 32
    assert spec_7b.num_key_value_heads == 8
    assert spec_7b.intermediate_size == 11008
    assert spec_7b.max_position_embeddings == 16384
    assert spec_7b.tie_word_embeddings is False
    assert spec_7b.vision_enabled is True


def test_model_preset_parameter_ranges() -> None:
    p500m = estimate_parameter_count(MODEL_PRESETS["inkcat-0.2-t4-500m"])
    p1b = estimate_parameter_count(MODEL_PRESETS["inkcat-0.2-t4-1b"])
    p3b = estimate_parameter_count(MODEL_PRESETS["inkcat-0.2-3b"])
    p7b = estimate_parameter_count(MODEL_PRESETS["inkcat-0.2-7b"])
    assert 500_000_000 <= p500m <= 530_000_000, p500m  # ~513M
    assert 1_050_000_000 <= p1b <= 1_100_000_000, p1b  # ~1.07B
    assert 2_900_000_000 <= p3b <= 3_050_000_000, p3b  # ~3.05B
    assert 6_200_000_000 <= p7b <= 6_350_000_000, p7b
    assert p500m < p1b < p3b < p7b


def test_estimate_parameter_count_types() -> None:
    spec = MODEL_PRESETS["inkcat-0.2-t4-500m"]
    assert isinstance(estimate_parameter_count(spec), int)
    try:
        estimate_parameter_count("not-a-spec")  # type: ignore[arg-type]
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError for non-ModelSpec")


def _gb(value: int) -> float:
    return value / (1024 ** 3)


def test_memory_estimate_keys_and_values() -> None:
    spec = MODEL_PRESETS["inkcat-0.2-t4-500m"]
    hardware = HARDWARE_PRESETS["colab-t4-16g"]
    result = estimate_training_memory_gb(spec, hardware)
    expected_keys = {
        "weights_gb",
        "grads_gb",
        "optimizer_gb",
        "activations_gb",
        "logits_gb",
        "total_gb",
        "usable_budget_gb",
        "fits_hardware",
        "headroom_gb",
    }
    assert set(result) == expected_keys
    assert result["usable_budget_gb"] == 16.0 * 0.85
    assert result["total_gb"] == (
        result["weights_gb"]
        + result["grads_gb"]
        + result["optimizer_gb"]
        + result["activations_gb"]
        + result["logits_gb"]
    )
    assert result["headroom_gb"] == result["usable_budget_gb"] - result["total_gb"]
    assert result["fits_hardware"] is (result["total_gb"] <= result["usable_budget_gb"])
    assert result["fits_hardware"] is True


def test_memory_estimate_preset_string() -> None:
    spec = MODEL_PRESETS["inkcat-0.2-7b"]
    result = estimate_training_memory_gb(spec, "m2u-192g")
    assert result["usable_budget_gb"] == 192.0 * 0.80
    assert result["fits_hardware"] is True


def test_t4_500m_fits_colab_t4_16g_adamw_chunked_ce() -> None:
    """inkcat-0.2-t4-500m fits a 16 GB (and even 15 GiB) Colab T4 with fp16/adamw."""
    spec = MODEL_PRESETS["inkcat-0.2-t4-500m"]
    result = estimate_training_memory_gb(
        spec,
        "colab-t4-16g",
        batch_size=2,
        seq_len=1024,
        precision="fp16",
        optimizer="adamw",
        chunked_ce=True,
        gradient_checkpointing=True,
    )
    assert result["fits_hardware"] is True
    assert result["total_gb"] <= 12.75  # fits 15 GiB usable on T4
    # 4x single-logits-buffer ratio at 1024: 2 * 256 * 16576 * 4 bytes
    assert abs(result["logits_gb"] - _gb(2 * 256 * 16576 * 4)) < 1e-6


def test_t4_1b_fits_colab_t4_16g_adafactor_chunked_ce() -> None:
    """inkcat-0.2-t4-1b fits Colab T4 with fp16/adafactor/chunked CE."""
    spec = MODEL_PRESETS["inkcat-0.2-t4-1b"]
    result = estimate_training_memory_gb(
        spec,
        "colab-t4-16g",
        batch_size=1,
        seq_len=1024,
        precision="fp16",
        optimizer="adafactor",
        chunked_ce=True,
        gradient_checkpointing=True,
    )
    assert result["fits_hardware"] is True
    assert result["total_gb"] <= 12.75


def test_chunked_ce_logits_vram_reduction() -> None:
    spec = MODEL_PRESETS["inkcat-0.2-t4-500m"]
    hardware = HARDWARE_PRESETS["colab-t4-16g"]
    full = estimate_training_memory_gb(spec, hardware, batch_size=2, seq_len=1024, chunked_ce=False)
    chunked = estimate_training_memory_gb(spec, hardware, batch_size=2, seq_len=1024, chunked_ce=True)
    assert abs(chunked["logits_gb"] - full["logits_gb"] / 4.0) < 1e-6  # seq 1024 -> 256 chunk
    assert chunked["total_gb"] < full["total_gb"]


def test_memory_estimate_optimizer_variants() -> None:
    spec = MODEL_PRESETS["inkcat-0.2-t4-1b"]
    params = estimate_parameter_count(spec)
    hidden, intermediate = spec.hidden_size, spec.intermediate_size
    kv_dim = hidden * spec.num_key_value_heads // spec.num_attention_heads
    # Independently derive the exact current decoder state from its tensor
    # layout: one embedding, six tensors/layer, final RMSNorm, tied head.
    tensors = 2 + 6 * spec.num_layers
    factored_elements = (spec.vocab_size + hidden + hidden + spec.num_layers * (
        (hidden + 2 * kv_dim + hidden) + (hidden + hidden)
        + (2 * intermediate + hidden) + (hidden + intermediate) + 2 * hidden
    ))
    base = estimate_training_memory_gb(spec, "colab-t4-16g", precision="fp16", optimizer="sgd")
    adamw = estimate_training_memory_gb(spec, "colab-t4-16g", precision="fp16", optimizer="adamw")
    adafactor = estimate_training_memory_gb(spec, "colab-t4-16g", precision="fp16", optimizer="adafactor")
    adamw8bit = estimate_training_memory_gb(spec, "colab-t4-16g", precision="fp16", optimizer="adamw8bit")
    for result in (base, adamw, adafactor, adamw8bit):
        assert result["weights_gb"] == result["grads_gb"] == _gb(params * 4)
    assert base["optimizer_gb"] == 0  # actual SGD has no momentum
    assert adamw["optimizer_gb"] == _gb(params * 8 + tensors * 4)
    assert adafactor["optimizer_gb"] == _gb(factored_elements * 4)
    assert adamw8bit["optimizer_gb"] == adamw["optimizer_gb"]  # conservative unknown CUDA implementation
    assert adamw["optimizer_gb"] > adafactor["optimizer_gb"] > base["optimizer_gb"]


def test_memory_estimate_validation() -> None:
    spec = MODEL_PRESETS["inkcat-0.2-t4-500m"]
    hardware = HARDWARE_PRESETS["colab-t4-16g"]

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

    # gradient_checkpointing / chunked_ce must be bool
    try:
        call(gradient_checkpointing=1)  # type: ignore[arg-type]
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError for non-bool gradient_checkpointing")
    try:
        call(chunked_ce=1)  # type: ignore[arg-type]
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError for non-bool chunked_ce")

    # float batch_size rejected (strictly ints)
    try:
        call(batch_size=2.0)  # type: ignore[arg-type]
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError for float batch_size")


def test_memory_estimate_lora() -> None:
    spec = MODEL_PRESETS["inkcat-0.2-t4-500m"]
    full = estimate_training_memory_gb(spec, "m5p-64g", lora_rank=0)
    lora = estimate_training_memory_gb(spec, "m5p-64g", lora_rank=8)
    assert lora["optimizer_gb"] < full["optimizer_gb"]
    assert lora["grads_gb"] < full["grads_gb"]


def test_memory_estimate_gradient_checkpointing() -> None:
    spec = MODEL_PRESETS["inkcat-0.2-t4-500m"]
    on = estimate_training_memory_gb(spec, "m5p-64g", gradient_checkpointing=True)
    off = estimate_training_memory_gb(spec, "m5p-64g", gradient_checkpointing=False)
    assert on["activations_gb"] <= off["activations_gb"]
