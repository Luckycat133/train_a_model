"""Offline planning must describe the real runner, not hypothetical half weights."""
from __future__ import annotations

import pytest

from inkcat.config import HARDWARE_PRESETS, MODEL_PRESETS, HardwareProfile, estimate_training_memory_gb
from inkcat.training import build_training_plan


@pytest.mark.parametrize("stage", ["pretrain", "sft"])
def test_t4_plan_default_is_runnable_and_describes_amp_storage(stage):
    spec = MODEL_PRESETS["inkcat-0.2-t4-500m"]
    plan = build_training_plan(spec.name, "colab-t4-16g", stage=stage)
    assert plan["seq_len"] == 1024
    assert plan["model_input_seq_len"] == plan["seq_len"] + (stage == "pretrain")
    assert plan["model_input_seq_len"] <= spec.max_position_embeddings
    assert plan["effective_batch_tokens"] == 2 * 8 * plan["seq_len"]
    assert plan["memory_estimate_basis"] == "inkcat_torch_fp32_parameters"
    assert plan["parameter_storage_precision"] == "fp32" and plan["precision"] == "fp16"
    assert plan["memory_units"] == "GiB" and not plan["quality_passed"]


def test_plan_checks_actual_packed_context_and_explicit_precision():
    name = "inkcat-0.2-t4-500m"
    with pytest.raises(ValueError, match="context"):
        build_training_plan(name, "colab-t4-16g", seq_len=2048)
    assert build_training_plan(name, "colab-t4-16g", seq_len=2047)["model_input_seq_len"] == 2048
    assert build_training_plan(name, "colab-t4-16g", stage="sft", seq_len=2048)["model_input_seq_len"] == 2048
    with pytest.raises(ValueError, match="bf16"):
        build_training_plan(name, "colab-t4-16g", precision="bf16")
    cpu = build_training_plan(name, "cpu-dev")
    assert cpu["precision"] == cpu["parameter_storage_precision"] == "fp32"
    with pytest.raises(ValueError, match="fp16"):
        build_training_plan(name, "cpu-dev", precision="fp16")


@pytest.mark.parametrize("bad", [0, -1, True, 2.5])
def test_plan_rejects_invalid_grad_accum(bad):
    with pytest.raises((TypeError, ValueError), match="grad_accum_steps"):
        build_training_plan("inkcat-0.2-t4-500m", "colab-t4-16g", grad_accum_steps=bad)


@pytest.mark.parametrize("capacity,fraction", [(0, .8), (-1, .8), (16, 0), (16, -1), (16, 1.01)])
def test_memory_plan_rejects_invalid_hardware_budget(capacity, fraction):
    base = HARDWARE_PRESETS["colab-t4-16g"]
    hardware = HardwareProfile(base.name, base.display_name, capacity, base.recommended_backend,
                               fraction, base.supports_bf16, base.supports_mps)
    with pytest.raises(ValueError, match="hardware"):
        estimate_training_memory_gb(MODEL_PRESETS["inkcat-0.2-t4-500m"], hardware)


def test_future_mlx_lora_remains_a_labeled_hypothetical_plan():
    plan = build_training_plan("inkcat-0.2-3b", "m5p-64g", lora_rank=16)
    assert plan["precision"] == "bf16" and plan["seq_len"] == 4096
    assert plan["memory_estimate_basis"] == "hypothetical_precision_storage"
    assert plan["parameter_storage_precision"] == "bf16"
    assert plan["execution_supported"] is False and plan["quality_passed"] is False


def test_quantized_optimizer_plan_does_not_promise_unverified_8bit_state():
    plan = build_training_plan("inkcat-0.2-t4-1b", "colab-t4-16g", optimizer="adamw8bit", micro_batch_size=1)
    adamw = build_training_plan("inkcat-0.2-t4-1b", "colab-t4-16g", optimizer="adamw", micro_batch_size=1)
    assert plan["optimizer_state_basis"] == "conservative_fp32_adamw_reserve_unverified_8bit"
    assert plan["memory_estimate_gb"]["optimizer_gb"] == adamw["memory_estimate_gb"]["optimizer_gb"]
