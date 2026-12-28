"""Tests for Classical Chinese SFT templates, device resolution, AMP/grad-accum, and checkpoints."""

import math
from pathlib import Path
import pytest

from src.training.sft_trainer import (
    CLASSICAL_SFT_TASKS,
    SFTConfig,
    SFTTrainer,
    format_classical_sft_prompt,
    resolve_sft_device,
)


def test_classical_sft_tasks_tuple():
    assert CLASSICAL_SFT_TASKS == ("chat", "compose_poem", "revise_poem", "classical_writing")


@pytest.mark.parametrize("task", CLASSICAL_SFT_TASKS)
def test_format_classical_sft_prompt_includes_task_and_assistant_marker(task):
    messages = [
        {"role": "system", "content": "守格律，尚雅正。"},
        {"role": "user", "content": "春夜喜雨"},
    ]
    prompt = format_classical_sft_prompt(messages, task=task)
    assert "守格律，尚雅正。" in prompt
    assert "春夜喜雨" in prompt
    assert prompt.endswith("### 助手：\n")


def test_format_classical_sft_prompt_trims_middle_turns_before_system_and_latest_user():
    draft = "舊作：\n孤帆遠影碧空盡\n唯見長江天際流"
    messages = [
        {"role": "system", "content": "SYSTEM_RULE: 律詩對仗嚴謹"},
        {"role": "user", "content": "OLD_TURN_1_" + "甲" * 120},
        {"role": "assistant", "content": "OLD_RESP_1_" + "乙" * 120},
        {"role": "user", "content": "OLD_TURN_2_" + "丙" * 120},
        {"role": "assistant", "content": "OLD_RESP_2_" + "丁" * 120},
        {"role": "user", "content": f"請改此詩：{draft}"},
    ]
    prompt = format_classical_sft_prompt(messages, task="revise_poem", max_prompt_chars=180)
    assert "SYSTEM_RULE: 律詩對仗嚴謹" in prompt
    assert "孤帆遠影碧空盡" in prompt
    assert "唯見長江天際流" in prompt
    assert "OLD_TURN_1_" not in prompt
    assert prompt.endswith("### 助手：\n")


def test_format_classical_sft_prompt_rejects_invalid_task():
    with pytest.raises(ValueError, match="Unsupported Classical SFT task"):
        format_classical_sft_prompt([{"role": "user", "content": "hi"}], task="unknown_task")


def test_resolve_sft_device_cpu_and_auto():
    assert str(resolve_sft_device(None)) == "cpu"
    assert str(resolve_sft_device("cpu")) == "cpu"
    resolved_auto = resolve_sft_device("auto")
    assert str(resolved_auto).startswith(("cpu", "cuda"))
    with pytest.raises(ValueError, match="Unsupported SFT device"):
        resolve_sft_device("tpu:0")


def test_sft_trainer_preserves_accelerator_not_implemented():
    with pytest.raises(NotImplementedError):
        SFTTrainer(config=SFTConfig(), accelerator=object())


def test_format_classical_sft_prompt_respects_small_max_prompt_chars():
    messages = [
        {"role": "system", "content": "守格律，尚雅正。"},
        {"role": "user", "content": "春夜喜雨，好雨知時節，當春乃發生。"},
    ]
    prompt = format_classical_sft_prompt(messages, task="compose_poem", max_prompt_chars=12)
    assert len(prompt) <= 12


def test_sft_trainer_rejects_bool_accumulation_steps_and_invalid_amp_dtype():
    with pytest.raises(ValueError, match="accumulation_steps"):
        SFTTrainer(config=SFTConfig(accumulation_steps=True), device="cpu")
    with pytest.raises(ValueError, match="amp_dtype"):
        SFTTrainer(config=SFTConfig(amp_dtype="float32"), device="cpu")


def test_torch_sft_config_grad_accum_and_atomic_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")

    from src.model import SimpleTransformer

    cfg = SFTConfig(
        model_save_dir=str(tmp_path),
        accumulation_steps=2,
        use_gradient_checkpointing=True,
        use_amp=False,
        amp_dtype="float16",
        learning_rate=1e-3,
    )
    model = SimpleTransformer(
        vocab_size=64,
        d_model=32,
        nhead=2,
        num_layers=1,
        dim_feedforward=64,
        max_len=32,
        mode="modern",
    )
    trainer = SFTTrainer(config=cfg, model=model, device="cpu")
    assert str(trainer.device) == "cpu"

    # Verify response-only loss masking (-100 on prompt tokens)
    input_ids = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    labels = torch.tensor([[-100, -100, -100, 4, 5]], dtype=torch.long)
    attn = torch.ones_like(input_ids)
    batch = {"input_ids": input_ids, "labels": labels, "attention_mask": attn}

    trainer.optimizer = torch.optim.AdamW(trainer.model.parameters(), lr=1e-3)
    trainer.optimizer.zero_grad(set_to_none=True)

    # Gradient accumulation across 2 microbatches
    loss1, metrics1 = trainer.compute_loss(batch)
    (loss1 / 2).backward()
    assert trainer.model.output_layer.weight.grad is not None
    grad_after_1 = trainer.model.output_layer.weight.grad.clone()
    loss2, metrics2 = trainer.compute_loss(batch)
    (loss2 / 2).backward()
    assert not torch.equal(trainer.model.output_layer.weight.grad, grad_after_1)
    assert metrics1["num_tokens"] == 2
    assert metrics2["num_tokens"] == 2
    trainer.optimizer.step()
    trainer.optimizer.zero_grad(set_to_none=True)

    # One epoch over 3 batches with accumulation_steps=2 -> exactly 2 optimizer steps
    summary = trainer.train_epoch([batch, batch, batch], epoch=0)
    assert trainer.global_step == 2
    assert math.isfinite(summary["loss"])
    assert math.isfinite(summary["train_loss"])

    # Atomic checkpoint save & load round-trip after mutating weights
    ckpt_path = Path(tmp_path) / "sft_ckpt.pt"
    saved = trainer.save_sft_checkpoint(ckpt_path, step=7, epoch=1, metadata={"task": "compose_poem"})
    assert saved == ckpt_path
    assert ckpt_path.exists()

    with torch.no_grad():
        for p in trainer.model.parameters():
            p.add_(1.0)

    loaded = trainer.load_sft_checkpoint(ckpt_path)
    assert loaded["step"] == 7
    assert loaded["epoch"] == 1
    assert loaded["metadata"] == {"task": "compose_poem"}
    loss_after, _ = trainer.compute_loss(batch)
    assert torch.isfinite(loss_after)
