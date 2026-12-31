"""Real PyTorch kernel + model tests for Inkcat 0.2 T4 kernels.

Skips cleanly without torch (``pytest.importorskip``); the CUDA/T4 kernels
run here on CPU in CI for correctness (loss/gradients/KV cache/checkpoint).
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")  # noqa: E402
import torch.nn.functional as F

from inkcat.chat_template import Message
from inkcat.config import ModelSpec
from inkcat.kernels import MemoryEfficientAdafactor, chunked_cross_entropy
from inkcat.model import InkcatForCausalLM
from inkcat.trainer_t4 import T4TrainConfig, T4Trainer, encode_chat_example

_TINY_SPEC = ModelSpec(
    name="inkcat-0.2-test-tiny",
    vocab_size=64,
    hidden_size=64,
    num_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    intermediate_size=128,
    max_position_embeddings=128,
    tie_word_embeddings=True,
    vision_enabled=False,
    languages=("zh-classical", "zh"),
)


def test_chunked_cross_entropy_matches_full_loss_and_gradients() -> None:
    torch.manual_seed(0)
    batch, seq_len, dim, vocab = 2, 17, 16, 32
    hidden = torch.randn(batch, seq_len, dim, requires_grad=True)
    lm_head_weight = torch.randn(vocab, dim, requires_grad=True)
    labels = torch.randint(0, vocab, (batch, seq_len))
    labels[0, 0] = -100
    labels[1, -1] = -100

    loss_chunked = chunked_cross_entropy(hidden, lm_head_weight, labels, chunk_size=5)
    loss_chunked.backward()

    hidden_grad = hidden.grad.clone()
    weight_grad = lm_head_weight.grad.clone()
    hidden.grad = None
    lm_head_weight.grad = None

    loss_full = F.cross_entropy(
        F.linear(hidden[:, :-1], lm_head_weight).reshape(-1, vocab),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    loss_full.backward()

    assert abs(loss_chunked.item() - loss_full.item()) < 1e-5, (
        loss_chunked.item(),
        loss_full.item(),
    )
    assert hidden.grad is not None and lm_head_weight.grad is not None
    assert (hidden_grad - hidden.grad).abs().max().item() < 1e-5
    assert (weight_grad - lm_head_weight.grad).abs().max().item() < 1e-5

    # All-ignored batch: finite zero loss attached to the graph, no NaN.
    all_ignored = torch.full((1, 5), -100)
    h_empty = hidden[:1, :5].detach().requires_grad_(True)
    w_empty = lm_head_weight.detach().requires_grad_(True)
    loss_empty = chunked_cross_entropy(h_empty, w_empty, all_ignored)
    assert torch.isfinite(loss_empty) and loss_empty.item() == 0.0
    loss_empty.backward()


def test_fused_blocks_and_model_forward_backward_with_checkpointing() -> None:
    torch.manual_seed(1)
    spec = _TINY_SPEC
    model = InkcatForCausalLM(spec)
    model.gradient_checkpointing_enable()
    model.train()

    input_ids = torch.randint(0, spec.vocab_size, (2, 16))
    labels = torch.randint(0, spec.vocab_size, (2, 16))
    loss, _ = model(input_ids, labels=labels)
    assert torch.isfinite(loss)
    loss.backward()

    for name, p in model.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert (p.grad.abs() > 0).any(), name


def test_kv_cache_matches_full_prefix_and_generates() -> None:
    torch.manual_seed(2)
    spec = _TINY_SPEC
    model = InkcatForCausalLM(spec)
    model.eval()

    input_ids = torch.randint(0, spec.vocab_size, (2, 10))
    with torch.no_grad():
        logits_full, _ = model(input_ids, use_cache=True)

    # Incremental decoding with the KV cache must match the full-prefix pass.
    with torch.no_grad():
        # Prefill the first 9 tokens; step the final token.
        _, presents_prefix = model(input_ids[:, :-1], use_cache=True)
        next_logits, _ = model(input_ids[:, -1:], past_key_values=presents_prefix, use_cache=True)
        assert next_logits.shape == (2, 1, spec.vocab_size)
        assert torch.allclose(next_logits[:, 0, :], logits_full[:, -1, :], atol=1e-4)

        # Multi-token cached step (past_len > 0 and tgt_len > 1: rectangular
        # causal mask path).
        _, presents_half = model(input_ids[:, :6], use_cache=True)
        tail_logits, _ = model(input_ids[:, 6:], past_key_values=presents_half, use_cache=True)
        assert torch.allclose(tail_logits, logits_full[:, 6:, :], atol=1e-4)

    # generate() runs cleanly: no EOS => fixed deterministic length (no flake).
    out = model.generate(input_ids[:, :4], max_new_tokens=6, temperature=1.0, top_k=0, eos_token_id=None)
    assert out.shape == (2, 10)

    # Batched EOS: stops once every sequence in the batch finishes.
    out_eos = model.generate(
        input_ids[:, :4], max_new_tokens=6, temperature=0.8, top_k=8, eos_token_id=1
    )
    assert out_eos.shape[0] == 2 and 5 <= out_eos.shape[1] <= 10

    # top_p and repetition_penalty options + validation.
    out_nucleus = model.generate(
        input_ids[:, :4],
        max_new_tokens=5,
        temperature=0.8,
        top_k=16,
        top_p=0.9,
        repetition_penalty=1.2,
        eos_token_id=None,
    )
    assert out_nucleus.shape == (2, 9)
    with pytest.raises(ValueError):
        model.generate(input_ids[:, :4], top_p=0.0)
    with pytest.raises(ValueError):
        model.generate(input_ids[:, :4], top_p=1.5)
    with pytest.raises(ValueError):
        model.generate(input_ids[:, :4], repetition_penalty=0.5)

    # top_p keeps the boundary token crossing top_p (right-shifted mask).
    class _FixedTopPModel(InkcatForCausalLM):
        def forward(self, input_ids, labels=None, past_key_values=None, use_cache=False, chunk_size=256):
            batch, seq = input_ids.shape
            logits = torch.full((batch, seq, self.spec.vocab_size), -100.0)
            logits[:, -1, 5] = 10.0  # ~0.50
            logits[:, -1, 6] = 10.0  # ~0.50
            logits[:, -1, 7] = 0.0   # ~0.00
            return logits, None

    fixed_model = _FixedTopPModel(spec)
    out_top_p = fixed_model.generate(
        input_ids[:1, :2],
        max_new_tokens=1,
        temperature=1.0,
        top_k=0,
        top_p=0.5,
        eos_token_id=None,
    )
    assert out_top_p[0, -1].item() in (5, 6)


def test_t4_trainer_pretrain_chat_sft_adafactor_and_atomic_checkpoint(tmp_path) -> None:
    torch.manual_seed(3)
    spec = _TINY_SPEC
    ckpt_path = tmp_path / "t4_ckpt.pt"

    vocab = {
        "<|bos|>": 0,
        "<|eos|>": 1,
        "<|user|>": 2,
        "<|assistant|>": 3,
        "<|think|>": 4,
        "<|/think|>": 5,
        "<|unk|>": 6,
        "床": 7,
        "前": 8,
        "明": 9,
        "月": 10,
        "光": 11,
        "疑": 12,
        "是": 13,
        "地": 14,
        "上": 15,
        "霜": 16,
    }
    messages = [
        {"role": "user", "content": "床前明月光"},
        {"role": "assistant", "content": "疑是地上霜"},
    ]

    def run_steps(optimizer_name):
        model = InkcatForCausalLM(spec)
        model.train()
        if optimizer_name == "adafactor":
            optimizer = MemoryEfficientAdafactor(model.parameters(), lr=1e-3)
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        config = T4TrainConfig(
            model_preset="inkcat-0.2-t4-500m",
            stage="sft",
            optimizer=optimizer_name,
            micro_batch_size=1,
            grad_accum_steps=2,
            seq_len=32,
            max_grad_norm=1.0,
        )
        trainer = T4Trainer(config, model, optimizer=optimizer, device="cpu")
        encoded = encode_chat_example(
            [Message(role=m["role"], content=m["content"]) for m in messages],
            vocab,
            max_len=2048,
        )
        batch = {
            "input_ids": torch.tensor([encoded["input_ids"]], dtype=torch.long),
            "labels": torch.tensor([encoded["labels"]], dtype=torch.long),
        }
        # Prompt (user + <|assistant|>) masked; assistant reply trained.
        assert all(t == -100 for t in batch["labels"][0][: encoded["prompt_len"]])
        assert all(t != -100 for t in batch["labels"][0][encoded["prompt_len"] :])
        m1 = trainer.train_step(batch)
        m2 = trainer.train_step(batch)
        assert m2["stepped"] is True
        assert m1["device"] == "cpu"
        # Gradients zeroed with set_to_none after the optimizer step.
        assert all(p.grad is None for p in model.parameters())
        return model, trainer

    # adamw path.
    model_adamw, trainer_adamw = run_steps("adamw")
    # MemoryEfficientAdafactor path (1B-full-param-on-T4 enablement, no bitsandbytes).
    model_adafac, trainer_adafac = run_steps("adafactor")

    # Atomic checkpoint save + weight mutation + weights_only=True restore.
    saved_weight = trainer_adamw.model.embed_tokens.weight.detach().clone()
    trainer_adamw.save_checkpoint(ckpt_path, step=42)
    assert ckpt_path.exists()
    with torch.no_grad():
        trainer_adamw.model.embed_tokens.weight.add_(1.0)
    assert not torch.allclose(
        trainer_adamw.model.embed_tokens.weight.detach(), saved_weight
    )
    loaded = trainer_adamw.load_checkpoint(ckpt_path, weights_only=True)
    assert loaded["step"] == 42
    assert torch.allclose(
        trainer_adamw.model.embed_tokens.weight.detach(), saved_weight
    )
