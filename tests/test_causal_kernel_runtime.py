"""Real CPU small-tensor checks for causal kernels/cache/generation."""
from __future__ import annotations

from dataclasses import replace
import contextlib
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

from inkcat.config import ModelSpec
from inkcat.kernels import FusedGQAAttention, RotaryEmbedding, apply_rotary_emb, chunked_cross_entropy
from inkcat.model import InkcatForCausalLM


SPEC = ModelSpec(name="inkcat-causal-tiny", vocab_size=32, hidden_size=16, num_layers=2,
                 num_attention_heads=2, num_key_value_heads=1, intermediate_size=32,
                 max_position_embeddings=16, tie_word_embeddings=True, vision_enabled=False)


def test_chunked_ce_does_not_retain_vocabulary_activations_before_backward():
    torch.manual_seed(12)
    batch, length, hidden_dim, vocab, chunk = 2, 13, 6, 41, 4
    hidden = torch.randn(batch, length, hidden_dim, requires_grad=True)
    weight = torch.randn(vocab, hidden_dim, requires_grad=True)
    labels = torch.randint(0, vocab, (batch, length))
    labels[0, 3] = -100
    saved = []
    weight_storage = weight.untyped_storage().data_ptr()

    def pack(tensor):
        saved.append((tuple(tensor.shape), tensor.untyped_storage().data_ptr()))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        loss = chunked_cross_entropy(hidden, weight, labels, chunk_size=chunk)
    retained_vocab_activations = [
        shape for shape, pointer in saved
        if len(shape) >= 2 and shape[-1] == vocab and pointer != weight_storage
    ]
    assert retained_vocab_activations == [], retained_vocab_activations
    loss.backward()
    grads = (hidden.grad.clone(), weight.grad.clone())
    hidden.grad = weight.grad = None
    reference = F.cross_entropy((hidden[:, :-1] @ weight.T).reshape(-1, vocab),
                                labels[:, 1:].reshape(-1), ignore_index=-100)
    reference.backward()
    assert loss.item() == pytest.approx(reference.item(), abs=1e-6)
    torch.testing.assert_close(grads[0], hidden.grad, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(grads[1], weight.grad, atol=1e-6, rtol=1e-5)


def test_chunked_ce_rejects_extra_labels_and_invalid_chunk_size():
    hidden = torch.randn(1, 4, 6)
    weight = torch.randn(11, 6)
    with pytest.raises(ValueError, match="labels.*shape"):
        chunked_cross_entropy(hidden, weight, torch.zeros(1, 5, dtype=torch.long), chunk_size=1)
    with pytest.raises(ValueError, match="chunk_size"):
        chunked_cross_entropy(hidden, weight, torch.zeros(1, 4, dtype=torch.long), chunk_size=0)


def test_empty_supervision_zero_gradients_for_hidden_and_head():
    hidden = torch.randn(1, 4, 6, requires_grad=True)
    weight = torch.randn(11, 6, requires_grad=True)
    labels = torch.full((1, 4), -100)
    loss = chunked_cross_entropy(hidden, weight, labels)
    assert loss.item() == 0.0
    loss.backward()
    assert hidden.grad is not None and not hidden.grad.any()
    assert weight.grad is not None and not weight.grad.any()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_chunk_rematerialization_restores_autocast_precision_in_backward(dtype):
    torch.manual_seed(31)
    hidden = torch.randn(2, 10, 6, requires_grad=True)
    weight = torch.randn(17, 6, requires_grad=True)
    labels = torch.randint(0, 17, (2, 10))
    labels[0, 2:5] = -100
    with torch.autocast("cpu", dtype=dtype):
        rematerialized = chunked_cross_entropy(hidden, weight, labels, chunk_size=4)
    rematerialized.backward()
    grads = hidden.grad.clone(), weight.grad.clone()
    hidden.grad = weight.grad = None
    targets = labels[:, 1:]
    shifted = hidden[:, :-1].contiguous()
    with torch.autocast("cpu", dtype=dtype):
        retained = sum(
            F.cross_entropy((shifted[:, start:start + 4] @ weight.T).reshape(-1, 17),
                            targets[:, start:start + 4].reshape(-1), ignore_index=-100, reduction="sum")
            for start in range(0, 9, 4)
        ) / (targets != -100).sum()
    retained.backward()
    torch.testing.assert_close(rematerialized, retained, atol=0, rtol=0)
    torch.testing.assert_close(grads[0], hidden.grad, atol=0, rtol=0)
    torch.testing.assert_close(grads[1], weight.grad, atol=0, rtol=0)


def test_rope_reuses_typed_storage_until_growth_and_preserves_values():
    rotary = RotaryEmbedding(8, max_seq_len=6)
    a, b = rotary.get_cos_sin(3, device="cpu", dtype=torch.float64)
    c, d = rotary.get_cos_sin(5, device="cpu", dtype=torch.float64)
    assert a.untyped_storage().data_ptr() == c.untyped_storage().data_ptr()
    assert b.untyped_storage().data_ptr() == d.untyped_storage().data_ptr()
    torch.testing.assert_close(a, c[:3])
    bigger_c, bigger_d = rotary.get_cos_sin(10, device="cpu", dtype=torch.float64)
    assert bigger_c.shape == bigger_d.shape == (10, 8)
    torch.testing.assert_close(bigger_c[:5], c)
    torch.testing.assert_close(bigger_d[:5], d)
    assert rotary.state_dict() == {}  # cache must never alter checkpoint keys
    with pytest.raises(ValueError, match="even"):
        RotaryEmbedding(7)


def test_rope_cache_built_in_inference_mode_remains_trainable():
    rotary = RotaryEmbedding(8, max_seq_len=2)
    with torch.inference_mode():
        rotary.get_cos_sin(5, dtype=torch.float64)  # grow master and active cache
    assert not rotary.cos.is_inference() and not rotary._active_cos.is_inference()
    q = torch.randn(1, 2, 5, 8, dtype=torch.float64, requires_grad=True)
    k = torch.randn(1, 1, 5, 8, dtype=torch.float64, requires_grad=True)
    cos, sin = rotary.get_cos_sin(5, dtype=q.dtype)
    qrot, krot = apply_rotary_emb(q, k, cos, sin)
    (qrot.square().sum() + krot.square().sum()).backward()
    assert q.grad is not None and k.grad is not None


def test_invalid_head_dimension_is_rejected_at_model_construction():
    with pytest.raises(ValueError, match="even"):
        InkcatForCausalLM(replace(SPEC, hidden_size=14))


def test_forward_rejects_mixed_layer_cache_positions_and_extra_layers():
    model = InkcatForCausalLM(SPEC).eval()
    x = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        _, past = model(x, use_cache=True)
        short = tuple(t[:, :, :-1, :] for t in past[1])
        with pytest.raises(ValueError, match="cache.*length"):
            model(x[:, :1], past_key_values=(past[0], short), use_cache=True)
        with pytest.raises(ValueError, match="cache.*layers"):
            model(x[:, :1], past_key_values=(*past, past[0]), use_cache=True)


def test_attention_cache_shape_and_dtype_mismatches_are_explicit():
    attention = FusedGQAAttention(16, 2, 1).eval()
    x = torch.randn(1, 4, 16)
    with torch.no_grad():
        _, past = attention(x, use_cache=True)
        with pytest.raises(ValueError, match="cache.*dtype"):
            attention(x[:, :1], past_key_values=tuple(t.double() for t in past))
        with pytest.raises(ValueError, match="cache.*shape"):
            attention(x, past_key_values=tuple(t.repeat(2, 1, 1, 1) for t in past))
        _, not_requested = attention(x, use_cache=False)
        assert not_requested is None


def test_turing_sdpa_dispatch_allows_math_fallback_without_claiming_cuda_execution(monkeypatch):
    attention = FusedGQAAttention(16, 2, 1)
    allowed = []
    fake_query = SimpleNamespace(is_cuda=True, device=torch.device("cuda:0"))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (7, 5))
    if attention._sdpa_kernel_fn is not None:
        def accept(backends):
            allowed.extend(backends)
            return contextlib.nullcontext()
        attention._sdpa_kernel_fn = accept
        with attention._attention_context(fake_query):
            pass
        assert {backend.name for backend in allowed} == {"EFFICIENT_ATTENTION", "MATH"}
    else:
        def accept_legacy(**flags):
            allowed.append(flags)
            return contextlib.nullcontext()
        attention._legacy_sdpa_kernel = accept_legacy
        with attention._attention_context(fake_query):
            pass
        assert allowed == [{"enable_flash": False, "enable_math": True, "enable_mem_efficient": True}]
    allowed.clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 0))
    with attention._attention_context(fake_query):
        pass
    assert not allowed


def test_forward_rejects_context_overrun_and_inconsistent_labels():
    model = InkcatForCausalLM(SPEC)
    with pytest.raises(ValueError, match="context"):
        model(torch.zeros(1, SPEC.max_position_embeddings + 1, dtype=torch.long))
    with pytest.raises(ValueError, match="labels.*shape"):
        model(torch.zeros(1, 4, dtype=torch.long), labels=torch.zeros(1, 5, dtype=torch.long))
    with pytest.raises(ValueError, match="cache"):
        model(torch.zeros(1, 4, dtype=torch.long), labels=torch.zeros(1, 4, dtype=torch.long), use_cache=True)


def test_causal_prefix_does_not_depend_on_future_and_cache_equivalence():
    torch.manual_seed(23)
    model = InkcatForCausalLM(SPEC).eval()
    x = torch.randint(0, SPEC.vocab_size, (2, 9))
    changed = x.clone()
    changed[:, 5:] = (changed[:, 5:] + 1) % SPEC.vocab_size
    with torch.no_grad():
        full, _ = model(x)
        changed_full, _ = model(changed)
        torch.testing.assert_close(full[:, :5], changed_full[:, :5], atol=1e-6, rtol=1e-5)
        _, past = model(x[:, :4], use_cache=True)
        remaining, present = model(x[:, 4:], past_key_values=past, use_cache=True)
        torch.testing.assert_close(remaining, full[:, 4:], atol=1e-5, rtol=1e-4)
        assert all(pair[0].shape == (2, SPEC.num_key_value_heads, 9, 8) for pair in present)


class _FixedBatchModel(InkcatForCausalLM):
    def __init__(self):
        super().__init__(SPEC)
        self.calls = 0

    def forward(self, input_ids, **kwargs):
        batch, length = input_ids.shape
        logits = torch.full((batch, length, self.spec.vocab_size), -10.)
        rows = [(1, 4), (5, 4), (6, 1)]
        for index, token in enumerate(rows[self.calls][:batch]):
            logits[index, -1, token] = 10.
        self.calls += 1
        return logits, object()


def test_batch_generation_freezes_finished_rows_and_restores_training_mode():
    model = _FixedBatchModel().train()
    start = torch.tensor([[2, 3], [2, 3]])
    out = model.generate(start, max_new_tokens=4, temperature=0, eos_token_id=1, top_p=1)
    assert out[:, 2:].tolist() == [[1, 1, 1], [4, 4, 1]]
    assert model.training


@pytest.mark.parametrize(("kwargs", "message"), [
    ({"max_new_tokens": -1}, "max_new_tokens"),
    ({"temperature": -1.0}, "temperature"),
    ({"temperature": float("nan")}, "temperature"),
    ({"top_k": 1.5}, "top_k"),
    ({"repetition_penalty": float("inf")}, "repetition_penalty"),
    ({"eos_token_id": 99}, "eos_token_id"),
    ({"max_new_tokens": 99}, "context"),
])
def test_generation_rejects_invalid_direct_options_before_forward(kwargs, message):
    model = _FixedBatchModel()
    with pytest.raises(ValueError, match=message):
        model.generate(torch.tensor([[2, 3]]), **kwargs)
    assert model.calls == 0


def test_greedy_generation_refuses_nonfinite_logits_and_keeps_mode():
    class BadModel(_FixedBatchModel):
        def forward(self, input_ids, **kwargs):
            logits, past = super().forward(input_ids, **kwargs)
            logits[0, -1, 7] = float("nan")
            return logits, past

    model = BadModel().train()
    with pytest.raises(RuntimeError, match="non-finite"):
        model.generate(torch.tensor([[2, 3]]), max_new_tokens=1, temperature=0)
    assert model.training


def test_zero_generation_is_noop_without_forward_or_mode_change():
    model = _FixedBatchModel().train()
    start = torch.tensor([[2, 3]])
    result = model.generate(start, max_new_tokens=0, temperature=None, top_k=None)
    assert torch.equal(start, result) and start.data_ptr() != result.data_ptr()
    assert model.calls == 0 and model.training


def test_training_context_budgets_fail_before_data_or_model_access(tmp_path, monkeypatch):
    from inkcat import colab_runner as runner
    monkeypatch.setattr(runner, "_require_torch", lambda: pytest.fail("model allocation reached"))
    common = dict(optimizer="adamw", checkpoint_dir=tmp_path / "ckpts", status_file=tmp_path / "status.json")
    with pytest.raises(ValueError, match=r"seq_len \+ 1.*context"):
        runner.run_pretrain(SPEC, train_bin=tmp_path / "missing.bin", seq_len=16, **common)
    with pytest.raises(ValueError, match="SFT seq_len.*context"):
        runner.run_sft(SPEC, train_jsonl=tmp_path / "missing.jsonl", val_jsonl=None,
                       tokenizer_path=tmp_path / "missing_vocab.json", init_checkpoint=None, seq_len=17, **common)
    assert not list(tmp_path.iterdir())
