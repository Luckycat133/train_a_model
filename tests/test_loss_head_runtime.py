"""Real CPU checks for assistant-masked, rematerialized loss-head computation."""
from __future__ import annotations

from copy import deepcopy

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

from inkcat import kernels
from inkcat.config import ModelSpec
from inkcat.model import InkcatForCausalLM

SPEC = ModelSpec("inkcat-loss-head-tiny", 33, 16, 1, 4, 2, 32, 32, True, False)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_ignored_hidden_rows_never_enter_head_or_poison_gradients(bad):
    generator = torch.Generator().manual_seed(23)
    hidden = torch.randn(2, 9, 4, generator=generator)
    weight = torch.randn(13, 4, generator=generator, requires_grad=True)
    labels = torch.full((2, 9), -100, dtype=torch.long)
    labels[0, 2:4] = torch.tensor([2, 3])
    labels[1, 7] = 5
    mask = labels[:, 1:] != -100
    hidden[:, :-1][~mask] = bad
    hidden[:, -1] = bad
    hidden.requires_grad_()
    loss = kernels.chunked_cross_entropy(hidden, weight, labels, chunk_size=3)
    ref_h = hidden.detach()[:, :-1][mask].clone().requires_grad_()
    ref_w = weight.detach().clone().requires_grad_()
    reference = F.cross_entropy(ref_h @ ref_w.T, labels[:, 1:][mask])
    reference.backward()
    loss.backward()
    torch.testing.assert_close(loss, reference)
    assert torch.isfinite(weight.grad).all()
    torch.testing.assert_close(weight.grad, ref_w.grad)
    torch.testing.assert_close(hidden.grad[:, :-1][mask], ref_h.grad)
    assert torch.isfinite(hidden.grad).all()
    assert not hidden.grad[:, :-1][~mask].any() and not hidden.grad[:, -1].any()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("chunk_size", [128, 1024])
def test_half_loss_sum_accumulates_in_fp32_without_overflow(dtype, chunk_size):
    # Every wrong target costs ~200. A finite average must not overflow
    # merely because the accumulated sum exceeds the FP16 maximum.
    hidden = torch.full((1, 402, 1), 100., dtype=dtype, requires_grad=True)
    weight = torch.tensor([[1.], [-1.]], dtype=dtype, requires_grad=True)
    labels = torch.ones(1, 402, dtype=torch.long)
    result = kernels.chunked_cross_entropy(hidden, weight, labels, chunk_size=chunk_size)
    ref_h = hidden.detach().clone().requires_grad_()
    ref_w = weight.detach().clone().requires_grad_()
    ref = F.cross_entropy((ref_h[:, :-1] @ ref_w.T).reshape(-1, 2).float(), labels[:, 1:].reshape(-1))
    assert result.dtype == torch.float32 and torch.isfinite(result)
    torch.testing.assert_close(result, ref, rtol=1e-6, atol=1e-6)
    result.backward()
    ref.backward()
    assert torch.isfinite(hidden.grad).all() and torch.isfinite(weight.grad).all()
    torch.testing.assert_close(hidden.grad, ref_h.grad, rtol=3e-3, atol=3e-3)
    torch.testing.assert_close(weight.grad, ref_w.grad, rtol=5e-3, atol=.5)


@pytest.mark.parametrize("gradient", [False, True])
def test_only_supervised_rows_are_projected_and_empty_chunks_are_skipped(monkeypatch, gradient):
    generator = torch.Generator().manual_seed(27)
    h = torch.randn(2, 17, 6, generator=generator, requires_grad=gradient)
    w = torch.randn(41, 6, generator=generator, requires_grad=gradient)
    labels = torch.full((2, 17), -100, dtype=torch.long)
    labels[0, 1:3] = torch.tensor([2, 4])
    labels[1, 9] = 5
    labels[1, 14] = 7
    rows = []
    real = F.cross_entropy

    def observe(logits, *args, **kwargs):
        rows.append(tuple(logits.shape))
        return real(logits, *args, **kwargs)

    monkeypatch.setattr(kernels.F, "cross_entropy", observe)
    with torch.set_grad_enabled(gradient):
        loss = kernels.chunked_cross_entropy(h, w, labels, chunk_size=4)
    # Baseline projects 32 positions (1,312 logit elements); target-aware
    # path projects exactly 4 (164), with no empty chunk call.
    assert rows == [(2, 41), (1, 41), (1, 41)]
    if gradient:
        loss.backward()
        assert sum(shape[0] for shape in rows[3:]) == 4
        assert torch.isfinite(h.grad).all() and torch.isfinite(w.grad).all()


def test_checkpoint_keeps_original_hidden_backing_not_full_shifted_copy():
    hidden = torch.randn(2, 13, 6, requires_grad=True)
    weight = torch.randn(41, 6, requires_grad=True)
    labels = torch.full((2, 13), -100, dtype=torch.long)
    labels[0, 2:5] = torch.tensor([1, 2, 3])
    labels[1, 8:11] = torch.tensor([2, 4, 6])
    source = hidden.untyped_storage().data_ptr()
    input_chunks = []

    def pack(tensor):
        if tensor.ndim == 3 and tensor.shape[-1] == hidden.shape[-1] and tensor.numel():
            input_chunks.append(tensor.untyped_storage().data_ptr())
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = kernels.chunked_cross_entropy(hidden, weight, labels, chunk_size=4)
    assert input_chunks and set(input_chunks) == {source}
    loss.backward()


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_native_model_sparse_loss_matches_full_logits_gradients_and_norm_rows(tied, checkpointing):
    from dataclasses import replace

    torch.manual_seed(91)
    model = InkcatForCausalLM(replace(SPEC, tie_word_embeddings=tied))
    reference = deepcopy(model)
    if checkpointing:
        model.gradient_checkpointing_enable()
    x = torch.randint(0, SPEC.vocab_size, (2, 13))
    labels = torch.full_like(x, -100)
    labels[0, 2:4] = x[0, 2:4]
    labels[1, 8:11] = x[1, 8:11]
    count = int((labels[:, 1:] != -100).sum())
    normalized = []
    hook = model.norm.register_forward_pre_hook(lambda module, args: normalized.append(args[0].numel() // SPEC.hidden_size))
    try:
        loss, _ = model(x, labels=labels, chunk_size=4)
        assert sum(normalized) == count
        loss.backward()
        assert sum(normalized) == 2 * count  # real backward rematerialization
    finally:
        hook.remove()
    logits, _ = reference(x)
    expected = F.cross_entropy(logits[:, :-1].reshape(-1, SPEC.vocab_size), labels[:, 1:].reshape(-1), ignore_index=-100)
    expected.backward()
    torch.testing.assert_close(loss, expected, rtol=1e-6, atol=1e-6)
    for (name, p), (ref_name, q) in zip(model.named_parameters(), reference.named_parameters()):
        assert name == ref_name and p.grad is not None and q.grad is not None
        torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=2e-5, msg=lambda msg, name=name: name + ": " + msg)


@pytest.mark.parametrize("length", [1, 8])
def test_model_zero_targets_retains_exact_zero_grad_for_final_norm_and_head(length):
    model = InkcatForCausalLM(SPEC)
    x = torch.zeros((2, length), dtype=torch.long)
    labels = torch.full_like(x, -100)
    norm_rows = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t):
        hook = model.norm.register_forward_pre_hook(lambda module, args: norm_rows.append(args[0].numel()))
        try:
            loss, _ = model(x, labels=labels)
            loss.backward()
        finally:
            hook.remove()
    assert loss.item() == 0 and sum(norm_rows) == 0
    assert model.norm.weight.grad is not None and not model.norm.weight.grad.any()
    assert model.lm_head_weight.grad is not None and not model.lm_head_weight.grad.any()


def test_strided_hidden_label_views_keep_same_direct_loss_and_gradients():
    h = torch.randn(3, 5, 11, requires_grad=True)
    hidden = h.transpose(1, 2)
    w = torch.randn(19, 5, requires_grad=True)
    padded = torch.randint(0, 19, (3, 22))
    labels = padded[:, ::2]
    labels[0, 2:4] = -100
    labels[1, 6:] = -100
    loss = kernels.chunked_cross_entropy(hidden, w, labels, chunk_size=3)
    loss.backward()
    grads = h.grad.clone(), w.grad.clone()
    h.grad = w.grad = None
    expected = F.cross_entropy((hidden[:, :-1] @ w.T).reshape(-1, 19),
                               labels[:, 1:].reshape(-1), ignore_index=-100)
    expected.backward()
    torch.testing.assert_close(loss, expected, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(grads[0], h.grad, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(grads[1], w.grad, atol=1e-6, rtol=1e-5)


def test_model_ignored_post_decoder_values_do_not_contaminate_final_norm_or_head():
    torch.manual_seed(55)
    model = InkcatForCausalLM(SPEC)
    x = torch.randint(0, SPEC.vocab_size, (2, 9))
    labels = torch.full_like(x, -100)
    labels[0, 2:5] = x[0, 2:5]
    labels[1, 7:9] = x[1, 7:9]
    supervised = torch.zeros_like(labels, dtype=torch.bool)
    supervised[:, :-1] = labels[:, 1:] != -100

    def inject(_module, _args, result):
        hidden, present = result
        # Artificially corrupt only the positions that reach the final loss
        # head, after all causal decoder computations have finished.
        hidden = hidden.masked_fill(~supervised.unsqueeze(-1), float("nan"))
        return hidden, present

    hook = model.layers[-1].register_forward_hook(inject)
    try:
        loss, _ = model(x, labels=labels, chunk_size=4)
        loss.backward()
    finally:
        hook.remove()
    assert torch.isfinite(loss)
    assert torch.isfinite(model.norm.weight.grad).all()
    assert torch.isfinite(model.lm_head_weight.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_only_final_norm_trainable_retains_gradient_and_rematerializes():
    model = InkcatForCausalLM(SPEC)
    for p in model.parameters():
        p.requires_grad_(False)
    model.norm.weight.requires_grad_(True)
    x = torch.randint(0, SPEC.vocab_size, (2, 7))
    labels = torch.full_like(x, -100)
    labels[:, 4:] = x[:, 4:]
    seen = []
    hook = model.norm.register_forward_pre_hook(lambda m, args: seen.append(args[0].numel() // SPEC.hidden_size))
    try:
        loss, _ = model(x, labels=labels, chunk_size=3)
        loss.backward()
    finally:
        hook.remove()
    assert sum(seen) == 2 * int((labels[:, 1:] != -100).sum())
    assert model.norm.weight.grad is not None and torch.isfinite(model.norm.weight.grad).all()
    assert model.norm.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.parameters() if p is not model.norm.weight)


def test_caller_supplied_nonpointwise_normalizer_keeps_whole_input_semantics():
    class GlobalNorm(torch.nn.Module):
        def forward(self, hidden):
            return hidden - hidden.mean(dim=1, keepdim=True)

    model = InkcatForCausalLM(SPEC)
    model.norm = GlobalNorm()
    x = torch.randint(0, SPEC.vocab_size, (2, 7))
    labels = torch.full_like(x, -100)
    labels[:, 4:] = x[:, 4:]
    with torch.no_grad():
        logits, _ = model(x)
        expected = F.cross_entropy(logits[:, :-1].reshape(-1, SPEC.vocab_size),
                                   labels[:, 1:].reshape(-1), ignore_index=-100)
        loss, _ = model(x, labels=labels, chunk_size=3)
    torch.testing.assert_close(loss, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_native_sparse_head_cpu_autocast_matches_retained_old_chunk_reference(dtype):
    torch.manual_seed(78)
    actual = InkcatForCausalLM(SPEC)
    reference = deepcopy(actual)
    x = torch.randint(0, SPEC.vocab_size, (2, 11))
    labels = torch.full_like(x, -100)
    labels[0, 4:7] = x[0, 4:7]
    labels[1, 9:11] = x[1, 9:11]
    with torch.autocast("cpu", dtype=dtype):
        loss, _ = actual(x, labels=labels, chunk_size=3)
        hidden = reference.embed_tokens(x)
        for layer in reference.layers:
            hidden, _ = layer(hidden, causal=True)
        hidden = reference.norm(hidden)[:, :-1].contiguous()
        targets = labels[:, 1:].contiguous()
        expected = sum(
            F.cross_entropy((hidden[:, start:start + 3] @ reference.lm_head_weight.T).reshape(-1, SPEC.vocab_size),
                            targets[:, start:start + 3].reshape(-1), ignore_index=-100, reduction="sum")
            for start in range(0, targets.shape[1], 3)
        ) / (targets != -100).sum()
    loss.backward()
    expected.backward()
    torch.testing.assert_close(loss, expected, rtol=1e-6, atol=1e-6)
    for (name, p), (_, q) in zip(actual.named_parameters(), reference.named_parameters()):
        # CPU AMP reductions can group zero rows differently after compaction;
        # retain the original exact rematerialization regression separately.
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-2, atol=2e-4, msg=lambda msg, name=name: name + ": " + msg)
