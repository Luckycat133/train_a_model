"""Compressed incremental GQA and private KV ownership on real CPU tensors."""
from __future__ import annotations

from copy import deepcopy

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

from inkcat import kernels
from inkcat.config import ModelSpec
from inkcat.kernels import FusedGQAAttention, _GenerationKVBuffer, apply_rotary_emb, validate_kv_cache
from inkcat.model import InkcatForCausalLM

SPEC = ModelSpec("incremental-gqa-tiny", 47, 48, 2, 6, 2, 64, 64, True, False)


def _repeat_reference(attention, hidden, past=None, *, causal=True, use_cache=True):
    """The literal pre-refactor repeat path, independent of candidate routing."""
    b, n, _ = hidden.shape
    qkv = attention.w_qkv(hidden)
    q_len, kv_len = attention.num_heads * attention.head_dim, attention.num_kv_heads * attention.head_dim
    q, k, v = qkv.split([q_len, kv_len, kv_len], dim=-1)
    q = q.view(b, n, attention.num_heads, attention.head_dim).transpose(1, 2)
    k = k.view(b, n, attention.num_kv_heads, attention.head_dim).transpose(1, 2)
    v = v.view(b, n, attention.num_kv_heads, attention.head_dim).transpose(1, 2)
    past_len = 0 if past is None else past[0].shape[2]
    total = past_len + n
    cos, sin = attention.rotary.get_cos_sin(total, device=q.device, dtype=q.dtype)
    q, k = apply_rotary_emb(q, k, cos[past_len:total], sin[past_len:total])
    if past is not None:
        k, v = torch.cat((past[0], k), 2), torch.cat((past[1], v), 2)
    elif use_cache:
        v = v.clone(memory_format=torch.contiguous_format)
    cache = (k, v) if use_cache else None
    if attention.num_heads != attention.num_kv_heads:
        factor = attention.num_heads // attention.num_kv_heads
        k, v = torch.repeat_interleave(k, factor, 1), torch.repeat_interleave(v, factor, 1)
    mask = None
    is_causal = past_len == 0 and causal
    if past_len and n > 1 and causal:
        mask = torch.arange(total)[None, :] <= past_len + torch.arange(n)[:, None]
    result = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                           dropout_p=attention.dropout if attention.training else 0.,
                                           is_causal=is_causal)
    return attention.o_proj(result.transpose(1, 2).contiguous().view(b, n, -1)), cache


@pytest.mark.parametrize("kv,group", [(1, 6), (2, 6), (2, 8), (3, 2)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
def test_single_token_sdpa_uses_compressed_heads_and_matches_repeat_reference(monkeypatch, kv, group, dtype):
    torch.manual_seed(37)
    heads, dim, batch, past_len = kv * group, 8, 2, 19
    attention = FusedGQAAttention(heads * dim, heads, kv, max_seq_len=32).to(dtype).eval()
    x = torch.randn(batch, 1, heads * dim).to(dtype)
    # Nontrivial distinct head histories, noncontiguous capacity views.
    past = tuple(torch.randn(batch, kv, 24, dim).to(dtype)[:, :, :past_len, :] for _ in range(2))
    with torch.no_grad():
        ref, ref_cache = _repeat_reference(attention, x, past)
    calls = []
    real = F.scaled_dot_product_attention

    def observe(q, k, v, **kwargs):
        calls.append((q, k, v, kwargs))
        return real(q, k, v, **kwargs)

    monkeypatch.setattr(kernels.F, "scaled_dot_product_attention", observe)
    with torch.no_grad():
        result, cache = attention(x, past_key_values=past, use_cache=True)
    assert len(calls) == 1
    q, k, v, opts = calls[0]
    assert q.shape == (batch, kv, group, dim)
    assert k.shape == v.shape == (batch, kv, past_len + 1, dim)
    assert not opts["is_causal"] and opts["attn_mask"] is None
    assert k.untyped_storage().data_ptr() == cache[0].untyped_storage().data_ptr()
    assert v.untyped_storage().data_ptr() == cache[1].untyped_storage().data_ptr()
    assert k.untyped_storage().nbytes() == k.numel() * k.element_size()
    assert v.untyped_storage().nbytes() == v.numel() * v.element_size()
    atol = 3e-3 if dtype in (torch.float16, torch.bfloat16) else 2e-6
    torch.testing.assert_close(result, ref, atol=atol, rtol=atol)
    for a, b in zip(cache, ref_cache):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("past_len", [0, 7])
def test_folded_queries_keep_per_head_order_and_gradient_equivalence(causal, past_len):
    torch.manual_seed(113)
    layer = FusedGQAAttention(48, 6, 2, dropout=0.).double().train()
    ref = deepcopy(layer)
    x = torch.randn(2, 1, 48, dtype=torch.float64, requires_grad=True)
    other_x = x.detach().clone().requires_grad_()
    past = None
    ref_past = None
    if past_len:
        past = tuple(torch.randn(2, 2, past_len, 8, dtype=torch.float64, requires_grad=True) for _ in range(2))
        ref_past = tuple(value.detach().clone().requires_grad_() for value in past)
    a, _ = layer(x, causal=causal, past_key_values=past, use_cache=True)
    b, _ = _repeat_reference(ref, other_x, ref_past, causal=causal, use_cache=True)
    torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)
    coeff = torch.randn_like(a)
    (a * coeff).sum().backward()
    (b * coeff).sum().backward()
    torch.testing.assert_close(x.grad, other_x.grad, atol=1e-10, rtol=1e-10)
    for p, q in zip(layer.parameters(), ref.parameters()):
        torch.testing.assert_close(p.grad, q.grad, atol=1e-10, rtol=1e-10)
    if past is not None:
        for p, q in zip(past, ref_past):
            torch.testing.assert_close(p.grad, q.grad, atol=1e-10, rtol=1e-10)


def test_multi_token_causal_and_dropout_paths_preserve_repeat_layout(monkeypatch):
    attention = FusedGQAAttention(48, 6, 2, dropout=.3).train()
    recorded = []
    real = F.scaled_dot_product_attention

    def capture(q, k, v, **options):
        recorded.append((q.shape, k.shape, options["is_causal"], options["dropout_p"], options["attn_mask"]))
        return real(q, k, v, **options)

    monkeypatch.setattr(kernels.F, "scaled_dot_product_attention", capture)
    x = torch.randn(2, 4, 48)
    torch.manual_seed(55)
    result, past = attention(x, use_cache=True)
    assert recorded[0][:4] == ((2, 6, 4, 8), (2, 6, 4, 8), True, .3)
    torch.manual_seed(55)
    reference, expected = _repeat_reference(attention, x)
    torch.testing.assert_close(result, reference, atol=0, rtol=0)
    torch.manual_seed(11)
    single, _ = attention(x[:, :1], past_key_values=past)
    torch.manual_seed(11)
    repeated, _ = _repeat_reference(attention, x[:, :1], expected, use_cache=False)
    torch.testing.assert_close(single, repeated, atol=0, rtol=0)
    assert recorded[-2][:4] == ((2, 6, 1, 8), (2, 6, 5, 8), False, .3)
    attention.eval()
    remaining, _ = attention(x[:, :2], past_key_values=past)
    reference, _ = _repeat_reference(attention, x[:, :2], past, use_cache=False)
    torch.testing.assert_close(remaining, reference, atol=0, rtol=0)
    assert recorded[-2][0] == (2, 6, 2, 8)
    assert recorded[-2][-1].shape == (2, 6)


def test_real_generation_prefill_unchanged_but_decode_sdpa_reads_native_buffer(monkeypatch):
    torch.manual_seed(75)
    model = InkcatForCausalLM(SPEC).eval()
    calls, presents = [], []
    real = F.scaled_dot_product_attention

    def observe(q, k, v, **kwargs):
        calls.append((tuple(q.shape), k, v))
        return real(q, k, v, **kwargs)

    monkeypatch.setattr(kernels.F, "scaled_dot_product_attention", observe)
    hooks = [layer.self_attn.register_forward_hook(lambda m, a, out: presents.append(out[1]))
             for layer in model.layers]
    try:
        start = torch.arange(20).reshape(2, 10)
        generated = model.generate(start, max_new_tokens=5, temperature=0, top_k=0)
    finally:
        for hook in hooks:
            hook.remove()
    assert generated.shape == (2, 15) and len(calls) == len(presents) == 10
    for idx, ((shape, k, v), present) in enumerate(zip(calls, presents)):
        if idx < 2:  # prefill unchanged
            assert shape == (2, 6, 10, 8) and k.shape[1] == 6
        else:
            assert shape == (2, 2, 3, 8) and k.shape[1] == 2
            for actual, prefix in zip((k, v), present):
                assert actual.shape == prefix.shape
                assert actual.untyped_storage().data_ptr() == prefix.untyped_storage().data_ptr()


@pytest.mark.parametrize("bad", ["foreign_prefix", "duplicate_buffer", "late_capacity"])
def test_model_private_cache_preflight_is_all_layer_before_mutation(bad):
    model = InkcatForCausalLM(SPEC).eval()
    x = torch.tensor([[1, 2, 3]])
    buffers = (_GenerationKVBuffer(9, 3), _GenerationKVBuffer(3 if bad == "late_capacity" else 9, 3))
    with torch.no_grad():
        _, past = model(x, use_cache=True, _generation_cache=buffers)
        prior = [(b.length, b.key.clone(), b.value.clone(), b.key.untyped_storage().data_ptr()) for b in buffers]
        selected = (buffers[0], buffers[0]) if bad == "duplicate_buffer" else buffers
        incoming = past
        if bad == "foreign_prefix":
            incoming = (past[0], tuple(t.clone() for t in past[1]))
        with pytest.raises(ValueError, match="cache|capacity|prefix|buffer"):
            model(x[:, :1], past_key_values=incoming, use_cache=True, _generation_cache=selected)
        for b, (length, k, v, pointer) in zip(buffers, prior):
            assert b.length == length and b.key.untyped_storage().data_ptr() == pointer
            torch.testing.assert_close(b.key, k)
            torch.testing.assert_close(b.value, v)


@pytest.mark.parametrize("bad", ["dtype", "value_shape", "foreign_prefix"])
def test_private_append_rejects_mismatch_without_advancing(bad):
    buffer = _GenerationKVBuffer(8, 2)
    key, value = torch.ones(1, 2, 2, 8), torch.zeros(1, 2, 2, 8)
    prefix = buffer.append(key, value, 0)
    old_pointer = buffer.key.untyped_storage().data_ptr()
    new_key, new_value = key[:, :, :1], value[:, :, :1]
    if bad == "dtype":
        new_key, new_value = new_key.double(), new_value.double()
    elif bad == "value_shape":
        new_value = new_value[:, :1]
    else:
        prefix = tuple(t.clone() for t in prefix)
    with pytest.raises(ValueError, match="cache|dtype|shape|prefix"):
        kwargs = {"past_key_values": prefix} if bad == "foreign_prefix" else {}
        buffer.append(new_key, new_value, 2, **kwargs)
    assert buffer.length == 2 and buffer.key.untyped_storage().data_ptr() == old_pointer


def test_failed_growth_keeps_original_compressed_buffer_and_prefix(monkeypatch):
    buffer = _GenerationKVBuffer(8, 2)
    key, value = torch.ones(1, 2, 2, 8), torch.zeros(1, 2, 2, 8)
    past = buffer.append(key, value, 0)
    old_key, old_value = buffer.key, buffer.value
    calls = 0
    real = torch.Tensor.copy_

    def fail_fourth(tensor, incoming, *args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise RuntimeError("injected growth copy failure")
        return real(tensor, incoming, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", fail_fourth)
    with pytest.raises(RuntimeError, match="growth copy"):
        buffer.append(key[:, :, :1], value[:, :, :1], 2)
    assert buffer.length == 2 and buffer.key is old_key and buffer.value is old_value
    monkeypatch.setattr(torch.Tensor, "copy_", real)
    result = buffer.append(key[:, :, :1], value[:, :, :1], 2, past_key_values=past)
    assert buffer.length == 3 and result[0].shape[2] == 3


@pytest.mark.parametrize("dtype", [torch.int64, torch.complex64])
def test_private_public_kv_reject_nonreal_cache_before_use(dtype):
    invalid = torch.ones(1, 2, 3, 8, dtype=dtype)
    with pytest.raises(ValueError, match="cache.*floating|cache.*dense"):
        validate_kv_cache((invalid, invalid), batch=1, num_kv_heads=2, head_dim=8)


def test_forged_same_backing_offset_prefix_is_not_accepted():
    layer = FusedGQAAttention(48, 6, 2).eval()
    buffer = _GenerationKVBuffer(8, 8)
    with torch.no_grad():
        x = torch.randn(1, 3, 48)
        _, past = layer(x, use_cache=True, _generation_cache=buffer)
        forged = (buffer.key[:, :, 1:4], past[1])
        assert forged[0].shape == past[0].shape
        assert forged[0].untyped_storage().data_ptr() == past[0].untyped_storage().data_ptr()
        with pytest.raises(ValueError, match="cache.*prefix"):
            layer(x[:, :1], past_key_values=forged, use_cache=True, _generation_cache=buffer)
    assert buffer.length == 3


def test_invalid_later_public_cache_is_refused_before_first_decoder_projection():
    model = InkcatForCausalLM(SPEC).eval()
    x = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        _, past = model(x, use_cache=True)
    invalid = (past[0], tuple(t.to(torch.int64) for t in past[1]))

    def reached(*args):
        pytest.fail("invalid cache reached first QKV projection")

    hook = model.layers[0].self_attn.w_qkv.register_forward_pre_hook(reached)
    try:
        with torch.no_grad(), pytest.raises(ValueError, match="cache.*floating"):
            model(x[:, :1], past_key_values=invalid, use_cache=True)
    finally:
        hook.remove()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cpu_autocast_fold_matches_literal_repeat_and_keeps_projection_dtype(dtype):
    torch.manual_seed(71)
    attention = FusedGQAAttention(48, 6, 2).eval()
    x = torch.randn(2, 7, 48)
    with torch.no_grad(), torch.autocast("cpu", dtype=dtype):
        _, cache = attention(x[:, :-1], use_cache=True)
        actual, prefix = attention(x[:, -1:], past_key_values=cache, use_cache=True)
        reference, expected = _repeat_reference(attention, x[:, -1:], cache)
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, reference, atol=2e-3, rtol=2e-3)
    for a, b in zip(prefix, expected):
        assert a.dtype == dtype
        torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.parametrize("temperature,top_k,top_p,rep", [(0., 0, 1., 1.), (.7, 20, .9, 1.3)])
def test_native_generation_matches_literal_old_repeat_backend(temperature, top_k, top_p, rep):
    class RepeatedAttention(FusedGQAAttention):
        def forward(self, hidden_states, causal=True, past_key_values=None, use_cache=False):
            return _repeat_reference(self, hidden_states, past_key_values, causal=causal, use_cache=use_cache)

    torch.manual_seed(91)
    native = InkcatForCausalLM(SPEC).eval()
    reference = deepcopy(native)
    for layer in reference.layers:
        attn = RepeatedAttention(SPEC.hidden_size, SPEC.num_attention_heads, SPEC.num_key_value_heads,
                                 max_seq_len=SPEC.max_position_embeddings).eval()
        attn.load_state_dict(layer.self_attn.state_dict())
        layer.self_attn = attn
    x = torch.randint(0, SPEC.vocab_size, (2, 12))
    opts = dict(max_new_tokens=16, temperature=temperature, top_k=top_k, top_p=top_p, repetition_penalty=rep)
    actual = native.generate(x, generator=torch.Generator().manual_seed(9), **opts)
    expected = reference.generate(x, generator=torch.Generator().manual_seed(9), **opts)
    assert torch.equal(actual, expected)
