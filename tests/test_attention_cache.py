"""CPU numerical contracts for cached causal attention and the legacy encoder."""
from copy import deepcopy
import math

import pytest
import torch
import torch.nn.functional as F

from src.model import ModernAttention, SimpleTransformer


def reference_attention(layer, x, mask=None, is_causal=True):
    """Explicit head mapping and softmax, independent of SDPA/cache helpers."""
    batch, length, _ = x.shape
    heads, kv_heads, dim = layer.num_heads, layer.num_kv_heads, layer.head_dim
    q = F.linear(x, layer.q_proj.weight).reshape(batch, length, heads, dim)
    k = F.linear(x, layer.k_proj.weight).reshape(batch, length, kv_heads, dim)
    v = F.linear(x, layer.v_proj.weight).reshape(batch, length, kv_heads, dim)
    frequencies = 1 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
    angles = torch.arange(length).float()[:, None] * frequencies
    angles = torch.cat((angles, angles), dim=-1)[None, :, None, :]
    q_half = torch.cat((-q[..., dim // 2:], q[..., :dim // 2]), dim=-1)
    k_half = torch.cat((-k[..., dim // 2:], k[..., :dim // 2]), dim=-1)
    q = q * angles.cos() + q_half * angles.sin()
    k = k * angles.cos() + k_half * angles.sin()
    positions = torch.arange(length)
    allowed = (positions[None, :] <= positions[:, None] if is_causal
               else torch.ones(length, length, dtype=torch.bool))
    if layer.use_sliding_window:
        allowed &= positions[None, :] > positions[:, None] - layer.window_size
    if mask is not None:
        if mask.ndim == 2:
            mask = mask[:, None, None, :]
        elif mask.ndim == 3:
            mask = mask[:, None, :, :]
    outputs = []
    for head in range(heads):
        kv = head // (heads // kv_heads)
        scores = q[:, :, head] @ k[:, :, kv].transpose(-2, -1) / math.sqrt(dim)
        scores = scores.masked_fill(~allowed, -torch.inf)
        if mask is not None:
            head_mask = mask[:, head if mask.shape[1] > 1 else 0]
            if head_mask.is_floating_point():
                scores = scores + head_mask
            else:
                scores = scores.masked_fill(~head_mask.bool(), -torch.inf)
        valid = scores.ne(-torch.inf).any(-1, keepdim=True)
        weights = scores.masked_fill(~valid, 0).softmax(-1).masked_fill(~valid, 0)
        outputs.append(weights @ v[:, :, kv])
    joined = torch.stack(outputs, dim=2).reshape(batch, length, -1)
    return F.linear(joined, layer.o_proj.weight)


def make_attention(backend=True, kv_heads=2, window=None):
    torch.manual_seed(123)
    return ModernAttention(16, 4, num_kv_heads=kv_heads, max_seq_len=2,
                           attention_dropout=0, use_flash_attention=backend,
                           use_sliding_window=window is not None,
                           window_size=window or 3).eval()


def chunked(layer, x, widths, mask=None):
    cache, outputs, start = None, [], 0
    for width in widths:
        stop = start + width
        chunk_mask = mask
        if mask is not None:
            chunk_mask = mask[..., :stop] if mask.ndim == 2 else mask[..., start:stop, :stop]
        output, cache = layer(x[:, start:stop], attention_mask=chunk_mask,
                              use_cache=True, past_key_values=cache)
        assert cache[0].shape == cache[1].shape == (x.shape[0], stop, layer.num_kv_heads, layer.head_dim)
        outputs.append(output)
        start = stop
    assert start == x.shape[1]
    return torch.cat(outputs, dim=1)


@pytest.mark.parametrize('backend', [False, True])
@pytest.mark.parametrize('kv_heads', [1, 2, 4])
@pytest.mark.parametrize('window', [None, 3])
@pytest.mark.parametrize('widths', [(3, 4), (3, 1, 1, 1, 1)])
def test_full_prefix_and_chunk_cache_match_independent_reference(backend, kv_heads, window, widths):
    layer = make_attention(backend, kv_heads, window)
    x = torch.randn(2, 7, 16)
    expected = reference_attention(layer, x)
    full, _ = layer(x)
    cached = chunked(layer, x, widths)
    torch.testing.assert_close(full, expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(cached, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('backend', [False, True])
@pytest.mark.parametrize('kind', ['bool', 'integer', 'additive'])
@pytest.mark.parametrize('rank', [2, 3, 4])
def test_cached_masks_keep_full_prefix_and_all_masked_rows(backend, kind, rank):
    layer = make_attention(backend, window=3)
    x = torch.randn(2, 7, 16)
    mask = torch.ones(2, 7, dtype=torch.bool)
    mask[0, :2] = False
    mask[1] = False
    if rank >= 3:
        mask = mask[:, None, :].expand(2, 7, 7).clone()
    if rank == 4:
        mask = mask[:, None, :, :].expand(2, 4, 7, 7).clone()
        mask[0, 1, :, 3] = False
    if kind == 'integer':
        mask = mask.long()
    elif kind == 'additive':
        mask = torch.zeros_like(mask, dtype=torch.float32).masked_fill(~mask, -torch.inf)
        mask[..., -1] = mask[..., -1] - 0.5
    expected = reference_attention(layer, x, mask)
    actual = chunked(layer, x, (3, 1, 3), mask)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual[1], torch.zeros_like(actual[1]), rtol=0, atol=0)


@pytest.mark.parametrize('backend', [False, True])
@pytest.mark.parametrize('window', [None, 3])
def test_attention_blocks_future_but_uses_recent_past(backend, window):
    layer = make_attention(backend, window=window)
    x = torch.randn(2, 7, 16)
    baseline, _ = layer(x)
    changed = x.clone()
    changed[:, 4:] += torch.randn_like(changed[:, 4:]) * 3
    future, _ = layer(changed)
    torch.testing.assert_close(future[:, :4], baseline[:, :4], rtol=0, atol=0)
    changed = x.clone()
    changed[:, 3] += 3
    past, _ = layer(changed)
    assert not torch.allclose(past[:, 4], baseline[:, 4], rtol=1e-5, atol=1e-6)
    if window:
        changed = x.clone()
        changed[:, 0] += 3
        outside, _ = layer(changed)
        torch.testing.assert_close(outside[:, 4:], baseline[:, 4:], rtol=0, atol=0)


@pytest.mark.parametrize('backend', [False, True])
def test_cached_attention_gradients_match_full_prefix(backend):
    layer = make_attention(backend, window=3)
    cached_layer = deepcopy(layer)
    x = torch.randn(2, 7, 16, requires_grad=True)
    cached_x = x.detach().clone().requires_grad_()
    expected, _ = layer(x)
    expected.square().sum().backward()
    actual = chunked(cached_layer, cached_x, (3, 1, 3))
    actual.square().sum().backward()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(cached_x.grad, x.grad, rtol=1e-5, atol=1e-6)
    for first, second in zip(layer.parameters(), cached_layer.parameters()):
        torch.testing.assert_close(second.grad, first.grad, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('checkpointed', [False, True])
def test_legacy_is_causal_and_matches_explicit_encoder_reference(checkpointed):
    torch.manual_seed(917)
    model = SimpleTransformer(23, d_model=16, nhead=4, num_layers=2,
                              dim_feedforward=32, dropout=0, max_len=16,
                              mode='legacy', use_checkpoint=checkpointed).train()
    reference = deepcopy(model)
    tokens = torch.randint(0, 23, (2, 7))
    embedded = reference.pos_encoder(reference.embedding(tokens) * math.sqrt(16))
    causal = torch.triu(torch.ones(7, 7, dtype=torch.bool), diagonal=1)
    expected = reference.output_layer(reference.transformer_encoder(embedded, mask=causal))
    actual = model(tokens)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.square().sum().backward()
    expected.square().sum().backward()
    for first, second in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(first.grad, second.grad, rtol=1e-5, atol=1e-6)
    future = tokens.clone()
    future[:, 4:] = (future[:, 4:] + 1) % 23
    torch.testing.assert_close(model(future)[:, :4], actual[:, :4], rtol=0, atol=0)
    past = tokens.clone()
    past[:, 0] = (past[:, 0] + 1) % 23
    assert not torch.allclose(model(past)[:, 4], actual[:, 4], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('backend', [False, True])
def test_noncausal_cached_swa_preserves_history_window_and_future_visibility(backend):
    layer = make_attention(backend, window=2)
    x = torch.randn(2, 7, 16)
    _, cache = layer(x[:, :3], is_causal=False, use_cache=True)
    actual, _ = layer(x[:, 3:], is_causal=False, past_key_values=cache)
    expected = reference_attention(layer, x, is_causal=False)
    torch.testing.assert_close(actual, expected[:, 3:], rtol=1e-5, atol=1e-6)
    changed = x.clone()
    changed[:, -1] += 3
    future, _ = layer(changed[:, 3:], is_causal=False, past_key_values=cache)
    assert not torch.allclose(future[:, 0], actual[:, 0], rtol=1e-5, atol=1e-6)
