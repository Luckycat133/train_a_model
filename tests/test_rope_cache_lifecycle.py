"""Real layer-local numerics and model-scoped RoPE cache lifecycle."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from threading import Event

import pytest

torch = pytest.importorskip("torch")

from inkcat.config import ModelSpec, decoder_parameter_shapes
from inkcat.kernels import FusedGQAAttention, RotaryEmbedding, apply_rotary_emb
from inkcat.model import InkcatForCausalLM

SPEC = ModelSpec("inkcat-rope-tiny", 64, 32, 3, 4, 2, 48, 128, True, False)


def _storage_bytes(tensors):
    return sum(dict((t.untyped_storage().data_ptr(), t.untyped_storage().nbytes())
                    for t in tensors).values())


@pytest.mark.parametrize("narrow", [torch.float16, torch.bfloat16])
def test_rope_dtype_roundtrip_never_reuses_narrow_rounded_angles(narrow):
    rotary = RotaryEmbedding(8, max_seq_len=128)
    original = rotary.get_cos_sin(101, dtype=torch.float64)
    expected = tuple(value.clone() for value in original)
    rotary.to(dtype=narrow).double()
    actual = rotary.get_cos_sin(101, dtype=torch.float64)
    for value, target in zip(actual, expected):
        assert value.dtype == torch.float64
        assert torch.equal(value, target)
    # A typed conversion must not alter any previously returned cache view.
    assert all(torch.equal(a, b) for a, b in zip(original, expected))


def test_rope_module_remap_drops_cache_without_copying_old_device_buffers():
    rotary = RotaryEmbedding(8, max_seq_len=32)
    before = rotary.get_cos_sin(32, dtype=torch.float64)
    master = rotary.cos, rotary.sin
    touched = []
    def convert(tensor):
        touched.append(tensor)
        return tensor.half()
    rotary._apply(convert)
    assert touched == []
    assert rotary._active_cos is None and rotary._active_sin is None
    assert rotary.cos is master[0] and rotary.sin is master[1]
    assert all(torch.equal(a, b) for a, b in zip(before, rotary.get_cos_sin(32, dtype=torch.float64)))


def test_failed_growth_keeps_previous_complete_rope_master_and_typed_pair(monkeypatch):
    rotary = RotaryEmbedding(8, max_seq_len=8)
    rotary.get_cos_sin(8, dtype=torch.float64)
    master = rotary.cos, rotary.sin
    active = rotary._active_cos, rotary._active_sin
    real_sin = torch.Tensor.sin
    def fail(*args, **kwargs):
        raise RuntimeError("injected sin failure")
    monkeypatch.setattr(torch.Tensor, "sin", fail)
    with pytest.raises(RuntimeError, match="sin failure"):
        rotary.get_cos_sin(16, dtype=torch.float64)
    assert rotary.cos is master[0] and rotary.sin is master[1]
    assert rotary._cached_len == 8
    assert rotary._active_cos is active[0] and rotary._active_sin is active[1]
    monkeypatch.setattr(torch.Tensor, "sin", real_sin)
    grown = rotary.get_cos_sin(16, dtype=torch.float64)
    assert all(torch.equal(value[:8], expected) for value, expected in zip(grown, active))


def test_failed_typed_copy_keeps_previous_complete_rope_pair(monkeypatch):
    rotary = RotaryEmbedding(8, max_seq_len=16)
    rotary.get_cos_sin(16, dtype=torch.float64)
    active = rotary._active_cos, rotary._active_sin
    key = rotary._active_key
    real_to = torch.Tensor.to
    def copy(tensor, *args, **kwargs):
        if tensor is rotary.sin and kwargs.get("dtype") == torch.float16:
            raise RuntimeError("injected typed sin copy failure")
        return real_to(tensor, *args, **kwargs)
    monkeypatch.setattr(torch.Tensor, "to", copy)
    with pytest.raises(RuntimeError, match="typed sin copy failure"):
        rotary.get_cos_sin(16, dtype=torch.float16)
    assert rotary._active_cos is active[0] and rotary._active_sin is active[1]
    assert rotary._active_key == key
    new = rotary.get_cos_sin(16, dtype=torch.float64)
    assert all(torch.equal(value, expected) for value, expected in zip(new, active))


def test_concurrent_dtype_copies_never_mix_cosine_and_sine(monkeypatch):
    rotary = RotaryEmbedding(8, max_seq_len=16)
    entered, release, b_started, b_done = Event(), Event(), Event(), Event()
    real_to = torch.Tensor.to
    def copy(tensor, *args, **kwargs):
        if tensor is rotary.sin and kwargs.get("dtype") == torch.float64:
            entered.set()
            assert release.wait(5), "test guard: first conversion not released"
        return real_to(tensor, *args, **kwargs)
    def other():
        b_started.set()
        try:
            return rotary.get_cos_sin(16, dtype=torch.float16)
        finally:
            b_done.set()
    monkeypatch.setattr(torch.Tensor, "to", copy)
    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(rotary.get_cos_sin, 16, dtype=torch.float64)
        try:
            assert entered.wait(5)
            second = workers.submit(other)
            assert b_started.wait(5)
            # Old code finishes B while A is between the two tensor copies.
            # Correct code may serialize them; release A in either case.
            b_done.wait(.5)
        finally:
            release.set()
        a, b = first.result(timeout=5), second.result(timeout=5)
    for dtype, pair in ((torch.float64, a), (torch.float16, b)):
        assert all(value.dtype == dtype for value in pair)
        assert all(torch.equal(value, real_to(master, dtype=dtype)) for value, master in zip(pair, (rotary.cos, rotary.sin)))


def test_model_has_one_master_and_one_typed_pair_across_all_native_layers():
    model = InkcatForCausalLM(SPEC).double()
    rotaries = [layer.self_attn.rotary for layer in model.layers]
    assert len({id(rotary) for rotary in rotaries}) == 1
    x = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        model(x)
    head_dim = SPEC.hidden_size // SPEC.num_attention_heads
    master = [tensor for rotary in rotaries for tensor in (rotary.cos, rotary.sin)]
    typed = [tensor for rotary in rotaries for tensor in (rotary._active_cos, rotary._active_sin)]
    assert _storage_bytes(master) == 2 * SPEC.max_position_embeddings * head_dim * 4
    assert _storage_bytes(typed) == 2 * SPEC.max_position_embeddings * head_dim * 8
    assert set(model.state_dict()) == set(decoder_parameter_shapes(SPEC))
    assert all(not rotary.state_dict() for rotary in rotaries)


def test_shared_model_cache_is_not_global_and_deepcopy_preserves_ownership():
    first = InkcatForCausalLM(SPEC).double()
    first(torch.tensor([[1, 2, 3]]))
    second = InkcatForCausalLM(SPEC).double()
    copied = deepcopy(first)
    for model in (first, second, copied):
        rotaries = [layer.self_attn.rotary for layer in model.layers]
        assert len({id(rotary) for rotary in rotaries}) == 1
    a, b, c = [model.layers[0].self_attn.rotary for model in (first, second, copied)]
    assert len({id(a), id(b), id(c)}) == 3
    assert len({r.cos.untyped_storage().data_ptr() for r in (a, b, c)}) == 3
    before = a.get_cos_sin(128, dtype=torch.float64)
    c.get_cos_sin(256, dtype=torch.float64)
    assert a._cached_len == b._cached_len == 128 and c._cached_len == 256
    assert all(torch.equal(x, y) for x, y in zip(before, a.get_cos_sin(128, dtype=torch.float64)))


def test_standalone_attention_retains_independent_rope_owners():
    a = FusedGQAAttention(32, 4, 2, max_seq_len=32)
    b = FusedGQAAttention(32, 4, 2, max_seq_len=32)
    assert a.rotary is not b.rotary
    assert a.rotary.cos.untyped_storage().data_ptr() != b.rotary.cos.untyped_storage().data_ptr()


@pytest.mark.parametrize("tied", [True, False])
def test_shared_rope_matches_independent_layer_loss_gradients_and_generation(tied):
    spec = replace(SPEC, tie_word_embeddings=tied)
    torch.manual_seed(31)
    model = InkcatForCausalLM(spec).double()
    independent = deepcopy(model)
    for layer in independent.layers:
        layer.self_attn.rotary = RotaryEmbedding(8, max_seq_len=spec.max_position_embeddings)
    x = torch.tensor([[1, 2, 3, 4, 5], [4, 5, 6, 7, 8]])
    model.gradient_checkpointing_enable()
    independent.gradient_checkpointing_enable()
    first, _ = model(x, labels=x, chunk_size=2)
    second, _ = independent(x, labels=x, chunk_size=2)
    assert torch.equal(first, second)
    first.backward(); second.backward()
    for (name, a), (other_name, b) in zip(model.named_parameters(), independent.named_parameters()):
        assert name == other_name and torch.equal(a.grad, b.grad)
    args = dict(max_new_tokens=6, temperature=.8, top_k=8)
    a = model.generate(x, generator=torch.Generator().manual_seed(22), **args)
    b = independent.generate(x, generator=torch.Generator().manual_seed(22), **args)
    assert torch.equal(a, b)


@pytest.mark.parametrize("base", [1e-100, 1e100, 1e-40])
def test_rope_unrepresentable_base_or_frequencies_refused_before_bad_cache(base):
    with pytest.raises(ValueError, match="RoPE.*(FP32|finite)"):
        RotaryEmbedding(128, max_seq_len=16, base=base)


def test_rope_precision_transition_preserves_exact_reference_rotations():
    rotary = RotaryEmbedding(8, max_seq_len=16)
    q, k = (torch.randn(1, n, 16, 8, dtype=torch.float64) for n in (4, 2))
    reference = apply_rotary_emb(q, k, *rotary.get_cos_sin(16, dtype=torch.float64))
    rotary.float().double()
    candidate = apply_rotary_emb(q, k, *rotary.get_cos_sin(16, dtype=torch.float64))
    assert all(torch.equal(x, y) for x, y in zip(reference, candidate))


def test_shared_construction_does_not_change_seeded_weights_or_rng(monkeypatch):
    from inkcat import model as model_module

    torch.manual_seed(719)
    shared = InkcatForCausalLM(SPEC)
    after = torch.get_rng_state().clone()
    real_block = model_module.InkcatBlock
    def independent_block(spec, layer_idx, **kwargs):
        # Match the old constructor: each block constructs its own rotary.
        return real_block(spec, layer_idx)
    monkeypatch.setattr(model_module, "InkcatBlock", independent_block)
    torch.manual_seed(719)
    independent = InkcatForCausalLM(SPEC)
    assert len({id(layer.self_attn.rotary) for layer in independent.layers}) == SPEC.num_layers
    assert all(torch.equal(value, independent.state_dict()[name])
               for name, value in shared.state_dict().items())
    assert torch.equal(torch.get_rng_state(), after)
