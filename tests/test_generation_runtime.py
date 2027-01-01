"""Real CPU generation and KV-storage contracts; no production model training."""
from __future__ import annotations

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from inkcat.config import ModelSpec
from inkcat.kernels import FusedGQAAttention
from inkcat.model import InkcatForCausalLM

SPEC = ModelSpec("inkcat-generation-tiny", 127, 48, 2, 6, 1, 96, 128, True, False)


def test_prefill_generation_projects_only_final_token():
    model = InkcatForCausalLM(SPEC)
    shapes = []
    hook = model.norm.register_forward_pre_hook(lambda _module, args: shapes.append(tuple(args[0].shape)))
    try:
        x = torch.arange(32).view(1, -1)
        result = model.generate(x, max_new_tokens=3, temperature=0, top_k=0)
    finally:
        hook.remove()
    assert result.shape == (1, 35)
    assert shapes == [(1, 1, SPEC.hidden_size)] * 3


@pytest.mark.parametrize("tie", [True, False])
def test_selective_logits_match_full_forward_and_cache(tie):
    spec = replace(SPEC, tie_word_embeddings=tie)
    model = InkcatForCausalLM(spec).eval()
    x = torch.arange(24).reshape(2, 12)
    with torch.no_grad():
        full, expected = model(x, use_cache=True)
        tail, cache = model(x, use_cache=True, logits_to_keep=3)
        assert tail.shape == (2, 3, spec.vocab_size)
        torch.testing.assert_close(tail, full[:, -3:], atol=1e-6, rtol=1e-5)
        for actual, prior in zip(cache, expected):
            for a, b in zip(actual, prior):
                torch.testing.assert_close(a, b)
        step, _ = model(x[:, :2], past_key_values=cache, use_cache=True, logits_to_keep=1)
        reference, _ = model(torch.cat((x, x[:, :2]), dim=1))
        torch.testing.assert_close(step, reference[:, -1:], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("batch,length", [(1,1), (1,9), (2,9)])
def test_public_kv_cache_owns_only_compressed_storage(batch, length):
    attention = FusedGQAAttention(48, 6, 1).eval()
    with torch.no_grad():
        _, past = attention(torch.randn(batch, length, 48), use_cache=True)
    for tensor in past:
        assert tensor.shape == (batch, 1, length, 8)
        assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()


def test_generation_cache_reuses_storage_instead_of_cat_each_token():
    model = InkcatForCausalLM(SPEC).eval()
    seen = []
    def hold_cache(_module, _args, result):
        # Retain actual tensor refs to eliminate allocator-pointer reuse as a
        # false positive. Cache prefix views may share the same live storage.
        seen.append(result[1])
    hook = model.layers[0].self_attn.register_forward_hook(hold_cache)
    try:
        model.generate(torch.arange(12).view(1,-1), max_new_tokens=12, temperature=0, top_k=0)
    finally:
        hook.remove()
    assert len(seen) == 12
    assert [pair[0].shape[2] for pair in seen] == list(range(12,24))
    assert len({pair[0].untyped_storage().data_ptr() for pair in seen}) < 3
    assert len({pair[1].untyped_storage().data_ptr() for pair in seen}) < 3


def test_generate_restores_mixed_module_modes_after_success_and_failure():
    model = InkcatForCausalLM(SPEC).train()
    model.layers[0].eval()
    model.layers[0].self_attn.w_qkv.train()
    before = [m.training for m in model.modules()]
    model.generate(torch.tensor([[2,3]]), max_new_tokens=1, temperature=0)
    assert [m.training for m in model.modules()] == before
    def fail(*args, **kwargs):
        raise RuntimeError("injected forward failure")
    handle = model.norm.register_forward_pre_hook(fail)
    try:
        with pytest.raises(RuntimeError, match="injected"):
            model.generate(torch.tensor([[2,3]]), max_new_tokens=1, temperature=0)
    finally:
        handle.remove()
    assert [m.training for m in model.modules()] == before


def test_explicit_missing_layer_cache_is_not_empty_prefix():
    model = InkcatForCausalLM(SPEC)
    with pytest.raises(ValueError, match="cache"):
        model(torch.tensor([[2,3]]), past_key_values=(None, None), use_cache=True)


class FixedLegacyForward(InkcatForCausalLM):
    """Existing override accepts the old signature, not new internal keywords."""
    def forward(self, input_ids, labels=None, past_key_values=None, use_cache=False, chunk_size=256):
        batch, seq = input_ids.shape
        logits = torch.full((batch, seq, self.spec.vocab_size), -float("inf"))
        logits[:, -1, 4] = 10.
        logits[:, -1, 5] = 9.
        return logits, None


@pytest.mark.parametrize("temperature", [5e-324, 1e-300, 1e300, 1.7976931348623157e308])
def test_finite_extreme_temperature_preserves_mask_and_sampleability(temperature):
    model = FixedLegacyForward(SPEC)
    out = model.generate(torch.tensor([[2,3]]), max_new_tokens=1, temperature=temperature,
                         top_k=0, generator=torch.Generator().manual_seed(42))
    assert out.shape == (1,3)
    assert out[0,-1].item() in (4,5)
    if temperature < 1:
        assert out[0,-1].item() == 4


def test_repetition_path_does_not_rescan_prefix_with_unique(monkeypatch):
    model = FixedLegacyForward(SPEC)
    monkeypatch.setattr(torch, "unique", lambda *a, **k: pytest.fail("repeated prefix sort"))
    start = torch.tensor([[2,4,4],[2,5,5]])
    result = model.generate(start, max_new_tokens=3, temperature=0, top_k=0, repetition_penalty=2)
    assert result.tolist() == [[2,4,4,5,4,4], [2,5,5,4,4,4]]


@pytest.mark.parametrize("kv_heads", [1, 3, 6])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
def test_growing_private_cache_matches_full_prefix_across_growth(kv_heads, dtype):
    from inkcat.kernels import _GenerationKVBuffer
    torch.manual_seed(137)
    spec = replace(SPEC, num_key_value_heads=kv_heads)
    model = InkcatForCausalLM(spec).to(dtype=dtype).eval()
    tokens = torch.randint(0, spec.vocab_size, (2, 13))
    buffers = tuple(_GenerationKVBuffer(13, 4) for _ in model.layers)
    past = None
    capacities = []
    with torch.no_grad():
        for end in range(3, 14):
            x = tokens[:, :end] if past is None else tokens[:, end-1:end]
            tail, past = model(x, use_cache=True, past_key_values=past,
                               logits_to_keep=1, _generation_cache=buffers)
            reference, _ = model(tokens[:, :end], logits_to_keep=1)
            atol = 2e-3 if dtype in (torch.float16, torch.bfloat16) else 1e-5
            torch.testing.assert_close(tail, reference, atol=atol, rtol=atol)
            assert all(buffer.length == end for buffer in buffers)
            assert all(pair[0].shape == (2, kv_heads, end, 8) for pair in past)
            cap = buffers[0].key.shape[2]
            assert end <= cap <= 13
            capacities.append(cap)
    assert capacities == [4,4,8,8,8,8,13,13,13,13,13]


@pytest.mark.parametrize("temperature,top_k,top_p,rep", [(0,0,1.,1.), (.8,30,.9,1.2), (1.,0,1.,2.)])
def test_native_prefill_buffer_matches_legacy_full_projection_generation(temperature,top_k,top_p,rep):
    class LegacyReference(InkcatForCausalLM):
        def forward(self, input_ids, labels=None, past_key_values=None, use_cache=False, chunk_size=256):
            return super().forward(input_ids, labels=labels, past_key_values=past_key_values,
                                   use_cache=use_cache, chunk_size=chunk_size)
    torch.manual_seed(98)
    native, reference = InkcatForCausalLM(SPEC), LegacyReference(SPEC)
    reference.load_state_dict(native.state_dict())
    x = torch.randint(0,SPEC.vocab_size,(2,23),dtype=torch.int32)
    before = x.clone()
    keys = set(native.state_dict())
    opts = dict(max_new_tokens=36, temperature=temperature, top_k=top_k, top_p=top_p, repetition_penalty=rep)
    a = native.generate(x, generator=torch.Generator().manual_seed(17), **opts)
    b = reference.generate(x, generator=torch.Generator().manual_seed(17), **opts)
    c = native.generate(x, generator=torch.Generator().manual_seed(17), **opts)
    assert torch.equal(a,b) and torch.equal(a,c)
    assert torch.equal(x,before)
    assert a.dtype == torch.long and a.is_contiguous()
    assert set(native.state_dict()) == keys


@pytest.mark.parametrize("kwargs,match", [
    ({"logits_to_keep":True}, "logits_to_keep"),
    ({"logits_to_keep":-1}, "logits_to_keep"),
    ({"logits_to_keep":5}, "logits_to_keep"),
    ({"logits_to_keep":1,"labels":torch.tensor([[1,2,3]])}, "training labels"),
])
def test_selective_logits_rejects_invalid_contract(kwargs,match):
    model = InkcatForCausalLM(SPEC)
    with pytest.raises(ValueError, match=match):
        model(torch.tensor([[1,2,3]]), **kwargs)


def test_early_eos_output_compact_and_legacy_prompt_contiguous():
    class ImmediateEOS(FixedLegacyForward):
        def forward(self, input_ids, labels=None, past_key_values=None, use_cache=False, chunk_size=256):
            assert input_ids.is_contiguous()
            logits, cache = super().forward(input_ids,labels,past_key_values,use_cache,chunk_size)
            logits[:, -1, 1] = 99.
            return logits, cache
    model = ImmediateEOS(SPEC)
    x = torch.tensor([[2,3],[4,5]], dtype=torch.int32)
    out = model.generate(x,max_new_tokens=100,temperature=0,eos_token_id=1)
    assert out.tolist() == [[2,3,1],[4,5,1]]
    assert out.untyped_storage().nbytes() == out.numel() * out.element_size()
    assert x.tolist() == [[2,3],[4,5]]


def test_generation_rejects_wrong_logit_vocab_and_input_id_before_sampling():
    class BadVocab(FixedLegacyForward):
        def forward(self, *args, **kwargs):
            logits, cache = super().forward(*args,**kwargs)
            return logits[:,:,:-1], cache
    model = BadVocab(SPEC)
    with pytest.raises(RuntimeError, match="generation logits"):
        model.generate(torch.tensor([[2,3]]),max_new_tokens=1,temperature=0)
    with pytest.raises(ValueError, match="outside.*vocabulary"):
        model.generate(torch.tensor([[2,SPEC.vocab_size]]),max_new_tokens=1,temperature=0)


def test_prefill_logits_actual_storage_ratio():
    model = InkcatForCausalLM(SPEC).eval()
    x = torch.randint(0,SPEC.vocab_size,(2,32))
    with torch.no_grad():
        full, _ = model(x)
        selected, _ = model(x,logits_to_keep=1)
    assert full.untyped_storage().nbytes() == 2*32*SPEC.vocab_size*4
    assert selected.untyped_storage().nbytes() == 2*SPEC.vocab_size*4
    torch.testing.assert_close(selected,full[:,-1:],atol=1e-6,rtol=1e-5)


def test_vectorized_repetition_and_sampling_matches_original_fp32_reference():
    # Fixed, non-tied mixed-sign logits, all previous-token penalties and
    # top-k/nucleus filtering. Reference reproduces the prior rowwise formula.
    class ScoreModel(FixedLegacyForward):
        def forward(self, input_ids, labels=None, past_key_values=None, use_cache=False, chunk_size=256):
            scores = torch.linspace(-3, 2, self.spec.vocab_size)
            scores[::17] = -float("inf")
            return scores.expand(input_ids.shape[0],input_ids.shape[1],-1).clone(), None
    model = ScoreModel(SPEC)
    start = torch.tensor([[2,119,123],[4,120,126]])
    penalty, temperature, top_k, top_p = 1.3, .85, 25, .91
    def old_reference(seed):
        ids = start.clone()
        generator = torch.Generator().manual_seed(seed)
        for _ in range(12):
            logits = model(ids)[0][:,-1,:].float()
            for row in range(ids.shape[0]):
                prior = torch.unique(ids[row])
                values = logits[row,prior]
                logits[row,prior] = torch.where(values>0,values/penalty,values*penalty)
            logits = logits / temperature
            cutoff = torch.topk(logits,top_k,dim=-1).values[...,-1:]
            logits = logits.masked_fill(logits<cutoff,-float("inf"))
            sorted_logits, order = torch.sort(logits,descending=True,dim=-1)
            p = torch.softmax(sorted_logits,dim=-1).cumsum(dim=-1)
            remove = p > top_p
            remove[...,1:] = remove[...,:-1].clone()
            remove[...,0] = False
            logits = torch.full_like(logits,-float("inf")).scatter(-1,order,sorted_logits.masked_fill(remove,-float("inf")))
            token = torch.multinomial(torch.softmax(logits,dim=-1),1,generator=generator)
            ids = torch.cat((ids,token),dim=1)
        return ids
    for seed in (0,1,42,137):
        result = model.generate(start,max_new_tokens=12,temperature=temperature,top_k=top_k,top_p=top_p,
                                repetition_penalty=penalty,generator=torch.Generator().manual_seed(seed))
        assert torch.equal(result,old_reference(seed))
