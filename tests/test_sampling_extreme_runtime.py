"""Real CPU extreme finite-score and active-batch sampling contracts."""
from __future__ import annotations

import math
from fractions import Fraction

import pytest

torch = pytest.importorskip("torch")

from inkcat.config import ModelSpec
from inkcat.model import InkcatForCausalLM

SPEC = ModelSpec("inkcat-sampler-tiny", 8, 8, 1, 2, 1, 16, 32, True, False)


class FixedScores(InkcatForCausalLM):
    def __init__(self, values, dtype=torch.float32):
        super().__init__(SPEC)
        self.scores = torch.full((SPEC.vocab_size,), -float("inf"), dtype=dtype)
        self.scores[:len(values)] = torch.tensor(values, dtype=dtype)

    def forward(self, input_ids, use_cache=False, past_key_values=None):
        return self.scores.expand(input_ids.shape[0], input_ids.shape[1], -1), None


def _probability_capture(monkeypatch):
    captured = []
    def multinomial(probabilities, num_samples, generator=None):
        assert num_samples == 1
        captured.append(probabilities.clone())
        return probabilities.argmax(dim=-1, keepdim=True)
    monkeypatch.setattr(torch, "multinomial", multinomial)
    return captured


def _reference(values, seen, penalty, temperature):
    rep = Fraction.from_float(penalty)
    scores = []
    for token, value in enumerate(values):
        if not math.isfinite(value):
            scores.append(None)
        else:
            score = Fraction.from_float(value)
            if token in seen:
                score = score / rep if score > 0 else score * rep
            scores.append(score)
    largest = max(score for score in scores if score is not None)
    centered = [float((score - largest) / Fraction.from_float(temperature))
                if score is not None else -float("inf") for score in scores]
    return torch.softmax(torch.tensor(centered, dtype=torch.float64), dim=-1)


@pytest.mark.parametrize("dtype,values,temperature", [
    (torch.float32, [-3e38, 3e38], 3e38),
    (torch.float64, [-1.7e308, 1.7e308], 1.7e308),
])
def test_finite_centering_difference_does_not_mask_candidate_before_large_temperature(
    monkeypatch, dtype, values, temperature,
):
    model = FixedScores(values, dtype)
    seen = _probability_capture(monkeypatch)
    model.generate(torch.tensor([[2]]), max_new_tokens=1, temperature=temperature, top_k=0)
    expected = _reference(model.scores.tolist(), set(), 1., temperature)
    torch.testing.assert_close(seen[0][0].double(), expected, atol=2e-7, rtol=2e-7)
    assert seen[0][0, 0] > .1


@pytest.mark.parametrize("values,prompt,penalty,temperature", [
    ([-1e308, 0.], [0], 2., 1e308),
    ([-1.7e308, -1.6e308], [0, 1], 2., 1.7e308),
])
def test_finite_negative_repetition_scores_remain_sampleable_after_large_temperature(
    monkeypatch, values, prompt, penalty, temperature,
):
    model = FixedScores(values, torch.float64)
    probabilities = _probability_capture(monkeypatch)
    model.generate(torch.tensor([prompt]), max_new_tokens=1, temperature=temperature, top_k=0,
                   repetition_penalty=penalty)
    expected = _reference(model.scores.tolist(), set(prompt), penalty, temperature)
    torch.testing.assert_close(probabilities[0][0].double(), expected, atol=1e-14, rtol=1e-14)
    assert (probabilities[0][0, :len(values)] > 0).all()


def test_greedy_repetition_underflow_keeps_true_highest_seen_score():
    model = FixedScores([1e-300, 2e-300], torch.float64)
    out = model.generate(torch.tensor([[0, 1]]), max_new_tokens=1, temperature=0, top_k=0,
                         repetition_penalty=1e308)
    assert out.tolist() == [[0, 1, 1]]


@pytest.mark.parametrize("filter_options", [{"top_k": 1, "top_p": 1.}, {"top_k": 0, "top_p": .4}])
def test_extreme_temperature_filter_ranks_before_rounding_to_equal_probabilities(monkeypatch, filter_options):
    model = FixedScores([1e-300, 2e-300], torch.float64)
    probabilities = _probability_capture(monkeypatch)
    out = model.generate(torch.tensor([[0, 1]]), max_new_tokens=1, temperature=1e308,
                         repetition_penalty=1e308, **filter_options)
    assert probabilities[0][0, :2].tolist() == [0., 1.]
    assert out[0, -1].item() == 1


def test_exact_fallback_top_k_preserves_threshold_ties(monkeypatch):
    model = FixedScores([-1e308, -1e308, -1.7e308], torch.float64)
    probabilities = _probability_capture(monkeypatch)
    model.generate(torch.tensor([[0, 1]]), max_new_tokens=1, temperature=1e308, top_k=2,
                   repetition_penalty=2.)
    expected = _reference(model.scores.tolist(), {0, 1}, 2., 1e308)
    torch.testing.assert_close(probabilities[0][0].double(), expected, atol=1e-14, rtol=1e-14)
    assert probabilities[0][0, 0] == probabilities[0][0, 1] > 0


def test_subnormal_temperature_on_subnormal_logits_preserves_relative_probabilities(monkeypatch):
    model = FixedScores([5e-324, 1e-323], torch.float64)
    captured = _probability_capture(monkeypatch)
    model.generate(torch.tensor([[2]]), max_new_tokens=1, temperature=5e-324, top_k=0)
    expected = _reference(model.scores.tolist(), set(), 1., 5e-324)
    torch.testing.assert_close(captured[0][0].double(), expected, atol=1e-14, rtol=1e-14)


@pytest.mark.parametrize("bad", [SPEC.vocab_size, -1])
def test_zero_budget_still_rejects_out_of_vocabulary_ids(bad):
    model = FixedScores([1., 2.])
    with pytest.raises(ValueError, match="outside.*vocabulary"):
        model.generate(torch.tensor([[bad]]), max_new_tokens=0)


def test_all_active_eos_route_does_not_gather_whole_vocab_per_step(monkeypatch):
    model = FixedScores([1., 2., 3.])
    real_getitem = torch.Tensor.__getitem__
    gathered = []
    def getitem(tensor, key):
        if (isinstance(key, torch.Tensor) and key.dtype == torch.bool and key.ndim == 1
                and tensor.ndim == 2 and tensor.shape[-1] == SPEC.vocab_size):
            gathered.append(tuple(tensor.shape))
        return real_getitem(tensor, key)
    monkeypatch.setattr(torch.Tensor, "__getitem__", getitem)
    start = torch.tensor([[0, 1], [1, 0]])
    out = model.generate(start, max_new_tokens=3, temperature=0, top_k=0,
                         eos_token_id=7, repetition_penalty=1.2)
    assert out.shape == (2, 5) and out[:, -3:].ne(7).all()
    assert not gathered


def test_partial_eos_ignores_finished_invalid_rows_and_restores_modes():
    class Partial(InkcatForCausalLM):
        def __init__(self):
            super().__init__(SPEC)
            self.calls = 0
        def forward(self, input_ids, use_cache=False, past_key_values=None):
            step = self.calls; self.calls += 1
            scores = torch.full((3, SPEC.vocab_size), -float("inf"))
            for row in range(3):
                if step > row:
                    scores[row].fill_(float("nan"))
                else:
                    scores[row, 7 if step == row else row + 1] = 1.
            return scores[:, None, :].expand(3, input_ids.shape[1], -1), None
    model = Partial().train()
    model.layers[0].eval()
    modes = [module.training for module in model.modules()]
    out = model.generate(torch.tensor([[0], [0], [0]]), max_new_tokens=5, temperature=0, top_k=0,
                         eos_token_id=7, repetition_penalty=1.2)
    assert out.tolist() == [[0,7,7,7], [0,2,7,7], [0,3,3,7]]
    assert [module.training for module in model.modules()] == modes
    assert out.untyped_storage().nbytes() == out.numel() * out.element_size()


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_raw_invalid_active_score_cannot_be_hidden_by_extreme_math(bad):
    model = FixedScores([0., bad], torch.float64)
    with pytest.raises(RuntimeError, match="non-finite"):
        model.generate(torch.tensor([[1]]), max_new_tokens=1, temperature=1e308, repetition_penalty=1e308)


def test_top_k_retains_true_rank_when_only_temperature_erases_difference(monkeypatch):
    model = FixedScores([1e-300, 2e-300], torch.float64)
    observed = _probability_capture(monkeypatch)
    result = model.generate(torch.tensor([[2]]), max_new_tokens=1, temperature=1e308, top_k=1)
    assert observed[0][0, :2].tolist() == [0., 1.]
    assert result[0, -1].item() == 1


def test_ordinary_batched_eos_sampling_matches_literal_old_seeded_active_order(monkeypatch):
    import inkcat.sampling as sampling

    class Scores(InkcatForCausalLM):
        def __init__(self):
            super().__init__(SPEC)
            self.scores = torch.tensor([
                [0.,1.,-2.,-1.,0.,.5,1.,5.],
                [0.,1.,-2.,-1.,0.,.5,1.,1.5],
                [0.,1.,-2.,-1.,0.,.5,1.,-4.],
            ])
        def forward(self, input_ids, use_cache=False, past_key_values=None):
            return self.scores[:, None, :].expand(3, input_ids.shape[1], -1), None

    model = Scores()
    start = torch.tensor([[0, 1], [0, 1], [0, 1]])
    def ordinary_reference(seed):
        ids = start.clone()
        finished = torch.zeros(3, dtype=torch.bool)
        rng = torch.Generator().manual_seed(seed)
        seen = torch.zeros((3, SPEC.vocab_size), dtype=torch.bool)
        seen.scatter_(1, ids, True)
        for _ in range(5):
            active = ~finished
            logits = model.scores[active].float()
            penalized = torch.where(logits > 0, logits / 1.2, logits * 1.2)
            logits = torch.where(seen[active], penalized, logits)
            centered = logits - logits.amax(-1, keepdim=True)
            logits = torch.where(centered == 0, 0., centered / .8)
            cutoff = torch.topk(logits, 4, dim=-1).values[..., -1:]
            logits = logits.masked_fill(logits < cutoff, -float("inf"))
            sorted_logits, order = torch.sort(logits, descending=True, dim=-1)
            remove = torch.softmax(sorted_logits, dim=-1).cumsum(-1) > .95
            remove[..., 1:] = remove[..., :-1].clone()
            remove[..., 0] = False
            logits = torch.full_like(logits, -float("inf")).scatter(-1, order, sorted_logits.masked_fill(remove, -float("inf")))
            sampled = torch.multinomial(torch.softmax(logits, dim=-1), 1, generator=rng)
            next_token = torch.full((3, 1), 7, dtype=torch.long)
            next_token[active] = sampled
            ids = torch.cat((ids, next_token), dim=1)
            seen.scatter_(1, next_token, True)
            finished |= next_token.squeeze(-1) == 7
            if bool(finished.all()):
                break
        return ids
    monkeypatch.setattr(sampling, "_exact_scores", lambda *a, **k: pytest.fail("ordinary sampling reached rare fallback"))
    for seed in (0, 1, 42):
        expected = ordinary_reference(seed)
        actual = model.generate(start, max_new_tokens=5, temperature=.8, top_k=4, top_p=.95,
                                repetition_penalty=1.2, eos_token_id=7,
                                generator=torch.Generator().manual_seed(seed))
        assert torch.equal(actual, expected)
        assert actual[0, 2:].eq(7).all() and actual[2, 2:].ne(7).all()
