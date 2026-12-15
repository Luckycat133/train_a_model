"""Quantitative unit and weighting checks for the public LM evaluator."""

import math

import pytest
import torch

from src.evaluation import LMMETRICS, StreamingLMEvaluator, create_standard_evaluator


class ConstantLogits(torch.nn.Module):
    def __init__(self, num_tokens, zero_bias=0.0):
        super().__init__()
        self.num_tokens = num_tokens
        self.zero_bias = zero_bias

    def forward(self, input_ids):
        logits = torch.zeros((*input_ids.shape, self.num_tokens), dtype=torch.float64)
        logits[..., 0] = self.zero_bias
        return logits


@pytest.fixture(params=[create_standard_evaluator, StreamingLMEvaluator])
def make_evaluator(request):
    return request.param


def report(evaluator, model, batches):
    return {
        result["metric_name"]: result
        for result in evaluator.evaluate(model, iter(batches)).to_dict()["results"]
    }


@pytest.mark.parametrize("vocab_size", [1, 2, 4, 256])
def test_char_aligned_natural_log_likelihoods_convert_directly_to_bits(vocab_size):
    assert LMMETRICS.bits_per_character([-math.log(4)] * 3, vocab_size) == pytest.approx(2.0)


@pytest.mark.parametrize("vocab_size", [2, 4, 256])
def test_uniform_four_way_token_report_retains_key_and_records_unit(make_evaluator, vocab_size):
    evaluator = make_evaluator(vocab_size=vocab_size)
    model = ConstantLogits(4)
    batches = [torch.tensor([[1, 2, 3]])]
    scores = report(evaluator, model, batches)
    assert set(scores) == {"perplexity", "bits_per_character", "token_accuracy"}
    assert scores["perplexity"]["value"] == pytest.approx(4.0)
    assert scores["token_accuracy"]["value"] == 0.0
    assert scores["bits_per_character"]["value"] == pytest.approx(2.0)
    assert scores["bits_per_character"]["metadata"]["unit"] == "bits_per_token"
    assert scores["bits_per_character"]["metadata"]["vocab_size"] == vocab_size
    assert evaluator.compute_metric("bpc", model, iter(batches)) == pytest.approx(2.0)
    assert evaluator.evaluate_single_sequence(model, [1, 2, 3])["bpc"] == pytest.approx(2.0)


def test_unequal_batches_are_weighted_by_scored_tokens_not_batch_count(make_evaluator):
    evaluator = make_evaluator(vocab_size=4)
    batches = [torch.tensor([[1, 0, 0, 0]]), torch.tensor([[1, 2]])]
    # Three correct targets prefer token zero by +4, and one other target
    # has score 0. The mean NLL is log(Z) - 3, not log(Z) - 2.
    mean_nats = math.log(math.exp(4) + 3) - 3
    expected_bits = mean_nats / math.log(2)
    for order in (batches, batches[::-1]):
        result = report(evaluator, ConstantLogits(4, zero_bias=4), order)
        assert result["bits_per_character"]["value"] == pytest.approx(expected_bits)
        assert result["perplexity"]["value"] == pytest.approx(math.exp(mean_nats))
        assert result["token_accuracy"]["value"] == pytest.approx(3 / 4)


def test_one_known_token_is_zero_bits_and_empty_dataset_is_unavailable(make_evaluator):
    evaluator = make_evaluator(vocab_size=1)
    model = ConstantLogits(1)
    scores = report(evaluator, model, [torch.tensor([[0, 0]])])
    assert scores["bits_per_character"]["value"] == pytest.approx(0.0)
    assert scores["perplexity"]["value"] == pytest.approx(1.0)
    assert scores["token_accuracy"]["value"] == pytest.approx(1.0)
    assert evaluator.evaluate_single_sequence(model, [0, 0])["bpc"] == pytest.approx(0.0)
    empty = report(evaluator, model, [])
    assert math.isinf(empty["bits_per_character"]["value"])
    assert empty["bits_per_character"]["metadata"]["unit"] == "bits_per_token"


def test_streaming_statistics_take_the_mean_log_likelihood_before_unit_conversion():
    evaluator = StreamingLMEvaluator(vocab_size=512)
    evaluator.update_stats(tokens=1, correct=0, log_likelihood=-4)
    evaluator.update_stats(tokens=3, correct=3, log_likelihood=-1)
    metrics = evaluator.get_metrics()
    assert metrics["bpc"] == pytest.approx(1.25 / math.log(2))
    assert metrics["perplexity"] == pytest.approx(math.exp(1.25))
    assert metrics["accuracy"] == pytest.approx(0.75)
