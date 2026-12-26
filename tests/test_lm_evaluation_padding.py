"""CPU regression for token counts in public standard and streaming LM reports."""

import math
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.data import PretrainDataset
from src.evaluation import StreamingLMEvaluator, create_standard_evaluator


class PadFavoredModel(torch.nn.Module):
    def forward(self, input_ids):
        logits = torch.zeros((*input_ids.shape, 4), dtype=torch.float64)
        logits[..., 0] = 4.0
        return logits


class TinyTokenizer:
    def encode(self, text, add_special_tokens=True):
        return [{"甲": 1, "乙": 2}[char] for char in text]


@pytest.fixture(params=[create_standard_evaluator, StreamingLMEvaluator])
def evaluator(request):
    return request.param(vocab_size=4)


def scores(evaluator, batches):
    return {
        result.metric_name: result.value
        for result in evaluator.evaluate(PadFavoredModel(), iter(batches)).results
    }


def test_short_pretrain_dataset_padding_cannot_improve_report(evaluator, tmp_path):
    corpus = tmp_path / "tiny.jsonl"
    corpus.write_text('{"text":"甲乙"}\n', encoding="utf-8")
    unpadded = PretrainDataset(corpus, tokenizer=TinyTokenizer(), context_length=2, min_length=2)
    padded = PretrainDataset(corpus, tokenizer=TinyTokenizer(), context_length=5, min_length=2)
    assert padded[0]["input_ids"].tolist() == [1, 2, 0, 0, 0]
    assert padded[0]["attention_mask"].tolist() == [1, 1, 0, 0, 0]
    clean = scores(evaluator, DataLoader(unpadded, batch_size=1))
    assert clean["perplexity"] == pytest.approx(math.exp(4.0) + 3)
    assert clean["token_accuracy"] == 0.0
    assert scores(evaluator, DataLoader(padded, batch_size=1)) == pytest.approx(clean)
    for dispatch, actual in (("perplexity", "perplexity"), ("bpc", "bits_per_character"),
                             ("accuracy", "token_accuracy")):
        assert evaluator.compute_metric(
            dispatch, PadFavoredModel(), DataLoader(padded, batch_size=1)
        ) == pytest.approx(clean[actual])


def test_real_zero_token_counts_and_unequal_rows_remain_token_weighted(evaluator):
    bare = [torch.tensor([[1, 2]]), torch.tensor([[1, 0, 2, 3]])]
    packed = {
        "input_ids": torch.tensor([[1, 2, 0, 0], [1, 0, 2, 3]]),
        "attention_mask": torch.tensor([[True, True, False, False], [True, True, True, True]]),
    }
    clean = scores(evaluator, bare)
    assert clean["token_accuracy"] == 1 / 4
    assert scores(evaluator, [packed]) == pytest.approx(clean)
    assert scores(evaluator, [dict(input_ids=bare[1])]) == pytest.approx(scores(evaluator, bare[1:]))


def test_left_padding_and_gaps_do_not_create_token_pairs(evaluator):
    skipped = {
        "input_ids": torch.tensor([[0, 1, 2, 0, 2, 3, 0]]),
        "attention_mask": [[0, 1, 1, 0, 1, 1, 0]],
    }
    clean = scores(evaluator, [torch.tensor([[1, 2]]), torch.tensor([[2, 3]])])
    assert scores(evaluator, [skipped]) == pytest.approx(clean)


@pytest.mark.parametrize("mask", [[[0, 0, 0]], [[0, 1, 0]], [[1, 0, 1]]])
def test_no_real_adjacent_tokens_keeps_no_data_result(evaluator, mask):
    result = scores(evaluator, [{"input_ids": torch.tensor([[0, 2, 0]]), "attention_mask": mask}])
    assert math.isinf(result["perplexity"])
    assert math.isinf(result["bits_per_character"])
    assert result["token_accuracy"] == 0.0


@pytest.mark.parametrize("mask, match", [
    ([[1, 1]], "same shape"),
    ([[1, 2, 0]], "only 0 or 1"),
    ([[1.0, float("nan"), 0.0]], "only 0 or 1"),
])
def test_invalid_mask_is_not_silently_scored(evaluator, mask, match):
    with pytest.raises(ValueError, match=match):
        scores(evaluator, [{"input_ids": torch.tensor([[1, 2, 0]]), "attention_mask": mask}])


@pytest.mark.parametrize("mask", [
    [[1, 1.00000001, 1]],
    [[1, 1e-50, 1]],
    ((1, -1e-50, 1),),
    [[1, 0.9999999999999999, 1]],
    [[1, Decimal("1.00000000000000000000000000001"), 1]],
    [[1, Fraction((1 << 100) + 1, 1 << 100), 1]],
])
def test_python_mask_is_validated_before_any_precision_loss(evaluator, mask):
    with pytest.raises(ValueError, match="only 0 or 1"):
        scores(evaluator, [{"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": mask}])


@pytest.mark.parametrize("mask", [
    [[True, -0.0, 1.0, 1]],
    ((True, 0, True, 1.0),),
    [[1, Decimal(0), Fraction(1), Decimal(1)]],
    torch.tensor([[1.0, 0.0, 1.0, 1.0]], dtype=torch.float64),
])
def test_binary_values_remain_valid_without_coercion_changes(evaluator, mask):
    masked = {"input_ids": torch.tensor([[1, 2, 0, 3]]), "attention_mask": mask}
    expected = scores(evaluator, [torch.tensor([[0, 3]])])
    assert scores(evaluator, [masked]) == pytest.approx(expected)


def test_high_precision_tensor_mask_still_rejects_nonbinary_values(evaluator):
    mask = torch.tensor([[1.0, 1.00000001, 1.0]], dtype=torch.float64)
    with pytest.raises(ValueError, match="only 0 or 1"):
        scores(evaluator, [{"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": mask}])


@pytest.mark.parametrize("mask", [
    [np.array([0, 1, 1], dtype=np.int64)],
    (np.array([0, 1, 1], dtype=np.float64),),
    [np.array([True, True, False])[::-1]],
    [np.broadcast_to(np.array([0, 1, 1]), (3,))],
])
def test_numpy_rows_preserve_legacy_sequence_masks(evaluator, mask):
    masked = {"input_ids": torch.tensor([[1, 0, 3]]), "attention_mask": mask}
    expected = scores(evaluator, [torch.tensor([[0, 3]])])
    assert scores(evaluator, [masked]) == pytest.approx(expected)


@pytest.mark.parametrize("mask, ids", [
    ([np.array([0]), np.array([1]), np.array([1])], [[1], [2], [3]]),
    ((np.array([1]),), [[2]]),
])
def test_numpy_rows_keep_singleton_dimensions(evaluator, mask, ids):
    measured = scores(evaluator, [{"input_ids": torch.tensor(ids), "attention_mask": mask}])
    assert math.isinf(measured["perplexity"]) and math.isinf(measured["bits_per_character"])
    assert measured["token_accuracy"] == 0.0


def test_numpy_rows_cannot_be_flattened_to_make_shapes_match(evaluator):
    mask = [np.array([0]), np.array([1]), np.array([1])]
    with pytest.raises(ValueError, match="same shape"):
        scores(evaluator, [{"input_ids": torch.tensor([1, 2, 3]), "attention_mask": mask}])


@pytest.mark.parametrize("mask, rows", [
    ([np.array([1, 1.00000001, 1], dtype=np.float64)], [[1, 2, 3]]),
    ((np.array([1, 1e-50, 1], dtype=np.float64),), [[1, 2, 3]]),
    ([np.array([0, 1, 1]), [1, 1.00000001, 1]], [[1, 2, 3], [1, 2, 3]]),
])
def test_numpy_rows_reject_nonbinary_values_in_their_source_dtype(evaluator, mask, rows):
    with pytest.raises(ValueError, match="only 0 or 1"):
        scores(evaluator, [{"input_ids": torch.tensor(rows), "attention_mask": mask}])


@pytest.mark.parametrize("dtype", [object, str])
def test_numpy_rows_do_not_enable_previously_unsupported_dtypes(evaluator, dtype):
    mask = [np.array([0, 1, 1], dtype=dtype)]
    with pytest.raises(ValueError, match="only 0 or 1"):
        scores(evaluator, [{"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": mask}])


def test_numpy_row_list_mask_emits_no_user_warning(evaluator):
    import warnings

    mask = [np.array([0, 1, 1], dtype=np.int64)]
    expected = scores(evaluator, [torch.tensor([[0, 3]])])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        actual = scores(evaluator, [{"input_ids": torch.tensor([[1, 0, 3]]), "attention_mask": mask}])
    user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
    assert not user_warnings
    assert actual == pytest.approx(expected)
