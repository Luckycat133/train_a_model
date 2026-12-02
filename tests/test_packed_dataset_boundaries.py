"""Packing preserves document payloads and counts separators only between documents."""

import pytest

from src.data.packed_dataset import PackedDataset


def pack(sequences, context_length, delimiter=(0,)):
    dataset = PackedDataset.__new__(PackedDataset)
    dataset.context_length = context_length
    return dataset._best_fit_packing(
        [{"tokens": list(tokens)} for tokens in sequences], list(delimiter)
    )


@pytest.mark.parametrize("full_document", [[3, 4, 5, 6], [3, 4, 5, 6, 7]])
def test_full_or_oversized_document_never_overwrites_previous_bin(full_document):
    samples = pack([[1, 2], full_document], 4)
    assert [sample["tokens"] for sample in samples] == [[1, 2, 0, 0], [3, 4, 5, 6]]
    assert [sample["doc_boundaries"] for sample in samples] == [[0], [0]]
    assert samples[0]["attention_mask"] == [1, 1, 0, 0]
    assert samples[0]["labels"] == [2, 0, -100, -100]


def test_separator_occupies_space_only_between_documents():
    samples = pack([[1], [2, 3]], 4)
    assert len(samples) == 1
    assert samples[0]["tokens"] == [1, 0, 2, 3]
    assert samples[0]["doc_boundaries"] == [0, 2]
    assert samples[0]["labels"] == [0, 2, 3, 0]
    assert samples[0]["attention_mask"] == [1, 1, 1, 1]


def test_best_fit_reuses_tightest_bin_without_losing_earlier_documents():
    samples = pack([[1, 2, 3], [4, 5, 6], [7, 8, 9, 10, 11], [12, 13]], 8)
    assert [sample["tokens"] for sample in samples] == [
        [1, 2, 3, 0, 4, 5, 6, 0], [7, 8, 9, 10, 11, 0, 12, 13]
    ]
    assert [sample["doc_boundaries"] for sample in samples] == [[0, 4], [0, 6]]


def test_empty_input_produces_no_bins():
    assert pack([], 4) == []
