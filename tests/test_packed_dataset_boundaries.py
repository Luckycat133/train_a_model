"""Packing preserves document payloads and counts separators only between documents."""

import json

import pytest

from src.data.packed_dataset import DynamicPackingDataset, PackedDataset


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


@pytest.mark.parametrize("dataset_class, options", [
    (PackedDataset, {}),
    (DynamicPackingDataset, {"shuffle_buffer": False}),
])
@pytest.mark.parametrize("extension", [".json", ".jsonl"])
@pytest.mark.parametrize("primary, expected", [(" \t", "乙"), ("丙" * 16, "丙")])
def test_packing_selects_first_nonblank_text_field(
    tmp_path, dataset_class, options, extension, primary, expected
):
    records = [
        {"text": "甲" * 16},
        {"text": primary, "content": "乙" * 16, "body": "丁" * 16},
    ]
    corpus = tmp_path / ("corpus" + extension)
    contents = json.dumps(records) if extension == ".json" else "\n".join(map(json.dumps, records))
    corpus.write_text(contents, encoding="utf-8")
    dataset = dataset_class(corpus, context_length=33, **options)
    ids = list(dataset[0]["input_ids"])
    assert ids[:16] == [ord("甲") % 30000] * 16
    assert ids[-16:] == [ord(expected) % 30000] * 16
