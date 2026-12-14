"""CPU regressions for the documented standalone evaluation entrypoint."""

import json
import math

import pytest
import torch

from examples import eval_example
from src.dataset import LMDataset
from src.model import SimpleTransformer
from tokenizer import ClassicalTokenizer


@pytest.fixture(autouse=True)
def run_loader_in_process(monkeypatch):
    # Keep CPU tests independent of multiprocessing/descriptor sharing support.
    def data_loader(*args, **kwargs):
        return torch.utils.data.DataLoader(*args, **{**kwargs, "num_workers": 0})

    monkeypatch.setattr(eval_example, "DataLoader", data_loader)


@pytest.fixture
def evaluation_inputs(tmp_path):
    tok_file = tmp_path / "tokenizer.json"
    tok_file.write_text(
        json.dumps({"vocab": {"<unk>": 0, "甲": 1, "乙": 2, "丙": 3, "丁": 4}}),
        encoding="utf-8",
    )
    corpus = tmp_path / "validation.jsonl"
    corpus.write_text('{"text":"甲甲甲甲甲甲甲甲乙丙丁乙丁"}\n', encoding="utf-8")
    torch.manual_seed(12)
    model = SimpleTransformer(
        vocab_size=5, d_model=16, nhead=4, num_layers=1, dim_feedforward=32, dropout=0.0
    ).eval()
    return tok_file, corpus, model


def test_evaluation_loss_is_token_weighted_across_uneven_batches(evaluation_inputs):
    tok_file, corpus, model = evaluation_inputs
    tokenizer = ClassicalTokenizer()
    tokenizer.load(str(tok_file))
    dataset = LMDataset(str(corpus), context_length=4, stride=4, tokenizer=tokenizer)
    assert len(dataset) == 3  # Batches of size 2 contain two windows then one.
    inputs = torch.stack([sample["input_ids"] for sample in dataset])
    targets = torch.stack([sample["target_ids"] for sample in dataset])
    with torch.no_grad():
        logits = model(inputs)
        per_token = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none"
        )
    assert per_token[:8].mean().item() != pytest.approx(per_token[8:].mean().item())
    expected = per_token.double().mean().item()

    for batch_size in (1, 2, 3):
        result = eval_example.evaluate_model(
            model, str(corpus), tokenizer_path=str(tok_file),
            context_length=4, batch_size=batch_size, device=torch.device("cpu"),
        ).compute_summary()
        assert result["loss"]["mean"] == pytest.approx(expected)
        assert result["perplexity"]["mean"] == pytest.approx(math.exp(expected))


def test_evaluation_without_scored_tokens_does_not_report_perfect_perplexity(evaluation_inputs):
    tok_file, corpus, model = evaluation_inputs
    corpus.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no valid target tokens"):
        eval_example.evaluate_model(
            model, str(corpus), tokenizer_path=str(tok_file),
            context_length=4, batch_size=2, device=torch.device("cpu"),
        )


def test_ignored_targets_do_not_dilute_loss_or_count_as_a_batch(evaluation_inputs, monkeypatch):
    tok_file, corpus, model = evaluation_inputs
    tok = ClassicalTokenizer()
    tok.load(str(tok_file))
    dataset = LMDataset(str(corpus), context_length=4, stride=4, tokenizer=tok)
    batches = [dataset[i] for i in range(len(dataset))]
    batches[0]["target_ids"][:2] = -100
    batches[2]["target_ids"][:] = -100
    monkeypatch.setattr(eval_example, "LMDataset", lambda *args, **kwargs: batches)

    inputs = torch.stack([sample["input_ids"] for sample in batches])
    labels = torch.stack([sample["target_ids"] for sample in batches])
    with torch.no_grad():
        outputs = model(inputs)
        expected = torch.nn.functional.cross_entropy(
            outputs.reshape(-1, outputs.size(-1)), labels.reshape(-1)
        ).item()
    summary = eval_example.evaluate_model(
        model, str(corpus), tokenizer_path=str(tok_file),
        context_length=4, batch_size=1, device=torch.device("cpu"),
    ).compute_summary()
    assert summary["loss"]["mean"] == pytest.approx(expected)
    assert summary["loss"]["count"] == 2
    assert summary["perplexity"]["mean"] == pytest.approx(math.exp(expected))
