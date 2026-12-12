"""Small, real CPU inference regression for the Linux CI job. No optimizer or training."""

from copy import deepcopy

import pytest
import torch

from scripts.classical_eval.infer import _forward, check_cache, predict
from scripts.classical_eval.protocol import POLICY, summarize
from src.model import SimpleTransformer


def example():
    torch.manual_seed(92)
    vocab = {
        "<pad>": 0,
        "<unk>": 1,
        "<bos>": 2,
        "<eos>": 3,
        **{chr(0x4E00 + n): n + 4 for n in range(54)},
        "，": 58,
    }
    m = SimpleTransformer(
        59,
        d_model=32,
        nhead=4,
        num_layers=2,
        dim_feedforward=64,
        dropout=0.0,
        mode="modern",
        max_len=512,
    ).eval()
    chars = "".join(list(vocab)[4:-1])
    r = [
        {
            "id": "fill",
            "work": "one",
            "task": "fill",
            "left": chars[:32],
            "right": chars[-16:],
        },
        {
            "id": "variant",
            "work": "two",
            "task": "variant",
            "left": chars[2:18],
            "right": chars[-16:],
            "options": [chars[14], chars[19]],
        },
        {
            "id": "long",
            "work": "one",
            "task": "continuation",
            "prompt": (chars * 2)[:64],
        },
    ]
    return m, r, vocab


def test_tiny_likelihood_and_inference_state():
    model, items, vocab = example()
    assert all(p.grad is None for p in model.parameters())
    previous = {k: v.clone() for k, v in model.state_dict().items()}
    before = torch.random.get_rng_state()
    probes = check_cache(model, items, vocab, "cpu")
    assert [p["length"] for p in probes] == [64, 128, 319]
    assert max(p["max_total_variation"] for p in probes) < 1e-5
    outputs = predict(model, items, vocab, "cpu")
    assert len(outputs[0]["left_rank"]) == 32
    assert len(outputs[1]["joint_rank"]) == 2
    assert torch.equal(before, torch.random.get_rng_state())
    assert predict(model, items, vocab, "cpu") == outputs
    assert all(torch.equal(previous[k], v) for k, v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())
    # Independent slow reference uses the complete sequence and scores one position at a time.
    with torch.inference_mode():
        for item, out in zip(items[:2], outputs[:2]):
            for i, candidate in enumerate(out["pool"]):
                sent = item["left"] + candidate + item["right"]
                ids = torch.tensor([[vocab[c] for c in sent]])
                logits = model(ids)[0].log_softmax(-1)
                j = len(item["left"])
                terms = [logits[n - 1, ids[0, n]].item() for n in range(j, len(sent))]
                assert terms[0] == pytest.approx(out["left_logp"][i], abs=1e-5)
                assert sum(terms) == pytest.approx(out["joint_logp"][i], abs=3e-5)
    x = {
        "format": "classical-eval-input-v1",
        "screen_sha256": "8" * 64,
        "split": "dev",
        "training_approved": False,
        "tokenizer_sha256": "4" * 64,
        "work_splits": {"dev": ["one", "two"], "test": ["three"]},
        "items": items,
    }
    k = {
        "format": "classical-eval-label-v1",
        "input_sha256": "6" * 64,
        "items": [
            {
                "id": "fill",
                "answer": items[0]["right"][0],
                "baseline": list(vocab)[4:36],
            },
            {
                "id": "variant",
                "answer": items[1]["options"][0],
                "baseline": items[1]["options"],
                "group": "reading_contrast",
            },
            {"id": "long", "reference": "漢" * 256},
        ],
    }
    y = {
        "format": "classical-eval-output-v1",
        "input_sha256": "6" * 64,
        "policy": deepcopy(POLICY),
        "items": outputs,
        "checkpoint_sha256": "1" * 64,
        "updates": 1,
        "fingerprint": "2" * 64,
    }
    rep = summarize(x, k, y, "6" * 64)
    assert rep["continuation"]["prompts"] == 1 and not rep["quality_passed"]
    model.train()
    with pytest.raises(ValueError):
        predict(model, items, vocab, "cpu")


@torch.inference_mode()
def test_cached_decode_uses_position_of_each_suffix_token():
    m, _, vocab = example()
    ids = torch.randint(4, len(vocab), (3, 82))
    full = m(ids)
    past = None
    for start, end in [(0, 64), (64, 65), (65, 66), (66, 82)]:
        got, past = _forward(m, ids[:, start:end], use_cache=True, past_key_values=past)
        torch.testing.assert_close(got, full[:, start:end], atol=1e-5, rtol=1e-5)
    assert past[0][0].shape[1] == 82
