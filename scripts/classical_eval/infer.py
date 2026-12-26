"""Inference only on an approved, verified T4. No optimizer, downloads or key file."""

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from .panels import han_only
from .protocol import POLICY, digest, read_inputs, write_once


def check_vocab(vocab):
    specials = {"<pad>": 0, "<unk>": 1, "<bos>": 2, "<eos>": 3}
    if (
        not isinstance(vocab, dict)
        or any(vocab.get(k) != v for k, v in specials.items())
        or any(
            type(i) is not int or not isinstance(c, str) or i >= 4 and len(c) != 1
            for c, i in vocab.items()
        )
        or set(vocab.values()) != set(range(len(vocab)))
        or len(vocab) < POLICY["top_k"] + 3
        or sum(bool(han_only(c)) for c in vocab if len(c) == 1) < POLICY["shortlist"]
    ):
        raise ValueError("invalid character tokenizer")


def check_identity(state, fingerprint, updates, tokenizer_sha, size, version, runtime):
    cfg = state.get("config", {})
    if (
        hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
        != fingerprint
        or state.get("fingerprint") != fingerprint
        or cfg.get("format") != "classical-continuation-state-v1"
        or cfg.get("tokenizer_sha256") != tokenizer_sha
        or cfg.get("model", {}).get("vocab_size") != size
        or any(
            type(state.get(k)) is not int or state[k] <= 0
            for k in ("updates", "tokens", "attempts")
        )
        or state["updates"] != updates
        or state["attempts"] < updates
        or cfg.get("torch_version") != version
        or cfg.get("runtime_policy") != runtime
        or cfg.get("plan", {}).get("context", 0) < 64 + POLICY["max_new_tokens"]
    ):
        raise ValueError("checkpoint metadata or runtime mismatch")


def check_origin(name, expected):
    """Guard against PYTHONPATH/site-packages shadowing the locked checkout."""
    spec = importlib.util.find_spec(name)
    if not spec or not spec.origin or Path(spec.origin).resolve() != expected:
        raise ValueError(f"unexpected import location: {name}")


def check_tree(root, sources):
    required = {
        "scripts/classical_runtime_policy.py",
        "src/__init__.py",
        "src/model.py",
        "src/model_layers.py",
    }
    if not isinstance(sources, dict) or not required.issubset(sources):
        raise ValueError("missing source hashes")
    for rel, want in sources.items():
        path = (root / rel).resolve()
        if (
            not path.is_relative_to(root)
            or path.relative_to(root).as_posix() != rel
            or not path.is_file()
            or digest(path) != want
        ):
            raise ValueError(f"inference source mismatch: {rel}")


def check_loaded_sources(root, sources, modules):
    for name, module in list(modules.items()):
        if (
            name == "src"
            or name.startswith("src.")
            or name == "scripts.classical_runtime_policy"
        ):
            file = getattr(module, "__file__", None)
            path = Path(file).resolve() if file else None
            if not path or not path.is_relative_to(root):
                raise ValueError(f"unexpected loaded source: {name}")
            rel = path.relative_to(root).as_posix()
            stem = name.replace(".", "/")
            if (
                rel not in (stem + ".py", stem + "/__init__.py")
                or rel not in sources
                or digest(path) != sources[rel]
            ):
                raise ValueError(f"unexpected loaded source: {name}")


def _forward(model, x, **kw):
    import torch

    precision = (
        torch.autocast("cuda", dtype=torch.float16) if x.is_cuda else nullcontext()
    )
    with precision:
        return model(x, **kw)


def _candidates(model, query, vocab, order, han_ids, device):
    """Compare log p(c | left) + log p(right | left, c) over equal-length candidates."""
    import torch

    left = [vocab[c] for c in query["left"]]
    right = [vocab[c] for c in query["right"]]
    base = _forward(model, torch.tensor([left], device=device))[0, -1].float()
    if not torch.isfinite(base).all():
        raise ValueError("non-finite prefix logits")
    if query["task"] == "fill":
        ids = han_ids[
            torch.argsort(base[han_ids], descending=True, stable=True)[
                : POLICY["shortlist"]
            ]
        ]
    else:
        ids = torch.tensor([vocab[c] for c in query["options"]], device=device)
    pool = ids.tolist()
    # Output at position len(left) (the candidate) predicts right[0]. Do not score
    # the left text again, and never append a true answer to a model shortlist.
    rows = [left + [v] + right[:-1] for v in pool]
    logits = _forward(model, torch.tensor(rows, device=device))[:, len(left) :].float()
    targets = torch.tensor(right, device=device).expand(len(pool), -1)
    ll = torch.nn.functional.cross_entropy(
        logits.transpose(1, 2), targets, reduction="none"
    )
    prefix = base.log_softmax(0)[ids]
    joint = prefix - ll.sum(dim=1)
    if not torch.isfinite(joint).all():
        raise ValueError("non-finite likelihoods")

    def rank(values):
        return [
            order[pool[i]]
            for i in torch.argsort(values, descending=True, stable=True).tolist()
        ]

    return {
        "id": query["id"],
        "raw_next": order[int(base.argmax())],
        "left_rank": rank(prefix),
        "joint_rank": rank(joint),
        "left_logp": prefix.tolist(),
        "joint_logp": joint.tolist(),
        "pool": [order[i] for i in pool],
    }


def item_seed(seed, uid):
    return (
        int.from_bytes(hashlib.sha256(f"{seed}/{uid}".encode()).digest()[:8], "big")
        >> 1
    )


def check_cache(model, items, vocab, device):
    """Compare cached and full-prefix distributions without generating extra text.

    Use identical teacher-forced tokens and probe short and near-limit positions.
    The long probe repeats the public prompt solely to exercise position indices.
    """
    import torch

    prompts = [r["prompt"] for r in items if r["task"] == "continuation"][:4]
    if not prompts or model.training:
        raise ValueError("missing continuation or inference mode")
    rows = torch.tensor([[vocab[c] for c in s] for s in prompts], device=device)
    result = []
    with torch.inference_mode():
        for length in (64, 128, 319):
            tokens = rows.repeat(1, (length + 63) // 64)[:, :length]
            full = _forward(model, tokens)[:, -1].float()
            _, past = _forward(model, tokens[:, :-1], use_cache=True)
            if past is None:
                raise ValueError("missing KV cache")
            out, _ = _forward(
                model, tokens[:, -1:], use_cache=True, past_key_values=past
            )
            cached = out[:, -1].float()
            if not (torch.isfinite(full).all() and torch.isfinite(cached).all()):
                raise ValueError("non-finite cache probe")
            tv = (full.softmax(-1) - cached.softmax(-1)).abs().sum(-1) * 0.5
            result.append(
                {
                    "length": length,
                    "rows": len(prompts),
                    "max_logit_delta": (full - cached).abs().max().item(),
                    "max_total_variation": tv.max().item(),
                    "argmax_changes": int(
                        (full.argmax(-1) != cached.argmax(-1)).sum().item()
                    ),
                }
            )
    if max(p["max_total_variation"] for p in result) > 0.02:
        raise ValueError(f"cache distribution drift: {result}")
    return result


def _generate(model, items, seed, vocab, order, device):
    """Independent RNG per prompt. Keep row order and a fixed batch shape after EOS."""
    import torch

    rows = torch.tensor(
        [[vocab[c] for c in item["prompt"]] for item in items], device=device
    )
    streams = [
        torch.Generator(device=device).manual_seed(item_seed(seed, item["id"]))
        for item in items
    ]
    alive = [True] * len(items)
    generated = [[] for _ in items]
    cache = None
    for _ in range(POLICY["max_new_tokens"]):
        output, cache = _forward(model, rows, use_cache=True, past_key_values=cache)
        if cache is None:
            raise ValueError("missing KV cache")
        last = output[:, -1, :].float() / POLICY["temperature"]
        del output
        if not torch.isfinite(last).all():
            raise ValueError("non-finite generation logits")
        last[:, :3] = -torch.inf
        values, idx = last.topk(POLICY["top_k"])
        probs = values.softmax(-1)
        choice = torch.stack(
            [torch.multinomial(row, 1, generator=g) for row, g in zip(probs, streams)]
        )
        step = idx.gather(1, choice)
        for j, t in enumerate(step.flatten().tolist()):
            if alive[j]:
                if t == 3:
                    alive[j] = False
                else:
                    generated[j].append(order[t])
        if not any(alive):
            break
        rows = step
    return [
        {"seed": seed, "continuation": "".join(s), "ended_eos": not live}
        for s, live in zip(generated, alive)
    ]


def predict(model, items, vocab, device, *, batch_size=4):
    """Assumes verified, key-free questions. The CLI binds device and batch size."""
    import torch

    if model.training or batch_size < 1 or model.mode != "modern":
        raise ValueError("expected model.eval() and positive batch size")
    check_vocab(vocab)
    order = {i: c for c, i in vocab.items()}
    han_ids = torch.tensor(
        sorted(i for c, i in vocab.items() if len(c) == 1 and han_only(c)),
        device=device,
    )
    texts = [r for r in items if r["task"] == "continuation"]
    result = {}
    with torch.inference_mode():
        for r in items:
            if r["task"] != "continuation":
                result[r["id"]] = _candidates(model, r, vocab, order, han_ids, device)
        for pos in range(0, len(texts), batch_size):
            block = texts[pos : pos + batch_size]
            for seed in POLICY["seeds"]:
                samples = _generate(model, block, seed, vocab, order, device)
                for r, s in zip(block, samples):
                    result.setdefault(r["id"], {"id": r["id"], "samples": []})[
                        "samples"
                    ].append(s)
    return [result[r["id"]] for r in items]


def reverse_variants(model, items, vocab, device):
    """Recompute both candidate rows in opposite order after the primary pass."""
    queries = [
        {**row, "options": row["options"][::-1]}
        for row in items
        if row["task"] == "variant"
    ]
    if not queries:
        raise ValueError("no variant questions")
    return {
        "format": "classical-variant-reversal-v1",
        "items": predict(model, queries, vocab, device),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "checkpoint", "tokenizer", "out"):
        ap.add_argument("--" + key, required=True, type=Path)
    for key in ("inputs-sha256", "checkpoint-sha256", "fingerprint"):
        ap.add_argument("--" + key, required=True)
    ap.add_argument("--updates", required=True, type=int)
    ap.add_argument(
        "--verify-variant-order",
        action="store_true",
        help="rerun only variant items with exchanged candidate positions",
    )
    args = ap.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    inputs = read_inputs(args.inputs, args.inputs_sha256)
    if inputs["split"] != "dev":
        raise ValueError("sealed final test disabled for the pilot evaluator")
    raw = args.tokenizer.read_bytes()
    if hashlib.sha256(raw).hexdigest() != inputs["tokenizer_sha256"]:
        raise ValueError("tokenizer digest mismatch")
    vocab = json.loads(raw)["vocab"]
    check_vocab(vocab)
    for row in inputs["items"]:
        for key in ("left", "right", "prompt", "options"):
            if any(ch not in vocab for ch in row.get(key, ())):
                raise ValueError("character absent from tokenizer")
    if digest(args.checkpoint) != args.checkpoint_sha256:
        raise ValueError("checkpoint checksum mismatch")
    root = Path.cwd().resolve()
    check_origin(
        "scripts.classical_runtime_policy", root / "scripts/classical_runtime_policy.py"
    )
    check_origin("src", root / "src/__init__.py")
    import torch

    from scripts.classical_runtime_policy import configure_runtime_policy

    runtime = configure_runtime_policy("cuda")
    if runtime["device_name"] != "Tesla T4":
        raise RuntimeError("verified T4 expected")
    if torch.cuda.mem_get_info()[0] < 3 * (1 << 30):
        raise RuntimeError("defer: less than 3 GiB idle GPU memory")
    state = torch.load(
        args.checkpoint, weights_only=True, map_location="cpu", mmap=True
    )
    check_identity(
        state,
        args.fingerprint,
        args.updates,
        inputs["tokenizer_sha256"],
        len(vocab),
        str(torch.__version__),
        runtime,
    )
    cfg = state["config"]
    # Verify the frozen training tree before importing the model. Project modules
    # and the requested checkpoint must already come from a trusted deployment.
    sources = cfg.get("source_hashes", {})
    check_tree(root, sources)
    check_origin("src.model", root / "src/model.py")
    from src.model import SimpleTransformer

    check_loaded_sources(root, sources, sys.modules)
    model = SimpleTransformer(**cfg["model"])
    model.load_state_dict(state["model_state_dict"], strict=True)
    del state
    torch.manual_seed(1733)
    model.eval().to("cuda")
    torch.cuda.reset_peak_memory_stats()
    probe = check_cache(model, inputs["items"], vocab, "cuda")
    torch.cuda.synchronize()
    start = time.monotonic()
    predictions = predict(model, inputs["items"], vocab, "cuda")
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    extra = {}
    if args.verify_variant_order:
        start = time.monotonic()
        extra["variant_reversal"] = reverse_variants(
            model, inputs["items"], vocab, "cuda"
        )
        torch.cuda.synchronize()
        extra["variant_reversal"]["seconds"] = time.monotonic() - start
    check_loaded_sources(root, sources, sys.modules)
    write_once(
        args.out,
        {
            "format": "classical-eval-output-v1",
            "input_sha256": args.inputs_sha256,
            "checkpoint_sha256": args.checkpoint_sha256,
            "updates": args.updates,
            "fingerprint": args.fingerprint,
            "policy": POLICY,
            "items": predictions,
            "runtime": runtime,
            "torch_version": str(torch.__version__),
            "source_revision": cfg["source_revision"],
            "eval_seconds": elapsed,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "inference_code_sha256": digest(__file__),
            "eval_modules": {
                p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))
            },
            "cache_probe": probe,
            **extra,
        },
    )
    print(
        "CLASSICAL_EVAL_COMPLETE",
        args.updates,
        len(predictions),
        digest(args.out),
        flush=True,
    )


if __name__ == "__main__":
    main()
