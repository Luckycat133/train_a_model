"""R4 character decoder and full-parameter training loop. Launched by scratch.py only."""

import fcntl
import hashlib
import json
import math
import os
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from checkpoint import SHARDS, read_manifest, sha, verify
from mlx import nn

D = Path(os.environ.get("R4_DATA", "packed"))
HASH = {
    "train.bin": "7c86df20fce8fa5cd124303a992eb3abf2a9a0cb064a631af82cb359e52cc2e5",
    "validation.bin": "0f35c0a238b754bf2468e7cdb1a84050efa9c884fa5408af912b08da1cbe6ae9",
    "tokenizer.json": "88afea156778b5314fd90aae306eb5c49357c5748e2ffd05622534489eec2cd6",
    "corpus-audit.json": "8d403ee3f0e786bb61a86b780154ed6179ef9ce27b74891e1213a96662582bf8",
}
V, W, N, H, K, F, T, B, SEED = 16539, 2048, 32, 128, 512, 5760, 256, 4, 20261212
ID = {
    "seed": SEED,
    "init": "random",
    "parent": None,
    "trainable": "all",
    "optimizer": "factored Adafactor",
    "layers": N,
    "width": W,
    "head_dim": H,
    "kv_width": K,
    "ffn": F,
    "vocab": V,
    "context": T,
    "batch": B,
    "inputs": HASH,
    "code": sha(Path(__file__)),
    "mlx": mx.__version__,
    "numpy": np.__version__,
}


def out(**kw):
    print(json.dumps(kw), flush=True)


def data():
    for f, h in HASH.items():
        if sha(D / f) != h:
            raise RuntimeError(f)
    if json.loads((D / "corpus-audit.json").read_text())["passed"] is not True:
        raise ValueError("Audit failed")
    v = json.loads((D / "tokenizer.json").read_text())["vocab"]
    assert len(v) == V and v["<eos>"] == 3
    a, b = [
        np.memmap(D / f, mode="r", dtype="<u2") for f in ("train.bin", "validation.bin")
    ]
    assert max(a.max(), b.max()) < V
    return a, b


def batch(a, idx):
    z = a[idx[:, None] * T + np.arange(T + 1)].astype("int32")
    x = z[:, :-1]
    seg = (x == 3).cumsum(1)
    mask = (seg[:, :, None] == seg[:, None, :]) & np.tri(T, dtype=bool)
    return mx.array(x), mx.array(z[:, 1:]), mx.array(mask[:, None])


def shapes():
    yield "emb", (V, W), 0.015
    yield "norm", (W,), 0
    for i in range(N):
        for key, s in {
            "qkv": (W + 2 * K, W),
            "out": (W, W),
            "gateup": (2 * F, W),
            "down": (W, F),
            "n1": (W,),
            "n2": (W,),
            "qs": (H,),
            "ks": (H,),
        }.items():
            yield (
                f"b{i:02}_{key}",
                s,
                (0.02 / math.sqrt(2 * N) if key in ("out", "down") else 0.02)
                if len(s) == 2
                else 0,
            )


def initialize():
    mx.random.seed(SEED)
    p = {}
    for name, s, sigma in shapes():
        p[name] = mx.random.normal(s) * sigma if sigma else mx.ones(s)
        if name.endswith("ks"):
            mx.eval(p)
    return p


def norm(x, w):
    return mx.fast.rms_norm(x, w.astype(x.dtype), 1e-6)


def forward(p, x, mask):
    e = p["emb"].astype(mx.bfloat16)
    # Avoid unordered GPU scatter-add on repeated character IDs during backprop.
    h = (x[:, :, None] == mx.arange(V)).astype(e.dtype) @ e
    for i in range(N):

        def w(key, i=i, dtype=h.dtype):
            return p[f"b{i:02}_{key}"].astype(dtype)

        q, k, v = mx.split(norm(h, w("n1")) @ w("qkv").T, [W, W + K], axis=-1)

        def heads(z):
            return z.reshape(*x.shape, -1, H).transpose(0, 2, 1, 3)

        def pos(z, key):
            return mx.fast.rope(
                norm(heads(z), w(key)),
                H,
                traditional=False,
                base=10000.0,
                scale=1.0,
                offset=0,
            )

        a = mx.fast.scaled_dot_product_attention(
            pos(q, "qs"), pos(k, "ks"), heads(v), scale=H**-0.5, mask=mask
        )
        h = h + a.transpose(0, 2, 1, 3).reshape(h.shape) @ w("out").T
        g, u = mx.split(norm(h, w("n2")) @ w("gateup").T, 2, axis=-1)
        h = h + (nn.silu(g) * u) @ w("down").T
    return (norm(h, p["norm"]) @ e.T).astype(mx.float32)


def loss(p, x, y, mask):
    return nn.losses.cross_entropy(forward(p, x, mask), y, reduction="mean")


grad = mx.value_and_grad(loss)


def update(p, s, grads, step):
    lr = 0.00015 * min(1, (step + 4) / 64)
    rho = step ** (-0.8)
    diffs = {}
    for n, w in p.items():
        g = grads.pop(n)
        sq = g * g + 1e-30

        def avg(key, x):
            s[key] = (1 - rho) * s.get(key, 0.0) + rho * x
            return s[key]

        if w.ndim == 2:
            r = avg(n + "_r", mx.mean(sq, axis=1))
            c = avg(n + "_c", mx.mean(sq, axis=0))
            u = g * mx.rsqrt(r / r.mean())[:, None] * mx.rsqrt(c)[None, :]
        else:
            u = g * mx.rsqrt(avg(n + "_v", sq))
        nw = w * (1 - lr * (0.01 if w.ndim == 2 else 0.0)) - lr * u / mx.maximum(
            1.0, mx.sqrt(mx.mean(u * u))
        )
        p[n] = nw
        if step == 1:
            diffs[n] = mx.sum(nw != w)
        if n.endswith("_ks"):
            mx.eval(p, s, diffs)
    mx.eval(p, s, diffs)
    if diffs:
        counts = {n: v.item() for n, v in diffs.items()}
        Path("updates.json").write_text(json.dumps(counts))
        out(
            changed_tensors=sum(bool(v) for v in counts.values()),
            tensors=len(p),
            changed_elements=sum(counts.values()),
        )
        assert min(counts.values()) > 0
    return lr


def digest(p):
    h = hashlib.sha256()
    for k, v in sorted(p.items()):
        h.update(k.encode())
        h.update(memoryview(np.asarray(v)).cast("B"))
    return h.hexdigest()


def save(p, s, step):
    root = Path(f"step-{step:06}")
    tmp = Path(f".partial-{step}-{os.getpid()}")
    tmp.mkdir()
    files = {}
    for i in range(8):

        def group(k):
            return int(k[1:3]) // 4 if k.startswith("b") else 0

        part = {
            kind + k: v
            for kind, d in [("w.", p), ("a.", s)]
            for k, v in d.items()
            if group(k) == i
        }
        file = tmp / f"{i:02}.safetensors"
        mx.save_safetensors(str(file), part)
        files[file.name] = sha(file)
    (tmp / "manifest.json").write_text(
        json.dumps(
            {"identity": ID, "step": step, "tokens": step * T * B, "files": files},
            indent=2,
        )
    )
    tmp.rename(root)
    out(saved=str(root), manifest=sha(root / "manifest.json"))


def load(step):
    root = Path(f"step-{step:06}")
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    m = read_manifest(root, None, identity=ID)
    d = {}
    for name in SHARDS:
        f = root / name
        verify(f, m["files"][name])
        shard = mx.load(str(f))
        if d.keys() & shard.keys():
            raise ValueError("Duplicate parameter across shards")
        d.update(shard)
    p, s = {}, {}
    for k, shape, _ in shapes():
        p[k] = d.pop("w." + k)
        assert p[k].shape == shape and p[k].dtype == mx.float32
        for suffix, n in zip(("_r", "_c") if len(shape) == 2 else ("_v",), shape):
            s[k + suffix] = d.pop("a." + k + suffix)
            assert s[k + suffix].shape == (n,) and s[k + suffix].dtype == mx.float32
    assert not d
    mx.eval(p, s)
    out(restored=step)
    return p, s


def main(args):
    if not __debug__ or not args.train or not 0 <= args.resume < args.until:
        raise ValueError("Explicit bounded training required")
    with open(".lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _run(args)


def _run(args):
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError("This experiment requires Metal. CPU fallback is disabled.")
    if not args.resume and any(Path.cwd().glob("step-[0-9]*")):
        raise FileExistsError(
            "Checkpoint already exists. Use an isolated working directory."
        )
    mx.set_cache_limit(512 << 20)
    a, b = data()
    if args.until * B > (len(a) - 1) // T:
        raise ValueError("Single-pass budget exceeded")
    for i in range(args.resume + 1, args.until + 1):
        if (i == 4 or i % 64 == 0 or i == args.until) and Path(f"step-{i:06}").exists():
            raise FileExistsError(f"Checkpoint {i} already exists")
    order = np.random.default_rng(SEED).permutation((len(a) - 1) // T)
    val = [
        batch(b, ix)
        for ix in np.array_split(
            np.random.default_rng(93).choice((len(b) - 1) // T, 16, replace=False), 4
        )
    ]
    if not args.resume and Path("step5.json").exists():
        raise FileExistsError("Existing reference")
    if args.resume == 4 and not Path("step5.json").is_file():
        raise ValueError("Replay reference missing")
    p, s = load(args.resume) if args.resume else (initialize(), {})
    out(
        params=sum(x.size for x in p.values()),
        train_tokens=len(a),
        device=str(mx.default_device()),
        resume=args.resume,
    )

    def evaluate(i):
        losses = [loss(p, *q).item() for q in val]
        out(validation_step=i, nll=sum(losses) / len(losses), validation_tokens=16 * T)

    if not args.resume:
        evaluate(0)
    for i in range(args.resume + 1, args.until + 1):
        start = time.perf_counter()
        idx = order[(i - 1) * B : i * B]
        l, g = grad(p, *batch(a, idx))
        mx.eval(l, g)
        if not math.isfinite(l.item()):
            raise RuntimeError("loss")
        lr = update(p, s, g, i)
        dt = time.perf_counter() - start
        out(
            step=i,
            nll=l.item(),
            seconds=dt,
            tps=T * B / dt,
            lr=lr,
            peakGB=mx.get_peak_memory() / 1e9,
        )
        if i == 5:
            proof = {
                "by_tensor": {k: digest({k: v}) for k, v in p.items()},
                "step": i,
                "windows": idx.tolist(),
                "weights": digest(p),
                "optimizer": digest(s),
                "loss": l.item(),
            }
            f = Path("step5.json")
            if args.resume and f.is_file():
                ref = json.loads(f.read_text())
                if proof != ref:
                    Path("mismatch.json").write_text(json.dumps(proof))
                    raise ValueError(
                        [
                            k
                            for k, v in proof["by_tensor"].items()
                            if ref["by_tensor"][k] != v
                        ]
                    )
                proof.pop("by_tensor")
                out(exact_replay=True, **proof)
            else:
                f.write_text(json.dumps(proof))
                proof.pop("by_tensor")
                out(reference=proof)
        if i == 4 or i % 64 == 0 or (i == args.until and (i != 5 or args.resume)):
            save(p, s, i)
        if i % 32 == 0 or i == args.until:
            evaluate(i)
