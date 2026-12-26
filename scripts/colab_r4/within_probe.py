"""Evaluate paired prefixes without training. Save a new report in the deployment folder."""

import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch


def sha(f):
    with f.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def read(f):
    return json.loads(f.read_text())


def sample(ids, keep):
    rng = random.Random(34369)
    pairs = []
    for d in np.split(ids, np.where(ids == 3)[0] + 1):
        letters = [int(i) for i in d if i in keep]
        if len(letters) < 144:
            continue
        j = rng.randrange(len(letters) - 143)
        a = letters[j : j + 64]
        b = letters[j + 80 : j + 144]
        if a[:48] == b[:48] or a[48:] == b[48:]:
            continue
        pairs.append([a, b, b[:48] + a[48:], a[:48] + b[48:]])
    rng.shuffle(pairs)
    return np.array(pairs[:128], dtype=np.int64)


def inputs(data):
    tokenizer = data / "packed/tokenizer.json"
    assert (
        sha(tokenizer)
        == "88afea156778b5314fd90aae306eb5c49357c5748e2ffd05622534489eec2cd6"
    )
    keep = {
        i
        for c, i in read(tokenizer)["vocab"].items()
        if len(c) == 1 and "\u3400" <= c <= "\u9fff"
    }
    ret = {}
    for split, f, h in [
        (
            "old",
            "packed/validation.bin",
            "0f35c0a238b754bf2468e7cdb1a84050efa9c884fa5408af912b08da1cbe6ae9",
        ),
        (
            "new",
            "evaluation/stage1/packed/validation.bin",
            "fd65675dd6cb8b5dd273ba5b2944dd1abfed43f0a42dad7b413c2e147d3ce2bb",
        ),
    ]:
        assert sha(data / f) == h
        ids = np.fromfile(data / f, dtype="<u2")
        pairs = sample(ids, keep)
        assert (
            len(pairs) > 50
            and np.all(pairs[:, 0, 48:] == pairs[:, 2, 48:])
            and np.all(pairs[:, 1, 48:] == pairs[:, 3, 48:])
        )
        # Same RNG and starts as the shared pilot. Random windows may overlap.
        starts = np.random.default_rng(8675309).integers(0, len(ids) - 512, size=64)
        windows = np.array([ids[s : s + 513] for s in starts], dtype=np.int64)
        ret[split] = (windows, pairs)
    return ret


@torch.inference_mode()
def evaluate(model, dataset, device):
    def loss(x, y):
        batch = max(1, 1024 // x.shape[1])
        out = []
        for i in range(0, len(x), batch):
            a, b = [torch.as_tensor(t[i : i + batch], device=device) for t in (x, y)]
            with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
                z = model(a)
            out.append(
                torch.nn.functional.cross_entropy(
                    z.float().transpose(1, 2), b, reduction="none"
                )
                .cpu()
                .numpy()
            )
            del z
        return np.concatenate(out)

    stats = {}
    for k, (w, pairs) in dataset.items():
        r = {}
        merged = pairs.reshape(-1, 64)
        # Predictions 47..62 cover exactly the 16 original suffix characters.
        token_loss = loss(merged[:, :-1], merged[:, 1:])[:, 47:]
        tail = token_loss[:, 4:].mean(1).reshape(-1, 4)
        delayed = tail[:, 2:].mean(1) - tail[:, :2].mean(1)
        r.update(
            after_four_wins=int((delayed > 0).sum()),
            after_four_gain=float(delayed.mean()),
            after_four=delayed.tolist(),
        )
        scores = token_loss.mean(axis=1).reshape(-1, 4)
        delta = scores[:, 2:].mean(1) - scores[:, :2].mean(1)
        r.update(
            pair_count=len(delta),
            wins=int((delta > 0).sum()),
            ties=int((delta == 0).sum()),
            gain_nats=float(delta.mean()),
            per_pair=delta.tolist(),
            pairs_sha256=hashlib.sha256(pairs.tobytes()).hexdigest(),
            windows_sha256=hashlib.sha256(w.tobytes()).hexdigest(),
        )
        stats[k] = r
    return stats


def run(root, arm):
    import fcntl

    lock = (root / "paired-probe.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert arm in ("parent", "shared", "isolated")
    repo = root / "source"
    sys.path[:0] = [str(repo), str(repo / "scripts")]
    if not __debug__ or sha(root / "deployment.json") != os.environ.get(
        "R4_DEPLOYMENT_SHA256"
    ):
        raise ValueError("Deployment or interpreter mismatch")
    deploy = read(root / "deployment.json")
    assert all(sha(repo / k) == h for k, h in deploy["source_files"].items())
    from classical_runtime_policy import configure_runtime_policy

    configure_runtime_policy("cuda")
    from src.model import SimpleTransformer

    if arm == "parent":
        path = root / "parent7004.pt"
        r = deploy["parent"]
    else:
        r = read(root / arm / "pilot-result.json")["last_cloud_receipt"]
        assert (
            r["complete"]
            and r["updates"] == 68
            and r["folder_id"] == deploy["arm_folders"][arm]
            and r["name"] == Path(r["name"]).name
        )
        path = root / arm / "full" / r["name"]
        if not path.is_file():
            path = root / arm / "pilot-step68.pt"
    assert sha(path) == r["sha256"]
    data = inputs(root / "data/shared")
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    assert all(r[k] == state[k] for k in ("fingerprint", "updates", "tokens"))
    if torch.cuda.mem_get_info()[0] < 4 * 2**30:
        raise RuntimeError("insufficient free VRAM")
    model = SimpleTransformer(**state["config"]["model"])
    model.load_state_dict(state["model_state_dict"], strict=True)
    del state
    result = {
        "arm": arm,
        "updates": r["updates"],
        "checkpoint": r["sha256"],
        "code": sha(Path(__file__)),
        "device": torch.cuda.get_device_name(),
        "sampling": "causal, same document prefix swap 80 chars apart, no decoding, no optimizer",
        "splits": evaluate(model.eval().cuda(), data, "cuda"),
    }
    import google.auth
    from drive_checkpointing import build_drive_service
    from googleapiclient.http import MediaFileUpload

    api = build_drive_service(google.auth.default()[0])
    name = "within-" + arm + "-" + result["code"][:10] + ".json"
    file = root / name
    file.write_text(json.dumps(result, allow_nan=False))
    folder = deploy["folder_id"]
    assert (
        not api.files()
        .list(
            q=f"'{folder}' in parents and trashed=false and name='{name}'",
            fields="files(id)",
        )
        .execute(num_retries=3)["files"]
    )
    rec = (
        api.files()
        .create(
            body={"name": name, "parents": [folder]},
            media_body=MediaFileUpload(str(file), mimetype="application/json"),
            fields="id,parents,sha256Checksum",
        )
        .execute(num_retries=3)
    )
    assert rec["parents"] == [folder] and rec["sha256Checksum"] == sha(file)
    print("PROBE_VERIFIED", arm, rec["id"], flush=True)


if __name__ == "__main__":
    run(Path("/content/classical-clean-r4b-20261212"), sys.argv[1])
