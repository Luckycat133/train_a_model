"""Prepared Colab driver: actual CUDA proof, controlled pilot, then durable continuation.

No CPU fallback, paid allocation, quota evasion, timer creation or global config.
The existing daily controller owns dispatch. This driver owns one worker at a time.
"""

import argparse
import fcntl
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from collections import Counter
from datetime import UTC
from pathlib import Path


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def repetition(samples, n):
    total = excess = 0
    for row in samples:
        s = "".join(row["continuation"].split())
        grams = [s[i : i + n] for i in range(max(0, len(s) - n + 1))]
        total += len(grams)
        excess += len(grams) - len(set(grams))
    return {
        "positions": total,
        "excess": excess,
        "rate": excess / total if total else 0.0,
    }


def sample_health(rows):
    if [x["prompt"] for x in rows] != PROMPTS:
        raise ValueError("prompt panel mismatch")
    lengths = []
    early = []
    per_prompt = []
    for x in rows:
        raw = x["continuation"]
        n = len(raw)
        if (
            x.get("generated_tokens") != n
            or n > 120
            or x.get("ended_eos") is not (n < 120)
        ):
            raise ValueError("sample accounting mismatch")
        length = sum(c.isalnum() for c in raw)
        lengths.append(length)
        if length < 12:
            early.append(x["prompt"])
        per_prompt.append(repetition([x], 8)["rate"])
    rates = {str(n): repetition(rows, n) for n in [4, 8]}
    ok = (
        len(early) <= 1
        and sum(lengths) >= 160
        and max(per_prompt) <= 0.55
        and rates["8"]["rate"] <= 0.20
    )
    return {
        "lengths": lengths,
        "short": early,
        "rep8_each": per_prompt,
        "grams": rates,
        "healthy": ok,
    }


def check_common_validation(val, receipt):
    if (
        val["receipt"] != receipt
        or val["context"] != 256
        or val["attention"] != "causal"
        or val.get("batch") != 4
        or val.get("precision") != "fp16 autocast"
    ):
        raise ValueError("common validation identity mismatch")
    for key, count in (("old", 727369), ("new", 60847)):
        split = val["splits"][key]
        nll, ppl = split["nll"], split.get("ppl")
        if (
            split["targets"] != count
            or type(nll) not in (int, float)
            or type(ppl) not in (int, float)
            or not (math.isfinite(nll) and math.isfinite(ppl))
            or nll < 0
            or ppl < 1
            or not math.isclose(math.log(ppl), nll, rel_tol=1e-9, abs_tol=1e-12)
        ):
            raise ValueError("invalid common validation")


def choose(results, *, repetition_weight=0.0):
    if set(results) != {"shared", "isolated"}:
        raise ValueError("both matched pilot results required")
    health = {}
    splits = {}
    for arm, r in results.items():
        val = r["common_validation"]
        check_common_validation(val, r["last_cloud_receipt"])
        if r.get("quality_guard_triggered"):
            raise ValueError("pilot quality guard triggered")
        sp = splits[arm] = val["splits"]
        health[arm] = sample_health(r["samples_after"])
        for k, limit in [
            ("old", math.log(49.01814) + 0.10),
            ("new", math.log(254.73106) + 0.05),
        ]:
            if sp[k]["nll"] > limit:
                health[arm]["healthy"] = False
    if results["shared"]["tokens"] != results["isolated"]["tokens"] or any(
        splits["shared"][k]["sha256"] != splits["isolated"][k]["sha256"]
        for k in ("old", "new")
    ):
        raise ValueError("unmatched pilots")
    a, b = health["shared"], health["isolated"]
    comparable = (
        all(
            splits["isolated"][k]["nll"] <= splits["shared"][k]["nll"] + 0.02
            for k in ["old", "new"]
        )
        and sum(b["lengths"]) >= 0.8 * sum(a["lengths"])
        and len(b["short"]) <= len(a["short"])
        and all(y >= min(24, 0.5 * x) for x, y in zip(a["lengths"], b["lengths"]))
        and all(y <= x + 0.10 for x, y in zip(a["rep8_each"], b["rep8_each"]))
        and all(
            b["grams"][n]["rate"] <= a["grams"][n]["rate"] + 0.01 for n in ("4", "8")
        )
    )
    selected = (
        "isolated"
        if b["healthy"] and (comparable or not a["healthy"])
        else "shared"
        if a["healthy"]
        else None
    )
    return {
        "selected_arm": selected,
        "health": health,
        "common_validation": splits,
        "quality_passed": False,
        "unlikelihood_enabled": repetition_weight > 0,
        "repetition_weight": repetition_weight,
        "selection_scope": "Provisional only. Matched historical causal validation, fixed seed raw samples. No claim of semantic gain.",
    }


def extract(path, target):
    target = Path(target)
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if len(names) != len(set(names)):
            raise ValueError("duplicate ZIP members")
        for name in names:
            p = Path(name)
            if (
                p.is_absolute()
                or ".." in p.parts
                or not (target / p).resolve().is_relative_to(target.resolve())
                or ((z.getinfo(name).external_attr >> 16) & 0o170000) == 0o120000
            ):
                raise ValueError("unsafe ZIP member")
        z.extractall(target)


PROMPTS = [
    "天地玄黃，",
    "學而時習之，",
    "昔者莊周夢為胡蝶，",
    "山川異域，",
    "春江潮水連海平，",
]
SAMPLING = {
    "temperature": 0.8,
    "top_k": 40,
    "max_new_tokens": 120,
    "seed": "12345 + prompt index",
    "bos": False,
}


def pilot_ok(result, fp, plan, folder, read_meta):
    if (
        not isinstance(result, dict)
        or result.get("stop_reason") != "pilot_boundary"
        or result.get("updates") != 68
        or result.get("quality_guard_triggered") is not False
        or result.get("signals") != []
    ):
        raise ValueError(
            "pilot incomplete or interrupted: inspect saved point, never compare partial pilots"
        )
    if (
        result.get("fingerprint") != fp
        or result.get("parent") != plan["parent"]
        or result.get("sampling") != SAMPLING
        or not result.get("resume_from")
        or not 1 <= result["updates_this_run"] <= 64
    ):
        raise ValueError("pilot run, sampling or budget mismatch")
    sample_health(result["samples_after"])
    if not any(s["continuation"].strip() for s in result["samples_after"]):
        raise ValueError("invalid or empty pilot samples")
    if (
        not math.isfinite(result["validation_after"]["nll"])
        or result["validation_after"]["tokens"] <= 0
    ):
        raise ValueError("invalid validation")
    receipt = result["last_cloud_receipt"]
    if (
        receipt["run_id"] != plan["run_id"]
        or receipt["folder_id"] != folder
        or receipt["complete"] is not True
        or any(
            receipt[k] != result[k]
            for k in ["updates", "tokens", "fingerprint", "attempts"]
        )
        or receipt["sha256"] != result["checkpoint_sha256"]
    ):
        raise ValueError("pilot checkpoint mismatch")
    verify_remote(receipt, read_meta)


def verify_remote(r, read_meta):
    meta = read_meta(r["file_id"])
    if (
        r["complete"] is not True
        or not meta
        or meta.get("trashed", True)
        or meta["id"] != r["file_id"]
        or meta["parents"] != [r["folder_id"]]
        or meta["name"] != r["name"]
        or int(meta["size"]) != r["bytes"]
        or meta["md5Checksum"] != r["md5"]
        or meta.get("sha256Checksum") != r["sha256"]
    ):
        raise ValueError("Drive content or location mismatch")
    props = meta["appProperties"]
    if (
        props.get("complete") != "true"
        or props.get("step") != str(r["updates"])
        or any(
            props.get(k) != str(r[k])
            for k in [
                "run_id",
                "fingerprint",
                "attempts",
                "tokens",
                "bytes",
                "sha256",
                "md5",
            ]
        )
    ):
        raise ValueError("Drive checkpoint properties mismatch")


def check_same_cloud_point(receipt, expected):
    """No silent fallback or forward jump between discovery and worker launch."""
    keys = (
        "file_id",
        "folder_id",
        "name",
        "run_id",
        "fingerprint",
        "md5",
        "sha256",
        "bytes",
        "updates",
        "attempts",
        "tokens",
    )
    if (
        not isinstance(receipt, dict)
        or not isinstance(expected, dict)
        or receipt.get("complete") is not True
        or expected.get("complete") is not True
        or any(k not in expected or receipt.get(k) != expected[k] for k in keys)
    ):
        raise ValueError("actual Drive restore does not match the selected checkpoint")


def checked_restore_record(out, receipt, expected, read_meta):
    """Check a fresh restore before archiving its distinct receipt, never as a new step."""
    check_same_cloud_point(receipt, expected)
    if receipt.get("fresh_download_sha256_verified") is not True:
        raise ValueError("restore does not match a freshly verified download")
    local = Path(receipt.get("downloaded_path") or "")
    if (
        not isinstance(receipt.get("rejected"), list)
        or not local.is_absolute()
        or local.name != "checkpoint.pt"
        or not local.parent.name.startswith("restore-")
        or local != local.resolve()
        or local.parent.parent != Path(out).resolve()
        or not local.is_file()
        or local.stat().st_size != expected["bytes"]
    ):
        raise ValueError("missing restore file or rejection history for this worker")
    payload = (
        json.dumps(receipt, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode()
    path = Path(out) / ("restore-" + hashlib.sha256(payload).hexdigest() + ".json")
    if not path.is_file() or path.is_symlink() or path.read_bytes() != payload:
        raise ValueError("missing or inconsistent on-disk restore receipt")
    verify_remote(receipt, read_meta)
    return path


def check_resumed_baseline(metric, expected):
    if (
        metric.get("state") != "running"
        or metric.get("migration") is not False
        or any(
            metric.get(k) != expected[k]
            for k in ("updates", "tokens", "attempts", "fingerprint")
        )
    ):
        raise ValueError("first worker metric does not match selected checkpoint")


def check_worker_exit(result, last_metric, downloaded_path, baseline_seen):
    if (
        not baseline_seen
        or not downloaded_path
        or not result
        or result != last_metric
        or result.get("state") not in ("paused", "stage_complete")
        or not result.get("resume_from")
        or str(Path(result["resume_from"]).resolve()) != downloaded_path
    ):
        raise ValueError("missing or stale worker result after Drive restore")


def single_artifact(page, label, *, required=False):
    """Never treat an incomplete Drive search as absence or a unique match."""
    entries = page.get("files") if isinstance(page, dict) else None
    if (
        not isinstance(entries, list)
        or page.get("nextPageToken") is not None
        or page.get("incompleteSearch", False) is not False
        or len(entries) > 1
        or (required and not entries)
        or (entries and (not isinstance(entries[0], dict) or not entries[0].get("id")))
    ):
        raise RuntimeError("missing, ambiguous or incomplete Drive result for " + label)
    return entries[0] if entries else None


def trim_cache(out, history, read_meta):
    # Only canonical local continuation files created by this worker, never proof, parent or Drive.
    while len(history) > 3:
        r = history[0]
        expected = f"checkpoint_step_{r['updates']:06d}_attempt_{r['attempts']:06d}.pt"
        if (
            r["name"] != expected
            or out.resolve() != out
            or out.name != "full"
            or any(
                r[k] != history[-1][k] for k in ["run_id", "folder_id", "fingerprint"]
            )
            or r["updates"] >= history[-3]["updates"]
        ):
            raise ValueError("ambiguous cache entry")
        p = out / expected
        if not p.is_file() or p.is_symlink():
            raise ValueError("unsafe local cache file")
        before = p.stat()
        if before.st_size != r["bytes"] or sha(p) != r["sha256"]:
            raise ValueError("local cache content mismatch")
        verify_remote(r, read_meta)
        after = p.lstat()
        if any(
            getattr(after, k) != getattr(before, k)
            for k in ["st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns"]
        ):
            raise ValueError("local cache changed during verification")
        p.unlink()
        history.pop(0)
        print(
            "LOCAL_CACHE_RELEASED_AFTER_DRIVE_SHA_VERIFICATION",
            r["file_id"],
            r["updates"],
            flush=True,
        )


def full_validation(path, r, data, arm, d, runtime):
    import numpy as np
    import torch

    from src.model import SimpleTransformer

    if sha(path) != r["sha256"]:
        raise ValueError("validation checkpoint hash mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    cfg = state["config"]
    if (
        any(state[k] != r[k] for k in ["updates", "tokens", "attempts", "fingerprint"])
        or hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
        != r["fingerprint"]
        or cfg["runtime_policy"] != runtime
        or cfg["plan"]["run_id"] != r["run_id"]
        or cfg["source_revision"] != d["source_revision"]
    ):
        raise ValueError("validation checkpoint identity mismatch")
    model = SimpleTransformer(**cfg["model"])
    model.load_state_dict(state["model_state_dict"], strict=True)
    del state
    model = model.eval().to("cuda")
    result = {
        "receipt": r,
        "attention": "causal",
        "context": 256,
        "batch": 4,
        "precision": "fp16 autocast",
        "splits": {},
        "quality_passed": False,
    }
    with torch.inference_mode():
        for label, key, n in [
            ("old", arm + "/packed/validation.bin", 727369),
            ("new", arm + "/evaluation/stage1/packed/validation.bin", 60847),
        ]:
            if sha(data / key) != d["data_files"][key]:
                raise ValueError("validation stream changed")
            ids = np.memmap(data / key, mode="r", dtype="<u2")
            if len(ids) != n + 1:
                raise ValueError("validation length mismatch")
            total = count = 0
            for start in range(0, n, 1024):
                size = min(n - start, 1024)
                length = ((size + 255) // 256) * 256
                x = np.zeros(length, dtype=np.int64)
                y = np.full(length, -100, dtype=np.int64)
                x[:size] = ids[start : start + size]
                y[:size] = ids[start + 1 : start + size + 1]
                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(torch.from_numpy(x).view(-1, 256).to("cuda"))
                total += torch.nn.functional.cross_entropy(
                    logits.flatten(0, 1).float(),
                    torch.from_numpy(y).to("cuda"),
                    ignore_index=-100,
                    reduction="sum",
                ).item()
                count += size
            if count != n or not math.isfinite(total):
                raise ValueError("invalid validation result")
            result["splits"][label] = {
                "nll": total / count,
                "ppl": math.exp(total / count),
                "targets": count,
                "sha256": d["data_files"][key],
            }
    return result


def apply_fragment_patch(data, patch, d):
    # The caller extracts the verified base archive anew after interruption.
    if sha(patch) != d["fragment_patch"]["sha256"]:
        raise ValueError("patch checksum")
    for key, want in d["fragment_patch"]["base_inputs"].items():
        if sha(data / key) != want:
            raise ValueError("fragment base mismatch")
    extract(patch, data)
    rows = json.loads((data / "fragment-edits.json").read_text())
    ed = {x["i"]: x for x in rows}
    if len(ed) != len(rows):
        raise ValueError("duplicate fragment index")
    source = data / "shared/train.jsonl"
    tmp = source.with_suffix(".partial")
    with source.open("rb") as inp, tmp.open("wb") as dst:
        for i, line in enumerate(inp):
            if i in ed:
                x = ed.pop(i)
                if hashlib.sha256(line).hexdigest() != x["old_line_sha256"]:
                    raise ValueError("fragment input mismatch")
                line = (
                    json.dumps(x["replacement"], ensure_ascii=False, sort_keys=True)
                    + "\n"
                ).encode()
            dst.write(line)
    if ed or sha(tmp) != d["data_files"]["shared/train.jsonl"]:
        raise ValueError("incomplete fragment edits")
    os.replace(tmp, source)
    content = (data / "shared/packed/train.bin").read_bytes()
    spans = [s for x in rows for s in x["spans"]]
    cursor = 0
    buf = bytearray()
    for a, b in spans:
        if not cursor <= 2 * a < 2 * b <= len(content):
            raise ValueError("invalid fragment offset")
        buf.extend(memoryview(content)[cursor : 2 * a])
        cursor = 2 * b
    buf.extend(memoryview(content)[cursor:])
    for arm in ("shared", "isolated"):
        key = arm + "/packed/train.bin"
        if hashlib.sha256(buf).hexdigest() != d["data_files"][key]:
            raise ValueError("wrong patched training stream")
        (data / key).write_bytes(buf)


def utc_now():
    from datetime import datetime

    return datetime.now(UTC).isoformat()


def stream_lines(pipe):
    """Read stdout even while Drive or validation blocks the main thread."""
    from queue import SimpleQueue
    from threading import Thread

    q = SimpleQueue()

    def read_lines():
        try:
            for line in pipe:
                q.put(line)
        except Exception as exc:  # noqa: BLE001 - re-raised on the consumer thread
            q.put(exc)
        finally:
            q.put(None)

    t = Thread(target=read_lines, daemon=True, name="trainer-log-reader")
    t.start()
    while True:
        msg = q.get()
        if msg is None:
            t.join()
            return
        if isinstance(msg, Exception):
            raise msg
        yield msg


def quality_observation(metric, fp, *, historical=False, previous=None):
    if metric["fingerprint"] != fp:
        raise ValueError("metric fingerprint mismatch")
    rows = metric.get("samples", metric.get("samples_after"))
    if rows is None:
        return None
    if historical:
        rows = [
            dict(
                x,
                generated_tokens=len(x["continuation"]),
                ended_eos=len(x["continuation"]) < 120,
            )
            for x in rows
        ]
    health = sample_health(rows)
    enriched = []
    for x, n in zip(rows, health["lengths"]):
        text = x["continuation"]
        # Repeated clauses can slip through long n-gram metrics when punctuation varies.
        import re

        clauses = [
            v
            for raw in re.split(r"[，。！？、；：,.!?;:\n]+", text)
            if len(v := "".join(c for c in raw if c.isalnum())) >= 4
        ]
        enriched.append(
            dict(
                x,
                content_length=n,
                lf=text.count("\n"),
                rep4=repetition([x], 4)["rate"],
                rep8=repetition([x], 8)["rate"],
                repeated_clauses=[
                    (s, c) for s, c in Counter(clauses).most_common(5) if c > 1
                ],
            )
        )
    val = metric.get("validation", metric.get("validation_after"))
    if not val or not math.isfinite(val["nll"]):
        raise ValueError("invalid panel validation")
    flagged = [
        x["prompt"]
        for x in enriched
        if x["rep8"] >= 0.20 or any(c >= 4 for _, c in x["repeated_clauses"])
    ]
    consecutive = []
    if (
        previous
        and previous["fingerprint"] == fp
        and previous["updates"] + 500 == metric["updates"]
    ):
        consecutive = [x for x in flagged if x in previous["flagged_prompts"]]
    return {
        "flagged_prompts": flagged,
        "consecutive_prompts": consecutive,
        "updates": metric["updates"],
        "tokens": metric["tokens"],
        "fingerprint": fp,
        "validation": val,
        "sampling": SAMPLING,
        "health": health,
        "rows": enriched,
        "historical_length_inference": historical,
        "quality_passed": False,
        "review_required": not health["healthy"] or bool(flagged),
    }


def interval_rate(prev, metric):
    if prev is None:
        return None
    if prev["fingerprint"] != metric["fingerprint"]:
        raise ValueError("mixed training sessions")
    dt = metric["elapsed_seconds"] - prev["elapsed_seconds"]
    delta = metric["tokens"] - prev["tokens"]
    if dt <= 0 or delta <= 0:
        return None
    return {
        "start": prev["updates"],
        "end": metric["updates"],
        "tokens_per_second": delta / dt,
        "elapsed_seconds": dt,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deployment", type=Path, required=True)
    ap.add_argument(
        "--root", type=Path, default=Path("/content/classical-clean-r4b-20261212")
    )
    ap.add_argument("--parent-folder-id", required=True)
    ap.add_argument("--deployment-sha256", required=True)
    a = ap.parse_args()
    if not a.parent_folder_id or sha(a.deployment) != a.deployment_sha256:
        raise ValueError("Missing parent or untrusted deployment manifest")
    if not __debug__:
        raise RuntimeError("Do not disable runtime contract checks")
    d = json.loads(a.deployment.read_text())
    revision = d["source_revision"]
    if (
        not isinstance(revision, str)
        or len(revision) != 40
        or any(c not in "0123456789abcdef" for c in revision)
    ):
        raise ValueError("Expected pinned Git commit")
    root = a.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "driver.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # A new PID is not proof that a prior training process stopped.
    active = []
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            cmd = p.read_bytes()
        except OSError:
            continue
        if any(
            x in cmd
            for x in [b"continue_classical.py", b"verify_classical_stage_live.py"]
        ):
            active.append(
                {"pid": int(p.parent.name), "command": cmd.decode(errors="replace")}
            )
    if active:
        raise RuntimeError(
            "Inspect existing workers; duplicate dispatch refused: "
            + json.dumps(active)
        )
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Free GPU unavailable; no large-model CPU fallback")
    if str(torch.__version__) != "2.14.1+cu130":
        raise RuntimeError("Runtime changed; validate a new runtime identity first")
    repo = root / "source"
    if not repo.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--filter=blob:none",
                "--no-checkout",
                "https://github.com/Luckycat133/train_a_model.git",
                str(repo),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "sparse-checkout", "init", "--no-cone"], cwd=repo, check=True
        )
        subprocess.run(
            ["git", "sparse-checkout", "set", "--no-cone", "--stdin"],
            input="/src/\n/scripts/\n/tests/\n/requirements-corpus.txt\n/requirements-drive.txt\n/AGENTS.md\n/README.md\n/LICENSE\n",
            text=True,
            cwd=repo,
            check=True,
        )
        subprocess.run(
            ["git", "checkout", "--detach", d["source_revision"]], cwd=repo, check=True
        )
    if (
        subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip()
        != d["source_revision"]
    ):
        raise RuntimeError("source revision mismatch")
    for name, h in d["source_files"].items():
        if sha(repo / name) != h:
            raise RuntimeError("source hash mismatch: " + name)
    sys.path.insert(0, str(repo / "scripts"))
    sys.path.insert(0, str(repo))
    from classical_runtime_policy import configure_runtime_policy

    runtime = configure_runtime_policy("cuda")
    gpu_observed = {
        "observed_at": utc_now(),
        "device": torch.cuda.get_device_name(),
        "kind": "existing_or_new_runtime_observed",
        "allocation_time_known": False,
    }
    if runtime["device_capability"] != [7, 5]:
        raise RuntimeError(
            "Expected free T4; inspect actual device before changing plan"
        )
    import google.auth
    from drive_checkpointing import DriveCheckpointStore, build_drive_service
    from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload

    creds, _ = google.auth.default()
    api = build_drive_service(creds)
    prior = DriveCheckpointStore(
        api, a.parent_folder_id, d["parent"]["run_id"], root / "parent-discovery"
    ).latest_verified(d["parent"]["fingerprint"])
    if (
        prior is None
        or prior["updates"] != d["parent"]["updates"]
        or prior["sha256"] != d["parent"]["sha256"]
    ):
        raise RuntimeError(
            "Parent cloud state changed or is unresolved; reconcile latest weights and rebind plan before migration"
        )

    def download(file_id, path, h):
        path = Path(path)
        if path.exists():
            if sha(path) != h:
                raise RuntimeError("existing download differs: " + str(path))
            return path
        tmp = path.with_suffix(path.suffix + ".partial")
        with tmp.open("wb") as stream:
            dl = MediaIoBaseDownload(
                stream, api.files().get_media(fileId=file_id), chunksize=64 << 20
            )
            done = False
            while not done:
                _, done = dl.next_chunk(num_retries=3)
        if sha(tmp) != h:
            raise RuntimeError("download hash mismatch")
        os.replace(tmp, path)
        return path

    def publish(path, name):
        path = Path(path)
        payload = path.read_bytes()
        snapshot = root / (
            "upload-" + hashlib.sha256(name.encode()).hexdigest() + ".snapshot"
        )
        snapshot.write_bytes(payload)
        md5 = hashlib.md5(payload).hexdigest()
        size = len(payload)
        q = (
            "'"
            + d["folder_id"]
            + "' in parents and trashed=false and name='"
            + name.replace("'", "\\'")
            + "'"
        )
        found = (
            api.files()
            .list(q=q, fields="files(id),nextPageToken,incompleteSearch", pageSize=100)
            .execute(num_retries=3)
        )
        existing = single_artifact(found, name)
        media = MediaFileUpload(str(snapshot), resumable=True, chunksize=8 << 20)
        if existing:
            req = api.files().update(
                fileId=existing["id"],
                media_body=media,
                fields="id,size,md5Checksum",
            )
        else:
            req = api.files().create(
                body={"name": name, "parents": [d["folder_id"]]},
                media_body=media,
                fields="id,size,md5Checksum",
            )
        result = None
        while result is None:
            _, result = req.next_chunk(num_retries=3)
        meta = (
            api.files()
            .get(fileId=result["id"], fields="id,size,md5Checksum,parents")
            .execute(num_retries=3)
        )
        if (
            int(meta["size"]) != size
            or meta["md5Checksum"] != md5
            or meta["parents"] != [d["folder_id"]]
        ):
            raise RuntimeError("driver artifact upload verification failed")
        snapshot.unlink()
        return {
            "file_id": meta["id"],
            "bytes": size,
            "sha256": hashlib.sha256(payload).hexdigest(),
            "md5": md5,
            "server_size_md5_parent_verified": True,
        }

    def read_meta(file_id):
        return (
            api.files()
            .get(
                fileId=file_id,
                fields="id,name,parents,size,md5Checksum,sha256Checksum,appProperties,trashed",
            )
            .execute(num_retries=3)
        )

    if shutil.disk_usage(root).free < 8 * 2**30:
        raise RuntimeError(
            "Insufficient temporary space for staging; preserve cloud points"
        )
    parts = [
        download(x["drive_id"], root / x["file"], x["sha256"])
        for x in d["data_archive"]["parts"]
    ]
    archive = root / "training-data.zip"
    if not archive.exists():
        tmp = archive.with_suffix(".assembling")
        with tmp.open("wb") as dst:
            for p in parts:
                with p.open("rb") as src:
                    shutil.copyfileobj(src, dst)
        if sha(tmp) != d["data_archive"]["sha256"]:
            raise RuntimeError("assembled data hash mismatch")
        os.replace(tmp, archive)
    if sha(archive) != d["data_archive"]["sha256"]:
        raise RuntimeError("data archive mismatch")
    data = root / "data"
    restored = data / "archive-restored.json"
    was_restored = restored.exists()
    if was_restored:
        if (
            json.loads(restored.read_text()).get("patch_sha256")
            != d["fragment_patch"]["sha256"]
            or json.loads(restored.read_text())["archive_sha256"]
            != d["data_archive"]["sha256"]
        ):
            raise RuntimeError("existing data belongs to another deployment")
    else:
        patch = d["fragment_patch"]
        local_patch = download(patch["drive_id"], root / patch["file"], patch["sha256"])
        extract(archive, data)
        apply_fragment_patch(data, local_patch, d)
    for name, h in d["data_files"].items():
        # GPU gate evidence is deliberately added only by actual CUDA proof; runner
        # validates every evidence file/hash and its stage fingerprint on full runs.
        if was_restored and name.endswith("/training_approval.json"):
            continue
        if sha(data / name) != h:
            raise RuntimeError("packed/control artifact mismatch: " + name)
    if not was_restored:
        write(
            restored,
            {
                "patch_sha256": d["fragment_patch"]["sha256"],
                "archive_sha256": d["data_archive"]["sha256"],
            },
        )
    parent = download(
        d["parent"]["drive_file_id"], root / "parent7004.pt", d["parent"]["sha256"]
    )
    import continue_classical as runner

    state = {
        "gpu_observed": gpu_observed,
        "driver_sha256": sha(__file__),
        "state": "prepared",
        "pid": os.getpid(),
        "source_revision": d["source_revision"],
        "deployment_sha256": sha(a.deployment),
        "runtime": runtime,
        "quality_passed": False,
        "arms": {},
    }
    status = root / "driver-status.json"

    def report():
        state["reported_at"] = utc_now()
        write(status, state)
        publish(status, "driver-status.json")

    report()

    def run_worker(name, command):
        minimum = (
            15
            if name.endswith("-proof")
            else 10
            if name.endswith("-continuation")
            else 6
        )
        if shutil.disk_usage(root).free < minimum * 2**30:
            raise RuntimeError("insufficient local space for " + name)
        history = []
        previous_step = start_step if name.endswith("-continuation") else 0
        expected = None
        if not name.endswith("-proof") and hasattr(runner, "resume_pin"):
            expected = state["arms"][name.split("-")[0]]["cloud_checkpoint"]
            command = [*command, "--expected-cloud-point", runner.resume_pin(expected)]
        path = root / (name + ".log")
        out = command[command.index("--out") + 1]
        with path.open("a", buffering=1) as log:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
            lines = stream_lines(process.stdout)
            prev = None
            prev_panel = None
            downloaded_path = last_metric = None
            baseline_seen = False
            try:
                state.pop("worker_exit", None)
                state.pop("last_rate", None)
                state.pop("worker_restore", None)
                state.update(
                    state="running",
                    worker_pid=process.pid,
                    worker_command=command,
                    worker_name=name,
                )
                report()
                for line in lines:
                    log.write(line)
                    print(line, end="", flush=True)
                    if line.startswith(
                        "DRIVE_CHECKPOINT_RESTORED "
                    ) and not name.endswith("-proof"):
                        if expected is None or "worker_restore" in state:
                            raise ValueError(
                                "unexpected or duplicate Drive restore event"
                            )
                        restored = json.loads(line.split(" ", 1)[1])
                        path_restore = checked_restore_record(
                            out, restored, expected, read_meta
                        )
                        downloaded_path = restored["downloaded_path"]
                        archive = publish(path_restore, name + "-" + path_restore.name)
                        state["worker_restore"] = {
                            "updates": restored["updates"],
                            "source_file_id": restored["file_id"],
                            "source_sha256": restored["sha256"],
                            "receipt": archive,
                            "rejected_count": len(restored.get("rejected", [])),
                        }
                        report()
                    if line.startswith("METRIC ") and not name.endswith("-proof"):
                        if expected is not None and "worker_restore" not in state:
                            raise ValueError(
                                "missing Drive restore receipt before first metric"
                            )
                        last_metric = metric = json.loads(line.split(" ", 1)[1])
                        if expected is not None and not baseline_seen:
                            check_resumed_baseline(metric, expected)
                            baseline_seen = True
                            state["worker_restore"]["baseline_verified"] = True
                            report()
                        current = name.split("-")[0]
                        arm_state = state["arms"][current]
                        panel = quality_observation(
                            metric, arm_state["fingerprint"], previous=prev_panel
                        )
                        if "train_nll" in metric:
                            rate = interval_rate(prev, metric)
                            prev = metric
                            if rate:
                                state["last_rate"] = dict(
                                    rate,
                                    worker=name,
                                    peak_allocated_gib=metric.get("peak_allocated_gib"),
                                )
                        if panel:
                            prev_panel = panel
                            panel.update(
                                observed_at=utc_now(),
                                worker=name,
                                last_rate=state.get("last_rate"),
                                last_reported_cloud_step=arm_state["cloud_checkpoint"][
                                    "updates"
                                ],
                            )
                            path_panel = root / (
                                name + "-samples-" + str(metric["updates"]) + ".json"
                            )
                            write(path_panel, panel)
                            arm_state["last_panel"] = dict(
                                publish(path_panel, path_panel.name),
                                updates=metric["updates"],
                                health=panel["health"],
                                flagged_prompts=panel["flagged_prompts"],
                                consecutive_prompts=panel["consecutive_prompts"],
                                review_required=panel["review_required"],
                            )
                            report()
                    if line.startswith("DRIVE_CHECKPOINT_VERIFIED "):
                        if expected is not None and not baseline_seen:
                            raise ValueError("cloud commit before verified restore baseline")
                        r = json.loads(line.split(" ", 1)[1])
                        current = name.split("-")[0]
                        if (
                            r["fingerprint"] != state["arms"][current]["fingerprint"]
                            or r["folder_id"] != d["arm_folders"][current]
                            or r["run_id"] != state["arms"][current]["run_id"]
                            or not r["complete"]
                        ):
                            raise ValueError("unexpected checkpoint identity")
                        state["checkpoint_observed_at"] = utc_now()
                        state["last_cloud_checkpoint"] = r
                        state["arms"][current]["cloud_checkpoint"] = r
                        report()
                        if name.endswith("-continuation"):
                            history.append(r)
                            trim_cache(Path(out), history, read_meta)
                            if (
                                r["updates"] // 1000 > previous_step // 1000
                                or r["updates"] == planned
                            ):
                                point = (
                                    Path(out)
                                    / f"checkpoint_step_{r['updates']:06d}_attempt_{r['attempts']:06d}.pt"
                                )
                                # checkpoint_guard announces before the trainer renames the temporary file.
                                deadline = time.monotonic() + 30
                                while (
                                    not point.exists()
                                    and process.poll() is None
                                    and time.monotonic() < deadline
                                ):
                                    time.sleep(0.2)
                                if (
                                    not point.is_file()
                                    or point.is_symlink()
                                    or point.name != r["name"]
                                ):
                                    raise ValueError(
                                        "missing committed validation point"
                                    )
                                verify_remote(r, read_meta)
                                if torch.cuda.mem_get_info()[0] >= 3 * 2**30:
                                    try:
                                        val = full_validation(
                                            point, r, data, current, d, runtime
                                        )
                                        vp = root / (
                                            current
                                            + "-validation-"
                                            + str(r["updates"])
                                            + ".json"
                                        )
                                        write(vp, val)
                                        state["last_validation"] = publish(vp, vp.name)
                                        state["last_validation"]["splits"] = val[
                                            "splits"
                                        ]
                                        state["last_validation"]["updates"] = r[
                                            "updates"
                                        ]
                                        if (
                                            val["splits"]["old"]["nll"]
                                            > math.log(49.01814) + 0.1
                                            or val["splits"]["new"]["nll"]
                                            > math.log(254.73106) + 0.05
                                        ):
                                            state["validation_guard_stop"] = r[
                                                "updates"
                                            ]
                                            if process.poll() is None:
                                                process.terminate()
                                    except torch.cuda.OutOfMemoryError:
                                        state["validation_deferred_for_memory"] = r[
                                            "updates"
                                        ]
                                    finally:
                                        torch.cuda.empty_cache()
                                else:
                                    state["validation_deferred_for_memory"] = r[
                                        "updates"
                                    ]
                                report()
                            previous_step = r["updates"]
                        # Small current logs are supplementary; model persistence belongs to the synchronous store barrier.
                        for p in [
                            Path(out) / "status.json",
                            Path(out) / "metrics.jsonl",
                        ]:
                            if p.is_file():
                                publish(p, name + "-" + p.name)
            except BaseException:
                # An observer failure must not leave an untracked training worker running.
                # Only children of this exact Popen are eligible; request the trainer's
                # graceful checkpoint path and drain stdout while it saves and exits.
                children = (
                    Path("/proc")
                    / str(process.pid)
                    / "task"
                    / str(process.pid)
                    / "children"
                )
                if children.exists():
                    for pid in children.read_text().split():
                        cmd = Path("/proc") / pid / "cmdline"
                        if (
                            cmd.exists()
                            and b"continue_classical.py" in cmd.read_bytes()
                            and str(root).encode() in cmd.read_bytes()
                        ):
                            try:
                                os.kill(int(pid), signal.SIGTERM)
                            except ProcessLookupError:
                                pass
                if process.poll() is None:
                    process.terminate()
                for line in lines:
                    log.write(line)
                process.wait()
                raise
            code = process.wait()
            state["worker_ended_at"] = utc_now()
            state.update(
                worker_exit=code, state="worker_failed" if code else "worker_finished"
            )
            publish(path, name + ".log")
            report()
            if code:
                raise RuntimeError("worker failed, inspect " + str(path))
            if not name.endswith("-proof"):
                for last in ("status.json", "metrics.jsonl"):
                    candidate = Path(out) / last
                    if candidate.is_file():
                        publish(candidate, name + "-" + last)
        result = (
            json.loads((Path(out) / "result.json").read_text())
            if (Path(out) / "result.json").exists()
            else None
        )
        if expected is not None:
            check_worker_exit(result, last_metric, downloaded_path, baseline_seen)
        return result

    results = {}
    budgets = {}
    plans = {}
    weights = {}
    for arm in ["shared", "isolated"]:
        packed = data / arm / "packed"
        planpath = data / arm / "stage-plan.json"
        plan = json.loads(planpath.read_text())
        out = root / arm
        if (
            plan.get("isolate_documents") is not (arm == "isolated")
            or plan["parent"] != d["parent"]
        ):
            raise ValueError("arm binding mismatch")
        plans[arm] = {
            k: v for k, v in plan.items() if k not in {"run_id", "isolate_documents"}
        }
        if plans["shared"] != plans[arm]:
            raise ValueError("arm plan mismatch")
        out.mkdir(parents=True, exist_ok=True)
        base = [
            sys.executable,
            str(repo / "scripts/continue_classical.py"),
            "--packed",
            str(packed),
            "--plan",
            str(planpath),
            "--parent-checkpoint",
            str(parent),
            "--device",
            "cuda",
            "--save-every",
            "100",
            "--save-seconds",
            "180",
            "--eval-every",
            "500",
            "--eval-batches",
            "8",
            "--generation-tokens",
            "120",
            "--out",
            str(out / "full"),
        ]
        probe = runner.parser().parse_args(base[2:] + ["--pilot-updates", "1"])
        _, config, fp, *_ = runner.prepare(probe)
        weights[arm] = float(config.get("repetition_weight", 0.0))
        store = DriveCheckpointStore(
            api, d["arm_folders"][arm], plan["run_id"], out / "discovery"
        )
        budgets[arm] = config["planned_updates"]
        proofpath = packed / "gpu_resume.json"
        if not proofpath.exists():
            q = (
                "'"
                + d["folder_id"]
                + "' in parents and trashed=false and name='"
                + arm
                + "-gpu-proof.json'"
            )
            cloud = (
                api.files()
                .list(
                    q=q,
                    fields="files(id,sha256Checksum),nextPageToken,incompleteSearch",
                    pageSize=100,
                )
                .execute(num_retries=3)
            )
            f = single_artifact(cloud, arm + " GPU proof")
            if f:
                proof = download(
                    f["id"], out / "cloud-gpu-proof.json", f["sha256Checksum"]
                )
                reportvalue = json.loads(proof.read_text())
                if (
                    reportvalue["fingerprint"] != fp
                    or reportvalue["data_identity"] != plan["data_identity"]
                    or not reportvalue["complete_state_exactly_equal"]
                ):
                    raise RuntimeError("GPU proof belongs to different stage")
                approval = json.loads((packed / "training_approval.json").read_text())
                for gate in ["gpu_resume", "gpu_pilot"]:
                    p = packed / (gate + ".json")
                    write(p, reportvalue)
                    approval["gates"][gate] = True
                    approval["evidence"][gate] = {"file": p.name, "sha256": sha(p)}
                write(packed / "training_approval.json", approval)
            else:
                if store.latest_verified(fp) is not None:
                    raise RuntimeError(
                        "partial existing proof; reconcile its cloud points, do not dispatch a duplicate"
                    )
                command = [
                    sys.executable,
                    str(repo / "scripts/verify_classical_stage_live.py"),
                    "--repo",
                    str(repo),
                    "--packed",
                    str(packed),
                    "--plan",
                    str(planpath),
                    "--parent-checkpoint",
                    str(parent),
                    "--out",
                    str(out / "proof"),
                    "--folder-id",
                    d["arm_folders"][arm],
                ]
                run_worker(arm + "-proof", command)
                publish(out / "proof/proof.json", arm + "-gpu-proof.json")
        for gate in ["gpu_resume", "gpu_pilot", "cpu_resume"]:
            runner.checked_evidence(
                packed,
                json.loads((packed / "training_approval.json").read_text()),
                gate,
                fingerprint=fp,
                config=config,
            )
        latest = store.latest_verified(fp)
        if latest is None:
            raise RuntimeError("GPU gate has no complete checkpoint")
        state["arms"][arm] = {
            "run_id": plan["run_id"],
            "fingerprint": fp,
            "folder_id": d["arm_folders"][arm],
            "cloud_checkpoint": latest,
        }
        report()
        if latest["updates"] < 68:
            command = base.copy()
            ix = command.index("--parent-checkpoint")
            del command[ix : ix + 2]
            command = command + [
                "--pilot-updates",
                str(68 - latest["updates"]),
                "--folder-id",
                d["arm_folders"][arm],
                "--journal-dir",
                str(out / "upload-journal"),
            ]
            results[arm] = run_worker(arm + "-pilot", command)
            pilot_ok(results[arm], fp, plan, d["arm_folders"][arm], read_meta)
            if results[arm]["updates_this_run"] != 68 - latest["updates"]:
                raise ValueError("unexpected pilot progress")
            write(out / "pilot-result.json", results[arm])
            publish(out / "pilot-result.json", arm + "-pilot-result.json")
        else:
            q = (
                "'"
                + d["folder_id"]
                + "' in parents and trashed=false and name='"
                + arm
                + "-pilot-result.json'"
            )
            f = single_artifact(
                api.files()
                .list(
                    q=q,
                    fields="files(id,sha256Checksum),nextPageToken,incompleteSearch",
                    pageSize=100,
                )
                .execute(num_retries=3),
                arm + " pilot result",
                required=True,
            )
            results[arm] = json.loads(
                download(
                    f["id"], out / "pilot-result.json", f["sha256Checksum"]
                ).read_text()
            )
            pilot_ok(results[arm], fp, plan, d["arm_folders"][arm], read_meta)
        # Compare the two pilots only under the same full historical evaluation protocol.
        receipt = results[arm]["last_cloud_receipt"]
        # Only our own completed pilot may have advanced this arm since discovery.
        selected = receipt if latest["updates"] < 68 else latest
        refreshed = store.latest_verified(fp)
        check_same_cloud_point(refreshed, selected)
        if selected["updates"] == 68:
            check_same_cloud_point(selected, receipt)
        state["arms"][arm]["cloud_checkpoint"] = refreshed
        name = arm + "-pilot-common-validation.json"
        q = (
            "'"
            + d["folder_id"]
            + "' in parents and trashed=false and name='"
            + name
            + "'"
        )
        existing = (
            api.files()
            .list(
                q=q,
                fields="files(id,sha256Checksum),nextPageToken,incompleteSearch",
                pageSize=100,
            )
            .execute(num_retries=3)
        )
        f = single_artifact(existing, name)
        if f:
            val = json.loads(
                download(f["id"], out / name, f["sha256Checksum"]).read_text()
            )
        else:
            point = out / "full" / receipt["name"]
            if Path(receipt["name"]).name != receipt["name"]:
                raise ValueError("unsafe point name")
            if not point.is_file():
                point = download(
                    receipt["file_id"], out / "pilot-step68.pt", receipt["sha256"]
                )
            val = full_validation(point, receipt, data, arm, d, runtime)
            torch.cuda.empty_cache()
            check_common_validation(val, receipt)
            write(out / name, val)
            publish(out / name, name)
        check_common_validation(val, receipt)
        for k, key in [
            ("old", "/packed/validation.bin"),
            ("new", "/evaluation/stage1/packed/validation.bin"),
        ]:
            if val["splits"][k]["sha256"] != d["data_files"][arm + key]:
                raise ValueError("validation data mismatch")
        results[arm]["common_validation"] = val
        state["arms"][arm]["common_validation"] = val["splits"]
        report()
    if results["shared"]["tokens"] != results["isolated"]["tokens"]:
        raise ValueError("unequal pilot targets")
    if weights["shared"] != weights["isolated"]:
        raise ValueError("unmatched repetition weights")
    decision = choose(results, repetition_weight=weights["shared"])
    write(root / "pilot-selection.json", decision)
    publish(root / "pilot-selection.json", "pilot-selection.json")
    state["selection"] = decision
    report()
    arm = decision["selected_arm"]
    if arm is None:
        state.update(state="both_pilots_failed_quality_guards")
        report()
        return
    if any(
        k != arm and v["cloud_checkpoint"]["updates"] > 68
        for k, v in state["arms"].items()
    ):
        raise RuntimeError("selected arm conflicts with prior continuation")
    out = root / arm
    packed = data / arm / "packed"
    planned = budgets[arm]
    start_step = state["arms"][arm]["cloud_checkpoint"]["updates"]
    if start_step >= planned:
        state.update(
            state="completed_budget_reconcile_final_artifacts", quality_passed=False
        )
        report()
        return
    if start_step < 68:
        raise RuntimeError("selected cloud checkpoint regressed")
    command = [
        sys.executable,
        str(repo / "scripts/continue_classical.py"),
        "--packed",
        str(packed),
        "--plan",
        str(data / arm / "stage-plan.json"),
        "--device",
        "cuda",
        "--save-every",
        "100",
        "--save-seconds",
        "180",
        "--eval-every",
        "500",
        "--eval-batches",
        "8",
        "--generation-tokens",
        "120",
        "--out",
        str(out / "full"),
        "--full-stage",
        "--folder-id",
        d["arm_folders"][arm],
        "--journal-dir",
        str(out / "upload-journal"),
    ]
    result = run_worker(arm + "-continuation", command)
    if (
        not result
        or result["fingerprint"] != state["arms"][arm]["fingerprint"]
        or not result["resume_from"]
    ):
        raise RuntimeError("missing or mismatched continuation result")
    state.update(
        state="stage_complete" if result["stage_complete"] else "paused",
        result=result,
        quality_passed=False,
    )
    report()
    for p in [out / "full/result.json", out / "full/inference_fp16.pt"]:
        if p.exists():
            publish(p, arm + "-" + p.name)
    print("CLEAN_STAGE_RESULT", json.dumps(state, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
