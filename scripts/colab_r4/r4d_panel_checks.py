import zipfile
from datetime import timezone
UTC = timezone.utc
from datetime import timezone
UTC = timezone.utc
"""Panel, validation, cache, and receipt checks for clean stage R4D driver."""

import hashlib
import json
import math
import os
from collections import Counter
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

