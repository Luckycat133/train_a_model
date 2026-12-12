"""Offline receipt, panel and retention contracts. No CUDA or cloud access."""

import copy
import hashlib
import tempfile
from pathlib import Path

from scripts.colab_r4 import run_clean_stage_r4d as m


def test_pilot_evidence_retention_and_selection():
    folder = "test-folder"
    plan = {"parent": {"updates": 7004}, "run_id": "test-run"}
    fp = "c" * 64
    server = {}

    def receipt(n):
        data = str(n).encode()
        r = {
            "file_id": str(n),
            "name": f"checkpoint_step_{n:06d}_attempt_{n:06d}.pt",
            "attempts": n,
            "updates": n,
            "tokens": n * 8192,
            "sha256": hashlib.sha256(data).hexdigest(),
            "md5": hashlib.md5(data).hexdigest(),
            "bytes": len(data),
            "complete": True,
            "folder_id": folder,
            "run_id": plan["run_id"],
            "fingerprint": fp,
        }
        props = {
            k: str(r[k])
            for k in (
                "attempts",
                "tokens",
                "fingerprint",
                "run_id",
                "sha256",
                "md5",
                "bytes",
            )
        }
        server[str(n)] = {
            "id": str(n),
            "name": r["name"],
            "size": str(len(data)),
            "md5Checksum": r["md5"],
            "sha256Checksum": r["sha256"],
            "appProperties": dict(props, step=str(n), complete="true"),
            "parents": [folder],
            "trashed": False,
        }
        return r

    rec = receipt(68)
    base = {
        "quality_guard_triggered": False,
        "parent": plan["parent"],
        "signals": [],
        "stop_reason": "pilot_boundary",
        "updates": 68,
        "updates_this_run": 64,
        "attempts": 68,
        "tokens": 68 * 8192,
        "validation_after": {"nll": 4.5, "tokens": 32768},
        "sampling": m.SAMPLING,
        "samples_after": [
            {
                "prompt": x,
                "continuation": "".join(chr(0x4E00 + j) for j in range(120)),
                "generated_tokens": 120,
                "ended_eos": False,
            }
            for x in m.PROMPTS
        ],
        "resume_from": "restore",
        "fingerprint": fp,
        "checkpoint_sha256": rec["sha256"],
        "last_cloud_receipt": rec,
    }

    def ok(x):
        return m.pilot_ok(x, fp, plan, folder, server.get)

    ok(base)

    def reject(f):
        try:
            f()
        except ValueError:
            return
        raise AssertionError("accepted invalid result")

    for change in [
        {"updates": 42, "stop_reason": "signal", "signals": [15]},
        {"updates": 67},
        {"fingerprint": "x"},
        {"samples_after": []},
        {"sampling": {}},
        {"resume_from": None},
        {"quality_guard_triggered": True},
        {"checkpoint_sha256": "incorrect"},
        {"validation_after": {"nll": float("nan"), "tokens": 32768}},
    ]:
        reject(lambda change=change: ok(dict(base, **change)))
    for change in [
        {"trashed": True},
        {"parents": ["wrong"]},
        {"sha256Checksum": "incorrect"},
        {"appProperties": {"complete": "false"}},
    ]:
        old = server["68"]
        server["68"] = dict(old, **change)
        reject(lambda: ok(base))
        server["68"] = old
    with tempfile.TemporaryDirectory() as td:
        out = Path(td).resolve() / "full"
        out.mkdir()
        hist = [receipt(n) for n in (168, 268, 368, 468)]
        for r in hist:
            (out / r["name"]).write_text(str(r["updates"]))
        first = out / hist[0]["name"]
        server["168"]["trashed"] = True
        reject(lambda: m.trim_cache(out, hist, server.get))
        assert first.exists()
        server["168"]["trashed"] = False
        first.write_text("XXX")
        reject(lambda: m.trim_cache(out, hist, server.get))
        first.write_text("168")
        m.trim_cache(out, hist, server.get)
        assert (
            not first.exists()
            and len(hist) == 3
            and all((out / r["name"]).exists() for r in hist)
        )

    def trial():
        x = copy.deepcopy(base)
        x["common_validation"] = {
            "receipt": x["last_cloud_receipt"],
            "context": 256,
            "attention": "causal",
            "splits": {
                k: {"nll": nll, "targets": n, "sha256": k}
                for k, n, nll in [("old", 727369, 3.89), ("new", 60847, 5.54)]
            },
        }
        return x

    x, y = trial(), trial()

    def choose(a, b):
        return m.choose({"shared": a, "isolated": b})["selected_arm"]

    assert choose(x, y) == "isolated"
    y["common_validation"]["splits"]["new"]["nll"] += 0.03
    assert choose(x, y) == "shared"
    y = trial()
    y["samples_after"][1].update(continuation="月", generated_tokens=1, ended_eos=True)
    assert choose(x, y) == "shared"
    y = trial()
    y["samples_after"][2]["continuation"] = "山水" * 60
    assert choose(x, y) == "shared" and choose(y, y) is None
    y = trial()
    for row in y["samples_after"]:
        row["continuation"] = "\n" * 120
    assert choose(x, y) == "shared" and choose(y, y) is None
    y = trial()
    y["samples_after"][0]["ended_eos"] = True
    reject(lambda: ok(y))
    y = trial()
    y["common_validation"]["splits"]["old"]["sha256"] = "other"
    reject(lambda: choose(x, y))
    y = trial()
    y["common_validation"]["splits"]["new"]["nll"] = float("nan")
    reject(lambda: choose(x, y))
    y = trial()
    y["common_validation"]["receipt"] = receipt(67)
    reject(lambda: choose(x, y))
    y = trial()
    y["tokens"] += 1
    reject(lambda: choose(x, y))
    y = trial()
    y["common_validation"]["attention"] = "other"
    reject(lambda: choose(x, y))


def test_different_runs_do_not_share_rates():
    import pytest

    last = {"fingerprint": "A", "tokens": 8, "updates": 1, "elapsed_seconds": 2}
    now = {"fingerprint": "A", "tokens": 24, "updates": 3, "elapsed_seconds": 4}
    assert m.interval_rate(last, now)["tokens_per_second"] == 8
    with pytest.raises(ValueError):
        m.interval_rate(last, dict(now, fingerprint="B"))


def test_untrusted_deployment_refused_before_device_access(tmp_path, monkeypatch):
    import sys

    import pytest

    path = tmp_path / "deployment.json"
    path.write_text("{}")
    out = tmp_path / "stage"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "driver",
            "--root",
            str(out),
            "--deployment",
            str(path),
            "--deployment-sha256",
            "wrong",
            "--parent-folder-id",
            "folder",
        ],
    )
    with pytest.raises(ValueError, match="untrusted"):
        m.main()
    assert not out.exists()
