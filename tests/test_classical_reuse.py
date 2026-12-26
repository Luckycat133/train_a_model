"""Pure checks for whole-row reuse, independent of model and dataset packages."""

import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.audit_classical_reuse import audit

ROOT = Path(__file__).resolve().parents[1]
WORD = "".join(chr(0x4E00 + i) for i in range(35))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def row(i, text):
    return {
        "split": "train",
        "doc_id": f"r{i}",
        "text": text,
        "clean_sha256": digest(text.encode()),
    }


def write(tmp_path, texts):
    path = tmp_path / "train.jsonl"
    raw = "".join(
        json.dumps(row(i, t), ensure_ascii=False) + "\n" for i, t in enumerate(texts)
    )
    path.write_bytes(raw.encode())
    return path, digest(path.read_bytes())


def test_normalization_and_coordinates(tmp_path):
    word = "〇甲乙丙丁戊己庚辛壬癸𠀀"
    # Non-Han hexagram symbols must not shift the host offsets.
    host = "昨日，䷀\U0002f000" + " ！ ".join(word) + "。"
    p, h = write(tmp_path, [host, word, word[:-1], "昨日", "，！？"])
    result = audit(p, h)
    assert result["normalized_han"] == 14 + 12 + 11 + 2
    assert result["below_minimum"] == 3
    assert result["examples"] == [
        {
            "line": 2,
            "host_line": 1,
            "start": 2,
            "end": 14,
            "match": "contained",
            "changed_offset": None,
        }
    ]
    assert result["flagged_rows"] == result["contained"] == 1
    assert result["one_substitution_eligible"] == 0
    assert digest(p.read_bytes()) == h
    p, h = write(tmp_path, ["空", "，。", "山"])
    assert audit(p, h)["flagged_rows"] == 0


def test_symmetric_candidates_multiplicity_and_exact_precedence(tmp_path):
    w = WORD[:24]
    p, h = write(tmp_path, [w, "天" + w[1:] + "玄黃", "地" + w, w, w])
    a = audit(p, h, sample_limit=8)
    # Three equal rows occur in a longer passage, after an earlier inexact match.
    assert [x["line"] for x in a["examples"]] == [1, 4, 5]
    assert all(x["host_line"] == 3 and x["start"] == 1 for x in a["examples"])
    assert a["flagged_rows"] == a["contained"] == 3
    assert audit(p, h, sample_limit=0)["examples"] == []
    p, h = write(tmp_path, [w, w, w])
    a = audit(p, h)
    assert [(r["line"], r["host_line"]) for r in a["examples"]] == [(2, 1), (3, 1)]


@pytest.mark.parametrize("n", [23, 24, 25, 35])
def test_every_single_substitution_with_context(tmp_path, n):
    word = WORD[:n]
    for j in range(n):
        host = "天" + word[:j] + "河" + word[j + 1 :] + "月"
        p, h = write(tmp_path, [word, host])
        a = audit(p, h)
        assert a["contained"] == 0
        if n < 24:
            assert a["flagged_rows"] == 0
        else:
            assert a["examples"] == [
                {
                    "line": 1,
                    "host_line": 2,
                    "start": 1,
                    "end": n + 1,
                    "match": "one_substitution",
                    "changed_offset": j,
                }
            ]


def test_against_exhaustive_oracle(tmp_path):
    rng = random.Random(718)
    rows = []
    for n in [11, 12, 23, 24, 25, 31, 32, 34]:
        txt = "".join(rng.choice("甲乙丙丁戊") for _ in range(n))
        rows += [txt, txt, "天" + txt + "地", "雨" * n, "河" + txt[1:-1] + "月"]
        for k in (0, n // 2, n - 1):
            rows.append(txt[:k] + "江" + txt[k + 1 :])
    rng.shuffle(rows)
    labels = {}
    for i, text in enumerate(rows, 1):
        if len(text) < 12:
            continue
        edits = set()
        for j, host in enumerate(rows, 1):
            if len(text) == len(host) and j >= i:
                continue
            for s in range(len(host) - len(text) + 1):
                edits.add(
                    sum(
                        x != y
                        for x, y in zip(
                            text,
                            host[s : s + len(text)],
                        )
                    )
                )
        if 0 in edits:
            labels[i] = "contained"
        elif 1 in edits and len(text) >= 24:
            labels[i] = "one_substitution"
    p, h = write(tmp_path, rows)
    report = audit(p, h, sample_limit=len(rows))
    assert report["flagged_rows"] == len(labels) > 20
    assert {w["line"]: w["match"] for w in report["examples"]} == labels
    for ex in report["examples"]:
        u = rows[ex["line"] - 1]
        v = rows[ex["host_line"] - 1][ex["start"] : ex["end"]]
        assert len(u) == len(v)
        mismatch = [k for k, (x, y) in enumerate(zip(u, v)) if x != y]
        assert mismatch == (
            [] if ex["match"] == "contained" else [ex["changed_offset"]]
        )


def test_map_and_cli(tmp_path):
    word = WORD[:11]
    p, h = write(tmp_path, ["賓" + word, "宾" + word])
    mapping = tmp_path / "map.tsv"
    mapping.write_bytes("# example\n賓\t宾 斌\n".encode())
    m = digest(mapping.read_bytes())
    assert audit(p, h)["contained"] == 0
    cmd = [
        sys.executable,
        "-I",
        "-B",
        "-S",
        str(ROOT / "scripts/audit_classical_reuse.py"),
        "--train",
        str(p),
        "--train-sha256",
        h,
        "--character-map",
        str(mapping),
        "--map-sha256",
        m,
    ]
    r = subprocess.run(cmd, check=True, capture_output=True, text=True)
    assert json.loads(r.stdout)["contained"] == 1
    assert word not in r.stdout
    negative = subprocess.run(cmd[:-2], check=False, capture_output=True, text=True)
    assert negative.returncode == 2 and not negative.stdout
    for payload in ("賓\t宾\n賓\t賓\n", "賓\t?", "賓\t宾賓", "empty", ""):
        mapping.write_bytes(payload.encode())
        with pytest.raises(ValueError, match="character map"):
            audit(p, h, character_map=mapping, map_sha256=digest(mapping.read_bytes()))
    with pytest.raises(ValueError, match="character map SHA"):
        audit(p, h, character_map=mapping, map_sha256=m)


def test_no_cross_boundary_and_reject_bad_identity(tmp_path):
    p, h = write(tmp_path, [WORD[:15], WORD[15:], WORD[8:24]])
    assert audit(p, h)["flagged_rows"] == 0
    with pytest.raises(ValueError, match="training SHA"):
        audit(p, "0" * 64)
    for v in (True, 1.5, -1):
        with pytest.raises(ValueError, match="limit"):
            audit(p, h, sample_limit=v)
    good = row(1, WORD)
    for bad in (
        [],
        {**good, "split": "validation"},
        {**good, "text": "改"},
        {**good, "doc_id": None},
    ):
        p.write_bytes(json.dumps(bad).encode())
        with pytest.raises(ValueError):
            audit(p, digest(p.read_bytes()))
    line = json.dumps(good).encode()
    for raw in (
        b"",
        b"\xff",
        b'{"a":1,"a":2}',
        line[:-1] + b',"weight":NaN}',
        line + b"\n" + line,
    ):
        p.write_bytes(raw)
        with pytest.raises(ValueError):
            audit(p, digest(raw))


def test_repeated_edges_and_mapped_duplicates(tmp_path):
    # The first and last anchors occur at nearly every position in both rows.
    p, h = write(tmp_path, ["山" * 1024, "山" * 498 + "水火" + "山" * 12])
    assert audit(p, h)["flagged_rows"] == 0
    p, h = write(tmp_path, ["山" * 1024, "山" * 499 + "水" + "山" * 12])
    assert audit(p, h)["examples"][0]["changed_offset"] == 499

    p, h = write(tmp_path, ["山" * 24 + "。" * i for i in range(500)])
    report = audit(p, h)
    assert report["containment_eligible"] == report["one_substitution_eligible"] == 500
    assert report["contained"] == 499 and report["one_substitution"] == 0
