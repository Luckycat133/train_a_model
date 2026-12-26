"""Standalone Org titles are provenance, not independent training texts."""

import json
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from src.corpus.merge import audit_database
from src.corpus.sources import _ingest_paragraphs, kanripo_records, ingest_tree
from src.corpus.store import CorpusStore
from src.corpus.snapshot import export_snapshot

ROOT = Path(__file__).parents[1]
TITLE = "張司空離情華"
BODY = (
    "*** 張司空離情華\n\n秋月照簾籠，¶\n懸光入丹墀。¶\n\n"
    "張司空離情華\n\n** 2 表\n*** 2.1　《三代世表》　　\n\n"
    "*** 頭一行是篇題\n次行是正文\n\n* 不處理|表格|\n\n"
    "一行正文\n* 章題\n\n*無空格\n\n*\n\n此為正文\n\n"
    "* xxXY中文¶\n\n** 學而篇\n<pb:KR1a0001_tls_031-21a>¶\n正文接在篇題後"
)


def fixture(tmp_path, *, page=False, crlf=False):
    source = tmp_path / "KR4h0001"
    source.mkdir(exist_ok=True)
    raw = "#+TITLE: 文選\n" + BODY
    if crlf:
        raw = raw.replace("\n", "\r\n")
    (source / "KR4h0001_031.txt").write_bytes(raw.encode())
    return next(kanripo_records(source, page_aware=page))


def write(db, item, enabled):
    with CorpusStore(db) as store:
        if not store.list_sources():
            store.add_source(
                "example",
                url="https://example.org/source",
                revision="fixture",
                license_name="review",
                status="approved",
            )
        if enabled:
            _ingest_paragraphs(store, "example", item, quarantine_headings=True)
        else:
            _ingest_paragraphs(store, "example", item)
        return list(store.iter_documents(admitted_only=True))


def children(db):
    with sqlite3.connect(db) as conn:
        conn.row_factory = sqlite3.Row
        return [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM documents WHERE record_id LIKE '%#paragraph:%' ORDER BY rowid"
            )
        ]


@pytest.mark.parametrize("page,crlf", [(False, False), (True, False), (True, True)])
def test_scope_depends_on_source_position_not_string(tmp_path, page, crlf):
    item = fixture(tmp_path, page=page, crlf=crlf)
    old, new = tmp_path / "before.db", tmp_path / "after.db"
    write(old, item, False)
    eligible = write(new, item, True)
    assert eligible == write(new, item, True)
    before, after = children(old), children(new)
    assert len(before) == len(after) >= 10
    for a, b in zip(before, after, strict=True):
        for key in (
            "clean_text",
            "original_text",
            "doc_id",
            "clean_sha256",
            "record_id",
        ):
            assert a[key] == b[key]
        assert (
            json.loads(a["metadata"])["prepared_offsets"]
            == json.loads(b["metadata"])["prepared_offsets"]
        )
    same = [r for r in after if r["clean_text"] == TITLE]
    assert len(same) == 2
    assert [r["is_quarantined"] for r in same] == [1, 0]
    assert same[0]["doc_id"] not in {r["doc_id"] for r in eligible}
    assert same[1]["doc_id"] in {r["doc_id"] for r in eligible}
    quarantined = [
        r["clean_text"]
        for r in after
        if "kanripo_heading_only" in json.loads(r["flags"])
    ]
    assert quarantined[:3] == [TITLE, "2 表\n2.1　《三代世表》", "xxXY中文"]
    assert quarantined[3:] == ([] if page else ["學而篇"])
    assert not any("kanripo_heading_only" in json.loads(r["flags"]) for r in before)
    assert audit_database(old)["passed"] and audit_database(new)["passed"]
    with pytest.raises(ValueError, match="immutable provenance"):
        write(old, item, True)


@pytest.mark.parametrize("tamper", ["remove", "add", "swap", "parent", "child"])
def test_historical_marker_cannot_be_replaced_by_text_equality(tmp_path, tamper):
    db = tmp_path / "titles.db"
    write(db, fixture(tmp_path), True)
    title, body = [r for r in children(db) if r["clean_text"] == TITLE]
    with sqlite3.connect(db) as conn:
        if tamper == "remove":
            conn.execute(
                "UPDATE documents SET flags='[]', is_quarantined=0 WHERE doc_id=?",
                (title["doc_id"],),
            )
        elif tamper == "add":
            conn.execute(
                "UPDATE documents SET flags=?, is_quarantined=1 WHERE doc_id=?",
                (title["flags"], body["doc_id"]),
            )
        elif tamper == "swap":
            conn.execute(
                "UPDATE documents SET flags='[]', is_quarantined=0, metadata=? WHERE doc_id=?",
                (body["metadata"], title["doc_id"]),
            )
        else:
            target = (
                title["doc_id"]
                if tamper == "child"
                else json.loads(title["metadata"])["parent_doc_id"]
            )
            conn.execute(
                "UPDATE documents SET metadata=json_remove(metadata,'$.kanripo_heading_policy') WHERE doc_id=?",
                (target,),
            )
    with pytest.raises(ValueError, match="heading"):
        audit_database(db)


def test_cli_checks_mode_before_creating_db_and_flags_only_real_headings(tmp_path):
    db = tmp_path / "no" / "titles.db"
    source = tmp_path / "KR4h0001"
    cmd = [
        sys.executable,
        "-m",
        "src.corpus",
        "--db",
        str(db),
        "ingest",
        "--root",
        str(source),
        "--kanripo-quarantine-headings",
    ]
    for options in [["--kind", "kanripo"], ["--kind", "poetry", "--paragraphs"]]:
        r = subprocess.run(cmd + options, cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 2 and "heading" in r.stderr and not db.parent.exists()
    fixture(tmp_path)
    for args in [
        ("init", "-q"),
        ("add", "."),
        (
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.org",
            "commit",
            "-qm",
            "sample",
        ),
    ]:
        subprocess.run(["git", *args], cwd=source, check=True, capture_output=True)
    r = subprocess.run(
        cmd + ["--kind", "kanripo", "--paragraphs", "--kanripo-page-aware"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    assert (
        sum("kanripo_heading_only" in json.loads(z["flags"]) for z in children(db)) == 3
    )
    with CorpusStore(db) as store:
        with pytest.raises(ValueError, match="heading"):
            ingest_tree(store, "kanripo", source, kanripo_quarantine_headings=True)


def test_snapshot_replays_headings_even_if_flags_were_cleared(tmp_path):
    from scripts.audit_classical_snapshot import audit

    db = tmp_path / "titles.db"
    source = fixture(tmp_path, page=True)
    write(db, source, True)
    with CorpusStore(db) as store:
        store.add_source(
            "base",
            url="https://example.org/base",
            revision="fixed",
            license_name="review",
            status="approved",
        )
        for i in range(800):
            text = (
                "天地玄黃"
                + "".join(chr(0x4E00 + int(x)) for x in f"{i:03}")
                + "宇宙洪荒"
            )
            store.ingest(
                source_id="base",
                record_id=str(i),
                work_id="work" + str(i),
                original_text=text,
                clean_text=text,
                pipeline_version="classical-clean-v2",
            )
        with store.transaction():
            export_snapshot(store, tmp_path / "good")
    audit(db, tmp_path / "good")
    with sqlite3.connect(db) as conn:
        # No homonymous prose in this example. Snapshot deduplication cannot hide the error.
        n = conn.execute(
            "UPDATE documents SET flags='[]',is_quarantined=0 WHERE clean_text=?",
            ("xxXY中文",),
        ).rowcount
        assert n == 1
    with CorpusStore(db) as store:
        with store.transaction():
            export_snapshot(store, tmp_path / "tampered")
    with pytest.raises(ValueError, match="heading"):
        audit(db, tmp_path / "tampered")


def test_heading_detection_refuses_modified_input_before_inserting(tmp_path):
    item = fixture(tmp_path)
    item["prepared_text"] = item["prepared_text"].replace("懸光", "假字")
    db = tmp_path / "modified.db"
    with pytest.raises(ValueError, match="heading"):
        write(db, item, True)
    assert not children(db)
