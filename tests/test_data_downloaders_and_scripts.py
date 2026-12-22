"""Domain tests for data downloaders, archives, and script hygiene."""

from __future__ import annotations

hashlib_import = __import__("hashlib")
import hashlib
import importlib.machinery
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import types
from typing import Optional
from unittest.mock import patch
import warnings
from urllib.error import URLError
import zipfile

import pytest

from src.data import cleaners as cleaners_mod
from src.data.cleaners import CleaningPipeline
from src.data import downloaders as dl_mod
from src.data.downloaders import (
    CustomDownloader,
    PoetryDownloader,
    WikiDownloader,
    create_downloader,
    extract_archive,
    safe_target_path,
    verify_checksum,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeHTTPResponse:
    def __init__(self, payload: bytes, status: int = 200, headers: Optional[dict] = None):
        self._buf = io.BytesIO(payload)
        self.status = status
        self.headers = headers or {}
        self._offset = 0

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            data = self._buf.read()
            self._offset = len(data)
            return data
        chunk = self._buf.read(size)
        self._offset += len(chunk)
        return chunk

    def getcode(self) -> int:
        return self.status

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def test_downloader_path_guards_checksum_resume_and_safe_archive_unpack(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="escapes output directory"):
        safe_target_path(tmp_path, "../outside.jsonl")
    with pytest.raises(ValueError, match="escapes output directory"):
        safe_target_path(tmp_path, "/etc/passwd")

    outside = tmp_path.parent / f"outside_{tmp_path.name}"
    outside.mkdir(exist_ok=True)
    escape_link = tmp_path / "escape_link.jsonl"
    escape_link.symlink_to(outside / "stolen.jsonl")
    with pytest.raises(ValueError, match="escapes output directory"):
        safe_target_path(tmp_path, "escape_link.jsonl")

    wiki = WikiDownloader(output_dir=str(tmp_path), backoff_base=0.0)
    with pytest.raises(ValueError, match="Invalid wiki category"):
        wiki.download_by_category("../bad", max_pages=1)

    full_bytes = b"0123456789abcdef" * 8
    expected_sha = hashlib.sha256(full_bytes).hexdigest()
    out_dir = tmp_path / "dl"
    out_dir.mkdir()
    (out_dir / "corpus.bin.part").write_bytes(full_bytes[:32])

    seen_ranges = []
    calls = {"n": 0}

    def fake_urlopen(req, timeout=30):
        calls["n"] += 1
        if calls["n"] == 1:
            raise URLError("transient network error")
        range_hdr = req.headers.get("Range") or req.headers.get("range")
        seen_ranges.append(range_hdr)
        assert range_hdr == "bytes=32-"
        return _FakeHTTPResponse(full_bytes[32:], status=206)

    monkeypatch.setattr(dl_mod, "urlopen", fake_urlopen)
    dl = CustomDownloader(
        base_url="https://example.invalid/api",
        output_dir=str(out_dir),
        max_retries=3,
        backoff_base=0.0,
    )
    saved = dl.download_file(
        "https://example.invalid/corpus.bin", "corpus.bin", expected_hash=expected_sha, resume=True
    )
    assert saved.read_bytes() == full_bytes
    assert verify_checksum(saved, expected_sha)
    assert not (out_dir / "corpus.bin.part").exists()
    assert seen_ranges == ["bytes=32-"]

    monkeypatch.setattr(dl_mod, "urlopen", lambda req, timeout=30: _FakeHTTPResponse(b"corrupt", status=200))
    with pytest.raises(ValueError, match="Checksum verification failed"):
        dl.download_file("https://example.invalid/bad.bin", "bad.bin", expected_hash="0" * 64, resume=False)
    assert not (out_dir / "bad.bin").exists()
    assert not (out_dir / "bad.bin.part").exists()

    bad_zip = tmp_path / "slip.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../evil.txt", "pwned")
    with pytest.raises(ValueError, match="escapes output directory"):
        extract_archive(bad_zip, tmp_path / "unzip_safe")

    bad_tar = tmp_path / "slip.tar"
    with tarfile.open(bad_tar, "w") as tf:
        sym = tarfile.TarInfo(name="sym_escape")
        sym.type = tarfile.SYMTYPE
        sym.linkname = "/etc/passwd"
        tf.addfile(sym)
    with pytest.raises(ValueError, match="Unsafe tar member"):
        extract_archive(bad_tar, tmp_path / "untar_safe")

    good_zip = tmp_path / "good.zip"
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("poem.jsonl", '{"text":"春江潮水连海平"}\n')
    extracted = extract_archive(good_zip, tmp_path / "unzip_ok")
    assert [p.name for p in extracted] == ["poem.jsonl"]


@pytest.mark.skipif(not hasattr(os, "link"), reason="hardlinks unsupported")
def test_cleaners_rejects_hardlink_alias_before_truncation(tmp_path):
    src_jsonl = tmp_path / "raw.jsonl"
    original_body = '{"text":"床前明月光，疑是地上霜。"}\n'
    src_jsonl.write_text(original_body, encoding="utf-8")
    hard_alias = tmp_path / "hard_alias.jsonl"
    os.link(src_jsonl, hard_alias)
    with pytest.raises(ValueError, match="same file"):
        CleaningPipeline().process(
            [{"text": "床前明月光，疑是地上霜。"}], output_path=str(hard_alias), source_path=src_jsonl
        )
    assert src_jsonl.read_text(encoding="utf-8") == original_body

    cli_res = subprocess.run(
        [sys.executable, "-m", "src.data.cleaners", "--input", str(src_jsonl), "--output", str(hard_alias)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert cli_res.returncode != 0
    assert src_jsonl.read_text(encoding="utf-8") == original_body
    assert cleaners_mod is not None


def test_wiki_search_poetry_immutability_and_custom_zero_pages(tmp_path, monkeypatch):
    wiki = create_downloader("wikisource", output_dir=str(tmp_path), backoff_base=0.0)
    responses = [
        {"query": {"search": [{"title": "岳阳楼记"}]}, "continue": {"sroffset": 1}},
        {"query": {"pages": {"101": {"title": "岳阳楼记", "extract": "庆历四年春" * 25, "touched": "2026-01-01"}}}},
    ]
    monkeypatch.setattr(wiki, "_request_json", lambda *a, **k: responses.pop(0) if responses else None)
    stats = wiki.download(filename="search.jsonl", mode="search", query="岳阳楼", max_pages=1)
    assert stats["total_downloaded"] == 1
    assert stats["total_size_bytes"] > 100

    poetry = PoetryDownloader(output_dir=str(tmp_path), backoff_base=0.0)
    raw_poem = {"paragraphs": ["白日依山尽，黄河入海流。"], "author": "王之涣"}
    snapshot = dict(raw_poem)
    monkeypatch.setattr(poetry, "POETRY_FILES", {"tang": ["poet.tang.0.json"]})
    monkeypatch.setattr(poetry, "_fetch_github_file", lambda _p: json.dumps([raw_poem]))
    items = list(poetry.fetch_data(dynasty="tang", max_poems=1))
    assert raw_poem == snapshot
    assert items[0]["_source_file"] == "poet.tang.0.json"

    custom = create_downloader("custom", output_dir=str(tmp_path), base_url="https://example.invalid/items")
    monkeypatch.setattr(custom, "_make_request", lambda *a, **k: pytest.fail("should not request when max_pages=0"))
    assert custom.download(max_pages=0)["total_downloaded"] == 0


def test_downloaders_response_size_guard_and_checksum_rollback(tmp_path, monkeypatch):
    class _DummyDL(dl_mod.BaseDownloader):
        def fetch_data(self, **kwargs):
            return iter(())

        def parse_item(self, raw_item):
            return raw_item

    dl = _DummyDL(output_dir=str(tmp_path), max_retries=1)
    monkeypatch.setattr(dl_mod, "urlopen", lambda req, timeout=30: _FakeHTTPResponse(b"0123456789"))
    with pytest.raises(ValueError, match="max size"):
        dl._make_request("https://example.com/big", max_bytes=5)

    monkeypatch.setattr(dl_mod, "urlopen", lambda req, timeout=30: _FakeHTTPResponse(b"bad-payload"))
    with pytest.raises(ValueError, match="Checksum verification failed"):
        dl.download_file("https://example.com/f.bin", "f.bin", expected_hash="0" * 64)
    assert not (tmp_path / "f.bin.part").exists()
    assert not (tmp_path / "f.bin").exists()


def _load_download_data_module(module_name: str):
    path = REPO_ROOT / "scripts/download_data.py"
    dummy_requests = types.SimpleNamespace(
        Session=type(
            "_DummySession",
            (),
            {
                "__init__": lambda self: setattr(self, "headers", {}),
                "get": lambda self, *a, **kw: types.SimpleNamespace(
                    raise_for_status=lambda: None,
                    iter_content=lambda chunk_size=8192: [],
                ),
            },
        ),
        exceptions=types.SimpleNamespace(RequestException=Exception),
    )
    dummy_tqdm_mod = types.ModuleType("tqdm")
    dummy_tqdm_mod.tqdm = type(
        "_DummyTqdm",
        (),
        {
            "__init__": lambda self, *a, **kw: None,
            "update": lambda self, *a, **kw: None,
            "close": lambda self: None,
        },
    )
    module = types.ModuleType(module_name)
    module.__file__ = str(path)
    spec = importlib.util.spec_from_loader(module_name, loader=None)
    assert spec is not None
    module.__spec__ = spec
    with patch.dict(sys.modules, {"requests": dummy_requests, "tqdm": dummy_tqdm_mod}):
        loader = importlib.machinery.SourceFileLoader(module_name, str(path))
        loader.exec_module(module)
    sys.modules[module_name] = module
    return module


def _load_module_from_path(module_name: str, relative_path: str):
    path = REPO_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_download_data_exits_when_optional_deps_missing():
    script_path = REPO_ROOT / "scripts/download_data.py"
    code = (
        "import runpy, sys; "
        "sys.modules['requests'] = None; "
        "runpy.run_path(sys.argv[1], run_name='__main__')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(script_path)],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
    )
    assert proc.returncode != 0


def test_download_multiple_derives_filename_without_unbound_local(tmp_path):
    mod = _load_download_data_module("download_data_test")
    downloader = mod.DataDownloader(output_dir=str(tmp_path))
    calls = []

    def fake_download_single(url, filename, expected_size=None, expected_hash=None, force_redownload=False):
        calls.append((url, filename))
        target = tmp_path / filename
        target.write_bytes(b"ok")
        return True, target

    with patch.object(downloader, "download_single", side_effect=fake_download_single):
        results = downloader.download_multiple(
            sources=[{"url": "https://example.com/corpus.jsonl?token=1"}],
            max_workers=1,
        )

    assert calls == [("https://example.com/corpus.jsonl?token=1", "corpus.jsonl")]
    assert results["corpus.jsonl"][0] is True


def test_download_multiple_rejects_missing_url_and_path_traversal(tmp_path):
    mod = _load_download_data_module("download_data_test_sec")
    downloader = mod.DataDownloader(output_dir=str(tmp_path))
    outside_file = tmp_path.parent / "evil.txt"

    with patch.object(downloader.session, "get") as mock_get:
        results = downloader.download_multiple(
            sources=[
                {"filename": "empty.txt", "url": ""},
                {"filename": "../evil.txt", "url": "https://example.com/a.txt"},
                {"filename": "/tmp/evil.txt", "url": "https://example.com/b.txt"},
            ],
            max_workers=1,
        )
        mock_get.assert_not_called()

    assert results["empty.txt"] == (False, "")
    assert results["../evil.txt"] == (False, "")
    assert results["/tmp/evil.txt"] == (False, "")
    assert not outside_file.exists()


def test_prepare_data_no_syntax_warning_and_cleans_text():
    with warnings.catch_warnings():
        warnings.simplefilter("error", SyntaxWarning)
        mod = _load_module_from_path("prepare_data_test", "scripts/prepare_data.py")

    cleaner = mod.DataCleaner()
    cleaned = cleaner.clean_text("Visit https://example.com/a?x=1 and user@example.com。")
    assert "[URL]" in cleaned


def test_download_data_no_import_log_and_hardened_paths(tmp_path):
    log_file = REPO_ROOT / "download.log"
    mod = _load_download_data_module("download_data_hardened_test")
    assert not log_file.exists()

    downloader = mod.DataDownloader(output_dir=str(tmp_path))
    assert downloader._resolve_output_path("%2e%2e%2fevil.txt") is None

    outside = tmp_path.parent / "outside_target.txt"
    outside.write_text("secret", encoding="utf-8")
    escape_link = tmp_path / "escape.txt"
    escape_link.symlink_to(outside)
    assert downloader._resolve_output_path("escape.txt") is None
    assert outside.read_text(encoding="utf-8") == "secret"

    results = downloader.download_multiple(
        sources=[{"url": "https://example.com/"}],
        max_workers=1,
    )
    assert results["https://example.com/"] == (False, "")
    assert "" not in results
    prep_mod = _load_module_from_path("prepare_data_test_in_dl", "scripts/prepare_data.py")
    cleaner = prep_mod.DataCleaner()
    cleaned = cleaner.clean_text("Visit https://example.com/a?x=1 and user@example.com。")
    assert "[URL]" in cleaned
    assert "[EMAIL]" in cleaned


def test_merge_data_total_target_and_empty_balanced():
    mod = _load_module_from_path("merge_data_test_rework", "scripts/merge_data.py")
    merger = mod.DataMerger(input_dir="/tmp", output_dir="/tmp")
    data = {"a": [{"id": i} for i in range(10)], "b": [{"id": i} for i in range(10)]}
    merged = merger.merge_with_ratios(data, {"a": 0.5, "b": 0.5}, total_target=6)
    assert len(merged) == 6
    assert merger.create_balanced_dataset({}) == []
