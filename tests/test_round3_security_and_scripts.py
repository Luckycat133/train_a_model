"""Round 3 security and script hygiene tests for Team 1B owned modules."""

import ast
import importlib.machinery
import importlib.util
import subprocess
import sys
import types
import warnings
from pathlib import Path
from typing import List, Optional, Union
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_download_data_module(module_name: str):
    """Load scripts/download_data.py with stubbed optional requests/tqdm modules."""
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
    with patch.dict(
        sys.modules,
        {"requests": dummy_requests, "tqdm": dummy_tqdm_mod},
    ):
        loader = importlib.machinery.SourceFileLoader(module_name, str(path))
        loader.exec_module(module)
    sys.modules[module_name] = module
    return module


def test_download_data_exits_when_optional_deps_missing():
    """Verify real ImportError fallback exits non-zero in a clean subprocess without AST stripping."""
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


def _load_module_from_path(module_name: str, relative_path: str):
    path = REPO_ROOT / relative_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def _load_api_server_helpers(module_name: str):
    api_path = REPO_ROOT / "api/server.py"
    source = api_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(api_path))
    selected_nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {"MAX_PROMPT_CHARS", "MAX_BATCH_PROMPTS"}:
                    selected_nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in {"_is_bool", "validate_generation_params", "iter_sse_events"}:
            selected_nodes.append(node)
    namespace = {
        "List": List,
        "Optional": Optional,
        "Union": Union,
        "Iterator": __import__("typing").Iterator,
        "json": __import__("json"),
        "logger": __import__("logging").getLogger(module_name),
    }
    exec(compile(ast.Module(body=selected_nodes, type_ignores=[]), str(api_path), "exec"), namespace)
    return types.SimpleNamespace(**namespace)


def test_validate_generation_params_rejects_booleans():
    server_mod = _load_api_server_helpers("api_server_bool_test")
    for flag in (True, False):
        with pytest.raises(ValueError):
            server_mod.validate_generation_params("hello", temperature=flag)
        with pytest.raises(ValueError):
            server_mod.validate_generation_params("hello", top_k=flag)
        with pytest.raises(ValueError):
            server_mod.validate_generation_params("hello", top_p=flag)
        with pytest.raises(ValueError):
            server_mod.validate_generation_params("hello", repetition_penalty=flag)
        with pytest.raises(ValueError):
            server_mod.validate_generation_params("hello", max_length=flag)
        with pytest.raises(ValueError):
            server_mod.validate_generation_params("hello", max_new_tokens=flag)


def test_iter_sse_events_sanitizes_mid_stream_exception():
    server_mod = _load_api_server_helpers("api_server_sse_test")

    def failing_stream():
        yield "partial"
        raise RuntimeError("SECRET_TOKEN_12345")

    frames = list(server_mod.iter_sse_events(failing_stream()))
    assert len(frames) == 2
    assert frames[0] == 'data: {"text": "partial"}\n\n'
    assert "SECRET_TOKEN_12345" not in frames[1]
    assert '"error": "Internal inference error"' in frames[1]
    assert '"done": true' in frames[1]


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


def test_api_server_validate_generation_params():
    api_path = REPO_ROOT / "api/server.py"
    source = api_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(api_path))

    selected_nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {"MAX_PROMPT_CHARS", "MAX_BATCH_PROMPTS"}:
                    selected_nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in {"_is_bool", "validate_generation_params"}:
            selected_nodes.append(node)

    namespace = {"List": List, "Optional": Optional, "Union": Union}
    exec(compile(ast.Module(body=selected_nodes, type_ignores=[]), str(api_path), "exec"), namespace)
    validate = namespace["validate_generation_params"]

    validate("床前明月光")
    validate(["prompt 1", "prompt 2"])

    with pytest.raises(ValueError):
        validate("床前明月光", temperature=-0.5)
    with pytest.raises(ValueError):
        validate("床前明月光", max_new_tokens=4096)
    with pytest.raises(ValueError):
        validate([])
    with pytest.raises(ValueError):
        validate("x" * 20000)


def test_api_server_routes_and_sse_wiring():
    api_path = REPO_ROOT / "api/server.py"
    source = api_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(api_path))

    route_paths = set()
    stream_endpoint_calls_iter_sse = False
    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute):
                    if getattr(dec.func.value, "id", None) == "app" and dec.func.attr in {"get", "post"}:
                        if dec.args and isinstance(dec.args[0], ast.Constant) and isinstance(dec.args[0].value, str):
                            route_paths.add((dec.func.attr.upper(), dec.args[0].value))
            if node.name == "generate_stream_endpoint":
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and getattr(sub.func, "id", None) == "iter_sse_events":
                        stream_endpoint_calls_iter_sse = True

    assert ("GET", "/") in route_paths
    assert ("GET", "/health") in route_paths
    assert ("POST", "/generate") in route_paths
    assert ("POST", "/generate/stream") in route_paths
    assert ("GET", "/model/info") in route_paths
    assert stream_endpoint_calls_iter_sse


def test_clean_before_run_skips_custom_save_dir_logs(tmp_path, monkeypatch):
    from src import run as run_mod

    repo_root = Path(run_mod.__file__).resolve().parent.parent
    custom_save = repo_root / "tmp_custom_run_dir"
    custom_logs = custom_save / "logs"
    custom_logs.mkdir(parents=True, exist_ok=True)
    marker = custom_logs / "keep.log"
    marker.write_text("keep", encoding="utf-8")
    try:
        run_mod._clean_before_run(str(custom_save), clean_plots=False)
        assert custom_logs.exists() and custom_logs.is_dir()
        assert not marker.exists()
    finally:
        import shutil
        shutil.rmtree(custom_save, ignore_errors=True)


def test_merge_data_total_target_and_empty_balanced():
    mod = _load_module_from_path("merge_data_test_rework", "scripts/merge_data.py")
    merger = mod.DataMerger(input_dir="/tmp", output_dir="/tmp")
    data = {"a": [{"id": i} for i in range(10)], "b": [{"id": i} for i in range(10)]}
    merged = merger.merge_with_ratios(data, {"a": 0.5, "b": 0.5}, total_target=6)
    assert len(merged) == 6
    assert merger.create_balanced_dataset({}) == []


def test_downloaders_response_size_guard_and_checksum_rollback(tmp_path, monkeypatch):
    from src.data import downloaders as dl_mod

    class _FakeResp:
        def __init__(self, payload: bytes, status: int = 200, headers: Optional[dict] = None):
            self._payload = payload
            self.status = status
            self.headers = headers or {}
            self._offset = 0

        def getcode(self):
            return self.status

        def read(self, n: int = -1):
            if self._offset >= len(self._payload):
                return b""
            chunk = self._payload[self._offset:self._offset + n]
            self._offset += len(chunk)
            return chunk

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _DummyDL(dl_mod.BaseDownloader):
        def fetch_data(self, **kwargs):
            return iter(())

        def parse_item(self, raw_item):
            return raw_item

    dl = _DummyDL(output_dir=str(tmp_path), max_retries=1)
    monkeypatch.setattr(dl_mod, "urlopen", lambda req, timeout=30: _FakeResp(b"0123456789"))
    with pytest.raises(ValueError, match="max size"):
        dl._make_request("https://example.com/big", max_bytes=5)

    monkeypatch.setattr(dl_mod, "urlopen", lambda req, timeout=30: _FakeResp(b"bad-payload"))
    with pytest.raises(ValueError, match="Checksum verification failed"):
        dl.download_file("https://example.com/f.bin", "f.bin", expected_hash="0" * 64)
    assert not (tmp_path / "f.bin.part").exists()
    assert not (tmp_path / "f.bin").exists()


def test_checkpoint_manager_save_final_accelerate_single_rank(tmp_path):
    from src.training.checkpoint_manager import CheckpointManager, TrainingStats

    class _FakeAccel:
        num_processes = 1
        process_index = 0
        is_main_process = True
        is_local_main_process = True
        project_configuration = None

        def wait_for_everyone(self):
            return None

        def save_state(self, output_dir: str):
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "model.safetensors").write_bytes(b"weights")
            (out / "optimizer.bin").write_bytes(b"opt")
            (out / "scheduler.bin").write_bytes(b"sched")
            (out / "random_states_0.pkl").write_bytes(b"rng")
            return str(out)

    mgr = CheckpointManager(save_dir=str(tmp_path))
    stats = TrainingStats(current_epoch=1, current_step=10, optimizer_updates=10)
    contract = {"arch": "test"}
    final_dir = mgr._save_final_accelerate(_FakeAccel(), contract, stats)
    assert final_dir.name == "final"
    assert (final_dir / "trainer-manifest.json").is_file()
    mgr.validate_accelerate(final_dir, contract)

