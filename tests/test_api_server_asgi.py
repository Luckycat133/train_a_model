import asyncio
import importlib
import json
import sys
from types import ModuleType
from unittest.mock import MagicMock

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")


def _load_server_module(monkeypatch, tmp_path, *, tokenizer_exists=True, model_exists=True):
    """Load api/server.py with stubbed scripts.generate dependencies."""
    repo_root = tmp_path / "repo"
    (repo_root / "api").mkdir(parents=True, exist_ok=True)
    if tokenizer_exists:
        (repo_root / "tokenizer.json").write_text("{}", encoding="utf-8")
    if model_exists:
        (repo_root / "model_weights").mkdir(parents=True, exist_ok=True)
        (repo_root / "model_weights/lingmao_moyun_best.pt").write_bytes(b"stub")

    fake_generate = ModuleType("scripts.generate")
    fake_generate.load_model = MagicMock(return_value=MagicMock(name="model"))
    fake_tok = MagicMock(name="tokenizer")
    fake_tok.eos_token_id = 2
    fake_tok.unk_token = "<unk>"
    fake_tok.eos_token = "<eos>"
    fake_tok.token_to_id = {"<unk>": 0, "<eos>": 2}
    fake_generate.load_tokenizer = MagicMock(return_value=fake_tok)
    fake_generate.GenerationConfig = MagicMock(side_effect=lambda **kw: kw)
    fake_generate.generate_text = MagicMock(return_value="generated")
    fake_generate.generate_stream = MagicMock(return_value=iter(["chunk1", "chunk2"]))
    fake_generate.setup_logger = MagicMock()

    monkeypatch.setitem(sys.modules, "scripts.generate", fake_generate)
    sys.modules.pop("api.server", None)
    mod = importlib.import_module("api.server")
    return mod, fake_generate


def test_validate_generation_params_rejects_booleans():
    from api.server import validate_generation_params

    with pytest.raises(ValueError, match="max_length"):
        validate_generation_params("hi", max_length=True)
    with pytest.raises(ValueError, match="temperature"):
        validate_generation_params("hi", temperature=False)
    with pytest.raises(ValueError, match="top_k"):
        validate_generation_params("hi", top_k=True)
    with pytest.raises(ValueError, match="top_p"):
        validate_generation_params("hi", top_p=False)
    with pytest.raises(ValueError, match="repetition_penalty"):
        validate_generation_params("hi", repetition_penalty=True)


def test_iter_sse_events_frames_and_error_handling():
    from api.server import iter_sse_events

    frames = list(iter_sse_events(iter(["a", "b"])))
    assert frames == [
        'data: {"text": "a"}\n\n',
        'data: {"text": "b"}\n\n',
    ]

    def _boom():
        yield "first"
        raise RuntimeError("secret db failure")

    err_frames = list(iter_sse_events(_boom()))
    assert len(err_frames) == 2
    assert err_frames[-1].startswith("event: error\n")
    data_lines = [
        line.removeprefix("data: ")
        for line in err_frames[-1].splitlines()
        if line.startswith("data: ")
    ]
    assert len(data_lines) == 1
    payload = json.loads(data_lines[0])
    assert payload["done"] is True
    assert "secret" not in payload["error"].lower()


def test_generate_and_stream_endpoints_direct_async(monkeypatch):
    import api.server as server

    fake_tok = MagicMock()
    fake_tok.eos_token_id = 2
    fake_model = MagicMock()

    monkeypatch.setattr(server, "model", fake_model)
    monkeypatch.setattr(server, "tokenizer", fake_tok)
    monkeypatch.setattr(server, "device", "cpu")
    monkeypatch.setattr(server, "generate_text", lambda *a, **kw: "hello world")
    monkeypatch.setattr(server, "generate_stream", lambda *a, **kw: iter(["tok1", "tok2"]))

    async def _exercise():
        req = server.GenerateRequest(prompt="hi")
        resp = await server.generate(req)
        assert resp.text == "hello world"

        stream_resp = await server.generate_stream_endpoint(req)
        chunks = []
        async for chunk in stream_resp.body_iterator:
            chunks.append(chunk)
        return "".join(chunks)

    joined = asyncio.run(_exercise())
    assert '"prompt": "hi"' in joined
    assert '"text": "tok1"' in joined
    assert '"text": "tok2"' in joined
    assert joined.count('"done": true') == 1


def test_startup_path_resolution_and_port_validation(monkeypatch, tmp_path):
    mod, fake_gen = _load_server_module(monkeypatch, tmp_path)
    custom_tok = tmp_path / "custom_tok.json"
    custom_tok.write_text("{}", encoding="utf-8")
    custom_model = tmp_path / "custom_model.pt"
    custom_model.write_bytes(b"weights")

    monkeypatch.setenv("TOKENIZER_PATH", str(custom_tok))
    monkeypatch.setenv("MODEL_PATH", str(custom_model))

    asyncio.run(mod.startup_event())
    fake_gen.load_tokenizer.assert_called_with(str(custom_tok))
    fake_gen.load_model.assert_called_with(str(custom_model), device="cpu")

    assert mod._parse_port("8080") == 8080
    for invalid_port in ("not-a-port", "0", "70000"):
        with pytest.raises(ValueError):
            mod._parse_port(invalid_port)
