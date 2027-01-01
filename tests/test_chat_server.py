"""Tests for inkcat.chat_server (local Web Chat Playground).

Pure-stdlib HTTP integration tests run without torch against a real threaded
HTTP server bound to ephemeral port 0. The PyTorch CPU end-to-end test calls
``pytest.importorskip("torch")`` (no custom marks) so it skips cleanly on
torch-less environments and runs in full when torch is available.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import http.client
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator

import pytest

from inkcat import chat_cli, chat_server
from inkcat import colab_runner as runner
from inkcat.chat_cli import ChatSession
from inkcat.chat_server import (
    DEFAULT_MAX_BODY_BYTES,
    DEFAULT_SERVE_MAX_HISTORY_TURNS,
    DEFAULT_SERVER_HOST,
    DEFAULT_SERVER_PORT,
    add_serve_arguments,
    build_parser,
    create_chat_server,
    is_loopback_host,
    validate_bind_host,
)
from inkcat.colab_runner import UnicodeCharTokenizer
from inkcat.config import MODEL_PRESETS, ModelSpec
from inkcat.evaluation import compute_generation_metrics
from inkcat.training_data import tokenizer_data_report

TINY_SPEC = ModelSpec(
    name="inkcat-web-tiny",
    vocab_size=64,
    hidden_size=16,
    num_layers=1,
    num_attention_heads=2,
    num_key_value_heads=1,
    intermediate_size=32,
    max_position_embeddings=64,
    tie_word_embeddings=True,
    vision_enabled=False,
    languages=("zh-classical", "zh"),
)


class _FakeChatEngine:
    """Lightweight pure-stdlib fake engine matching ClassicalChatEngine's contract."""

    def __init__(
        self,
        *,
        preset: str = "inkcat-web-fake",
        device: str = "cpu",
        max_history_turns: int = 6,
        delay_seconds: float = 0.0,
    ) -> None:
        self.preset = preset
        self.device = device
        self.session = ChatSession(max_history_turns=max_history_turns)
        self.delay_seconds = delay_seconds
        self.calls: list[dict[str, Any]] = []
        self.reset_count = 0
        self._in_flight = 0
        self.overlap_detected = False

    def reset(self) -> None:
        self.session.reset()
        self.reset_count += 1

    def reply(
        self,
        user_text: str,
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        seed: int | None = None,
        session: ChatSession | None = None,
    ) -> dict[str, Any]:
        active_session = self.session if session is None else session
        self._in_flight += 1
        if self._in_flight > 1:
            self.overlap_detected = True
        try:
            if self.delay_seconds > 0:
                time.sleep(self.delay_seconds)
            self.calls.append(
                {
                    "message": user_text,
                    "max_new_tokens": max_new_tokens,
                    "temperature": temperature,
                    "top_k": top_k,
                    "top_p": top_p,
                    "repetition_penalty": repetition_penalty,
                    "seed": seed,
                }
            )
            answer = f"善哉，所问「{user_text}」已悉。"
            active_session.record_turn(user_text, answer)
            text_metrics = compute_generation_metrics(answer)
            return {
                "prompt": user_text,
                "reply": answer,
                "eos_stopped": True,
                "metrics": {
                    **text_metrics,
                    "eos_stopped": True,
                    "generated_tokens": len(answer),
                    "prompt_tokens": len(user_text) + 4,
                    "history_turns": active_session.num_turns,
                },
                "generation": {
                    "sampling_seed_hex": f"{seed:016x}" if seed is not None else "000000000000cafe",
                },
                "quality_passed": False,
            }
        finally:
            self._in_flight -= 1


@contextlib.contextmanager
def _running_server(engine: Any, **kwargs: Any) -> Iterator[tuple[str, int]]:
    server = create_chat_server(engine, host="127.0.0.1", port=0, **kwargs)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    try:
        yield str(host), int(port)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)


def _http_request(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection(host, port, timeout=5.0)
    try:
        req_headers = {"Connection": "close"}
        if headers:
            req_headers.update(headers)
        conn.request(method, path, body=body, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, raw
    finally:
        conn.close()


def _write_vocab(tmp_path: Path, name: str = "vocab.json") -> Path:
    chars = list("子曰學而時習之不亦說乎春風又綠江南岸明月秋水山夜泊，。？！\n")
    tokens = ["<pad>", "<unk>", "<bos>", "<eos>", *chars]
    path = tmp_path / name
    path.write_text(
        json.dumps(
            {"type": "unicode_character", "vocab": tokens, "normalization": "NFC"},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# Pure-stdlib tests (always run without torch)
# ---------------------------------------------------------------------------


def test_zero_dep_import_without_torch() -> None:
    """`inkcat.chat_server` imports and validates cleanly when torch is absent."""
    code = (
        "import sys; sys.modules['torch'] = None; "
        "import inkcat.chat_server as s; "
        "assert s.is_loopback_host('127.0.0.1'); "
        "assert not s.is_loopback_host('0.0.0.0'); "
        "parser = s.build_parser(); "
        "args = parser.parse_args(['--checkpoint', 'w.pt', '--tokenizer-path', 'v.json']); "
        "assert args.host == '127.0.0.1' and args.port == 8765"
    )
    env = {"PYTHONPATH": str(Path(__file__).resolve().parent.parent / "src")}
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_index_html_offline_safe_and_escaped() -> None:
    engine = _FakeChatEngine(preset='inkcat-<script>alert(1)</script>', device="mps")
    with _running_server(engine) as (host, port):
        status, headers, raw = _http_request(host, port, "GET", "/")
        assert status == 200
        assert headers["content-type"] == "text/html; charset=utf-8"
        assert headers["cache-control"] == "no-store"
        assert headers["x-content-type-options"] == "nosniff"
        assert headers["x-frame-options"] == "DENY"
        csp = headers["content-security-policy"]
        assert "default-src 'none'" in csp
        assert "script-src 'nonce-" in csp
        assert "object-src 'none'" in csp

        body = raw.decode("utf-8")
        # 100% offline: zero external HTTP/HTTPS CDN URLs.
        assert "http://" not in body
        assert "https://" not in body
        # Zero innerHTML / dangerous DOM HTML sinks anywhere in the document.
        assert "innerHTML" not in body
        assert "outerHTML" not in body
        assert "insertAdjacentHTML" not in body
        assert "document.write" not in body
        assert "textContent" in body

        # Dark/light color-scheme + fallback, IME safety, 4 prompt chips, controls, preview badge.
        assert '<meta name="color-scheme" content="light dark">' in body
        assert "color-scheme: light dark;" in body
        assert "light-dark(" in body
        assert "prefers-color-scheme: dark" in body
        assert "isComposing" in body
        for label in ("文言聊天", "写诗", "改诗", "文言写作"):
            assert label in body
        for ctrl in ("temperature", "top_p", "repetition_penalty", "max_new_tokens"):
            assert ctrl in body
        assert "quality_passed: false" in body
        # Untrusted/special characters in preset metadata are HTML-escaped.
        assert "<script>alert(1)</script>" not in body
        assert "inkcat-&lt;script&gt;alert(1)&lt;/script&gt;" in body


def test_health_chat_multiturn_and_reset_flow() -> None:
    engine = _FakeChatEngine(preset="inkcat-0.2-t4-500m", device="mps", max_history_turns=6)
    with _running_server(engine) as (host, port):
        # 1. GET /api/health
        status, headers, raw = _http_request(host, port, "GET", "/api/health")
        assert status == 200
        assert headers["content-type"] == "application/json; charset=utf-8"
        assert headers["cache-control"] == "no-store"
        health = json.loads(raw)
        assert health == {
            "status": "ok",
            "preset": "inkcat-0.2-t4-500m",
            "device": "mps",
            "ready": True,
            "history_turns": 0,
            "max_history_turns": 6,
            "quality_passed": False,
        }

        # 2. Turn 1 POST /api/chat with custom sampling overrides
        req1 = json.dumps(
            {
                "message": "春風又綠江南岸",
                "temperature": 0.5,
                "top_k": 24,
                "top_p": 0.85,
                "repetition_penalty": 1.2,
                "max_new_tokens": 64,
            }
        ).encode("utf-8")
        status, headers, raw = _http_request(
            host,
            port,
            "POST",
            "/api/chat",
            body=req1,
            headers={"Content-Type": "application/json", "Content-Length": str(len(req1))},
        )
        assert status == 200
        assert headers["content-type"] == "application/json; charset=utf-8"
        assert headers["cache-control"] == "no-store"
        chat1 = json.loads(raw)
        assert chat1["reply"] == "善哉，所问「春風又綠江南岸」已悉。"
        assert chat1["eos_stopped"] is True
        assert chat1["history_turns"] == 1
        assert chat1["latency_ms"] >= 0.0
        assert chat1["sampling_seed_hex"] == "000000000000cafe"
        assert chat1["quality_passed"] is False
        assert "han_ratio" in chat1["metrics"] and "rep4" in chat1["metrics"]
        assert engine.calls[0]["temperature"] == 0.5
        assert engine.calls[0]["top_k"] == 24
        assert engine.calls[0]["top_p"] == 0.85
        assert engine.calls[0]["repetition_penalty"] == 1.2
        assert engine.calls[0]["max_new_tokens"] == 64

        # 3. Turn 2 POST /api/chat verifies multi-turn history growth
        req2 = json.dumps({"message": "明月秋水"}).encode("utf-8")
        status, _, raw = _http_request(
            host,
            port,
            "POST",
            "/api/chat",
            body=req2,
            headers={"Content-Type": "application/json", "Content-Length": str(len(req2))},
        )
        assert status == 200
        chat2 = json.loads(raw)
        assert chat2["history_turns"] == 2
        assert chat2["quality_passed"] is False

        # Health reflects updated history_turns
        _, _, raw_h = _http_request(host, port, "GET", "/api/health")
        assert json.loads(raw_h)["history_turns"] == 2

        # 4. POST /api/reset clears history back to 0
        status, headers, raw = _http_request(
            host,
            port,
            "POST",
            "/api/reset",
            body=b"",
            headers={"Content-Length": "0"},
        )
        assert status == 200
        assert headers["content-type"] == "application/json; charset=utf-8"
        assert headers["cache-control"] == "no-store"
        assert json.loads(raw) == {"status": "reset", "history_turns": 0}
        assert engine.reset_count == 1

        _, _, raw_h2 = _http_request(host, port, "GET", "/api/health")
        assert json.loads(raw_h2)["history_turns"] == 0


def test_chat_api_validation_and_error_codes() -> None:
    engine = _FakeChatEngine()
    with _running_server(engine, max_body_bytes=256) as (host, port):
        # Malformed JSON -> 400
        bad_json = b"{not-valid-json"
        status, headers, raw = _http_request(
            host,
            port,
            "POST",
            "/api/chat",
            body=bad_json,
            headers={"Content-Type": "application/json", "Content-Length": str(len(bad_json))},
        )
        assert status == 400
        assert headers["content-type"] == "application/json; charset=utf-8"
        assert headers["cache-control"] == "no-store"
        assert "error" in json.loads(raw)

        # Non-object JSON -> 400
        list_body = b'["hello"]'
        status, _, _ = _http_request(
            host,
            port,
            "POST",
            "/api/chat",
            body=list_body,
            headers={"Content-Type": "application/json", "Content-Length": str(len(list_body))},
        )
        assert status == 400

        # Missing or blank message -> 400
        for bad_payload in ({}, {"message": ""}, {"message": "   \n\t "}, {"message": 123}):
            encoded = json.dumps(bad_payload).encode("utf-8")
            status, _, _ = _http_request(
                host,
                port,
                "POST",
                "/api/chat",
                body=encoded,
                headers={"Content-Type": "application/json", "Content-Length": str(len(encoded))},
            )
            assert status == 400, f"expected 400 for {bad_payload!r}"

        # Oversized payload -> 413
        big_body = json.dumps({"message": "甲" * 300}).encode("utf-8")
        assert len(big_body) > 256
        status, headers, raw = _http_request(
            host,
            port,
            "POST",
            "/api/chat",
            body=big_body,
            headers={"Content-Type": "application/json", "Content-Length": str(len(big_body))},
        )
        assert status == 413
        assert headers["content-type"] == "application/json; charset=utf-8"
        assert headers["cache-control"] == "no-store"
        assert "error" in json.loads(raw)

        # Invalid sampling parameters -> 400
        invalid_params = [
            {"message": "春風", "temperature": -0.1},
            {"message": "春風", "temperature": True},
            {"message": "春風", "temperature": "warm"},
            {"message": "春風", "top_p": 0.0},
            {"message": "春風", "top_p": 1.5},
            {"message": "春風", "repetition_penalty": 0.9},
            {"message": "春風", "max_new_tokens": 0},
            {"message": "春風", "max_new_tokens": -5},
            {"message": "春風", "max_new_tokens": True},
            {"message": "春風", "max_new_tokens": 12.5},
            {"message": "春風", "top_k": -1},
            {"message": "春風", "top_k": 3.5},
        ]
        for payload in invalid_params:
            encoded = json.dumps(payload).encode("utf-8")
            status, headers, _ = _http_request(
                host,
                port,
                "POST",
                "/api/chat",
                body=encoded,
                headers={"Content-Type": "application/json", "Content-Length": str(len(encoded))},
            )
            assert status == 400, f"expected 400 for {payload!r}"
            assert headers["cache-control"] == "no-store"

        # Unknown route -> 404; wrong method -> 405
        status_404, _, _ = _http_request(host, port, "GET", "/api/does-not-exist")
        assert status_404 == 404
        status_405, headers_405, _ = _http_request(host, port, "GET", "/api/chat")
        assert status_405 == 405
        assert headers_405["allow"] == "POST"
        status_405_post, headers_405_post, _ = _http_request(host, port, "POST", "/api/health")
        assert status_405_post == 405
        assert headers_405_post["allow"] == "GET"


def test_keepalive_connection_safe_after_rejected_post_bodies() -> None:
    """Rejecting unread POST bodies (413/411/404/405) must close cleanly so HTTP/1.1 never desyncs."""
    engine = _FakeChatEngine()
    with _running_server(engine, max_body_bytes=128) as (host, port):
        conn = http.client.HTTPConnection(host, port, timeout=5.0)
        try:
            # 1. Oversized POST /api/chat -> 413 + Connection: close, followed by GET /api/health -> 200
            big_body = json.dumps({"message": "A" * 256}).encode("utf-8")
            conn.request(
                "POST",
                "/api/chat",
                body=big_body,
                headers={"Content-Type": "application/json", "Content-Length": str(len(big_body))},
            )
            resp = conn.getresponse()
            raw = resp.read()
            assert resp.status == 413
            assert resp.getheader("Connection", "").lower() == "close"
            assert "error" in json.loads(raw)

            conn.request("GET", "/api/health")
            resp_ok = conn.getresponse()
            health = json.loads(resp_ok.read())
            assert resp_ok.status == 200
            assert health["status"] == "ok"

            # 2. Chunked Transfer-Encoding on POST /api/chat -> 411 + Connection: close, then GET /api/health -> 200
            chunked_body = b"5\r\nhello\r\n0\r\n\r\n"
            conn.request(
                "POST",
                "/api/chat",
                body=chunked_body,
                headers={"Content-Type": "application/json", "Transfer-Encoding": "chunked"},
            )
            resp_411 = conn.getresponse()
            assert resp_411.status == 411
            assert resp_411.getheader("Connection", "").lower() == "close"
            assert "error" in json.loads(resp_411.read())

            conn.request("GET", "/api/health")
            resp_ok2 = conn.getresponse()
            assert resp_ok2.status == 200
            assert json.loads(resp_ok2.read())["status"] == "ok"

            # 3. Chunked Transfer-Encoding & oversized body on POST /api/reset -> 411/413 + Connection: close
            conn.request(
                "POST",
                "/api/reset",
                body=chunked_body,
                headers={"Transfer-Encoding": "chunked"},
            )
            resp_reset_411 = conn.getresponse()
            assert resp_reset_411.status == 411
            assert resp_reset_411.getheader("Connection", "").lower() == "close"
            resp_reset_411.read()

            conn.request("GET", "/api/health")
            resp_ok3 = conn.getresponse()
            assert resp_ok3.status == 200
            resp_ok3.read()

            conn.request(
                "POST",
                "/api/reset",
                body=big_body,
                headers={"Content-Length": str(len(big_body))},
            )
            resp_reset_413 = conn.getresponse()
            assert resp_reset_413.status == 413
            assert resp_reset_413.getheader("Connection", "").lower() == "close"
            resp_reset_413.read()

            conn.request("GET", "/api/health")
            resp_ok4 = conn.getresponse()
            assert resp_ok4.status == 200
            resp_ok4.read()

            # 4. POST to 404 and 405 endpoints with an unread body -> Connection: close, then GET /api/health -> 200
            small_body = b'{"x": 1}'
            for path, expected_status in (("/api/unknown", 404), ("/api/health", 405)):
                conn.request(
                    "POST",
                    path,
                    body=small_body,
                    headers={"Content-Type": "application/json", "Content-Length": str(len(small_body))},
                )
                r_err = conn.getresponse()
                assert r_err.status == expected_status
                assert r_err.getheader("Connection", "").lower() == "close"
                r_err.read()

                conn.request("GET", "/api/health")
                r_next = conn.getresponse()
                assert r_next.status == 200
                assert json.loads(r_next.read())["status"] == "ok"
        finally:
            conn.close()


def test_concurrent_chat_requests_are_serialized() -> None:
    engine = _FakeChatEngine(delay_seconds=0.04, max_history_turns=6)
    with _running_server(engine) as (host, port):
        def send_one(idx: int) -> dict[str, Any]:
            body = json.dumps({"message": f"問{idx}"}).encode("utf-8")
            status, _, raw = _http_request(
                host,
                port,
                "POST",
                "/api/chat",
                body=body,
                headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
            )
            assert status == 200
            return json.loads(raw)

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(send_one, range(4)))

        assert not engine.overlap_detected
        assert sorted(r["history_turns"] for r in results) == [1, 2, 3, 4]
        assert engine.session.num_turns == 4


def test_non_loopback_host_rejection_and_cli_help() -> None:
    assert is_loopback_host("127.0.0.1")
    assert is_loopback_host("127.0.1.1")
    assert is_loopback_host("::1")
    assert is_loopback_host("localhost")
    assert not is_loopback_host("0.0.0.0")
    assert not is_loopback_host("::")
    assert not is_loopback_host("192.168.1.5")

    engine = _FakeChatEngine()
    for bad_host in ("0.0.0.0", "::", "192.168.1.5", "example.com"):
        with pytest.raises(ValueError, match="allow-remote"):
            create_chat_server(engine, host=bad_host, port=0)

    assert validate_bind_host("0.0.0.0", allow_remote=True) == "0.0.0.0"

    # CLI parser defaults & helper wiring readiness.
    custom_parser = argparse.ArgumentParser()
    add_serve_arguments(custom_parser)
    parsed = custom_parser.parse_args(["--checkpoint", "w.pt", "--tokenizer-path", "v.json"])
    assert parsed.host == DEFAULT_SERVER_HOST == "127.0.0.1"
    assert parsed.port == DEFAULT_SERVER_PORT == 8765
    assert parsed.max_history_turns == DEFAULT_SERVE_MAX_HISTORY_TURNS == 6
    assert parsed.max_body_bytes == DEFAULT_MAX_BODY_BYTES == 65536
    assert parsed.allow_remote is False
    assert parsed.device == "auto"

    standalone = build_parser().parse_args(
        ["--checkpoint", "w.pt", "--tokenizer-path", "v.json", "--allow-remote", "--host", "0.0.0.0"]
    )
    assert standalone.allow_remote is True
    assert standalone.host == "0.0.0.0"

    # Non-loopback host via CLI exits 2 without requiring torch.
    rc = chat_server.main(
        ["--checkpoint", "w.pt", "--tokenizer-path", "v.json", "--host", "0.0.0.0"]
    )
    assert rc == 2

    # `--help` exits 0 without requiring torch.
    env = {"PYTHONPATH": str(Path(__file__).resolve().parent.parent / "src")}
    proc = subprocess.run(
        [sys.executable, "-m", "inkcat.chat_server", "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    for flag in (
        "--checkpoint",
        "--tokenizer-path",
        "--preset",
        "--host",
        "--port",
        "--allow-remote",
        "--device",
        "--max-history-turns",
        "--seed",
    ):
        assert flag in proc.stdout


# ---------------------------------------------------------------------------
# Real PyTorch CPU end-to-end test (skips cleanly when torch is unavailable)
# ---------------------------------------------------------------------------


def test_web_chat_server_end_to_end_with_tiny_fp16_engine(monkeypatch, tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from inkcat.config import model_spec_payload
    from inkcat.model import InkcatForCausalLM

    monkeypatch.setitem(MODEL_PRESETS, TINY_SPEC.name, TINY_SPEC)
    vocab_path = _write_vocab(tmp_path)
    tokenizer = UnicodeCharTokenizer.from_file(vocab_path, target_vocab_size=TINY_SPEC.vocab_size)
    tok_hash = tokenizer_data_report(tokenizer)["tokenizer_sha256"]

    torch.manual_seed(101)
    model = InkcatForCausalLM(TINY_SPEC)
    state = {name: value.detach().clone() for name, value in model.state_dict().items()}

    full_ckpt = tmp_path / "checkpoint_step_000008.pt"
    torch.save(
        {
            "schema_version": "inkcat-t4-checkpoint-v1",
            "step": 8,
            "config": {"model_preset": TINY_SPEC.name},
            "model_spec": model_spec_payload(TINY_SPEC),
            "meta": {"resume_context": {"tokenizer_sha256": tok_hash}},
            "model_state_dict": state,
            "optimizer_state_dict": {"state": {}, "param_groups": []},
        },
        full_ckpt,
    )
    fp16_path = tmp_path / "model_fp16.pt"
    cfg_path = tmp_path / "model_config.json"
    runner.export_fp16_weights(
        checkpoint=full_ckpt,
        output=fp16_path,
        preset=TINY_SPEC.name,
        config_output=cfg_path,
    )

    original_load = torch.load
    load_calls: list[dict[str, Any]] = []

    def spy_load(*args: Any, **kwargs: Any) -> Any:
        load_calls.append(kwargs.copy())
        return original_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", spy_load)

    engine = chat_cli.ClassicalChatEngine(
        checkpoint=fp16_path,
        tokenizer_path=vocab_path,
        preset=TINY_SPEC.name,
        device="cpu",
        max_history_turns=6,
        seed=2027,
    )
    assert len(load_calls) == 1
    assert load_calls[0].get("weights_only") is True

    with _running_server(engine) as (host, port):
        # Health check
        status, _, raw = _http_request(host, port, "GET", "/api/health")
        assert status == 200
        health = json.loads(raw)
        assert health["status"] == "ok"
        assert health["preset"] == TINY_SPEC.name
        assert health["device"] == "cpu"
        assert health["ready"] is True
        assert health["history_turns"] == 0
        assert health["quality_passed"] is False

        # Chat request
        payload = json.dumps(
            {
                "message": "春風又綠江南岸",
                "temperature": 0.7,
                "top_k": 16,
                "top_p": 0.9,
                "repetition_penalty": 1.1,
                "max_new_tokens": 8,
            }
        ).encode("utf-8")
        status, headers, raw = _http_request(
            host,
            port,
            "POST",
            "/api/chat",
            body=payload,
            headers={"Content-Type": "application/json", "Content-Length": str(len(payload))},
        )
        assert status == 200
        assert headers["content-type"] == "application/json; charset=utf-8"
        assert headers["cache-control"] == "no-store"
        reply_data = json.loads(raw)
        assert isinstance(reply_data["reply"], str)
        assert isinstance(reply_data["eos_stopped"], bool)
        assert reply_data["history_turns"] == 1
        assert reply_data["latency_ms"] >= 0.0
        assert isinstance(reply_data["sampling_seed_hex"], str) and len(reply_data["sampling_seed_hex"]) == 16
        assert reply_data["quality_passed"] is False
        for metric_key in ("han_ratio", "rep4", "eos_stopped", "generated_tokens", "prompt_tokens"):
            assert metric_key in reply_data["metrics"]

        # Reset request
        status, _, raw = _http_request(
            host,
            port,
            "POST",
            "/api/reset",
            body=b"",
            headers={"Content-Length": "0"},
        )
        assert status == 200
        assert json.loads(raw) == {"status": "reset", "history_turns": 0}

        _, _, raw_h = _http_request(host, port, "GET", "/api/health")
        assert json.loads(raw_h)["history_turns"] == 0

        # Actual CPU engine, distinct browser sessions and per-session R22 seed
        # counters; neither page mutates the default direct API history.
        tokens = []
        for _ in range(2):
            sstatus, _, sraw = _http_request(host, port, "GET", "/api/session")
            assert sstatus == 200
            tokens.append(json.loads(sraw)["session_token"])
        replies = []
        receipt_payload = json.dumps({**json.loads(payload), "request_id": 1}).encode()
        for token in tokens:
            sstatus, _, sraw = _http_request(
                host, port, "POST", "/api/chat", body=receipt_payload,
                headers={"Content-Type": "application/json", "X-Inkcat-Session": token},
            )
            assert sstatus == 200
            replies.append(json.loads(sraw))
        assert replies[0]["sampling_seed_hex"] == replies[1]["sampling_seed_hex"]
        assert replies[0]["reply"] == replies[1]["reply"]
        assert [r["history_turns"] for r in replies] == [1, 1]
        assert engine.session.num_turns == 0
        sstatus, _, sraw = _http_request(
            host, port, "POST", "/api/chat", body=receipt_payload,
            headers={"Content-Type": "application/json", "X-Inkcat-Session": tokens[0]},
        )
        assert sstatus == 200 and json.loads(sraw) == replies[0]
        sstatus, _, _ = _http_request(host, port, "POST", "/api/reset", body=b"",
                                      headers={"X-Inkcat-Session": tokens[0]})
        assert sstatus == 200
        sstatus, _, sraw = _http_request(host, port, "POST", "/api/chat", body=payload,
            headers={"Content-Type": "application/json", "X-Inkcat-Session": tokens[0]})
        assert sstatus == 200
        assert json.loads(sraw)["sampling_seed_hex"] == replies[0]["sampling_seed_hex"]
        assert engine.session.num_turns == 0


@pytest.mark.parametrize("extra", [
    {"Host": "unrelated.invalid"},
    {"Origin": "http://unrelated.invalid"},
    {"Origin": "null"},
    {"Sec-Fetch-Site": "cross-site"},
])
def test_unrelated_request_authority_cannot_mutate_chat(extra):
    engine = _FakeChatEngine()
    body = b'{"message":"synthetic"}'
    with _running_server(engine) as (host,port):
        status, _, raw = _http_request(host,port,"POST","/api/chat",body=body,
            headers={"Content-Type":"application/json",**extra})
        assert status in (400,403,421) and "error" in json.loads(raw)
    assert engine.calls == [] and engine.session.num_turns == 0


@pytest.mark.parametrize("body", [
    b'{"message":"one","message":"two"}',
    b'{"message":"one","extra":NaN}',
    b'{"message":"one","temperature":1e999}',
    b'{"message":"\\ud800"}',
])
def test_strict_json_and_unicode_rejected_before_engine(body):
    engine = _FakeChatEngine()
    with _running_server(engine) as (host,port):
        status, _, raw = _http_request(host,port,"POST","/api/chat",body=body,
            headers={"Content-Type":"application/json"})
        assert status == 400 and "error" in json.loads(raw)
    assert engine.calls == []


def test_json_null_receives_400_instead_of_hanging():
    engine = _FakeChatEngine()
    with _running_server(engine) as (host,port):
        conn = http.client.HTTPConnection(host,port,timeout=.5)
        try:
            conn.request("POST","/api/chat",body=b"null",headers={"Content-Type":"application/json"})
            response = conn.getresponse()
            assert response.status == 400 and "error" in json.loads(response.read())
        except TimeoutError:
            pytest.fail("valid JSON null received no HTTP response")
        finally:
            conn.close()


def test_duplicate_lengths_and_get_body_rejected_before_engine():
    engine = _FakeChatEngine()
    with _running_server(engine) as (host,port):
        body=b'{"message":"one"}'
        conn=http.client.HTTPConnection(host,port,timeout=2)
        try:
            conn.putrequest("POST","/api/chat")
            conn.putheader("Content-Type","application/json")
            conn.putheader("Content-Length",str(len(body)))
            conn.putheader("Content-Length","0")
            conn.endheaders(body)
            response=conn.getresponse()
            assert response.status==400 and response.getheader("Connection")=="close"
            response.read()
        finally:
            conn.close()
        status,headers,_=_http_request(host,port,"GET","/api/health",body=b"unexpected")
        assert status==400 and headers["connection"]=="close"
    assert engine.calls==[]


def test_public_page_sessions_are_isolated_and_unknown_token_never_falls_back():
    engine=_FakeChatEngine()
    with _running_server(engine) as (host,port):
        def new():
            status,_,raw=_http_request(host,port,"GET","/api/session")
            assert status==200
            return json.loads(raw)["session_token"]
        a,b=new(),new()
        assert a!=b
        def chat(token, message):
            return _http_request(host,port,"POST","/api/chat",body=json.dumps({"message":message}).encode(),
                                 headers={"Content-Type":"application/json","X-Inkcat-Session":token})
        assert json.loads(chat(a,"A")[2])["history_turns"]==1
        assert json.loads(chat(b,"B")[2])["history_turns"]==1
        assert json.loads(chat(a,"A2")[2])["history_turns"]==2
        status,_,raw=_http_request(host,port,"POST","/api/reset",body=b"",
                                  headers={"X-Inkcat-Session":a})
        assert status==200 and json.loads(raw)["history_turns"]==0
        assert json.loads(chat(b,"B2")[2])["history_turns"]==2
        assert chat("unknown-token","not applied")[0] in (404,410)
    assert engine.session.num_turns==0
    assert len(engine.calls)==4


def test_non_json_mutation_is_rejected():
    engine=_FakeChatEngine()
    with _running_server(engine) as (host,port):
        status,_,_=_http_request(host,port,"POST","/api/chat",body=b'{"message":"one"}',
                                  headers={"Content-Type":"text/plain"})
        assert status==415
    assert engine.calls==[]


def test_invalid_engine_reply_is_a_finite_json_error(monkeypatch):
    engine=_FakeChatEngine()
    monkeypatch.setattr(engine,"reply",lambda *a,**k:{"reply":None,"metrics":{"latency":float("nan")}})
    with _running_server(engine) as (host,port):
        status,_,raw=_http_request(host,port,"POST","/api/chat",body=b'{"message":"one"}',
                                  headers={"Content-Type":"application/json"})
        assert status==500 and "error" in json.loads(raw)


def test_serve_impossible_budget_rejected_before_model(monkeypatch):
    monkeypatch.setattr(chat_server,"ClassicalChatEngine",lambda **kwargs:pytest.fail("model allocated"))
    args=build_parser().parse_args(["--checkpoint","missing","--tokenizer-path","missing",
                                    "--max-new-tokens","1000000000"])
    with pytest.raises(ValueError,match="context"):
        chat_server.run_serve(args)


def test_same_origin_page_token_and_nonrecursive_metadata():
    import re
    engine = _FakeChatEngine(preset="literal-__PROMPT_CHIPS__")
    with _running_server(engine) as (host,port):
        status,_,raw=_http_request(host,port,"GET","/")
        assert status==200
        page=raw.decode()
        assert "literal-__PROMPT_CHIPS__" in page
        match=re.search(r'const sessionToken = "([A-Za-z0-9_-]+)";',page)
        assert match is not None
        token=match.group(1)
        headers={"X-Inkcat-Session":token,"Origin":f"http://{host}:{port}",
                 "Sec-Fetch-Site":"same-origin","Content-Type":"application/json"}
        status,_,body=_http_request(host,port,"POST","/api/chat",body=b'{"message":"local"}',headers=headers)
        assert status==200 and json.loads(body)["history_turns"]==1
        # The browser page has its own history rather than changing the
        # backwards-compatible direct local API session.
        assert engine.session.num_turns==0
        status,_,body=_http_request(host,port,"GET","/api/health",headers={"X-Inkcat-Session":token})
        assert status==200 and json.loads(body)["history_turns"]==1
        assert 'const draft = input.value;' in page
        assert page.index('if (!resp.ok)') < page.index('appendMessage("user", message, null);')


def test_session_capacity_eviction_never_reuses_default_engine():
    engine=_FakeChatEngine()
    app=chat_server.ChatServerApp(engine)
    tokens=[app.new_session() for _ in range(chat_server._MAX_WEB_SESSIONS+1)]
    assert len(set(tokens))==len(tokens)
    with pytest.raises(ValueError,match="expired"):
        app.handle_chat({"message":"expired"},tokens[0])
    assert app.handle_chat({"message":"active"},tokens[-1])["history_turns"]==1
    assert engine.session.num_turns==0


def test_colab_serve_alias_dispatches_same_arguments(monkeypatch):
    captured=[]
    monkeypatch.setattr(chat_server,"run_serve",lambda args:captured.append(args) or 0)
    assert runner.main(["serve","--checkpoint","w.pt","--tokenizer-path","v.json","--port","0"])==0
    assert captured[0].port==0 and captured[0].checkpoint=="w.pt"
