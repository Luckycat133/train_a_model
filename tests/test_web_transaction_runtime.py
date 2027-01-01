"""Loopback HTTP and deterministic concurrent Web session regressions."""
from __future__ import annotations

import concurrent.futures
import json
import socket
import threading
import time

import pytest

from inkcat import chat_server
from test_chat_server import _FakeChatEngine, _http_request, _running_server


def _new(host, port):
    status, _, raw = _http_request(host, port, "GET", "/api/session")
    assert status == 200
    return json.loads(raw)["session_token"]


def _chat(host, port, token, message, request_id=None, **options):
    payload = {"message": message, **options}
    if request_id is not None:
        payload["request_id"] = request_id
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["X-Inkcat-Session"] = token
    status, _, raw = _http_request(host, port, "POST", "/api/chat", body=json.dumps(payload).encode(),
                                   headers=headers)
    return status, json.loads(raw)


def _health(host, port, token):
    headers = {"X-Inkcat-Session": token} if token is not None else {}
    status, _, raw = _http_request(host, port, "GET", "/api/health", headers=headers)
    return status, json.loads(raw)


def _reset(host, port, token):
    status, _, raw = _http_request(host, port, "POST", "/api/reset", body=b"",
                                   headers={"X-Inkcat-Session": token})
    return status, json.loads(raw)


@pytest.mark.parametrize("token_mode", [False, True])
@pytest.mark.parametrize("bad", ["nan", "invalid_reply", "wrong_reply", "raise"])
def test_invalid_response_does_not_commit_engine_mutation(token_mode, bad):
    class Broken(_FakeChatEngine):
        def reply(self, user_text, *, session=None, **kwargs):
            result = super().reply(user_text, session=session, **kwargs)
            if bad == "nan":
                result["metrics"]["han_ratio"] = float("nan")
            elif bad == "invalid_reply":
                result["reply"] = None
            elif bad == "wrong_reply":
                result["reply"] = "not the actual committed assistant message"
            else:
                raise RuntimeError("after draft mutation")
            return result

    engine = Broken()
    with _running_server(engine) as (host, port):
        token = _new(host, port) if token_mode else None
        status, _ = _chat(host, port, token, "春")
        assert status == 500
        status, health = _health(host, port, token)
        assert status == 200 and health["history_turns"] == 0
        assert engine.session.completed_turns == 0


def test_kwargs_only_backend_never_claims_isolated_page_sessions():
    class Legacy(_FakeChatEngine):
        def reply(self, user_text, **kwargs):
            return super().reply(user_text, **kwargs)

    engine = Legacy()
    with _running_server(engine) as (host, port):
        status, _, raw = _http_request(host, port, "GET", "/api/session")
        assert status == 501 and "isolated" in json.loads(raw)["error"]
        assert _chat(host, port, None, "legacy")[0] == 200
        status, _, page = _http_request(host, port, "GET", "/")
        assert status == 200 and "共享默认会话" in page.decode()


def test_stateless_explicit_backend_must_actually_commit_one_draft_turn():
    class Ignoring(_FakeChatEngine):
        def reply(self, user_text, *, session=None, **kwargs):
            # Deliberately ignores the supplied session: retained count=0
            # cannot by itself prove the backend honored the session.
            return super().reply(user_text, session=None, **kwargs)

    engine = Ignoring(max_history_turns=0)
    with _running_server(engine) as (host, port):
        token = _new(host, port)
        assert _chat(host, port, token, "ignored")[0] == 500
        assert _health(host, port, token)[1]["history_turns"] == 0


@pytest.mark.parametrize("history_limit", [0, 6])
def test_same_request_receipt_replays_without_generation_and_old_ids_fail(history_limit):
    engine = _FakeChatEngine(max_history_turns=history_limit)
    with _running_server(engine) as (host, port):
        a, b = _new(host, port), _new(host, port)
        status, first = _chat(host, port, a, "春", 1)
        assert status == 200 and first["next_request_id"] == 2
        assert _chat(host, port, a, "春", 1) == (200, first)
        assert _chat(host, port, a, "changed", 1)[0] == 409
        assert _chat(host, port, a, "gap", 3)[0] == 409
        assert _chat(host, port, b, "other", 1)[0] == 200
        assert _chat(host, port, a, "秋", 2)[0] == 200
        assert _chat(host, port, a, "春", 1)[0] == 409
        status, replay_reset = _reset(host, port, a)
        assert status == 200 and replay_reset["next_request_id"] == 4
        assert _chat(host, port, a, "秋", 2)[0] == 409
        assert _chat(host, port, a, "new", 4)[0] == 200
    assert len(engine.calls) == 4 and engine.session.completed_turns == 0


class _GateEngine(_FakeChatEngine):
    def __init__(self):
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()

    def reply(self, user_text, *, session=None, **kwargs):
        if user_text == "blocked":
            self.started.set()
            if not self.release.wait(5):
                raise RuntimeError("test gate timed out")
        return super().reply(user_text, session=session, **kwargs)


def test_registry_health_new_page_and_reset_not_blocked_by_generation():
    engine = _GateEngine()
    with _running_server(engine) as (host, port), concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        a, b = _new(host, port), _new(host, port)
        first = pool.submit(_chat, host, port, a, "blocked", 1)
        try:
            assert engine.started.wait(2)
            assert pool.submit(_health, host, port, b).result(timeout=.7)[0] == 200
            assert pool.submit(_new, host, port).result(timeout=.7)
            status, reset = pool.submit(_reset, host, port, a).result(timeout=.7)
            assert status == 200 and reset["history_turns"] == 0
        finally:
            engine.release.set()
        assert first.result(timeout=2)[0] == 409
        assert _health(host, port, a)[1]["history_turns"] == 0


def test_pending_admission_is_bounded_but_health_remains_responsive(monkeypatch):
    monkeypatch.setattr(chat_server, "_MAX_CHAT_REQUESTS", 1, raising=False)
    engine = _GateEngine()
    with _running_server(engine) as (host, port), concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        a, b = _new(host, port), _new(host, port)
        first = pool.submit(_chat, host, port, a, "blocked", 1)
        try:
            assert engine.started.wait(2)
            assert pool.submit(_chat, host, port, b, "excess", 1).result(timeout=.7)[0] == 503
            assert pool.submit(_health, host, port, b).result(timeout=.7)[0] == 200
        finally:
            engine.release.set()
        assert first.result(timeout=2)[0] == 200
        assert _chat(host, port, b, "retry", 1)[0] == 200
    assert len(engine.calls) == 2


def test_active_session_is_pinned_during_lru_eviction(monkeypatch):
    monkeypatch.setattr(chat_server, "_MAX_WEB_SESSIONS", 2)
    engine = _GateEngine()
    with _running_server(engine) as (host, port), concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        active, idle = _new(host, port), _new(host, port)
        first = pool.submit(_chat, host, port, active, "blocked", 1)
        try:
            assert engine.started.wait(2)
            fresh = pool.submit(_new, host, port).result(timeout=.7)
            assert fresh not in (active, idle)
            assert _health(host, port, idle)[0] == 410
        finally:
            engine.release.set()
        assert first.result(timeout=2)[0] == 200
        assert _health(host, port, active)[1]["history_turns"] == 1


def test_http_connection_threads_bounded_and_capacity_recovers(monkeypatch):
    monkeypatch.setattr(chat_server, "_MAX_HTTP_CONNECTIONS", 2, raising=False)
    accepted = threading.Semaphore(0)
    original = chat_server._ChatRequestHandler.setup

    def setup(self):
        original(self)
        accepted.release()

    monkeypatch.setattr(chat_server._ChatRequestHandler, "setup", setup)
    with _running_server(_FakeChatEngine()) as (host, port):
        sockets = []
        try:
            for _ in range(2):
                peer = socket.create_connection((host, port), timeout=2)
                sockets.append(peer)
                peer.sendall(b"GET /api/health HTTP/1.1\r\n")
                assert accepted.acquire(timeout=2)
            assert _http_request(host, port, "GET", "/api/health")[0] == 503
        finally:
            for peer in sockets:
                peer.close()
        until = time.monotonic() + 2
        while True:
            status, _, _ = _http_request(host, port, "GET", "/api/health")
            if status == 200:
                break
            assert status == 503 and time.monotonic() < until
            time.sleep(.01)


def test_page_has_retry_receipt_and_clear_recovery_copy():
    with _running_server(_FakeChatEngine()) as (host, port):
        _, _, raw = _http_request(host, port, "GET", "/")
        page = raw.decode()
        assert "request_id" in page and "next_request_id" in page
        assert "重试上一轮" in page and "pendingRequest" in page


def test_lost_http_reply_replays_same_commit_without_second_generation():
    engine = _GateEngine()
    with _running_server(engine) as (host, port):
        token = _new(host, port)
        payload = b'{"message":"blocked","request_id":1}'
        peer = socket.create_connection((host, port), timeout=2)
        try:
            peer.sendall(
                f"POST /api/chat HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\n"
                f"X-Inkcat-Session: {token}\r\nContent-Length: {len(payload)}\r\n\r\n".encode() + payload
            )
            assert engine.started.wait(2)
        finally:
            peer.close()
            engine.release.set()
        status, response = _chat(host, port, token, "blocked", 1)
        assert status == 200 and response["request_id"] == 1
        assert _health(host, port, token)[1]["history_turns"] == 1
        assert len(engine.calls) == 1


def test_concurrent_duplicate_and_reset_fence_queued_requests():
    engine = _GateEngine()
    with _running_server(engine) as (host, port), concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        a, b = _new(host, port), _new(host, port)
        first = pool.submit(_chat, host, port, a, "blocked", 1)
        try:
            assert engine.started.wait(2)
            duplicate = pool.submit(_chat, host, port, a, "blocked", 1)
            pending = pool.submit(_chat, host, port, b, "queued", 1)
            assert pool.submit(_reset, host, port, b).result(timeout=.7)[0] == 200
        finally:
            engine.release.set()
        assert first.result(timeout=2) == duplicate.result(timeout=2)
        assert pending.result(timeout=2)[0] == 409
        assert len(engine.calls) == 1 and _health(host, port, b)[1]["history_turns"] == 0


def test_closed_app_discards_running_and_queued_drafts():
    engine = _GateEngine()
    app = chat_server.ChatServerApp(engine)
    a, b = app.new_session(), app.new_session()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(app.handle_chat, {"message": "blocked", "request_id": 1}, a)
        try:
            assert engine.started.wait(2)
            second = pool.submit(app.handle_chat, {"message": "queued", "request_id": 1}, b)
            app.close()
        finally:
            engine.release.set()
        for future in (first, second):
            with pytest.raises(RuntimeError, match="closing"):
                future.result(timeout=2)
        assert len(engine.calls) == 1
        assert all(record.session.completed_turns == 0 for record in app._sessions.values())
