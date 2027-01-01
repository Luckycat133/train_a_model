"""Zero-external-dependency local Web Chat Playground for Inkcat 0.2.

Pure-stdlib HTTP server (``http.server``, ``json``, ``threading``, ``html``,
``ipaddress``, ``secrets``) serving an offline Classical Chinese ink-wash
minimal chat UI and JSON API backed by :class:`inkcat.chat_cli.ClassicalChatEngine`.

Imports and runs without ``torch`` when backed by any engine implementing
``.reply(...)`` and ``.reset()``. Real model inference uses lazy-torch loading
via :class:`ClassicalChatEngine` (``allow_mps=True``, strict ``weights_only=True``).
"""
from __future__ import annotations

import argparse
import html
import inspect
import ipaddress
import json
import math
import re
import secrets
import socket
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional
from urllib.parse import urlsplit

from .chat_cli import (
    DEFAULT_CHAT_MAX_NEW_TOKENS,
    DEFAULT_CHAT_REPETITION_PENALTY,
    DEFAULT_CHAT_TEMPERATURE,
    DEFAULT_CHAT_TOP_K,
    DEFAULT_CHAT_TOP_P,
    ClassicalChatEngine,
    ChatSession,
    _validate_nonblank_text,
    _validate_max_history_turns,
)
from .config import MODEL_PRESETS
from .data import parse_strict_json
from .evaluation import validate_generation_options
from .randomness import validate_seed

DEFAULT_SERVER_HOST = "127.0.0.1"
DEFAULT_SERVER_PORT = 8765
DEFAULT_MAX_BODY_BYTES = 65536
DEFAULT_SERVE_MAX_HISTORY_TURNS = 6
_MAX_WEB_SESSIONS = 64
_MAX_CHAT_REQUESTS = 8
_MAX_HTTP_CONNECTIONS = 32
_MAX_REQUEST_ID = 2**53 - 1
_REQUEST_TIMEOUT_SECONDS = 15.0
_BODY_ERROR = object()


class _SessionExpired(ValueError):
    pass


class _SessionConflict(ValueError):
    pass


class _ServerBusy(RuntimeError):
    pass


@dataclass
class _WebSession:
    session: ChatSession
    sequence: int = 0
    reset_revision: int = 0
    pins: int = 0
    receipt: Optional[tuple[int, tuple, bytes]] = None


DEFAULT_PROMPT_CHIPS: tuple[tuple[str, str], ...] = (
    ("文言聊天", "子曰：学而时习之，不亦说乎？请以古风简答。"),
    ("写诗", "请作七言绝句一首，题为《秋江夜泊》。"),
    ("改诗", "润色下句：春风吹绿江南岸，明月照亮旧城楼。"),
    ("文言写作", "仿欧阳修笔法，写一段书斋记事。"),
)

_SECURITY_HEADERS: tuple[tuple[str, str], ...] = (
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
    ("Referrer-Policy", "no-referrer"),
    ("Cross-Origin-Resource-Policy", "same-origin"),
    ("Cross-Origin-Opener-Policy", "same-origin"),
    ("Permissions-Policy", "camera=(), geolocation=(), microphone=()"),
)


def _strip_ipv6_brackets(host: str) -> str:
    if host.startswith("[") and host.endswith("]"):
        return host[1:-1]
    return host


def is_loopback_host(host: str) -> bool:
    """Return True when ``host`` strictly refers to a loopback address."""
    if not isinstance(host, str):
        return False
    cleaned = host.strip()
    if not cleaned:
        return False
    if cleaned.lower() == "localhost":
        return True
    try:
        addr = ipaddress.ip_address(_strip_ipv6_brackets(cleaned))
    except ValueError:
        return False
    return addr.is_loopback


def validate_bind_host(host: str, *, allow_remote: bool = False) -> str:
    """Validate HTTP bind host; refuse non-loopback hosts unless ``allow_remote``."""
    if not isinstance(host, str) or not host.strip():
        raise ValueError("host must be a nonblank string")
    cleaned = _strip_ipv6_brackets(host.strip())
    if not allow_remote and not is_loopback_host(cleaned):
        raise ValueError(
            f"refusing to bind to non-loopback host {host!r} without explicit --allow-remote"
        )
    return cleaned


def _validate_port(port: int) -> int:
    if type(port) is not int or not (0 <= port <= 65535):
        raise ValueError("port must be an integer in [0, 65535]")
    return port


def _validate_max_body_bytes(max_body_bytes: int) -> int:
    if type(max_body_bytes) is not int or max_body_bytes <= 0:
        raise ValueError("max_body_bytes must be a positive integer")
    return max_body_bytes


def _extract_int_param(payload: dict[str, Any], name: str, default: int) -> int:
    if name not in payload or payload[name] is None:
        return default
    value = payload[name]
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    return value


def _extract_float_param(payload: dict[str, Any], name: str, default: float) -> float:
    if name not in payload or payload[name] is None:
        return default
    value = payload[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (ValueError, OverflowError):
        raise ValueError(f"{name} must be a finite number") from None
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _normalized_host(host: str) -> str:
    try:
        return ipaddress.ip_address(host).compressed
    except ValueError:
        if not re.fullmatch(r"[A-Za-z0-9.-]+", host):
            raise ValueError("invalid HTTP host") from None
        return host.lower()


def _authority(value: str) -> tuple[str, int]:
    if not value or any(ch.isspace() or ord(ch) < 32 or ch in "/?#@,\\" for ch in value):
        raise ValueError("invalid HTTP authority")
    parsed = urlsplit("//" + value)
    if not parsed.hostname or parsed.path or parsed.query or parsed.fragment or parsed.username is not None:
        raise ValueError("invalid HTTP authority")
    return _normalized_host(parsed.hostname), parsed.port if parsed.port is not None else 80


def _json_bytes(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")


def _engine_history_turns(engine: Any) -> int:
    session = getattr(engine, "session", None)
    if session is not None and hasattr(session, "num_turns"):
        return int(session.num_turns)
    return 0


def _engine_max_history_turns(engine: Any) -> int:
    session = getattr(engine, "session", None)
    if session is not None and hasattr(session, "max_history_turns"):
        return int(session.max_history_turns)
    return DEFAULT_SERVE_MAX_HISTORY_TURNS


def _render_prompt_chips_html() -> str:
    parts: list[str] = []
    for label, prompt in DEFAULT_PROMPT_CHIPS:
        safe_label = html.escape(label, quote=True)
        safe_prompt = html.escape(prompt, quote=True)
        parts.append(
            f'<button type="button" class="chip" data-prompt="{safe_prompt}">'
            f'<span class="chip-tag">{safe_label}</span>'
            f'<span class="chip-text">{safe_prompt}</span>'
            f"</button>"
        )
    return "\n          ".join(parts)


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-Hans">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <title>灵猫墨韵 Inkcat 0.2 · 古典汉语本地对话</title>
  <style nonce="__CSP_NONCE__">
    :root {
      --bg-paper-light: #f6f3eb;
      --bg-surface-light: #fdfbf6;
      --bg-subtle-light: #ece6d9;
      --ink-primary-light: #1c1b18;
      --ink-secondary-light: #555046;
      --border-light: #8a8172;
      --border-soft-light: #c9c0b0;
      --accent-light: #9e2a2b;
      --accent-hover-light: #7f1f20;
      --accent-ink-light: #ffffff;
      --jade-light: #2d5a56;
      --jade-bg-light: #e5efed;
      --warn-ink-light: #7a3e00;
      --warn-bg-light: #f7ead7;
      --error-ink-light: #8b1e1e;
      --error-bg-light: #fae8e8;
      --bubble-user-light: #ebe5d8;
      --bubble-assistant-light: #fdfbf6;
      --scroll-thumb-light: #756d60;
      --scroll-track-light: #e9e3d5;
      --focus-light: #9e2a2b;

      --bg-paper-dark: #141412;
      --bg-surface-dark: #1d1c19;
      --bg-subtle-dark: #272520;
      --ink-primary-dark: #ede8dc;
      --ink-secondary-dark: #b9b1a2;
      --border-dark: #7d7669;
      --border-soft-dark: #3f3b34;
      --accent-dark: #e06c64;
      --accent-hover-dark: #ea837c;
      --accent-ink-dark: #141412;
      --jade-dark: #7fb9b3;
      --jade-bg-dark: #1d2d2b;
      --warn-ink-dark: #f2be7e;
      --warn-bg-dark: #2f2416;
      --error-ink-dark: #f49c9c;
      --error-bg-dark: #351d1d;
      --bubble-user-dark: #28251f;
      --bubble-assistant-dark: #1d1c19;
      --scroll-thumb-dark: #8e8678;
      --scroll-track-dark: #1f1e1a;
      --focus-dark: #f08981;

      --bg-paper: var(--bg-paper-light);
      --bg-surface: var(--bg-surface-light);
      --bg-subtle: var(--bg-subtle-light);
      --ink-primary: var(--ink-primary-light);
      --ink-secondary: var(--ink-secondary-light);
      --border: var(--border-light);
      --border-soft: var(--border-soft-light);
      --accent: var(--accent-light);
      --accent-hover: var(--accent-hover-light);
      --accent-ink: var(--accent-ink-light);
      --jade: var(--jade-light);
      --jade-bg: var(--jade-bg-light);
      --warn-ink: var(--warn-ink-light);
      --warn-bg: var(--warn-bg-light);
      --error-ink: var(--error-ink-light);
      --error-bg: var(--error-bg-light);
      --bubble-user: var(--bubble-user-light);
      --bubble-assistant: var(--bubble-assistant-light);
      --scroll-thumb: var(--scroll-thumb-light);
      --scroll-track: var(--scroll-track-light);
      --focus-ring: var(--focus-light);

      color-scheme: light dark;
      accent-color: var(--accent);
      font-family: "Songti SC", "STSong", "Noto Serif CJK SC", "Source Han Serif SC", "PingFang SC", Georgia, serif;
    }

    @media (prefers-color-scheme: dark) {
      :root {
        --bg-paper: var(--bg-paper-dark);
        --bg-surface: var(--bg-surface-dark);
        --bg-subtle: var(--bg-subtle-dark);
        --ink-primary: var(--ink-primary-dark);
        --ink-secondary: var(--ink-secondary-dark);
        --border: var(--border-dark);
        --border-soft: var(--border-soft-dark);
        --accent: var(--accent-dark);
        --accent-hover: var(--accent-hover-dark);
        --accent-ink: var(--accent-ink-dark);
        --jade: var(--jade-dark);
        --jade-bg: var(--jade-bg-dark);
        --warn-ink: var(--warn-ink-dark);
        --warn-bg: var(--warn-bg-dark);
        --error-ink: var(--error-ink-dark);
        --error-bg: var(--error-bg-dark);
        --bubble-user: var(--bubble-user-dark);
        --bubble-assistant: var(--bubble-assistant-dark);
        --scroll-thumb: var(--scroll-thumb-dark);
        --scroll-track: var(--scroll-track-dark);
        --focus-ring: var(--focus-dark);
      }
    }

    @supports (color: light-dark(white, black)) {
      :root {
        --bg-paper: light-dark(var(--bg-paper-light), var(--bg-paper-dark));
        --bg-surface: light-dark(var(--bg-surface-light), var(--bg-surface-dark));
        --bg-subtle: light-dark(var(--bg-subtle-light), var(--bg-subtle-dark));
        --ink-primary: light-dark(var(--ink-primary-light), var(--ink-primary-dark));
        --ink-secondary: light-dark(var(--ink-secondary-light), var(--ink-secondary-dark));
        --border: light-dark(var(--border-light), var(--border-dark));
        --border-soft: light-dark(var(--border-soft-light), var(--border-soft-dark));
        --accent: light-dark(var(--accent-light), var(--accent-dark));
        --accent-hover: light-dark(var(--accent-hover-light), var(--accent-hover-dark));
        --accent-ink: light-dark(var(--accent-ink-light), var(--accent-ink-dark));
        --jade: light-dark(var(--jade-light), var(--jade-dark));
        --jade-bg: light-dark(var(--jade-bg-light), var(--jade-bg-dark));
        --warn-ink: light-dark(var(--warn-ink-light), var(--warn-ink-dark));
        --warn-bg: light-dark(var(--warn-bg-light), var(--warn-bg-dark));
        --error-ink: light-dark(var(--error-ink-light), var(--error-ink-dark));
        --error-bg: light-dark(var(--error-bg-light), var(--error-bg-dark));
        --bubble-user: light-dark(var(--bubble-user-light), var(--bubble-user-dark));
        --bubble-assistant: light-dark(var(--bubble-assistant-light), var(--bubble-assistant-dark));
        --scroll-thumb: light-dark(var(--scroll-thumb-light), var(--scroll-thumb-dark));
        --scroll-track: light-dark(var(--scroll-track-light), var(--scroll-track-dark));
        --focus-ring: light-dark(var(--focus-light), var(--focus-dark));
      }
    }

    *, *::before, *::after {
      box-sizing: border-box;
    }

    html, body {
      margin: 0;
      padding: 0;
      min-height: 100%;
      background-color: var(--bg-paper);
      color: var(--ink-primary);
      line-height: 1.65;
    }

    .visually-hidden:where(:not(:focus-within, :active)) {
      position: absolute !important;
      clip-path: inset(50%) !important;
      overflow: hidden !important;
      width: 1px !important;
      height: 1px !important;
      margin: -1px !important;
      padding: 0 !important;
      border: 0 !important;
      white-space: nowrap !important;
    }

    .skip-link:focus-visible {
      position: fixed;
      inset-block-start: 0.75rem;
      inset-inline-start: 0.75rem;
      z-index: 100;
      padding: 0.6rem 1rem;
      background: var(--accent);
      color: var(--accent-ink);
      text-decoration: none;
      border-radius: 6px;
      font-weight: 600;
    }

    :where(a:any-link, button, input, textarea):focus-visible {
      outline: 2px solid var(--focus-ring);
      outline-offset: 2px;
    }

    .app-shell {
      display: grid;
      grid-template-rows: auto 1fr;
      min-height: 100dvh;
      max-width: 1180px;
      margin-inline: auto;
      padding-inline: 1rem;
      padding-block: 1rem;
      gap: 1rem;
    }

    .topbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 0.75rem 1rem;
      padding: 0.9rem 1.2rem;
      background-color: var(--bg-surface);
      border: 1px solid var(--border-soft);
      border-radius: 12px;
    }

    .brand {
      display: flex;
      align-items: center;
      gap: 0.75rem;
    }

    .seal {
      display: inline-grid;
      place-items: center;
      inline-size: 2.4rem;
      block-size: 2.4rem;
      border-radius: 6px;
      border: 2px solid var(--accent);
      color: var(--accent);
      font-weight: 700;
      font-size: 1.05rem;
      letter-spacing: 0.04em;
      flex-shrink: 0;
    }

    .brand-title {
      margin: 0;
      font-size: 1.25rem;
      font-weight: 700;
      letter-spacing: 0.04em;
    }

    .brand-subtitle {
      margin: 0;
      font-size: 0.88rem;
      color: var(--ink-secondary);
    }

    .status-strip {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 0.5rem;
      font-family: ui-monospace, "SFMono-Regular", Menlo, Monaco, Consolas, monospace;
      font-size: 0.78rem;
    }

    .badge {
      display: inline-flex;
      align-items: center;
      gap: 0.35rem;
      padding: 0.25rem 0.6rem;
      border-radius: 999px;
      border: 1px solid var(--border-soft);
      background-color: var(--bg-subtle);
      color: var(--ink-primary);
    }

    .badge-preview {
      border-color: var(--warn-ink);
      background-color: var(--warn-bg);
      color: var(--warn-ink);
      font-weight: 600;
    }

    .badge-ready {
      border-color: var(--jade);
      background-color: var(--jade-bg);
      color: var(--jade);
      font-weight: 600;
    }

    .workspace {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 290px;
      gap: 1rem;
      min-height: 0;
    }

    .chat-panel {
      display: grid;
      grid-template-rows: auto 1fr auto;
      gap: 0.75rem;
      min-height: 0;
      background-color: var(--bg-surface);
      border: 1px solid var(--border-soft);
      border-radius: 12px;
      padding: 1rem;
    }

    .chips-region {
      display: flex;
      flex-direction: column;
      gap: 0.45rem;
    }

    .section-heading {
      margin: 0;
      font-size: 0.92rem;
      color: var(--ink-secondary);
      font-weight: 600;
      letter-spacing: 0.03em;
    }

    .chips-grid {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 0.5rem;
    }

    .chip {
      display: flex;
      flex-direction: column;
      align-items: flex-start;
      gap: 0.2rem;
      text-align: start;
      min-block-size: 2.75rem;
      padding: 0.55rem 0.75rem;
      border-radius: 8px;
      border: 1px solid var(--border-soft);
      background-color: var(--bg-paper);
      color: var(--ink-primary);
      font: inherit;
      font-size: 0.88rem;
      cursor: pointer;
    }

    .chip:hover {
      border-color: var(--accent);
      background-color: var(--bg-subtle);
    }

    .chip-tag {
      font-size: 0.75rem;
      font-weight: 700;
      color: var(--accent);
      letter-spacing: 0.06em;
    }

    .chip-text {
      color: var(--ink-primary);
      overflow: hidden;
      display: -webkit-box;
      -webkit-line-clamp: 2;
      -webkit-box-orient: vertical;
    }

    .transcript {
      overflow-y: auto;
      min-block-size: 240px;
      max-block-size: 56dvh;
      padding: 0.75rem;
      border-radius: 10px;
      border: 1px solid var(--border-soft);
      background-color: var(--bg-paper);
      display: flex;
      flex-direction: column;
      gap: 0.85rem;
      scrollbar-width: thin;
      scrollbar-color: var(--scroll-thumb) var(--scroll-track);
    }

    @supports not (scrollbar-color: auto) {
      .transcript {
        scrollbar-width: auto;
      }
      .transcript::-webkit-scrollbar {
        width: 10px;
        height: 10px;
      }
      .transcript::-webkit-scrollbar-thumb {
        background: var(--scroll-thumb);
        border-radius: 6px;
      }
      .transcript::-webkit-scrollbar-track {
        background: var(--scroll-track);
      }
    }

    .empty-state {
      margin: auto;
      text-align: center;
      color: var(--ink-secondary);
      padding: 1.5rem 1rem;
      max-width: 34ch;
    }

    .empty-state p {
      margin: 0.3rem 0;
    }

    .message {
      display: flex;
      flex-direction: column;
      gap: 0.45rem;
      padding: 0.8rem 0.95rem;
      border-radius: 10px;
      border: 1px solid var(--border-soft);
      max-width: 92%;
    }

    .message-user {
      align-self: flex-end;
      background-color: var(--bubble-user);
    }

    .message-assistant {
      align-self: flex-start;
      background-color: var(--bubble-assistant);
    }

    .message-role {
      font-size: 0.78rem;
      font-weight: 700;
      color: var(--ink-secondary);
      letter-spacing: 0.05em;
    }

    .message-assistant .message-role {
      color: var(--accent);
    }

    .message-body {
      margin: 0;
      white-space: pre-wrap;
      word-break: break-word;
      font-size: 1rem;
    }

    .metrics-row {
      display: flex;
      flex-wrap: wrap;
      gap: 0.35rem;
      padding-block-start: 0.3rem;
      border-top: 1px dashed var(--border-soft);
      font-family: ui-monospace, "SFMono-Regular", Menlo, Monaco, Consolas, monospace;
      font-size: 0.72rem;
    }

    .metric-pill {
      display: inline-flex;
      align-items: center;
      padding: 0.15rem 0.45rem;
      border-radius: 999px;
      border: 1px solid var(--border-soft);
      background-color: var(--bg-subtle);
      color: var(--ink-secondary);
    }

    .metric-pill-preview {
      border-color: var(--warn-ink);
      background-color: var(--warn-bg);
      color: var(--warn-ink);
    }

    .error-banner {
      display: flex;
      align-items: center;
      gap: 0.5rem;
      padding: 0.65rem 0.85rem;
      border-radius: 8px;
      border: 1px solid var(--error-ink);
      background-color: var(--error-bg);
      color: var(--error-ink);
      font-size: 0.9rem;
    }

    .error-banner[hidden] {
      display: none;
    }

    .composer-form {
      display: flex;
      flex-direction: column;
      gap: 0.55rem;
    }

    .composer-label-row {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 0.5rem;
    }

    .composer-hint {
      font-size: 0.8rem;
      color: var(--ink-secondary);
    }

    .composer-input {
      width: 100%;
      min-block-size: 4.5rem;
      max-block-size: 12rem;
      resize: vertical;
      padding: 0.7rem 0.85rem;
      border-radius: 8px;
      border: 1px solid var(--border);
      background-color: var(--bg-paper);
      color: var(--ink-primary);
      font: inherit;
      font-size: max(1rem, 1em);
      line-height: 1.55;
    }

    .composer-actions {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 0.6rem;
    }

    .live-status {
      font-size: 0.82rem;
      color: var(--ink-secondary);
    }

    .btn-group {
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
    }

    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      min-block-size: 2.75rem;
      min-inline-size: 5.5rem;
      padding: 0.55rem 1.05rem;
      border-radius: 8px;
      border: 1px solid var(--border);
      background-color: var(--bg-subtle);
      color: var(--ink-primary);
      font: inherit;
      font-size: 0.95rem;
      font-weight: 600;
      cursor: pointer;
    }

    .btn:hover:not(:disabled) {
      border-color: var(--ink-primary);
    }

    .btn-primary {
      border-color: var(--accent);
      background-color: var(--accent);
      color: var(--accent-ink);
    }

    .btn-primary:hover:not(:disabled) {
      border-color: var(--accent-hover);
      background-color: var(--accent-hover);
    }

    .btn:disabled {
      opacity: 0.6;
      cursor: not-allowed;
    }

    .controls-panel {
      display: flex;
      flex-direction: column;
      gap: 0.9rem;
      padding: 1rem;
      background-color: var(--bg-surface);
      border: 1px solid var(--border-soft);
      border-radius: 12px;
      align-self: start;
    }

    .controls-fieldset {
      margin: 0;
      padding: 0;
      border: 0;
      display: flex;
      flex-direction: column;
      gap: 0.9rem;
    }

    .controls-legend {
      font-size: 0.95rem;
      font-weight: 700;
      margin-block-end: 0.35rem;
      letter-spacing: 0.04em;
    }

    .control-group {
      display: flex;
      flex-direction: column;
      gap: 0.3rem;
    }

    .control-header {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 0.5rem;
      font-size: 0.88rem;
    }

    .control-output {
      font-family: ui-monospace, "SFMono-Regular", Menlo, Monaco, Consolas, monospace;
      font-size: 0.82rem;
      color: var(--accent);
      font-weight: 600;
    }

    .control-range {
      width: 100%;
      min-block-size: 2rem;
      cursor: pointer;
    }

    .control-number {
      width: 100%;
      min-block-size: 2.5rem;
      padding: 0.45rem 0.65rem;
      border-radius: 6px;
      border: 1px solid var(--border);
      background-color: var(--bg-paper);
      color: var(--ink-primary);
      font: inherit;
      font-size: max(1rem, 1em);
      font-family: ui-monospace, "SFMono-Regular", Menlo, Monaco, Consolas, monospace;
    }

    @supports not (accent-color: auto) {
      .control-range {
        -webkit-appearance: none;
        appearance: none;
        background: transparent;
      }
      .control-range::-webkit-slider-runnable-track {
        height: 6px;
        border-radius: 999px;
        background: var(--border-soft);
      }
      .control-range::-webkit-slider-thumb {
        -webkit-appearance: none;
        appearance: none;
        width: 18px;
        height: 18px;
        margin-top: -6px;
        border-radius: 50%;
        background: var(--accent);
        border: 2px solid var(--bg-surface);
      }
    }

    .meta-note {
      margin: 0;
      padding-block-start: 0.7rem;
      border-top: 1px solid var(--border-soft);
      font-size: 0.8rem;
      color: var(--ink-secondary);
    }

    @media (max-width: 860px) {
      .workspace {
        grid-template-columns: minmax(0, 1fr);
      }
      .chips-grid {
        grid-template-columns: minmax(0, 1fr);
      }
    }

    @media (pointer: coarse) {
      .btn, .chip {
        min-block-size: 3rem;
      }
    }

    @media (forced-colors: active) {
      .topbar, .chat-panel, .controls-panel, .transcript, .message, .chip, .btn, .badge, .metric-pill {
        border: 1px solid CanvasText;
      }
      :where(a:any-link, button, input, textarea):focus-visible {
        outline: 3px solid Highlight;
      }
    }
  </style>
</head>
<body>
  <a href="#chat-input" class="skip-link visually-hidden">跳至输入框</a>
  <div class="app-shell">
    <header class="topbar">
      <div class="brand">
        <span class="seal" aria-hidden="true">墨韵</span>
        <div>
          <h1 class="brand-title">灵猫墨韵 Inkcat 0.2</h1>
          <p class="brand-subtitle">古典汉语本地对话试验台 · 离线单机运行</p>
        </div>
      </div>
      <div class="status-strip" aria-label="运行状态">
        <span class="badge badge-ready" id="status-badge">状态: 就绪</span>
        <span class="badge" id="preset-badge">预设: __PRESET__</span>
        <span class="badge" id="device-badge">设备: __DEVICE__</span>
        <span class="badge" id="turns-badge">轮次: 0/__MAX_HISTORY_TURNS__</span>
        <span class="badge badge-preview" id="preview-badge">预览 · quality_passed: false</span>
      </div>
    </header>

    <div class="workspace">
      <main class="chat-panel" aria-label="对话区域">
        <section class="chips-region" aria-labelledby="chips-heading">
          <h2 id="chips-heading" class="section-heading">示例题笺（点击即填）</h2>
          <div class="chips-grid" id="prompt-chips">
          __PROMPT_CHIPS__
          </div>
        </section>

        <div class="transcript" id="transcript" role="log" aria-live="polite" aria-label="对话记录">
          <div class="empty-state" id="empty-state">
            <p>墨池初研，静候佳句。</p>
            <p>可点选上方题笺，或直接键入文言问句、赋诗与润色之嘱。</p>
          </div>
        </div>

        <div class="error-banner" id="error-banner" role="alert" hidden>
          <span aria-hidden="true">[!]</span>
          <span id="error-text"></span>
        </div>

        <form class="composer-form" id="chat-form" action="/api/chat" method="post" novalidate>
          <div class="composer-label-row">
            <label for="chat-input" class="section-heading">输入文言或诗题</label>
            <span class="composer-hint" id="composer-hint">Enter 发送（兼容中文输入法），Shift+Enter 换行</span>
          </div>
          <textarea
            id="chat-input"
            name="message"
            class="composer-input"
            rows="3"
            placeholder="例如：请作七言绝句一首，题为《秋江夜泊》。"
            aria-describedby="composer-hint"
            enterkeyhint="send"
            required
          ></textarea>
          <div class="composer-actions">
            <span class="live-status" id="live-status" role="status" aria-live="polite">待命</span>
            <div class="btn-group">
              <button type="button" class="btn" id="reset-button">重置对话</button>
              <button type="submit" class="btn btn-primary" id="send-button">发送</button>
            </div>
          </div>
        </form>
      </main>

      <aside class="controls-panel" aria-label="采样与会话参数">
        <fieldset class="controls-fieldset">
          <legend class="controls-legend">采样参数</legend>

          <div class="control-group">
            <div class="control-header">
              <label for="param-temperature">温度 (temperature)</label>
              <output id="out-temperature" for="param-temperature" class="control-output">__DEFAULT_TEMPERATURE__</output>
            </div>
            <input
              type="range"
              id="param-temperature"
              name="temperature"
              class="control-range"
              min="0"
              max="2"
              step="0.05"
              value="__DEFAULT_TEMPERATURE__"
            >
          </div>

          <div class="control-group">
            <div class="control-header">
              <label for="param-top-p">核采样 (top_p)</label>
              <output id="out-top-p" for="param-top-p" class="control-output">__DEFAULT_TOP_P__</output>
            </div>
            <input
              type="range"
              id="param-top-p"
              name="top_p"
              class="control-range"
              min="0.05"
              max="1"
              step="0.05"
              value="__DEFAULT_TOP_P__"
            >
          </div>

          <div class="control-group">
            <div class="control-header">
              <label for="param-rep-penalty">重复惩罚 (repetition_penalty)</label>
              <output id="out-rep-penalty" for="param-rep-penalty" class="control-output">__DEFAULT_REPETITION_PENALTY__</output>
            </div>
            <input
              type="range"
              id="param-rep-penalty"
              name="repetition_penalty"
              class="control-range"
              min="1"
              max="2"
              step="0.05"
              value="__DEFAULT_REPETITION_PENALTY__"
            >
          </div>

          <div class="control-group">
            <div class="control-header">
              <label for="param-max-tokens">最大新词元 (max_new_tokens)</label>
            </div>
            <input
              type="number"
              id="param-max-tokens"
              name="max_new_tokens"
              class="control-number"
              min="1"
              max="1024"
              step="1"
              inputmode="numeric"
              value="__DEFAULT_MAX_NEW_TOKENS__"
            >
          </div>
        </fieldset>

        <p class="meta-note">
          默认仅监听本机回环地址，__SESSION_NOTE__。无外部资源；输出仅作预览研究用途（quality_passed: false）。
        </p>
      </aside>
    </div>
  </div>

  <script nonce="__CSP_NONCE__">
    (function () {
      "use strict";

      const transcript = document.getElementById("transcript");
      const emptyState = document.getElementById("empty-state");
      const form = document.getElementById("chat-form");
      const input = document.getElementById("chat-input");
      const sendBtn = document.getElementById("send-button");
      const resetBtn = document.getElementById("reset-button");
      const chipsContainer = document.getElementById("prompt-chips");
      const errorBanner = document.getElementById("error-banner");
      const errorText = document.getElementById("error-text");
      const liveStatus = document.getElementById("live-status");
      const statusBadge = document.getElementById("status-badge");
      const presetBadge = document.getElementById("preset-badge");
      const deviceBadge = document.getElementById("device-badge");
      const turnsBadge = document.getElementById("turns-badge");

      const tempInput = document.getElementById("param-temperature");
      const tempOut = document.getElementById("out-temperature");
      const topPInput = document.getElementById("param-top-p");
      const topPOut = document.getElementById("out-top-p");
      const repInput = document.getElementById("param-rep-penalty");
      const repOut = document.getElementById("out-rep-penalty");
      const maxTokensInput = document.getElementById("param-max-tokens");

      const sessionToken = __SESSION_TOKEN__;
      function apiHeaders(jsonBody) {
        const headers = {};
        if (sessionToken) headers["X-Inkcat-Session"] = sessionToken;
        if (jsonBody) headers["Content-Type"] = "application/json; charset=utf-8";
        return headers;
      }

      let maxHistoryTurns = __MAX_HISTORY_TURNS__;
      let isBusy = false;
      let lastCompositionEndAt = null;
      let nextRequestId = 1;
      let pendingRequest = null;
      let requiresReset = false;
      let displayRevision = 0;

      function showError(message) {
        errorText.textContent = message;
        errorBanner.hidden = false;
      }

      function clearError() {
        errorText.textContent = "";
        errorBanner.hidden = true;
      }

      function updateTurns(current, limit) {
        if (typeof limit === "number" && Number.isFinite(limit)) {
          maxHistoryTurns = limit;
        }
        turnsBadge.textContent = "轮次: " + String(current) + "/" + String(maxHistoryTurns);
      }

      function setBusy(busy, statusText) {
        isBusy = busy;
        sendBtn.disabled = busy || requiresReset;
        sendBtn.textContent = pendingRequest ? "重试上一轮" : "发送";
        resetBtn.disabled = busy;
        liveStatus.textContent = statusText;
        statusBadge.textContent = busy ? "状态: 推演中" : "状态: 就绪";
      }

      function makePill(text, isPreview) {
        const pill = document.createElement("span");
        pill.className = isPreview ? "metric-pill metric-pill-preview" : "metric-pill";
        pill.textContent = text;
        return pill;
      }

      function appendMessage(role, content, details) {
        if (emptyState && emptyState.parentNode === transcript) {
          emptyState.remove();
        }
        const article = document.createElement("article");
        article.className = role === "user" ? "message message-user" : "message message-assistant";

        const roleLabel = document.createElement("div");
        roleLabel.className = "message-role";
        roleLabel.textContent = role === "user" ? "君" : "灵猫";
        article.appendChild(roleLabel);

        const body = document.createElement("p");
        body.className = "message-body";
        body.textContent = content;
        article.appendChild(body);

        if (role === "assistant" && details) {
          const metricsRow = document.createElement("div");
          metricsRow.className = "metrics-row";

          const metrics = details.metrics || {};
          if (typeof metrics.han_ratio === "number") {
            metricsRow.appendChild(makePill("han_ratio: " + (metrics.han_ratio * 100).toFixed(1) + "%", false));
          }
          if (typeof metrics.rep4 === "number") {
            metricsRow.appendChild(makePill("rep4: " + metrics.rep4.toFixed(3), false));
          }
          metricsRow.appendChild(makePill("eos_stopped: " + (details.eos_stopped ? "true" : "false"), false));
          if (typeof details.latency_ms === "number") {
            metricsRow.appendChild(makePill("latency: " + details.latency_ms.toFixed(1) + " ms", false));
          }
          metricsRow.appendChild(makePill("quality_passed: " + String(Boolean(details.quality_passed)), true));
          article.appendChild(metricsRow);
        }

        transcript.appendChild(article);
        transcript.scrollTop = transcript.scrollHeight;
      }

      function bindRange(rangeEl, outEl) {
        const sync = function () {
          outEl.textContent = Number(rangeEl.value).toFixed(2);
        };
        rangeEl.addEventListener("input", sync);
        sync();
      }

      bindRange(tempInput, tempOut);
      bindRange(topPInput, topPOut);
      bindRange(repInput, repOut);

      chipsContainer.addEventListener("click", function (event) {
        const btn = event.target.closest("button[data-prompt]");
        if (!btn) {
          return;
        }
        input.value = btn.getAttribute("data-prompt") || "";
        if (!pendingRequest && !requiresReset) clearError();
        input.focus();
      });

      input.addEventListener("compositionend", function (event) {
        lastCompositionEndAt = event.timeStamp;
      });

      input.addEventListener("keydown", function (event) {
        if (event.key === "Enter" && !event.shiftKey) {
          if (event.isComposing || event.keyCode === 229) {
            return;
          }
          if (lastCompositionEndAt !== null && Math.abs(event.timeStamp - lastCompositionEndAt) < 50) {
            return;
          }
          event.preventDefault();
          form.requestSubmit();
        }
      });

      input.addEventListener("input", function () {
        if (!errorBanner.hidden && !pendingRequest && !requiresReset) {
          clearError();
        }
      });

      async function refreshHealth() {
        const observedRevision = displayRevision;
        try {
          const resp = await fetch("/api/health", { method: "GET", cache: "no-store", headers: apiHeaders(false) });
          if (!resp.ok) {
            return;
          }
          const data = await resp.json();
          if (data.preset) {
            presetBadge.textContent = "预设: " + String(data.preset);
          }
          if (data.device) {
            deviceBadge.textContent = "设备: " + String(data.device);
          }
          if (!isBusy && observedRevision === displayRevision) {
            updateTurns(data.history_turns || 0, data.max_history_turns);
          }
        } catch (_err) {
          statusBadge.textContent = "状态: 连接异常";
        }
      }

      async function parseJsonSafe(resp) {
        try {
          return await resp.json();
        } catch (_err) {
          return {};
        }
      }

      form.addEventListener("submit", async function (event) {
        event.preventDefault();
        if (isBusy || requiresReset) {
          return;
        }
        const draft = input.value;
        let attempt = pendingRequest;
        if (!attempt) {
          const message = draft.trim();
          if (!message) {
            showError("请输入内容后再发送。");
            input.focus();
            return;
          }
          const maxNewTokens = Number.parseInt(maxTokensInput.value, 10);
          if (!Number.isInteger(maxNewTokens) || maxNewTokens <= 0) {
            showError("max_new_tokens 须为正整数。");
            maxTokensInput.focus();
            return;
          }
          const payload = {
            message: message,
            temperature: Number(tempInput.value),
            top_p: Number(topPInput.value),
            repetition_penalty: Number(repInput.value),
            max_new_tokens: maxNewTokens
          };
          if (sessionToken) payload.request_id = nextRequestId;
          attempt = {draft: draft, payload: payload};
        }
        // The button explicitly says "retry last turn" after an ambiguous
        // result. Freeze the original request including sampling controls;
        // any newer draft remains intact after a successful replay.
        if (sessionToken) pendingRequest = attempt;
        const message = attempt.payload.message;
        clearError();
        displayRevision += 1;
        setBusy(true, "灵猫推演中…");

        try {
          const resp = await fetch("/api/chat", {
            method: "POST",
            headers: apiHeaders(true),
            body: JSON.stringify(attempt.payload)
          });
          const data = await parseJsonSafe(resp);
          if (!resp.ok) {
            if (resp.status === 400 || resp.status === 415) pendingRequest = null;
            showError(data.error ? "请求失败：" + String(data.error) : "请求失败（HTTP " + String(resp.status) + "）");
            if (resp.status === 409 || resp.status === 410) {
              requiresReset = true;
              pendingRequest = null;
              showError("会话请求已过期或顺序冲突，请重置或刷新后再试。");
            }
            setBusy(false, "发生错误");
            return;
          }
          if (typeof data.reply !== "string" || (sessionToken && (
            data.request_id !== attempt.payload.request_id ||
            data.next_request_id !== attempt.payload.request_id + 1
          ))) {
            showError(sessionToken ? "未收到有效回执；请重试上一轮或重置。" : "服务返回无效回复；请重置或刷新后重试。");
            setBusy(false, "发生错误");
            return;
          }
          if (sessionToken) nextRequestId = data.next_request_id;
          pendingRequest = null;
          appendMessage("user", message, null);
          appendMessage("assistant", data.reply, data);
          if (input.value === attempt.draft) input.value = "";
          if (typeof data.history_turns === "number") {
            updateTurns(data.history_turns, maxHistoryTurns);
          }
          setBusy(false, "已回复（耗时 " + Number(data.latency_ms || 0).toFixed(1) + " ms）");
        } catch (_err) {
          showError(sessionToken
            ? "连接中断；可重试上一轮获取同一回执，新输入不会覆盖原请求。"
            : "连接中断，本轮或已提交；输入已保留，请重置或刷新后再试。");
          setBusy(false, "连接失败");
        }
      });

      resetBtn.addEventListener("click", async function () {
        if (isBusy) {
          return;
        }
        clearError();
        displayRevision += 1;
        setBusy(true, "正在重置对话…");
        try {
          const resp = await fetch("/api/reset", { method: "POST", headers: apiHeaders(false) });
          const data = await parseJsonSafe(resp);
          if (!resp.ok) {
            showError(data.error ? "重置失败：" + String(data.error) : "重置失败");
            setBusy(false, "重置失败");
            return;
          }
          if (sessionToken && (!Number.isSafeInteger(data.next_request_id) || data.next_request_id <= 0)) {
            requiresReset = true;
            showError("重置回执无效，请再次重置或刷新。");
            setBusy(false, "重置失败");
            return;
          }
          if (sessionToken) nextRequestId = data.next_request_id;
          pendingRequest = null;
          requiresReset = false;
          while (transcript.firstChild) {
            transcript.removeChild(transcript.firstChild);
          }
          transcript.appendChild(emptyState);
          updateTurns(data.history_turns || 0, maxHistoryTurns);
          setBusy(false, "对话历史已清空");
          input.focus();
        } catch (_err) {
          if (sessionToken) requiresReset = true;
          showError(sessionToken ? "重置连接中断；请再次重置或刷新。" : "无法连接本地服务。");
          setBusy(false, "连接失败");
        }
      });

      refreshHealth();
    })();
  </script>
</body>
</html>
"""


class ChatServerApp:
    """Thread-safe application controller for the Inkcat 0.2 Web Chat Playground."""

    def __init__(
        self,
        engine: Any,
        *,
        max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
        max_new_tokens: int = DEFAULT_CHAT_MAX_NEW_TOKENS,
        temperature: float = DEFAULT_CHAT_TEMPERATURE,
        top_k: int = DEFAULT_CHAT_TOP_K,
        top_p: float = DEFAULT_CHAT_TOP_P,
        repetition_penalty: float = DEFAULT_CHAT_REPETITION_PENALTY,
        seed: Optional[int] = None,
    ) -> None:
        _validate_max_body_bytes(max_body_bytes)
        validate_generation_options(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )
        if seed is not None:
            seed = validate_seed(seed)

        self.engine = engine
        self.max_body_bytes = max_body_bytes
        self.default_max_new_tokens = max_new_tokens
        self.default_temperature = float(temperature)
        self.default_top_k = top_k
        self.default_top_p = float(top_p)
        self.default_repetition_penalty = float(repetition_penalty)
        self.seed = seed
        # Registry and model operations are different authorities. Never hold
        # the registry while waiting on or running potentially slow inference.
        self._lock = threading.RLock()
        self._generation_lock = threading.Lock()
        self._chat_slots = threading.BoundedSemaphore(_MAX_CHAT_REQUESTS)
        self._sessions: OrderedDict[str, _WebSession] = OrderedDict()
        self._closed = False
        try:
            parameter = inspect.signature(engine.reply).parameters.get("session")
            self._session_capable = parameter is not None and parameter.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY,
            )
        except (AttributeError, TypeError, ValueError):
            self._session_capable = False
        self._chips_html = _render_prompt_chips_html()

    def _require_open(self) -> None:
        if self._closed:
            raise _ServerBusy("server is closing")

    def close(self) -> None:
        """Fence waiting/running drafts; a native model call cannot be killed."""
        with self._lock:
            self._closed = True

    def new_session(self) -> Optional[str]:
        """Mint a bounded token, never evicting an admitted active session."""
        if not self._session_capable:
            return None
        with self._lock:
            self._require_open()
            if len(self._sessions) >= _MAX_WEB_SESSIONS:
                evict = next((key for key, record in self._sessions.items() if not record.pins), None)
                if evict is None:
                    raise _ServerBusy("all web sessions are busy")
                del self._sessions[evict]
            token = secrets.token_urlsafe(24)
            while token in self._sessions:
                token = secrets.token_urlsafe(24)
            default = getattr(self.engine, "session", None)
            self._sessions[token] = _WebSession(ChatSession(
                max_history_turns=_engine_max_history_turns(self.engine),
                max_context_tokens=getattr(default, "max_context_tokens", None),
            ))
            return token

    def _record(self, token: Optional[str]) -> Optional[_WebSession]:
        if token is None:
            return None
        record = self._sessions.get(token)
        if record is None:
            raise _SessionExpired("web session expired or unknown; open a new page/session")
        self._sessions.move_to_end(token)
        return record

    @staticmethod
    def _receipt(record: _WebSession, request_id: Optional[int], signature: tuple):
        if request_id is None:
            return None
        if record.receipt is not None and record.receipt[0] == request_id:
            if record.receipt[1] != signature:
                raise _SessionConflict("request id already committed with different input")
            # Return a fresh structure; neither direct callers nor the HTTP
            # serializer can mutate the retained receipt.
            return json.loads(record.receipt[2])
        if request_id != record.sequence + 1:
            raise _SessionConflict("request id is stale or out of sequence; reset or open a new page")
        return None

    def health_payload(self, session_token: Optional[str] = None) -> dict[str, Any]:
        with self._lock:
            self._require_open()
            record = self._record(session_token)
            session = record.session if record is not None else None
            history_turns = session.num_turns if session is not None else _engine_history_turns(self.engine)
            max_history_turns = session.max_history_turns if session is not None else _engine_max_history_turns(self.engine)
            result = {
                "status": "ok", "preset": str(getattr(self.engine, "preset", "unknown")),
                "device": str(getattr(self.engine, "device", "unknown")), "ready": True,
                "history_turns": history_turns, "max_history_turns": max_history_turns, "quality_passed": False,
            }
            if record is not None:
                result.update(next_request_id=record.sequence + 1, busy=bool(record.pins))
            return result

    def handle_chat(self, payload: Any, session_token: Optional[str] = None) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("request body must be a JSON object")

        message = _validate_nonblank_text(payload.get("message"), "message")
        try:
            message.encode("utf-8")
        except UnicodeEncodeError:
            raise ValueError("message must contain valid Unicode") from None

        temperature = _extract_float_param(payload, "temperature", self.default_temperature)
        top_k = _extract_int_param(payload, "top_k", self.default_top_k)
        top_p = _extract_float_param(payload, "top_p", self.default_top_p)
        repetition_penalty = _extract_float_param(
            payload, "repetition_penalty", self.default_repetition_penalty
        )
        max_new_tokens = _extract_int_param(
            payload, "max_new_tokens", self.default_max_new_tokens
        )

        validate_generation_options(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )

        request_id = payload.get("request_id")
        if "request_id" in payload and (
            session_token is None or type(request_id) is not int or not 1 <= request_id <= _MAX_REQUEST_ID
        ):
            raise ValueError("request_id requires a web session and a positive safe integer")
        signature = (message, max_new_tokens, temperature, top_k, top_p, repetition_penalty, self.seed)
        if not self._chat_slots.acquire(blocking=False):
            raise _ServerBusy("chat queue is full; retry shortly")
        record = None
        pinned = False
        try:
            with self._lock:
                self._require_open()
                record = self._record(session_token)
                if record is not None:
                    cached = self._receipt(record, request_id, signature)
                    if cached is not None:
                        return cached
                    record.pins += 1
                    pinned = True
                    reset_revision = record.reset_revision
            with self._generation_lock:
                with self._lock:
                    self._require_open()
                    if record is not None:
                        if record.reset_revision != reset_revision:
                            raise _SessionConflict("session was reset while request was waiting")
                        cached = self._receipt(record, request_id, signature)
                        if cached is not None:
                            return cached
                        live = record.session
                    else:
                        default = getattr(self.engine, "session", None)
                        live = default if self._session_capable and isinstance(default, ChatSession) else None
                    fork, revision = live._fork_transaction() if live is not None else (None, None)
                reply_kwargs = {
                    "max_new_tokens": max_new_tokens, "temperature": temperature, "top_k": top_k,
                    "top_p": top_p, "repetition_penalty": repetition_penalty,
                }
                if self.seed is not None:
                    reply_kwargs["seed"] = self.seed
                if fork is not None:
                    reply_kwargs["session"] = fork
                t0 = time.perf_counter()
                result = self.engine.reply(message, **reply_kwargs)
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                history_turns = fork.num_turns if fork is not None else _engine_history_turns(self.engine)
                response = self._format_result(result, history_turns, latency_ms, fork is not None)
                with self._lock:
                    self._require_open()
                    if record is not None:
                        if record.reset_revision != reset_revision:
                            raise _SessionConflict("session was reset during generation")
                        sequence = record.sequence + 1
                        response["next_request_id"] = sequence + 1
                        if request_id is not None:
                            response["request_id"] = request_id
                    # Prove the exact response can be serialized before the
                    # draft's only live-history commit.
                    serialized = _json_bytes(response)
                    if live is not None and not live._commit_transaction(fork, revision, message, response["reply"]):
                        raise _SessionConflict("session changed during generation; reply discarded")
                    if record is not None:
                        record.sequence = sequence
                        record.receipt = (sequence, signature, serialized) if request_id is not None else None
                    return response
        finally:
            if pinned:
                with self._lock:
                    record.pins -= 1
            self._chat_slots.release()

    def _format_result(self, result, history_turns: int, latency_ms: float, staged: bool):
        if not isinstance(result, dict) or not isinstance(result.get("reply"), str):
            raise RuntimeError("chat engine returned an invalid reply payload")
        metrics = result.get("metrics", {})
        if not isinstance(metrics, dict):
            raise RuntimeError("chat engine returned invalid metrics")
        metrics_dict = dict(metrics)
        declared_turns = metrics_dict.get("history_turns", history_turns)
        if type(declared_turns) is not int or declared_turns < 0:
            raise RuntimeError("chat engine returned invalid history count")
        if not staged and getattr(self.engine, "session", None) is None:
            history_turns = declared_turns
        elif declared_turns != history_turns:
            raise RuntimeError("chat engine history count differs from committed session")
        metrics_dict["history_turns"] = history_turns

        eos_stopped = result.get("eos_stopped", metrics_dict.get("eos_stopped", False))
        if type(eos_stopped) is not bool or (
            "eos_stopped" in metrics_dict and (type(metrics_dict["eos_stopped"]) is not bool
                                               or metrics_dict["eos_stopped"] != eos_stopped)
        ):
            raise RuntimeError("chat engine returned invalid EOS flag")
        generation = result.get("generation")
        sampling_seed_hex: Optional[str] = None
        if isinstance(generation, dict) and generation.get("sampling_seed_hex") is not None:
            sampling_seed_hex = str(generation["sampling_seed_hex"])
        elif result.get("sampling_seed_hex") is not None:
            sampling_seed_hex = str(result["sampling_seed_hex"])

        if sampling_seed_hex is not None and not re.fullmatch(r"[0-9a-f]{16}", sampling_seed_hex):
            raise RuntimeError("chat engine returned invalid sampling seed")
        response = {
            "reply": result["reply"],
            "metrics": metrics_dict,
            "eos_stopped": eos_stopped,
            "history_turns": history_turns,
            "latency_ms": latency_ms,
            "sampling_seed_hex": sampling_seed_hex,
            "quality_passed": False,
        }
        try:
            _json_bytes(response)
        except (TypeError, ValueError, UnicodeEncodeError, OverflowError) as exc:
            raise RuntimeError("chat engine returned non-serializable response data") from exc
        return response

    def handle_reset(self, session_token: Optional[str] = None) -> dict[str, Any]:
        if session_token is not None:
            with self._lock:
                self._require_open()
                record = self._record(session_token)
                record.session.reset()
                record.reset_revision += 1
                # Invalidate even the next queued request id, not just the
                # most recent receipt. A lost old response cannot replay
                # into a reset conversation.
                record.sequence += 1
                record.receipt = None
                return {"status": "reset", "history_turns": 0, "next_request_id": record.sequence + 1}
        # Preserve the legacy engine's reset callback and serialize it with
        # the model, since an arbitrary legacy backend may not own ChatSession.
        with self._generation_lock:
            with self._lock:
                self._require_open()
            reset_fn = getattr(self.engine, "reset", None)
            if callable(reset_fn):
                reset_fn()
            else:
                default_session = getattr(self.engine, "session", None)
                if default_session is not None and callable(getattr(default_session, "reset", None)):
                    default_session.reset()
            return {"status": "reset", "history_turns": _engine_history_turns(self.engine)}

    def render_index_html(self, nonce: str) -> str:
        with self._lock:
            token = self.new_session()
            health = self.health_payload(token)
        replacements = {
            "__SESSION_TOKEN__": json.dumps(token or ""),
            "__SESSION_NOTE__": ("每次打开页面新建独立会话" if token else "此后端使用共享默认会话"),
            "__CSP_NONCE__": html.escape(nonce, quote=True),
            "__PRESET__": html.escape(str(health["preset"]), quote=True),
            "__DEVICE__": html.escape(str(health["device"]), quote=True),
            "__MAX_HISTORY_TURNS__": str(int(health["max_history_turns"])),
            "__DEFAULT_TEMPERATURE__": f"{self.default_temperature:.2f}",
            "__DEFAULT_TOP_P__": f"{self.default_top_p:.2f}",
            "__DEFAULT_REPETITION_PENALTY__": f"{self.default_repetition_penalty:.2f}",
            "__DEFAULT_MAX_NEW_TOKENS__": str(self.default_max_new_tokens),
            "__PROMPT_CHIPS__": self._chips_html,
        }
        # One pass: metadata containing a placeholder is still text, never
        # recursively substituted with HTML or script content.
        pattern = re.compile("|".join(re.escape(key) for key in replacements))
        return pattern.sub(lambda match: replacements[match.group(0)], _HTML_TEMPLATE)


class InkcatChatHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying the :class:`ChatServerApp` instance."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        app: ChatServerApp,
    ) -> None:
        self.app = app
        self._connection_slots = threading.BoundedSemaphore(_MAX_HTTP_CONNECTIONS)
        super().__init__(server_address, handler_class)

    def process_request(self, request, client_address):
        if not self._connection_slots.acquire(blocking=False):
            body = b'{"error":"HTTP connection capacity reached; retry shortly"}'
            headers = (
                b"HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json; charset=utf-8\r\n"
                b"Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n"
                b"Retry-After: 1\r\nContent-Length: " + str(len(body)).encode("ascii") + b"\r\n\r\n"
            )
            try:
                request.settimeout(.1)
                request.sendall(headers + body)
            except OSError:
                pass
            finally:
                self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._connection_slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._connection_slots.release()

    def server_close(self):
        self.app.close()
        super().server_close()


class _InkcatChatHTTPServerV6(InkcatChatHTTPServer):
    address_family = socket.AF_INET6


class _ChatRequestHandler(BaseHTTPRequestHandler):
    server: InkcatChatHTTPServer  # type: ignore[assignment]
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_common_security_headers(self) -> None:
        for header, value in _SECURITY_HEADERS:
            self.send_header(header, value)

    def _send_json(
        self,
        status: int,
        payload: dict[str, Any],
        *,
        extra_headers: Optional[dict[str, str]] = None,
        close_connection: bool = False,
    ) -> None:
        try:
            body = _json_bytes(payload)
        except (TypeError, ValueError, UnicodeEncodeError, OverflowError):
            status = HTTPStatus.INTERNAL_SERVER_ERROR
            body = b'{"error":"non-serializable response"}'
            close_connection = True
        if close_connection:
            self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        if close_connection:
            self.send_header("Connection", "close")
        self._send_common_security_headers()
        if extra_headers:
            for key, value in extra_headers.items():
                self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, status: int, content: str, *, nonce: str) -> None:
        body = content.encode("utf-8")
        csp = "; ".join(
            (
                "default-src 'none'",
                f"script-src 'nonce-{nonce}'",
                f"style-src 'nonce-{nonce}'",
                "connect-src 'self'",
                "img-src 'self' data:",
                "object-src 'none'",
                "base-uri 'none'",
                "form-action 'self'",
                "frame-ancestors 'none'",
            )
        )
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", csp)
        self.send_header("Content-Length", str(len(body)))
        self._send_common_security_headers()
        self.end_headers()
        self.wfile.write(body)

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(_REQUEST_TIMEOUT_SECONDS)

    def handle(self) -> None:
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
            self.close_connection = True

    def _request_path(self) -> Optional[str]:
        try:
            raw_hosts = self.headers.get_all("Host", [])
            if len(raw_hosts) != 1:
                raise ValueError("exactly one Host header is required")
            host, port = _authority(raw_hosts[0])
            bound_host = _normalized_host(self.server.bind_host)
            actual_host = _normalized_host(str(self.server.server_address[0]))
            if is_loopback_host(bound_host):
                accepted = is_loopback_host(host)
            elif actual_host in ("0.0.0.0", "::"):
                try:
                    ipaddress.ip_address(host)
                    accepted = True
                except ValueError:
                    accepted = host == "localhost"
            else:
                accepted = host in (bound_host, actual_host)
            if not accepted or port != self.server.server_address[1]:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "request Host does not match this server"},
                                close_connection=True)
                return None
            if not self.path.startswith("/") or self.path.startswith("//"):
                raise ValueError("invalid request target")
            target = urlsplit(self.path)
            if target.scheme or target.netloc or target.fragment:
                raise ValueError("invalid request target")
            path = target.path
            origins = self.headers.get_all("Origin", [])
            if origins:
                if len(origins) != 1:
                    raise ValueError("ambiguous Origin header")
                origin = urlsplit(origins[0])
                if (origin.scheme != "http" or origin.path or origin.query or origin.fragment
                        or _authority(origin.netloc) != (host, port)):
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "cross-origin request refused"},
                                    close_connection=True)
                    return None
            fetch_sites = self.headers.get_all("Sec-Fetch-Site", [])
            if (path.startswith("/api/") or self.command == "POST") and fetch_sites and (
                len(fetch_sites) != 1 or fetch_sites[0] not in ("same-origin", "none")
            ):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "cross-site request refused"}, close_connection=True)
                return None
            return path
        except (ValueError, UnicodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid HTTP authority or request target"},
                            close_connection=True)
            return None

    def _session_token(self):
        values = self.headers.get_all("X-Inkcat-Session", [])
        if len(values) > 1 or (values and not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", values[0])):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid session token"}, close_connection=True)
            return _BODY_ERROR
        if not values and not is_loopback_host(str(self.client_address[0])):
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "remote API requires a web session token"},
                            close_connection=True)
            return _BODY_ERROR
        return values[0] if values else None

    def _content_length(self, *, required=False) -> Optional[int]:
        if self.headers.get_all("Transfer-Encoding", []):
            self._send_json(HTTPStatus.LENGTH_REQUIRED,
                            {"error": "transfer encoding is not supported; provide Content-Length"},
                            close_connection=True)
            return None
        lengths = self.headers.get_all("Content-Length", [])
        if not lengths and not required:
            return 0
        if len(lengths) != 1 or not re.fullmatch(r"[0-9]+", lengths[0]):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid or ambiguous Content-Length header"},
                            close_connection=True)
            return None
        try:
            length = int(lengths[0])
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid Content-Length header"}, close_connection=True)
            return None
        if length > self.server.app.max_body_bytes:
            self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                            {"error": f"request body exceeds {self.server.app.max_body_bytes} bytes"},
                            close_connection=True)
            return None
        return length

    def _read_json_body(self, *, reset=False):
        length = self._content_length(required=not reset)
        if length is None:
            return _BODY_ERROR
        if reset and length == 0:
            return {}
        content_types = self.headers.get_all("Content-Type", [])
        if len(content_types) != 1 or content_types[0].split(";", 1)[0].strip().lower() != "application/json":
            self._send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Content-Type must be application/json"},
                            close_connection=True)
            return _BODY_ERROR
        try:
            body = self.rfile.read(length)
        except (TimeoutError, OSError):
            self._send_json(HTTPStatus.REQUEST_TIMEOUT, {"error": "request body read timed out"}, close_connection=True)
            return _BODY_ERROR
        if len(body) != length:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "incomplete request body"}, close_connection=True)
            return _BODY_ERROR
        try:
            return parse_strict_json(body.decode("utf-8"))
        except (ValueError, UnicodeError, RecursionError, OverflowError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "malformed or non-strict JSON"})
            return _BODY_ERROR

    def do_GET(self) -> None:  # noqa: N802
        path = self._request_path()
        if path is None:
            return
        length = self._content_length()
        if length is None:
            return
        if length:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "GET request body is not supported"}, close_connection=True)
            return
        if path == "/":
            nonce = secrets.token_urlsafe(16)
            try:
                page = self.server.app.render_index_html(nonce)
            except _ServerBusy as exc:
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)}, extra_headers={"Retry-After": "1"})
                return
            self._send_html(HTTPStatus.OK, page, nonce=nonce)
            return
        if path == "/api/session":
            try:
                token = self.server.app.new_session()
            except _ServerBusy as exc:
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)}, extra_headers={"Retry-After": "1"})
                return
            if token is None:
                self._send_json(HTTPStatus.NOT_IMPLEMENTED, {"error": "engine does not support isolated sessions"})
            else:
                self._send_json(HTTPStatus.OK, {"session_token": token, "next_request_id": 1, "quality_passed": False})
            return
        if path == "/api/health":
            token = self._session_token()
            if token is _BODY_ERROR:
                return
            try:
                self._send_json(HTTPStatus.OK, self.server.app.health_payload(token))
            except _SessionExpired as exc:
                self._send_json(HTTPStatus.GONE, {"error": str(exc)})
            except _ServerBusy as exc:
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)}, extra_headers={"Retry-After": "1"})
            return
        if path in ("/api/chat", "/api/reset"):
            self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "method not allowed; use POST"},
                            extra_headers={"Allow": "POST"})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        path = self._request_path()
        if path is None:
            return
        if path in ("/api/chat", "/api/reset"):
            token = self._session_token()
            if token is _BODY_ERROR:
                return
            payload = self._read_json_body(reset=path == "/api/reset")
            if payload is _BODY_ERROR:
                return
            try:
                if path == "/api/reset":
                    if payload != {}:
                        raise ValueError("reset body must be empty or an empty JSON object")
                    response = self.server.app.handle_reset(token)
                else:
                    response = self.server.app.handle_chat(payload, token)
            except _SessionExpired as exc:
                self._send_json(HTTPStatus.GONE, {"error": str(exc)})
                return
            except _SessionConflict as exc:
                self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                return
            except _ServerBusy as exc:
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)}, extra_headers={"Retry-After": "1"})
                return
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            except Exception:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "chat engine failed"})
                return
            self._send_json(HTTPStatus.OK, response)
            return
        if path in ("/", "/api/health", "/api/session"):
            self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "method not allowed; use GET"},
                            extra_headers={"Allow": "GET"}, close_connection=True)
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"}, close_connection=True)

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "cross-origin preflight is not supported"},
                        close_connection=True)


def create_chat_server(
    engine: Any,
    *,
    host: str = DEFAULT_SERVER_HOST,
    port: int = DEFAULT_SERVER_PORT,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    allow_remote: bool = False,
    max_new_tokens: int = DEFAULT_CHAT_MAX_NEW_TOKENS,
    temperature: float = DEFAULT_CHAT_TEMPERATURE,
    top_k: int = DEFAULT_CHAT_TOP_K,
    top_p: float = DEFAULT_CHAT_TOP_P,
    repetition_penalty: float = DEFAULT_CHAT_REPETITION_PENALTY,
    seed: Optional[int] = None,
) -> InkcatChatHTTPServer:
    """Create a configured threaded HTTP server for Inkcat 0.2 Web Chat."""
    bind_host = validate_bind_host(host, allow_remote=allow_remote)
    valid_port = _validate_port(port)
    app = ChatServerApp(
        engine,
        max_body_bytes=max_body_bytes,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        seed=seed,
    )
    server_cls: type[InkcatChatHTTPServer] = InkcatChatHTTPServer
    try:
        if ipaddress.ip_address(bind_host).version == 6:
            server_cls = _InkcatChatHTTPServerV6
    except ValueError:
        pass
    server = server_cls((bind_host, valid_port), _ChatRequestHandler, app)
    server.bind_host = bind_host
    return server


def add_serve_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Attach local Web Chat Playground server options to ``parser``."""
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to FP16 weight artifact or full training checkpoint",
    )
    parser.add_argument(
        "--tokenizer-path",
        required=True,
        help="Path to unicode_character vocab JSON",
    )
    parser.add_argument(
        "--preset",
        default="inkcat-0.2-t4-500m",
        choices=sorted(MODEL_PRESETS),
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_SERVER_HOST,
        help="Bind host (loopback only by default; pass --allow-remote for non-loopback)",
    )
    parser.add_argument("--port", type=int, default=DEFAULT_SERVER_PORT)
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="Explicitly allow binding to non-loopback interfaces",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Execution device: auto, cpu, mps, cuda, or cuda:N",
    )
    parser.add_argument(
        "--precision",
        choices=("auto", "fp16", "fp32"),
        default="auto",
    )
    parser.add_argument(
        "--max-history-turns",
        type=int,
        default=DEFAULT_SERVE_MAX_HISTORY_TURNS,
    )
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_CHAT_MAX_NEW_TOKENS)
    parser.add_argument("--temperature", type=float, default=DEFAULT_CHAT_TEMPERATURE)
    parser.add_argument("--top-k", type=int, default=DEFAULT_CHAT_TOP_K)
    parser.add_argument("--top-p", type=float, default=DEFAULT_CHAT_TOP_P)
    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=DEFAULT_CHAT_REPETITION_PENALTY,
    )
    parser.add_argument("--max-body-bytes", type=int, default=DEFAULT_MAX_BODY_BYTES)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed for reproducible sampling",
    )
    return parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m inkcat.chat_server",
        description="Inkcat 0.2 local Classical Chinese Web Chat Playground",
    )
    return add_serve_arguments(parser)


def run_serve(args: argparse.Namespace) -> int:
    """Validate arguments, load the chat engine, and serve the local Web UI."""
    bind_host = validate_bind_host(args.host, allow_remote=bool(args.allow_remote))
    port = _validate_port(args.port)
    max_body_bytes = _validate_max_body_bytes(args.max_body_bytes)
    max_history_turns = _validate_max_history_turns(args.max_history_turns)
    validate_generation_options(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
    )
    seed = validate_seed(args.seed) if args.seed is not None else None
    if args.max_new_tokens >= MODEL_PRESETS[args.preset].max_position_embeddings:
        raise ValueError("max_new_tokens leaves no model context budget for the prompt")

    engine = ClassicalChatEngine(
        checkpoint=args.checkpoint,
        tokenizer_path=args.tokenizer_path,
        preset=args.preset,
        device=args.device,
        precision=args.precision,
        max_history_turns=max_history_turns,
        seed=seed,
    )
    server = create_chat_server(
        engine,
        host=bind_host,
        port=port,
        max_body_bytes=max_body_bytes,
        allow_remote=bool(args.allow_remote),
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        seed=seed,
    )
    bound_host, bound_port = server.server_address[:2]
    display_host = f"[{bound_host}]" if ":" in str(bound_host) else str(bound_host)
    print(
        f"Inkcat 0.2 Web Chat Playground listening on http://{display_host}:{bound_port}/ "
        f"(preset={engine.preset}, device={engine.device}, precision={engine.precision}, "
        f"max_history_turns={max_history_turns}, quality_passed=false)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run_serve(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
