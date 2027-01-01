#!/usr/bin/env python3
"""Claude Code: bounded read-only context, no permissions or blocking decisions."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BOUNDARIES = (
    ".git",
    "AGENTS.md",
    "AGENTS.override.md",
    ".codex/config.toml",
    ".codex/hooks.json",
    "CLAUDE.md",
    "CLAUDE.local.md",
    "GEMINI.md",
    ".claude/settings.json",
    ".claude/CLAUDE.md",
    ".claude/settings.local.json",
)
LIMIT = 65536
SESSION_START_ENABLED = False
RULES = [(('src/inkcat/',), '本次改动涉及 `inkcat` 核心代码：`archive/v0.1` 与 `inkcat-v0.1` 已冻结勿覆盖；0.2 主线聚焦古文聊天与 Tesla T4（`sm_75`）无损算子优化，改后跑受影响 `tests/test_*_runtime.py`。')]


def in_project(raw) -> bool:
    if not isinstance(raw, str) or not raw or not Path(raw).is_absolute():
        return False
    current = Path(raw).resolve(strict=True)
    if not current.is_dir() or (current != ROOT and ROOT not in current.parents):
        return False
    while current != ROOT:
        if any((current / marker).exists() for marker in BOUNDARIES):
            return False
        current = current.parent
    return True


def target_path(raw, cwd):
    if not raw or "\x00" in raw:
        return None
    path = Path(raw)
    resolved = (path if path.is_absolute() else Path(cwd) / path).resolve()
    if resolved == ROOT or ROOT not in resolved.parents:
        return None
    parent = resolved.parent
    while not parent.exists() and parent != ROOT:
        parent = parent.parent
    return resolved if in_project(str(parent)) else None


def read_project_context_md() -> str | None:
    p = ROOT / ".agents" / "rules" / "project-context.md"
    if not p.is_file():
        return None
    text = p.read_text(encoding="utf-8", errors="ignore").strip()
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            text = parts[2].strip()
    return text[:500] if text else None


def context_for(data: dict) -> str | None:
    event = data.get("hook_event_name")
    if event == "SessionStart" and SESSION_START_ENABLED:
        return read_project_context_md()
    if event == "PostToolUse" and data.get("tool_name") in ("Edit", "Write"):
        value = data.get("tool_input")
        raw = value.get("file_path") if isinstance(value, dict) else None
        if not isinstance(raw, str) or not raw or not Path(raw).is_absolute():
            return None
        resolved = target_path(raw, data.get("cwd") or str(Path.cwd()))
        if resolved is None:
            return None
        rel = resolved.relative_to(ROOT).as_posix()
        msgs = [
            msg
            for prefixes, msg in RULES
            if any(rel.startswith(pref) or rel == pref for pref in prefixes)
        ]
        return " ".join(msgs) if msgs else None
    return None


def main() -> None:
    result = {}
    try:
        raw = sys.stdin.buffer.read(LIMIT + 1)
        if len(raw) <= LIMIT:
            data = json.loads(raw)
            if (
                isinstance(data, dict)
                and in_project(data.get("cwd"))
                and in_project(str(Path.cwd()))
            ):
                context = context_for(data)
                if context:
                    result = {
                        "hookSpecificOutput": {
                            "hookEventName": data["hook_event_name"],
                            "additionalContext": context,
                        }
                    }
    except (ValueError, TypeError, OSError, RuntimeError, RecursionError):
        pass
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
