#!/usr/bin/env python3
"""Read-only Antigravity PreInvocation context; no tool/permission decisions."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
LIMIT = 65536
BOUNDARIES = (
    ".git",
    "AGENTS.md",
    "AGENTS.override.md",
    "GEMINI.md",
    "CLAUDE.md",
    "CLAUDE.local.md",
    ".claude/CLAUDE.md",
    ".claude/settings.json",
    ".claude/settings.local.json",
    ".agents/hooks.json",
    ".agent/hooks.json",
    ".codex/config.toml",
    ".codex/hooks.json",
)
RULES = [(('src/inkcat/',), '本次改动涉及 `inkcat` 核心代码：`archive/v0.1` 与 `inkcat-v0.1` 已冻结勿覆盖；0.2 主线聚焦古文聊天与 Tesla T4（`sm_75`）无损算子优化，改后跑受影响 `tests/test_*_runtime.py`。')]


def local_path(relative: str):
    target = (ROOT / relative).resolve()
    if ROOT not in target.parents:
        return None
    current = target if target.is_dir() else target.parent
    while current != ROOT:
        if any((current / marker).exists() for marker in BOUNDARIES):
            return None
        current = current.parent
    return target


def scoped(data: dict) -> bool:
    if Path.cwd().resolve() != ROOT / ".agents":
        return False
    paths = data.get("workspacePaths")
    if not isinstance(paths, list) or len(paths) > 64:
        return False
    if not any(
        isinstance(p, str) and p and Path(p).is_absolute() and Path(p).resolve() == ROOT
        for p in paths
    ):
        return False
    # Debounce: only inject once at the start of a turn (invocationNum == 0)
    return type(data.get("invocationNum")) is int and data["invocationNum"] == 0


def git_output(args: list[str]) -> bytes:
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    result = subprocess.run(
        ["git", "-c", "core.fsmonitor=false", "-c", "core.untrackedCache=false", "-C", str(ROOT), *args],
        env=env,
        capture_output=True,
        timeout=1,
        check=False,
    )
    if result.returncode or len(result.stdout) > LIMIT:
        return b""
    return result.stdout


def matched_contexts() -> list[str]:
    top = git_output(["rev-parse", "--show-toplevel"]).decode("utf-8", errors="ignore").strip()
    if not top or Path(top).resolve() != ROOT:
        return []
    raw = git_output(["status", "--porcelain=v1", "-z", "--no-renames", "--untracked-files=all"])
    changed = []
    for record in raw.split(b"\0"):
        if len(record) < 4:
            continue
        rel = record[3:].decode("utf-8", errors="surrogateescape")
        if local_path(rel) is not None:
            changed.append(rel)
    if not changed:
        return []
    msgs = []
    for prefixes, msg in RULES:
        if any(rel.startswith(pref) or rel == pref for rel in changed for pref in prefixes):
            msgs.append(msg)
    return msgs


def main() -> None:
    output = {}
    try:
        raw = sys.stdin.buffer.read(LIMIT + 1)
        if len(raw) <= LIMIT:
            data = json.loads(raw)
            if isinstance(data, dict) and scoped(data):
                msgs = matched_contexts()
                if msgs:
                    output = {"injectSteps": [{"systemMessage": {"systemMessage": " ".join(msgs)}}]}
    except (OSError, ValueError, TypeError, RuntimeError, RecursionError, subprocess.SubprocessError):
        pass
    print(json.dumps(output, ensure_ascii=False))


if __name__ == "__main__":
    main()
