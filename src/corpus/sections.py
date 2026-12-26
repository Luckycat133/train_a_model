"""Read-only section audit for editions with explicit line-initial ◎ headings.

Offsets count original Unicode code points, with an exclusive end. Whitespace
following a section is outside its digest. A flag is a prompt for source review,
and an empty flag list never grants permission to train.
"""
from __future__ import annotations

import hashlib
import re

from .cleaning import _has_cjk, _is_pua

# Only the original line conventions count. Do not normalize, strip indentation,
# split at inline references, or merge across an empty/malformed title.
_HEADING = re.compile(r"(?:\A|(?<=\A\ufeff)|(?<=[\r\n]))◎")
_BREAK = re.compile(r"\r\n?|\n")
_TITLE_STOP = re.compile("[。！？；]")
_END = re.compile(r"[。！？][）》”’」』】〕]*\Z")
# Common pieces of unresolved glyphs in transcriptions. They can also occur in
# dictionaries, so these are review signals, never substitutions or deletions.
_COMPONENT = re.compile(r"[亻冫刂忄扌氵灬犭礻纟糹艹衤訁讠辶釒钅阝飠饣\u2e80-\u2fdf\u2ff0-\u2fff\u31ef]")


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _entry(raw: str, start: int, ordinal: int) -> dict:
    flags = []
    end = start + len(raw)
    title_end = body_start = None
    if not ordinal:
        flags.append("prefix")
    else:
        split = _BREAK.search(raw)
        title_end = start + split.start() if split else end
        body_start = start + split.end() if split else end
        title = raw[1:title_end - start]
        if not _has_cjk(title):
            flags.append("invalid_title")
        elif _TITLE_STOP.search(title):
            flags.append("suspect_title")
        if not _has_cjk(raw[body_start - start:]):
            flags.append("no_body")
        elif not _END.search(raw):
            flags.append("unfinished")
        if "○" in raw or "△" in raw:
            flags.append("nested_marker")
    if raw.find("◎", 1 if ordinal else 0) != -1:
        flags.append("embedded_marker")
    if any(c in "?□■〓\ufffd" or _is_pua(c) for c in raw):
        flags.append("placeholder")
    if _COMPONENT.search(raw):
        flags.append("component")
    return {
        "ordinal": ordinal,
        "start0": start,
        "end0": end,
        "title_end0": title_end,
        "body_start0": body_start,
        "sha256": _digest(raw),
        "flags": flags,
    }


def audit_sections(text: str, expected_sha256: str) -> dict:
    """Inventory an exact source, including an unheaded preface as ordinal zero.

    Input must already be decoded without universal newline translation.
    A leading BOM before a heading is retained as its own prefix. The body
    starts just after the title's first line break, including any blank lines.
    Callers can read bytes and decode UTF-8, then check every returned slice
    directly against its digest. The result contains no source passages.
    """
    if not isinstance(text, str) or not isinstance(expected_sha256, str):
        raise ValueError("expected original text and a SHA-256 string")
    if _digest(text) != expected_sha256:
        raise ValueError("source SHA-256 mismatch")
    sections = []
    start = ordinal = 0
    for marker in _HEADING.finditer(text):
        part = text[start:marker.start()].rstrip()
        if part:
            sections.append(_entry(part, start, ordinal))
        ordinal += 1
        start = marker.start()
    tail = text[start:].rstrip()
    if tail:
        sections.append(_entry(tail, start, ordinal))
    return {
        "format": "marked-sections-v1",
        "source_sha256": expected_sha256,
        "sections": sections,
        "training_approved": False,
    }
