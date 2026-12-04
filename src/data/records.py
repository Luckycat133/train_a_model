"""Readers, writers, path guards, and lexical patterns shared across data pipelines."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, Optional, Union

# Keep URL separators (including IPv6 brackets); the final dash is literal.
# Prevents greedy consumption of non-URL text or CJK characters following a URL (1fd15c18).
ASCII_URL_BODY_REGEX = (r"(?:[a-zA-Z]|[0-9]|[$_@.&+/:;=?%'\[\]-]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+")
HTTP_URL_REGEX = rf"http[s]?://{ASCII_URL_BODY_REGEX}"
WEB_URL_REGEX = rf"(?:https?://|www\.){ASCII_URL_BODY_REGEX}"
EMAIL_REGEX = r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"


def ensure_distinct_paths(input_path: Union[str, Path], output_path: Union[str, Path]) -> None:
    """Reject output paths that alias ``input_path`` (same path, symlink, or hardlink) before truncation."""
    input_stat = Path(input_path).stat()
    try:
        output_stat = Path(output_path).stat()
    except FileNotFoundError:
        output_stat = None
    if output_stat is not None and os.path.samestat(input_stat, output_stat):
        raise ValueError("Input and output refer to the same file")


def sha256_file(path: Union[str, Path], algorithm: str = "sha256") -> str:
    """Compute a streaming file digest via ``hashlib.file_digest``."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, algorithm).hexdigest()


def iter_jsonl(
    path: Union[str, Path], on_invalid: Optional[Callable[[int], None]] = None, *, encoding: str = "utf-8",
    on_invalid_line: Optional[Callable[[int, str], None]] = None
) -> Iterator[Any]:
    with open(path, encoding=encoding) as source:
        for number, raw_line in enumerate(source, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                if on_invalid is not None:
                    on_invalid(number)
                if on_invalid_line is not None:
                    on_invalid_line(number, line)
                continue
            yield record


def read_training_samples(
    path: Union[str, Path], parse_item: Callable[[Any], Optional[dict]], warn: Callable[[str], None]
) -> list:
    """Collect accepted training examples and preserve malformed-row diagnostics."""
    samples = []
    for record in iter_jsonl(path, lambda number: warn(f"Skipping malformed JSON at line {number}")):
        sample = parse_item(record)
        if sample:
            samples.append(sample)
    return samples


def read_json(
    path: Union[str, Path], on_invalid: Optional[Callable[[Path], None]] = None, *, encoding: str = "utf-8"
) -> list:
    path_obj = Path(path)
    with open(path_obj, encoding=encoding) as source:
        try:
            records = json.load(source)
        except json.JSONDecodeError:
            if on_invalid is None:
                raise
            on_invalid(path_obj)
            return []
    if isinstance(records, list):
        return records
    if isinstance(records, dict):
        return [records]
    return []


def iter_text(
    path: Union[str, Path], *, encoding: str = "utf-8", include_line_id: bool = False
) -> Iterator[dict]:
    with open(path, encoding=encoding) as source:
        for idx, line in enumerate(source):
            text = line.strip()
            if not text:
                continue
            if include_line_id:
                yield {"text": text, "line_id": idx}
            else:
                yield {"text": text}


def write_jsonl(
    path: Union[str, Path], items: Iterable[Dict[str, Any]], *, encoding: str = "utf-8",
    source_path: Optional[Union[str, Path]] = None
) -> int:
    """Write an iterable of dictionaries as UTF-8 JSONL, guarding optional ``source_path`` aliases."""
    target = Path(path)
    if source_path is not None:
        ensure_distinct_paths(source_path, target)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(target, "w", encoding=encoding) as out_f:
        for item in items:
            out_f.write(json.dumps(item, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_packing_records(path: Path) -> list:
    """Both dynamic packing and concatenation skip malformed JSONL rows."""
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return list(iter_jsonl(path))
    if suffix == ".json":
        return read_json(path)
    if suffix == ".txt":
        return list(iter_text(path))
    return []
