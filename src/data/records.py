"""Readers shared by streaming, pretraining, packing and SFT datasets."""

import json
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Union


def iter_jsonl(path: Union[str, Path], on_invalid: Optional[Callable[[int], None]] = None) -> Iterator[Any]:
    with open(path, encoding="utf-8") as source:
        for number, line in enumerate(source, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                if on_invalid is not None:
                    on_invalid(number)
                continue
            yield record


def read_training_samples(
    path: Union[str, Path],
    parse_item: Callable[[Any], Optional[dict]],
    warn: Callable[[str], None],
) -> list:
    """Collect accepted training examples and preserve malformed-row diagnostics."""
    samples = []
    for record in iter_jsonl(path, lambda number: warn(f"Skipping malformed JSON at line {number}")):
        sample = parse_item(record)
        if sample:
            samples.append(sample)
    return samples


def read_json(path: Path, on_invalid: Optional[Callable[[Path], None]] = None) -> list:
    with open(path, encoding="utf-8") as source:
        try:
            records = json.load(source)
        except json.JSONDecodeError:
            if on_invalid is None:
                raise
            on_invalid(path)
            return []
    return records if isinstance(records, list) else [records]


def iter_text(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as source:
        for line in source:
            text = line.strip()
            if text:
                yield {"text": text}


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
