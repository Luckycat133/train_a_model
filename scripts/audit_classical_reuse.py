"""Audit full-passage reuse within a checksum-pinned training JSONL.

No model, tokenizer, test data, or network needed. Report positions, never source
text. This is a read-only diagnostic, not a rule to delete attributed variants.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryFile

WIDTH = 12
NON_HAN = re.compile(
    r"[^〇\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0002a6df"
    r"\U0002a700-\U0002ee5f\U0002f800-\U0002fa1f\U00030000-\U0003347f]"
)
DIGEST = re.compile("[0-9a-f]{64}")


def _hash(value):
    return hashlib.sha256(value).hexdigest()


def _mapping(path, expected):
    if path is None and expected is None:
        return {}
    if path is None or not isinstance(expected, str) or not DIGEST.fullmatch(expected):
        raise ValueError("supply both character map and SHA-256")
    data = path.read_bytes()
    if _hash(data) != expected:
        raise ValueError("character map SHA-256 mismatch")
    table = {}
    for line_no, row in enumerate(data.decode("utf-8-sig").splitlines(), 1):
        if not row.strip() or row.startswith("#"):
            continue
        source, _, options = row.partition("\t")
        targets = options.split()
        if (
            len(source) != 1
            or NON_HAN.search(source)
            or ord(source) in table
            or not targets
            or len(targets[0]) != 1
            or NON_HAN.search(targets[0])
        ):
            raise ValueError(f"invalid character map at line {line_no}")
        table[ord(source)] = targets[0]
    if not table:
        raise ValueError("empty character map")
    return table


def _unique_object(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate JSON field")
    return obj


def _reject_constant(_):
    raise ValueError("nonfinite number in JSON")


def _records(path, expected, table):
    seen = set()
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for line_no, raw in enumerate(fh, 1):
            digest.update(raw)
            try:
                row = json.loads(
                    raw.decode("utf-8"),
                    object_pairs_hook=_unique_object,
                    parse_constant=_reject_constant,
                )
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"malformed JSONL at line {line_no}") from exc
            if not isinstance(row, dict) or row.get("split") != "train":
                raise ValueError(f"expected train split at line {line_no}")
            key = row.get("doc_id")
            if not isinstance(key, str) or not key.strip() or key in seen:
                raise ValueError(f"missing or repeated doc_id at line {line_no}")
            seen.add(key)
            text = row.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"empty text at line {line_no}")
            try:
                key.encode("utf-8")
                content_hash = _hash(text.encode("utf-8"))
            except UnicodeEncodeError as exc:
                raise ValueError(f"invalid Unicode at line {line_no}") from exc
            if content_hash != row.get("clean_sha256"):
                raise ValueError(f"text SHA-256 mismatch at line {line_no}")
            yield (
                line_no,
                NON_HAN.sub("", unicodedata.normalize("NFKC", text)).translate(table),
            )
    if not seen:
        raise ValueError("empty training partition")
    if digest.hexdigest() != expected:
        raise ValueError("training SHA-256 mismatch")


def _relation(needle, host, pos):
    # The lengths and placement of this candidate have already been checked.
    if host.startswith(needle, pos):
        return "contained", None
    if len(needle) < 2 * WIDTH:
        return None
    # Locate the first mismatch by comparing runs, even on long common prefixes.
    lo, hi = 0, len(needle)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if host.startswith(needle[lo:mid], pos + lo):
            lo = mid
        else:
            hi = mid
    if host.startswith(needle[lo + 1 :], pos + lo + 1):
        return "one_substitution", lo
    return None


def _find(anchors, loc, data):
    """Shorter row is the query. For equal lengths, the later row is the query."""

    @lru_cache(maxsize=128)
    def read(idx):
        start, size, _ = loc[idx]
        return data[start : start + size].decode("utf-8")

    witnesses = {}
    # The same title or formula can recur thousands of times. Order each
    # bucket by length so an interior hit skips the whole overlong tail.
    for bucket in anchors.values():
        if len(bucket) > 1:
            bucket.sort(key=lambda signed: loc[abs(signed)][2])
    for host_id in sorted(loc, key=lambda n: (-loc[n][2], n)):
        host = read(host_id)
        for pos in range(len(host) - WIDTH + 1):
            candidates = anchors.get(host[pos : pos + WIDTH])
            if not candidates:
                continue
            room = max(len(host) - pos, pos + WIDTH)
            for signed in candidates:
                query = abs(signed)
                width = loc[query][2]
                if width > room:
                    break
                if width == len(host) and query <= host_id:
                    continue
                if query in witnesses and witnesses[query]["match"] == "contained":
                    continue
                start = pos if signed > 0 else pos + WIDTH - width
                if start < 0 or start + width > len(host):
                    continue
                needle = read(query)
                # The left anchor was considered at this very alignment
                # earlier in the scan. Only the right-only hits are new.
                if signed < 0 and host.startswith(needle[:WIDTH], start):
                    continue
                hit = _relation(needle, host, start)
                if hit is None or (query in witnesses and hit[0] != "contained"):
                    continue
                witnesses[query] = {
                    "line": query,
                    "host_line": host_id,
                    "start": start,
                    "end": start + width,
                    "match": hit[0],
                    "changed_offset": hit[1],
                }
    read.cache_clear()
    return witnesses


def audit(
    train: Path,
    train_sha256: str,
    *,
    character_map: Path | None = None,
    map_sha256: str | None = None,
    sample_limit: int = 5,
):
    """Count a row once. A full normalized containment takes precedence."""
    if type(sample_limit) is not int or sample_limit < 0:
        raise ValueError("sample limit must be a nonnegative integer")
    if not isinstance(train_sha256, str) or not DIGEST.fullmatch(train_sha256):
        raise ValueError("expected training SHA-256")
    table = _mapping(character_map, map_sha256)
    loc = {}
    anchors = defaultdict(list)
    originals = {}
    duplicates = {}
    han = rows = long_rows = 0
    # Keep the text on temporary storage, one normalized copy, no dense pair matrix.
    with TemporaryFile() as cache:
        for rows, text in _records(train, train_sha256, table):
            han += len(text)
            if len(text) < WIDTH:
                continue
            data = text.encode("utf-8")
            long_rows += int(len(text) >= 2 * WIDTH)
            # Identical rows otherwise turn one repeated passage into a quadratic
            # number of comparisons. Validate the bytes, not just the digest.
            key = hashlib.sha256(data).digest()
            if key in originals:
                first = originals[key]
                start, size, _ = loc[first]
                end = cache.tell()
                cache.seek(start)
                if cache.read(size) != data:
                    raise ValueError("normalized content digest collision")
                cache.seek(end)
                duplicates[rows] = first
                continue
            originals[key] = rows
            loc[rows] = cache.tell(), len(data), len(text)
            cache.write(data)
            anchors[text[:WIDTH]].append(rows)
            if len(text) >= 2 * WIDTH:
                # With at most one substitution, one of these disjoint ends is exact.
                anchors[text[-WIDTH:]].append(-rows)
        del originals
        hits = {}
        if loc:
            cache.flush()
            with mmap.mmap(cache.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                hits = _find(anchors, loc, mm)
    for idx, original in duplicates.items():
        earlier = hits.get(original)
        if earlier and earlier["match"] == "contained":
            hits[idx] = {**earlier, "line": idx}
        else:
            hits[idx] = {
                "line": idx,
                "host_line": original,
                "start": 0,
                "end": loc[original][2],
                "match": "contained",
                "changed_offset": None,
            }
    eligible = len(loc) + len(duplicates)
    by_kind = Counter(item["match"] for item in hits.values())
    return {
        "format": "classical-train-reuse-v1",
        "train_sha256": train_sha256,
        "map_sha256": map_sha256,
        "unicode_version": unicodedata.unidata_version,
        "normalization": "NFKC / Han / optional single-character map",
        "non_han_pattern": NON_HAN.pattern,
        "normalized_han": han,
        "rows": rows,
        "below_minimum": rows - eligible,
        "containment_eligible": eligible,
        "one_substitution_eligible": long_rows,
        "contained": by_kind["contained"],
        "one_substitution": by_kind["one_substitution"],
        "flagged_rows": len(hits),
        "examples": [hits[n] for n in sorted(hits)[:sample_limit]],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--train-sha256", required=True)
    parser.add_argument("--character-map", type=Path)
    parser.add_argument("--map-sha256")
    parser.add_argument("--sample-limit", type=int, default=5)
    args = parser.parse_args(argv)
    try:
        result = audit(**vars(args))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
