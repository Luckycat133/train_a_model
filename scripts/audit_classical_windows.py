"""Compare same-document prefix coverage on the exact packed training stream.

Measure exposure opportunities, without loading a model or modifying inputs.
Run from the checkout with python -m scripts.audit_classical_windows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from src.corpus.sampling import validate_window_shifts


def spans(path, expected):
    """Yield [start, stop) token ranges without EOS. Verify the whole input."""
    checksum = hashlib.sha256()
    start = offset = 0
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            checksum.update(chunk)
            ids = np.frombuffer(chunk, dtype="<u2")
            if np.any(ids == 0) or np.any(ids == 2):
                raise ValueError("unexpected padding or BOS in packed training stream")
            for end in np.flatnonzero(ids == 3):
                end = offset + int(end)
                if end == start:
                    raise ValueError("empty document")
                yield start, end
                start = end + 1
            offset += len(ids)
    if checksum.hexdigest() != expected:
        raise ValueError("training SHA-256 mismatch")
    if offset < 2 or offset != start:
        raise ValueError("expected a nonempty stream ending in document EOS")


def audit(path: Path, expected: str, context: int, shifts: list[int], history: list[int],
          *, batch: int | None = None, allow_extra_window: bool = False):
    """An eligible target has k preceding tokens within its own source document.

    Count these by (target_index - 1) mod context. Each complete period
    contributes one to each bin, plus a residual interval that may wrap around
    the histogram. The actual training data never wraps around.
    """
    if not isinstance(expected, str) or not re.fullmatch("[0-9a-f]{64}", expected):
        raise ValueError("expected lowercase training SHA-256")
    if not isinstance(shifts, list) or not 1 <= len(shifts) <= 1024:
        raise ValueError("supply 1..1024 per-epoch shifts")
    size = path.stat().st_size
    if size % 2 or type(context) is not int or not 1 <= context <= 65536:
        raise ValueError("expected aligned uint16 stream and context of 1..65536")
    if (not isinstance(history, list) or not 1 <= len(history) <= 32
            or any(type(k) is not int or not 1 <= k <= context for k in history)
            or len(set(history)) != len(history)):
        raise ValueError("expected distinct prefix lengths within context")
    count = size // 2
    validate_window_shifts(count, context, len(shifts), shifts, batch=batch,
                           allow_extra_window=allow_extra_window)
    adjustments = {k: [0] * (context + 1) for k in history}
    docs = end = 0
    for start, end in spans(path, expected):
        docs += 1
        for k, delta in adjustments.items():
            eligible = end - start - k
            if eligible <= 0:
                continue
            full, residual = divmod(eligible, context)
            first = (start + k - 1) % context
            last = first + residual
            delta[0] += full
            delta[first] += 1
            if last > context:
                delta[0] += 1
                last -= context
            delta[last] -= 1
    if end + 1 != count:
        raise ValueError("unexpected final document position")

    result = {}
    positions = np.arange(context)
    for k in history:
        bins = np.cumsum(adjustments[k][:-1], dtype=np.int64)
        missed = []
        seen = np.zeros(context, dtype=np.int32)
        for shift in shifts:
            # Targets in the first short window already satisfy target >= k.
            visible = (positions + shift) % context + 1 >= k
            seen += visible
            missed.append(int(bins[~visible].sum()))
        result[str(k)] = {
            "eligible": int(bins.sum()),
            "fixed_never": int(bins[:k - 1].sum()),
            "trial_never": int(bins[seen == 0].sum()),
            "per_epoch_missed": missed,
            "trial_seen_epochs": np.bincount(
                seen, weights=bins, minlength=len(shifts) + 1
            ).astype(np.int64).tolist(),
        }
    report = {
        "format": "classical-window-coverage-v1",
        "sha256": expected,
        "total_targets": count - 1,
        "non_eos": count - docs,
        "documents": docs,
        "context": context,
        "windows": (count - 2) // context + 1,
        "shifts": shifts,
        "metrics": result,
        "quality_passed": False,
    }
    if batch is not None:
        report.update(batch=batch, allow_extra_window=allow_extra_window,
                      windows_per_epoch=[(count - 2 + s) // context + 1 for s in shifts],
                      batches_per_epoch=(report["windows"] - 1) // batch + 1)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-bin", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--context", required=True, type=int)
    parser.add_argument("--shifts", required=True, type=int, nargs="+")
    parser.add_argument("--history", required=True, type=int, nargs="+")
    parser.add_argument("--batch", type=int, help="Show per-epoch rows and batch count")
    parser.add_argument("--allow-extra-window", action="store_true",
                        help="Allow one extra window within existing batches (requires --batch)")
    args = parser.parse_args()
    print(json.dumps(audit(args.train_bin, args.sha256, args.context,
                           args.shifts, args.history, batch=args.batch,
                           allow_extra_window=args.allow_extra_window), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
