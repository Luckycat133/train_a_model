"""Exercise integer quotas through the balanced merge CLI, not just its summary."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "merge_data.py"


@pytest.mark.parametrize("small,large", [(1, 49), (3, 47), (100, 161), (4, 4)])
def test_balanced_merge_keeps_exact_quota_for_each_category(tmp_path, small, large):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    sizes = {"small": small, "large": large}
    records = [{"category": cat, "id": n} for cat, size in sizes.items() for n in range(size)]
    (src / "shard.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in records), encoding="utf-8"
    )
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--mode", "balanced", "--input", str(src), "--output", str(out)],
        cwd=tmp_path, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    rows = [json.loads(line) for line in (out / "merged.jsonl").read_bytes().splitlines()]
    assert Counter(row["category"] for row in rows) == {"small": small, "large": small}
    unique = {(row["category"], row["id"]) for row in rows}
    assert len(unique) == 2 * small
    assert all(0 <= idx < sizes[cat] for cat, idx in unique)
    summary = json.loads((out / "merge_summary.json").read_bytes())
    assert summary["total"] == len(rows)
    assert summary["categories"] == {
        cat: {"original": n, "sampled": small, "target": small} for cat, n in sizes.items()
    }
