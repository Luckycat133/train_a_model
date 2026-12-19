"""Keep independent evaluation sets without dropping duplicate source annotations."""

import json
import random
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_data.py"
SPLITS = ("train", "val", "test")


def _run(tmp_path, sources, ratios, seed=13):
    raw = tmp_path / "raw"
    output = tmp_path / "processed"
    raw.mkdir()
    for name, rows in sources.items():
        (raw / name).write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    # Invoke the real entry point with an isolated random seed, log and inputs.
    cmd = [
        sys.executable, "-c",
        "import random, runpy, sys; random.seed(int(sys.argv.pop(1))); "
        "runpy.run_path(sys.argv.pop(1), run_name='__main__')",
        str(seed), str(SCRIPT), "--input", str(raw), "--output", str(output),
    ]
    for name, ratio in zip(SPLITS, ratios):
        cmd.extend([f"--{name}-ratio", str(ratio)])
    subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True, check=True, timeout=20)
    splits = [[json.loads(line) for line in (output / f"{name}.jsonl")
               .read_text(encoding="utf-8").splitlines()] for name in SPLITS]
    summary = json.loads((output / "data_summary.json").read_text(encoding="utf-8"))
    assert summary["splits"] == dict(zip(SPLITS, map(len, splits)))
    assert summary["total_processed"] == sum(map(len, splits))
    return splits


@pytest.mark.parametrize("seed", [0, 19])
def test_same_cleaned_text_stays_together_without_losing_provenance(tmp_path, seed):
    text = "两个来源共用的合成评估文本"
    train, val, test = _run(tmp_path, {
        "classical.json": [{"content": text, "metadata": {"label": "甲"}}],
        "modern.json": [{"content": f"<b>{text}</b>", "metadata": {"label": "乙"}}],
    }, (.5, 0, .5), seed)
    assert not val
    assert not ({row["content"] for row in train} & {row["content"] for row in test})
    assert sorted((row["source"], row["category"], row["metadata"]["label"])
                  for row in train + test) == [
        ("classical.json", "classical", "甲"), ("modern.json", "modern", "乙")]


@pytest.mark.parametrize("ratios", [(0.6, .2, .2), (0, .5, .5), (0, 0, 1)])
def test_unique_corpus_retains_legacy_seeded_membership_and_order(tmp_path, ratios):
    texts = [f"准备数据集用的唯一合成样本{i}" for i in range(13)]
    splits = _run(tmp_path, {"records.json": [{"content": text} for text in texts]}, ratios)
    shuffled = ["[CLS]" + text + "[SEP]" for text in texts]
    random.Random(13).shuffle(shuffled)
    t = int(len(texts) * ratios[0])
    v = t + int(len(texts) * ratios[1])
    assert [[r["content"] for r in rows] for rows in splits] == [
        shuffled[:t], shuffled[t:v], shuffled[v:]]


@pytest.mark.parametrize("seed", [1, 17, 29])
def test_mixed_corpus_keeps_all_sources_and_disjoint_holdouts(tmp_path, seed):
    # Uneven groups and three active partitions exercise both cut points.
    texts = [f"两次采集中的合成回归语料{i}" for i in range(10)]
    sources = {
        f"source{source}.json": [{"content": text} for i, text in enumerate(texts)
                                 if (source == 0 or (i % (source + 1) == 0))]
        for source in range(3)
    }
    splits = _run(tmp_path, sources, (.5, .25, .25), seed)
    contents = [{row["content"] for row in split} for split in splits]
    assert all(contents)
    assert all(contents[i].isdisjoint(contents[j]) for i, j in ((0, 1), (0, 2), (1, 2)))
    assert sorted((row["source"], row["content"]) for split in splits for row in split) == sorted(
        (source, "[CLS]" + row["content"] + "[SEP]")
        for source, rows in sources.items() for row in rows)
