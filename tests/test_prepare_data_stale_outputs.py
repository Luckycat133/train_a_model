"""Do not feed a previous run's shard into the current data-preparation CLI."""

import json
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_data.py"
OLD_RECORD = {"id": "prior-run", "category": "general", "content": "上一次任务的过时语料记录", "source": "previous"}
NEW_CONTENT = "这是一份在本次数据准备中读到的全新测试文本"


def _jsonl(record):
    return (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")


def _directories(tmp_path):
    raw = tmp_path / "raw"
    output = tmp_path / "processed"
    raw.mkdir()
    output.mkdir()
    old = {
        "records_processed.jsonl": _jsonl(OLD_RECORD),
        "train.jsonl": _jsonl({"content": "上一轮已经验收的训练集"}),
        "val.jsonl": _jsonl({"content": "上一轮已经验收的验证集"}),
        "test.jsonl": _jsonl({"content": "上一轮已经验收的测试集"}),
        "data_summary.json": b'{"total_processed": 3, "status": "previous successful run"}\n',
    }
    for name, data in old.items():
        (output / name).write_bytes(data)
    return raw, output, old


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _invoke(tmp_path, raw, output, *flags):
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--input", str(raw), "--output", str(output), *flags],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )


@pytest.mark.parametrize(
    ("suffix", "unreadable"),
    [(".json", b'{"content":'), (".txt", b'\xff\xfe')],
    ids=["malformed-json", "invalid-utf8"],
)
def test_failed_conversion_never_consumes_an_earlier_shard(tmp_path, suffix, unreadable):
    raw, output, old = _directories(tmp_path)
    source = raw / ("records" + suffix)
    source.write_bytes(unreadable)

    result = _invoke(tmp_path, raw, output)

    assert result.returncode != 0, result.stdout + result.stderr
    assert source.name in result.stdout + result.stderr
    assert "数据集准备完成!" not in result.stdout
    assert {name: (output / name).read_bytes() for name in old} == old
    assert source.read_bytes() == unreadable


def test_successful_rerun_replaces_the_old_shard_and_uses_current_rows(tmp_path):
    raw, output, _ = _directories(tmp_path)
    (raw / "records.json").write_bytes(
        json.dumps([{"content": NEW_CONTENT}, {"content": NEW_CONTENT}], ensure_ascii=False).encode("utf-8")
    )

    result = _invoke(tmp_path, raw, output)

    assert result.returncode == 0, result.stdout + result.stderr
    fresh_rows = _read_jsonl(output / "records_processed.jsonl")
    assert len(fresh_rows) == 1
    assert fresh_rows[0]["content"] == "[CLS]" + NEW_CONTENT + "[SEP]"
    emitted_splits = [
        row
        for name in ("train.jsonl", "val.jsonl", "test.jsonl")
        for row in _read_jsonl(output / name)
    ]
    assert emitted_splits == fresh_rows
    summary = json.loads((output / "data_summary.json").read_text(encoding="utf-8"))
    assert summary["total_processed"] == 1
    assert sum(summary["splits"].values()) == 1


def test_colliding_shard_names_do_not_overwrite_processed_data(tmp_path):
    raw, output, old = _directories(tmp_path)
    (raw / "unique.txt").write_text(NEW_CONTENT)
    (raw / "records.txt").write_text(NEW_CONTENT)
    (raw / "records.json").write_text(json.dumps({"content": NEW_CONTENT + "另一来源"}))

    result = _invoke(tmp_path, raw, output)

    assert result.returncode != 0
    for name in ("records.json", "records.txt", "records_processed.jsonl"):
        assert name in result.stdout + result.stderr
    assert {p.name: p.read_bytes() for p in output.iterdir()} == old


def test_category_filter_cannot_replace_existing_splits_with_empty_selection(tmp_path):
    raw, output, old = _directories(tmp_path)
    (raw / "modern.txt").write_text(NEW_CONTENT)

    result = _invoke(tmp_path, raw, output, "--categories", "classical")

    assert result.returncode != 0
    assert "classical" in result.stdout + result.stderr
    assert {p.name: p.read_bytes() for p in output.iterdir()} == old


def test_unselected_colliding_stems_do_not_block_valid_selection(tmp_path):
    raw, output, old = _directories(tmp_path)
    (raw / "records.txt").write_text("not selected")
    (raw / "records.json").write_text("not even parsed")
    (raw / "modern.txt").write_text(NEW_CONTENT)

    result = _invoke(tmp_path, raw, output, "--categories", "modern")

    assert result.returncode == 0, result.stdout + result.stderr
    assert (output / "records_processed.jsonl").read_bytes() == old["records_processed.jsonl"]
    assert json.loads((output / "data_summary.json").read_bytes())["total_processed"] == 1
