"""Regression coverage for formatter data preservation and public entry points."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from src.data import JSONLFormatter, SentenceFormatter, DialogueFormatter
from src.data.formatters import create_formatter


@pytest.mark.parametrize('body', ['{"text":"hello"}', ' \n {"text":"hello"}', '{\n  "text": "hello"\n}', '[{"text":"hello"}]', '\n [{"text":"hello"}]'])
def test_json_detection_handles_objects_arrays_and_whitespace(tmp_path, body):
    source = tmp_path / 'source.json'
    source.write_text(body)
    output = tmp_path / 'out.jsonl'
    stats = create_formatter('jsonl').convert(source, output)
    assert json.loads(output.read_text()) == {'text': 'hello'}
    assert (stats.input_count, stats.output_count) == (1, 1)


def test_jsonl_with_json_extension(tmp_path):
    source = tmp_path / 'source.json'
    source.write_text('{"text":"one"}\n{"text":"two"}\n')
    output = tmp_path / 'out.jsonl'
    stats = JSONLFormatter().convert(source, output)
    assert [json.loads(line)['text'] for line in output.read_text().splitlines()] == ['one', 'two']
    assert stats.output_count == 2


def test_sentence_metadata_is_written_and_counted(tmp_path):
    source = tmp_path / 'source.jsonl'
    source.write_text('{"id":"source-1","text":"Hello world. Another sentence."}\n')
    output = tmp_path / 'out.jsonl'
    formatter = create_formatter('sentence', add_metadata=True)
    stats = formatter.format_file(source, output, output_key='segments')
    row = json.loads(output.read_text())
    assert row['id'] == 'source-1'
    assert row['text'] == 'Hello world. Another sentence.'
    assert row['segments'] == formatter.format(row['text'])
    assert row['sentence_count'] == len(row['segments'])
    assert (stats.input_count, stats.output_count, stats.skipped_count) == (1, 1, 0)


def test_sentence_cli_skips_non_object_rows_and_keeps_later_sentences(tmp_path):
    source = tmp_path / "source.jsonl"
    rows = [
        {"id": "first", "text": "First sentence."},
        None,
        ["this is not a record"],
        "not a record",
        42,
        {"id": "missing-text"},
        {"id": "last", "text": "Last sentence. Still present."},
    ]
    original = "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")
    source.write_bytes(original)
    output = tmp_path / "out.jsonl"
    result = subprocess.run(
        [sys.executable, "-B", "-m", "src.data.formatters", "--type", "sentence",
         "--input", str(source), "--output", str(output)],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, check=True,
    )
    assert [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()] == [
        {"text": "First sentence.", "source_id": "first"},
        {"text": "Last sentence.", "source_id": "last"},
        {"text": "Still present.", "source_id": "last"},
    ]
    stats = json.loads(result.stdout.partition("格式化完成：")[2])
    assert (stats["input"], stats["output"], stats["skipped"], stats["errors"]) == (7, 3, 5, 0)
    assert source.read_bytes() == original

    metadata = tmp_path / "metadata.jsonl"
    stats = SentenceFormatter(add_metadata=True).format_file(source, metadata)
    records = [json.loads(line) for line in metadata.read_text(encoding="utf-8").splitlines()]
    assert [record["id"] for record in records] == ["first", "last"]
    assert [record["sentence_count"] for record in records] == [1, 2]
    assert (stats.input_count, stats.output_count, stats.skipped_count, stats.error_count) == (7, 2, 5, 0)


CASES = [
    ('auto', '{"text":"one"}\n'),
    ('json', '{"text":"one"}'),
    ('jsonl', '{"text":"one"}\n'),
    ('csv', 'text\none\n'),
    ('text', 'one\n'),
    ('sentence', '{"text":"Hello world."}\n'),
    ('dialogue', '{"messages":[{"role":"user","content":"hello"}]}\n'),
]


def convert(kind, source, output):
    if kind == 'sentence':
        return SentenceFormatter().format_file(source, output)
    if kind == 'dialogue':
        return DialogueFormatter().convert(source, output, input_format='openai')
    formatter = JSONLFormatter()
    if kind == 'auto':
        return formatter.convert(source, output, input_format='jsonl')
    return getattr(formatter, f'convert_{kind}_to_jsonl')(source, output)


@pytest.mark.parametrize('kind,body', CASES)
@pytest.mark.parametrize('alias', ['same', 'symlink', 'hardlink'])
def test_output_alias_rejected_without_truncating_input(tmp_path, kind, body, alias):
    source = tmp_path / 'source'
    source.write_text(body)
    source.chmod(0o640)
    output = source if alias == 'same' else tmp_path / 'output'
    if alias == 'symlink':
        output.symlink_to(source)
    elif alias == 'hardlink':
        os.link(source, output)
    with pytest.raises(ValueError, match='same file'):
        convert(kind, source, output)
    assert source.read_text() == body
    assert source.stat().st_mode & 0o777 == 0o640
    assert output.is_symlink() == (alias == 'symlink')


def test_unrelated_output_keeps_permissions_and_symlink(tmp_path):
    source = tmp_path / 'source.jsonl'
    source.write_text('{"text":"one"}\n')
    target = tmp_path / 'target.jsonl'
    target.write_text('old output')
    target.chmod(0o640)
    output = tmp_path / 'output.jsonl'
    output.symlink_to(target)
    inode = target.stat().st_ino
    JSONLFormatter().convert(source, output)
    assert output.is_symlink()
    assert target.stat().st_ino == inode
    assert target.stat().st_mode & 0o777 == 0o640
    assert target.read_text() == source.read_text().replace(':', ': ')


def test_formatter_module_cli(tmp_path):
    source = tmp_path / 'source.json'
    source.write_text('{"text":"hello"}')
    output = tmp_path / 'output.jsonl'
    result = subprocess.run([sys.executable, '-m', 'src.data.formatters', '--input', str(source), '--output', str(output)], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_text()) == {'text': 'hello'}


def test_text_to_jsonl_line_numbers_and_semicolon_sentences():
    from src.data.formatters import JSONLFormatter
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        src = tmp / "lines.txt"
        out = tmp / "lines.jsonl"
        src.write_text("第一行\n第二行\n", encoding="utf-8")
        JSONLFormatter().convert_text_to_jsonl(src, out, add_line_numbers=True)
        rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
        assert [r["line_number"] for r in rows] == [1, 2]
    assert SentenceFormatter().format("First clause; second clause.") == ["First clause;", "second clause."]
