"""Exercise the shell merge command using only temporary input datasets."""
import json
import os
import signal
import shutil
import subprocess
from pathlib import Path

import pytest


pytestmark = pytest.mark.skipif(not shutil.which("bash"), reason="pipeline requires Bash")


@pytest.fixture
def pipeline(tmp_path):
    script = tmp_path / "scripts" / "data_pipeline.sh"
    script.parent.mkdir()
    shutil.copyfile(Path(__file__).resolve().parents[1] / "scripts" / script.name, script)
    processed = tmp_path / "dataset" / "processed"
    processed.mkdir(parents=True)
    inputs = (processed / "poetry.jsonl", processed.parent / "classical.jsonl", processed / "terms.jsonl")
    return script, inputs


def run_merge(script, target, **options):
    return subprocess.run(
        ["bash", str(script), "merge", "-o", str(target)],
        cwd=script.parents[1], text=True, capture_output=True, **options,
    )


def test_missing_newlines_do_not_join_records(pipeline, tmp_path):
    script, (poetry, classical, terms) = pipeline
    poetry.write_bytes(b'{"a":1}\r\n{"a":2}')
    classical.write_bytes(b'')
    terms.write_bytes(b'{"a":3}')
    output = tmp_path / "merged data.jsonl"
    result = run_merge(script, output)
    assert result.returncode == 0, result.stderr
    assert output.read_bytes() == b'{"a":1}\r\n{"a":2}\n{"a":3}\n'
    assert [json.loads(line)["a"] for line in output.read_bytes().splitlines()] == [1, 2, 3]
    assert "3 total records" in result.stdout


def test_merge_follows_output_symlink_and_reports_missing_sources(pipeline, tmp_path):
    script, (poetry, classical, terms) = pipeline
    poetry.write_bytes(b'{}\r\n')
    target = tmp_path / "previous"
    target.write_bytes(b"old")
    target.chmod(0o640)
    link = tmp_path / "merged"
    link.symlink_to(target.name)
    result = run_merge(script, link)
    assert result.returncode == 0, result.stderr
    assert link.is_symlink() and target.read_bytes() == b'{}\r\n'
    assert target.stat().st_mode & 0o777 == 0o640
    for missing in (classical, terms):
        assert f"File not found, skipping: {missing}" in result.stderr


@pytest.mark.parametrize("kind", ["direct", "symlink", "hardlink"])
def test_merge_rejects_input_alias(pipeline, tmp_path, kind):
    script, (poetry, _, _) = pipeline
    poetry.write_bytes(b'{"keep":1}')
    target = poetry if kind == "direct" else tmp_path / "alias"
    if kind == "symlink":
        target.symlink_to(poetry)
    elif kind == "hardlink":
        os.link(poetry, target)
    result = run_merge(script, target)
    assert result.returncode != 0 and "must differ from input" in result.stderr
    assert poetry.read_bytes() == b'{"keep":1}'


def test_failed_write_keeps_old_output(pipeline, tmp_path):
    resource = pytest.importorskip("resource")
    script, (poetry, _, _) = pipeline
    target = tmp_path / "merged.jsonl"
    target.write_bytes(b"previous output")
    poetry.write_bytes(b"{}\n" * 4096)

    def limit_file_size():
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (1024, 1024))

    result = run_merge(script, target, preexec_fn=limit_file_size)
    assert result.returncode != 0
    assert target.read_bytes() == b"previous output"
    assert not list(tmp_path.glob(".merge-*"))


def test_empty_sources_make_empty_output(pipeline, tmp_path):
    script, inputs = pipeline
    for source in inputs:
        source.touch()
    output = tmp_path / "empty.jsonl"
    result = run_merge(script, output)
    assert result.returncode == 0, result.stderr
    assert output.read_bytes() == b""
    assert "0 total records" in result.stdout
