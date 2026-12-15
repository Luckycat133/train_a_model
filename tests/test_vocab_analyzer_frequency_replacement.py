"""Loading a dictionary replaces the matching counters, not those of a previous project."""
import io
import json

import pytest

from src.data import VocabularyAnalyzer


def seeded_vocab():
    vocab = VocabularyAnalyzer()
    vocab.build_from_texts(["春春秋"])
    return vocab


def state(vocab):
    return dict(vocab.token_to_id), dict(vocab.id_to_token), dict(vocab.freq)


@pytest.mark.parametrize("fmt, include", [("json", False), ("json", True), ("txt", True)])
def test_load_replaces_the_previous_frequency_table(tmp_path, fmt, include):
    path = tmp_path / f"new.{fmt}"
    producer = VocabularyAnalyzer()
    producer.build_from_texts(["冬冬冬夏"])
    producer.save(path, format=fmt, include_freq=include)
    original = path.read_bytes()

    fresh = VocabularyAnalyzer()
    reused = seeded_vocab()
    for vocab in (fresh, reused):
        vocab.load(path, format=fmt)
    assert state(reused) == state(fresh)
    assert reused.get_stats() == fresh.get_stats()
    assert reused.decode(reused.encode("冬夏")) == "冬夏"
    assert set(reused.freq).isdisjoint("春秋")
    assert reused.freq["冬"] == (3 if include else 0)

    out = tmp_path / "saved.json"
    reused.save(out)
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["frequency"] == dict(fresh.freq)
    assert path.read_bytes() == original


def test_two_column_text_does_not_inherit_old_counts(tmp_path):
    path = tmp_path / "legacy.txt"
    path.write_text("4\t春\n5\t夏\t7\n", encoding="utf-8")
    vocab = seeded_vocab()
    vocab.load(path, format="txt")
    assert vocab.encode("春夏") == [4, 5]
    assert dict(vocab.freq) == {"夏": 7}


@pytest.mark.parametrize("fmt", ["json", "txt"])
def test_missing_file_preserves_usable_state(tmp_path, fmt):
    vocab = seeded_vocab()
    before = state(vocab)
    with pytest.raises(FileNotFoundError):
        vocab.load(tmp_path / f"missing.{fmt}", format=fmt)
    assert state(vocab) == before


@pytest.mark.parametrize("fmt", ["json", "txt"])
def test_late_conversion_failure_does_not_publish_partial_maps(tmp_path, fmt):
    path = tmp_path / f"partial.{fmt}"
    content = ('{"token_to_id":{"冬":4},"id_to_token":{"4":"冬","not-an-id":"夏"}}'
               if fmt == "json" else "4\t冬\t3\n5\t夏\tnot-a-number\n")
    path.write_text(content, encoding="utf-8")
    vocab = seeded_vocab()
    before = state(vocab)
    with pytest.raises(ValueError):
        vocab.load(path, format=fmt)
    assert state(vocab) == before
    assert path.read_text(encoding="utf-8") == content


def test_read_error_after_one_text_row_and_retry(tmp_path, monkeypatch):
    class Interrupted(io.StringIO):
        def __iter__(self):
            yield self.readline()
            raise OSError("interrupted read")

    path = tmp_path / "new.txt"
    text = "4\t冬\t3\n5\t夏\t1\n"
    path.write_text(text, encoding="utf-8")
    vocab = seeded_vocab()
    before = state(vocab)
    with monkeypatch.context() as patch:
        patch.setattr("src.data.analyzers.open", lambda *a, **k: Interrupted(text), raising=False)
        with pytest.raises(OSError, match="interrupted read"):
            vocab.load(path, format="txt")
    assert state(vocab) == before
    vocab.load(path, format="txt")
    assert vocab.decode([4, 5]) == "冬夏"
    assert dict(vocab.freq) == {"冬": 3, "夏": 1}


@pytest.mark.parametrize("bad", [None, 19])
def test_existing_length_error_leaves_state_intact(tmp_path, bad):
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps({"token_to_id": bad, "id_to_token": {}}), encoding="utf-8")
    vocab = seeded_vocab()
    before = state(vocab)
    with pytest.raises(TypeError) as expected:
        len(bad)
    with pytest.raises(TypeError) as actual:
        vocab.load(path)
    assert str(actual.value) == str(expected.value)
    assert state(vocab) == before


@pytest.mark.parametrize("frequency", [None, {"甲": 0, "未入表": 7}])
def test_json_optional_frequency_keeps_legacy_null_and_explicit_values(tmp_path, frequency):
    path = tmp_path / "incoming.json"
    expected_ids = {"<unk>": 1, "甲": 9}
    path.write_text(json.dumps({
        "token_to_id": expected_ids,
        "id_to_token": {"1": "<unk>", "9": "甲"},
        "frequency": frequency,
    }), encoding="utf-8")
    vocab = seeded_vocab()
    vocab.load(path)
    assert vocab.token_to_id == expected_ids
    assert vocab.encode("甲旧") == [9, 1]
    out = tmp_path / "re-export.json"
    vocab.save(out)
    assert json.loads(out.read_bytes())["frequency"] == (frequency or {})


def test_txt_mixed_fields_preserve_explicit_zero_without_retaining_old_tokens(tmp_path):
    path = tmp_path / "new.txt"
    path.write_bytes("5\t春\r\n7\t新\t0\r\n".encode("utf-8"))
    vocab = seeded_vocab()
    vocab.load(path, format="txt")
    assert vocab.encode("春新秋") == [5, 7, 1]
    assert dict(vocab.freq) == {"新": 0}


@pytest.mark.parametrize(
    ("fmt", "bad", "error"),
    [("json", b'{"token_to_id":{"new":9},"id_to_token":{"9":"new"},"frequency":19}', TypeError),
     ("txt", b"9\tnew\t3\n\xff\n", UnicodeDecodeError)],
)
def test_parse_failure_preserves_source_and_previous_tables_then_allows_retry(tmp_path, fmt, bad, error):
    path = tmp_path / ("new." + fmt)
    path.write_bytes(bad)
    vocab = seeded_vocab()
    before = state(vocab)
    with pytest.raises(error):
        vocab.load(path, format=fmt)
    assert state(vocab) == before
    assert path.read_bytes() == bad
    incoming = VocabularyAnalyzer()
    incoming.build_from_texts(["新", "甲甲"])
    incoming.save(path, format=fmt)
    fresh = VocabularyAnalyzer()
    fresh.load(path, format=fmt)
    vocab.load(path, format=fmt)
    assert state(vocab) == state(fresh)
