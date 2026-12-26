"""The public analyzer's update mode extends a vocabulary without renumbering it."""
import pytest

from src.data import VocabularyAnalyzer


@pytest.mark.parametrize("capacity, next_id", [(6, 1), (7, 6)])
def test_append_retains_old_character_ids_and_respects_capacity(capacity, next_id):
    vocab = VocabularyAnalyzer(max_vocab_size=capacity)
    vocab.build_from_texts(["甲甲乙"])
    old = vocab.encode("甲乙")
    assert old == [4, 5]

    vocab.build_from_texts(["丙" * 7], update=True)

    assert vocab.decode(old) == "甲乙"
    assert vocab.encode("甲乙丙") == [4, 5, next_id]
    assert vocab.freq["丙"] == 7
    assert len(vocab.token_to_id) == len(vocab.id_to_token) == capacity
    assert all(vocab.id_to_token[i] == t for t, i in vocab.token_to_id.items())


@pytest.mark.parametrize("fmt", ["json", "txt"])
def test_append_after_reload_preserves_previously_encoded_text(tmp_path, fmt):
    first = VocabularyAnalyzer(max_vocab_size=7)
    first.build_from_texts(["春春秋"])
    path = tmp_path / f"vocabulary.{fmt}"
    first.save(path, format=fmt)
    before = path.read_bytes()

    updated = VocabularyAnalyzer(max_vocab_size=7)
    updated.load(path, format=fmt)
    updated.build_from_texts(["冬冬冬"], update=True)
    other = tmp_path / f"extended.{fmt}"
    updated.save(other, format=fmt)

    restored = VocabularyAnalyzer(max_vocab_size=7)
    restored.load(other, format=fmt)
    assert restored.decode(first.encode("春秋")) == "春秋"
    assert restored.encode("春秋冬") == [4, 5, 6]
    assert path.read_bytes() == before


def test_new_words_are_ranked_by_frequency_then_name_once_eligible():
    vocab = VocabularyAnalyzer(vocab_type="word", min_freq=2, max_vocab_size=7)
    vocab.build_from_texts(["pear pear plum"])
    assert vocab.encode("pear plum") == [4, 1]
    vocab.build_from_texts(["plum lime lime fig fig fig"], update=True)
    assert vocab.encode("pear fig lime plum") == [4, 5, 6, 1]
    assert vocab.freq["plum"] == 2


def test_existing_tokens_do_not_swap_ids_when_frequency_order_changes():
    vocab = VocabularyAnalyzer(max_vocab_size=8)
    vocab.build_from_texts(["aab"])
    original = dict(vocab.token_to_id)
    vocab.build_from_texts(["bbb"], update=True)
    assert vocab.token_to_id == original
    assert vocab.freq["b"] == 4


def test_append_never_uses_reserved_ids_or_reassigns_reserved_words():
    special = {"<pad>": 0, "<unk>": 2, "z": 4}
    vocab = VocabularyAnalyzer(special_tokens=special, max_vocab_size=6)
    vocab.build_from_texts(["zzzabc"], update=True)
    assert vocab.encode("abcz") == [1, 3, 5, 4]
    assert vocab.decode([1, 3, 5, 4], skip_special=False) == "abcz"
    assert all(vocab.token_to_id[t] == i for t, i in special.items())


def test_rebuild_still_replaces_the_table_and_counters():
    vocab = VocabularyAnalyzer(max_vocab_size=6)
    vocab.build_from_texts(["甲甲乙"])
    vocab.build_from_texts(["baab"], update=False)
    assert vocab.encode("ab甲乙") == [4, 5, 1, 1]
    assert vocab.freq == {"a": 2, "b": 2}
