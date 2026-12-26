"""Synthetic-only regressions for URL/email replacement in data preparation."""
import importlib.util
import warnings
from pathlib import Path

import pytest


def test_cleaner_compiles_with_strict_literal_escape_checks():
    # Python 3.12 promoted invalid escapes from DeprecationWarning to SyntaxWarning.
    script = Path(__file__).resolve().parents[1] / "scripts" / "prepare_data.py"
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        warnings.simplefilter("error", SyntaxWarning)
        compile(script.read_bytes(), str(script), "exec", dont_inherit=True)


@pytest.fixture
def cleaner(monkeypatch, tmp_path):
    # Importing the cleaner must not open an unused CLI log in the caller's directory.
    monkeypatch.chdir(tmp_path)
    script = Path(__file__).resolve().parents[1] / "scripts" / "prepare_data.py"
    spec = importlib.util.spec_from_file_location("prepare_data_cleaner_test", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert not (tmp_path / "prepare_data.log").exists()
    return module.DataCleaner()


@pytest.mark.parametrize("suffix", ["^NOTE", "<NOTE", ">NOTE"])
def test_url_replacement_preserves_adjacent_non_url_text(cleaner, suffix):
    assert cleaner.url_pattern.match("https://example.com" + suffix).group() == "https://example.com"
    # The existing Unicode filter removes caret/angle brackets, but must not lose NOTE.
    expected_suffix = suffix.replace("^", "").replace("<", "").replace(">", "")
    assert cleaner.clean_text("链接 https://example.com" + suffix) == "链接 [URL]" + expected_suffix


@pytest.mark.parametrize("url", [
    "http://example.com",
    "https://[2001:db8::1]:8080/a?b=c",
    "https://sub-domain.example.com:8080/a_b/c-d?key=value&other=a+b",
    "https://example.com/a;param=value?q=%E4%B8%AD",
    "https://example.com/it's",
])
def test_existing_url_forms_still_replace_completely(cleaner, url):
    assert cleaner.url_pattern.fullmatch(url)
    assert cleaner.clean_text("前文 " + url + " 后文") == "前文 [URL] 后文"


@pytest.mark.parametrize("suffix", ["c|m", "c|M", "C|m"])
def test_pipe_is_not_an_email_suffix_letter(cleaner, suffix):
    invalid = "reader@example." + suffix
    assert cleaner.email_pattern.search(invalid) is None
    assert cleaner.clean_text(invalid) == "readerexample." + suffix.replace("|", "")


@pytest.mark.parametrize("email", ["reader@example.com", "Reader+tag@example.CO", "reader@example.CoM"])
def test_valid_email_suffix_case_is_preserved(cleaner, email):
    assert cleaner.email_pattern.fullmatch(email)
    assert cleaner.clean_text("联系 " + email) == "联系 [EMAIL]"


def test_replacement_options_and_unicode_policy_remain_unchanged(cleaner):
    text = "古詩\n甲乙 https://example.com/a?b=c reader@example.com"
    assert "[URL]" not in cleaner.clean_text(text, remove_urls=False)
    assert "[EMAIL]" not in cleaner.clean_text(text, remove_emails=False)
    assert cleaner.clean_text("古詩\n甲乙", normalize_whitespace=False) == "古詩\n甲乙"
    assert cleaner.clean_text("古詩\n甲乙") == "古詩 甲乙"
