"""Real failure pattern: one damaged entry used to cost a whole volume."""
import hashlib

import pytest

from src.corpus.sections import audit_sections


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def scan(text):
    result = audit_sections(text, sha(text))
    assert result["source_sha256"] == sha(text)
    assert result["training_approved"] is False
    previous = 0
    for row in result["sections"]:
        a, b = row["start0"], row["end0"]
        assert previous <= a < b <= len(text)
        assert not text[previous:a].strip()
        assert sha(text[a:b]) == row["sha256"]
        if row["ordinal"]:
            assert a < row["title_end0"] <= row["body_start0"] <= b
            assert text[a] == "◎"
        previous = b
    assert not text[previous:].strip()
    return result["sections"]


@pytest.mark.parametrize("break_", ["\n", "\r", "\r\n"])
def test_held_volume_keeps_exact_independent_spans(break_):
    raw = break_.join(["○某卷", "◎甲傳", "𠮷\U000e0100氏嘗問，未可乎？", "", "◎乙傳", "余?未決。",
                       "◎丙傳", "余語之。", ""])
    entries = scan(raw)
    assert [x["ordinal"] for x in entries] == [0, 1, 2, 3]
    assert [x["flags"] for x in entries] == [["prefix"], [], ["placeholder"], []]
    assert raw[entries[1]["start0"]:entries[1]["end0"]] == "◎甲傳" + break_ + "𠮷\U000e0100氏嘗問，未可乎？"
    assert entries[1]["title_end0"] == raw.index("甲傳") + 2
    assert entries[1]["body_start0"] == raw.index("𠮷")


def test_invalid_title_still_breaks_the_previous_entry():
    raw = "◎甲\n事已畢。\n◎\n失其名。\n◎乙\n◎丙\n諸生請問。\n◎丁"
    rows = scan(raw)
    assert len(rows) == 5
    assert rows[0]["end0"] == raw.index("。") + 1
    assert "invalid_title" in rows[1]["flags"]
    assert "no_body" in rows[2]["flags"] and "no_body" in rows[4]["flags"]
    assert not rows[3]["flags"]


@pytest.mark.parametrize("defect,flag", [("氵公", "component"), ("股忄栗", "component"),
                        ("劉讠某", "component"), ("□", "placeholder"), ("\ufffd", "placeholder"),
                        ("\U000f0301", "placeholder"), ("\ue000", "placeholder")])
def test_damage_in_title_or_prose_stays_local(defect, flag):
    raw = f"◎彼{defect}者\n此人也。\n◎甲\n此{defect}也。\n◎乙\n後至。"
    assert [r["flags"] for r in scan(raw)] == [[flag], [flag], []]


def test_nested_or_inline_marker_never_invents_a_record():
    raw = "◎記\n△其一\n序中◎符。\n  ◎別記\n未完，\n◎另記\n畢。”"
    first, second = scan(raw)
    assert set(first["flags"]) == {"embedded_marker", "nested_marker", "unfinished"}
    assert second["flags"] == []


def test_unmarked_prose_is_one_prefix_without_auto_admission():
    assert scan("無題之序。")[0]["flags"] == ["prefix"]
    assert scan("  \n \t") == []
    assert scan("") == []
    assert scan("\r\n◎記\n有之。\n\t")[0]["ordinal"] == 1


def test_equal_text_is_located_by_source_position():
    entry = "◎記\n嘗見之。"
    one, two = scan(entry + "\n" + entry)
    assert one["sha256"] == two["sha256"] and two["start0"] == len(entry) + 1


@pytest.mark.parametrize("body,flag", [
    ("事畢。\n　○卷二\n他事。", "nested_marker"),
    ("事畢。△卷二\n他事。", "nested_marker"),
    ("劉〓某。", "placeholder"),
    ("劉■某。", "placeholder"),
    ("其字作⿰木公。", "component"),
    ("其字作⺡。", "component"),
    ("其字作⽔。", "component"),
])
def test_alternate_markers_and_unresolved_glyphs(body, flag):
    record, following = scan("◎甲\n" + body + "\n◎乙\n無他。")
    assert flag in record["flags"]
    assert following["flags"] == []


def test_damaged_heading_and_mark_in_prefix_require_review():
    prefix, row = scan("序◎誤題\n◎甲傳。昔人嘗至。\n以此記之。")
    assert "embedded_marker" in prefix["flags"]
    assert "suspect_title" in row["flags"]


def test_bom_and_empty_lines_keep_their_source_coordinates():
    text = "\ufeff◎甲\r\n\r\n有之。\n◎乙\n亦有之。"
    prefix, first, second = scan(text)
    assert "prefix" in prefix["flags"] and prefix["end0"] == 1
    assert first["start0"] == 1 and first["body_start0"] == 5
    assert text[first["body_start0"]:first["end0"]] == "\r\n有之。"
    assert second["ordinal"] == 2


@pytest.mark.parametrize("pin", ["", "X" * 64, True, None, sha("◎記\n體。")])
def test_exact_parent_digest_is_required(pin):
    with pytest.raises(ValueError):
        audit_sections("◎記\r\n體。", pin)
