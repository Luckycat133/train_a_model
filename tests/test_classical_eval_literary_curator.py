"""Unit and CLI tests for Stage R6 Classical Chinese literary corpus curator."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from scripts import classical_ops
from scripts.classical_eval import literary_corpus_curator as curator


def _write_tokenizer(path: Path, chars: str) -> Path:
    vocab = {"<pad>": 0, "<unk>": 1}
    for idx, ch in enumerate(chars, start=2):
        vocab[ch] = idx
    path.write_text(json.dumps({"vocab": vocab}, ensure_ascii=False), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("rel_path", "title", "expected_reason"),
    [
        ("史藏/正史/史記.md", "", "chronicle_or_gazetteer"),
        ("史部/編年/資治通鑑.md", "", "chronicle_or_gazetteer"),
        ("方志/縣志/臨海縣志.md", "", "chronicle_or_gazetteer"),
        ("子藏/醫藏/傷寒論.md", "", "non_literary_collection"),
        ("算法/九章算術.md", "", "non_literary_collection"),
        ("現代作品/散文.md", "", "non_literary_collection"),
        ("未知/其他/雜檔.md", "", "unclassified_collection"),
    ],
)
def test_classify_source_path_rejects_non_literary(rel_path: str, title: str, expected_reason: str) -> None:
    res = curator.classify_source_path(rel_path, title=title)
    assert res["accepted"] is False
    assert res["category"] is None
    assert res["reason"] == expected_reason


@pytest.mark.parametrize(
    ("rel_path", "expected_category"),
    [
        ("诗藏/唐詩三百首.md", "poetry"),
        ("诗藏/诗集/唐诗.md", "poetry"),
        ("诗藏/词集/词选.md", "ci_qu"),
        ("诗藏/剧曲/云谣集.md", "ci_qu"),
        ("诗藏/诗话/然脂余韵.md", "poetics_criticism"),
        ("诗藏/词话/看山阁.md", "poetics_criticism"),
        ("chinese-poetry/poet.tang.0.json.md", "poetry"),
        ("词集/稼軒長短句.md", "ci_qu"),
        ("剧曲/牡丹亭.md", "ci_qu"),
        ("诗话/滄浪詩話.md", "poetics_criticism"),
        ("集藏/四库别集/李太白集.md", "literary_anthology"),
        ("艺藏/書法論.md", "arts_aesthetics"),
        ("子藏/笔记/世說新語.md", "classical_notes"),
    ],
)
def test_classify_source_path_accepts_literary(rel_path: str, expected_category: str) -> None:
    res = curator.classify_source_path(rel_path)
    assert res["accepted"] is True
    assert res["category"] == expected_category


def test_curate_markdown_preserves_orthography_and_filters_noise(tmp_path: Path) -> None:
    src_dir = tmp_path / "corpus"
    (src_dir / "诗集").mkdir(parents=True)
    (src_dir / "史藏").mkdir(parents=True)

    trad_poem = (
        "---\n"
        "title: 登高\n"
        "---\n"
        "風急天高猿嘯哀，渚清沙白鳥飛回。無邊落木蕭蕭下，不盡長江滾滾來。\n"
        "\ue001缺字占位符\n"
        "中华书局影印本版權所有\n"
        "【未闭合括号\n"
        "春風春風春風春風春風春風\n"
        "短句\n"
    )
    (src_dir / "诗集" / "dufu.md").write_text(trad_poem, encoding="utf-8")
    (src_dir / "史藏" / "records.md").write_text("# 實錄\n太祖實錄卷一記載軍務糧饷甚詳。\n", encoding="utf-8")

    vocab_chars = "登高風急天高猿嘯哀渚清沙白鳥飛回無邊落木蕭蕭下不盡長江滾滾來，。"
    tok_path = _write_tokenizer(tmp_path / "tokenizer.json", vocab_chars)

    out_dir = tmp_path / "out"
    manifest = curator.curate_markdown_sources(src_dir, out_dir, tokenizer_path=tok_path)

    assert manifest["schema_version"] == "classical-literary-curation-v1"
    assert manifest["quality_passed"] is False
    assert manifest["orthography_preserved"] is True
    assert manifest["accepted_documents"] == 1
    assert manifest["category_counts"] == {"poetry": 1}
    assert manifest["rejected_reasons"]["chronicle_or_gazetteer"] == 1
    assert manifest["rejected_reasons"]["pua_or_placeholder_glyph"] == 1
    assert manifest["rejected_reasons"]["modern_editorial_note"] == 1
    assert manifest["rejected_reasons"]["unbalanced_brackets"] == 1
    assert manifest["rejected_reasons"]["triple_repetition_loop"] == 1
    assert manifest["rejected_reasons"]["below_min_han"] == 1
    assert manifest["oov_gate_passed"] is True
    assert str(tmp_path) not in json.dumps(manifest, ensure_ascii=False)

    jsonl_lines = (out_dir / "curated_literary.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(jsonl_lines) == 1
    row = json.loads(jsonl_lines[0])
    assert "風急天高猿嘯哀" in row["text"]


def test_curate_markdown_oov_gate_fail_and_symlink_rejection(tmp_path: Path) -> None:
    src_dir = tmp_path / "corpus"
    (src_dir / "诗集").mkdir(parents=True)
    (src_dir / "诗集" / "poem.md").write_text("# 詠物\n明月幾時有，把酒問青天。不知天上宮闕，今夕是何年。\n", encoding="utf-8")

    tok_path = _write_tokenizer(tmp_path / "tokenizer.json", "明月")
    manifest = curator.curate_markdown_sources(src_dir, tmp_path / "out", tokenizer_path=tok_path)
    assert manifest["oov_gate_passed"] is False
    assert manifest["oov_rate"] >= 0.01

    link_path = src_dir / "诗集" / "link.md"
    os.symlink(src_dir / "诗集" / "poem.md", link_path)
    with pytest.raises(ValueError, match="Symlink input is not allowed"):
        curator.curate_markdown_sources(src_dir, tmp_path / "out2", tokenizer_path=tok_path)


def test_classify_source_path_segment_scoped_rejects_and_title_exceptions() -> None:
    # Legitimate poetry in literary path whose title mentions 碑记 or 职官 should be accepted.
    accepted = curator.classify_source_path("诗藏/唐詩.md", title="題古碑記後")
    assert accepted["accepted"] is True
    assert accepted["category"] == "poetry"

    # Chronicle/gazetteer titles are still rejected even under literary-looking path.
    rejected = curator.classify_source_path("集藏/文总集/卷一.md", title="太祖實錄")
    assert rejected["accepted"] is False
    assert rejected["reason"] == "chronicle_or_gazetteer"


def test_curate_markdown_redirect_stub_rejected_explicitly(tmp_path: Path) -> None:
    src_dir = tmp_path / "corpus"
    (src_dir / "诗藏" / "诗集").mkdir(parents=True)
    redirect_doc = "---\ntitle: 某書\nredirect_to: 诗藏/诗集/他書.md\n---\n\n"
    (src_dir / "诗藏" / "诗集" / "stub.md").write_text(redirect_doc, encoding="utf-8")

    manifest = curator.curate_markdown_sources(src_dir, tmp_path / "out")
    assert manifest["accepted_documents"] == 0
    assert manifest["rejected_reasons"] == {"redirect_stub": 1}
    assert "empty_after_cleaning" not in manifest["rejected_reasons"]


def test_curate_markdown_rejects_invalid_oov_threshold(tmp_path: Path) -> None:
    src_dir = tmp_path / "corpus"
    src_dir.mkdir()
    for bad in (float("nan"), float("inf"), -0.1, 1.5, True):
        with pytest.raises(ValueError, match="oov_threshold"):
            curator.curate_markdown_sources(src_dir, tmp_path / "out", oov_threshold=bad)  # type: ignore[arg-type]


def test_build_sft_seeds_all_four_tasks_and_dedup(tmp_path: Path) -> None:
    records = [
        {
            "title": "江雪",
            "author": "柳宗元",
            "paragraphs": ["千山鳥飛絕，萬徑人蹤滅。", "孤舟簑笠翁，獨釣寒江雪。"],
        },
        {
            "title": "江雪",
            "author": "柳宗元",
            "paragraphs": ["千山鳥飛絕，萬徑人蹤滅。", "孤舟簑笠翁，獨釣寒江雪。"],
        },
        {
            "modern": "今天天气很好，适合出游。",
            "classical": "今日天氣甚佳，宜於出遊。",
        },
    ]
    src_file = tmp_path / "seeds.json"
    src_file.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")

    out_dir = tmp_path / "sft_out"
    manifest = curator.build_sft_seeds(src_file, out_dir)
    assert manifest["schema_version"] == "classical-sft-seed-v1"
    assert manifest["quality_passed"] is False
    assert manifest["task_counts"] == {
        "chat": 1,
        "classical_writing": 1,
        "compose_poem": 1,
        "revise_poem": 1,
    }
    assert manifest["seed_count"] == 4
    assert manifest["skipped_records"] == 0

    seeded = [json.loads(line) for line in (out_dir / "sft_seeds.jsonl").read_text(encoding="utf-8").splitlines()]
    revise_rec = next(r for r in seeded if r["task"] == "revise_poem")
    assert revise_rec["synthetic_draft"] is True
    user_content = revise_rec["messages"][0]["content"]
    assistant_content = revise_rec["messages"][1]["content"]
    assert "千山鳥飛絕，萬徑人蹤滅。" not in user_content
    assert assistant_content.startswith("千山鳥飛絕，萬徑人蹤滅。\n孤舟簑笠翁，獨釣寒江雪。\n\n按：")


def test_cli_curate_help_and_subcommands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert classical_ops.main(["curate", "--help"]) == 0
    capsys.readouterr()

    rc = classical_ops.main(["curate", "classify", "诗集/唐詩.md"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["accepted"] is True
    assert payload["category"] == "poetry"

    src_file = tmp_path / "pairs.jsonl"
    src_file.write_text(
        json.dumps({"modern": "山高水长", "classical": "山高水長"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    rc = classical_ops.main(["curate", "build-sft", "--input", str(src_file), "--out-dir", str(tmp_path / "out")])
    assert rc == 0
    sft_manifest = json.loads(capsys.readouterr().out)
    assert sft_manifest["seed_count"] == 2
