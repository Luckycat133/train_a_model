"""Offline, de-identified regression examples for the R4d raw-sample audit."""

import json
from copy import deepcopy

import pytest

from scripts.classical_eval.panels import (
    R4_PROMPTS,
    audit,
    diagnose,
    find_alternating_templates,
    find_book_title_repeats,
    find_periodic_repeats,
    han_only,
    repeated_ngrams,
)


def panel(step=500):
    rows = [
        "以正元氣。\n日月光，\n日月光。",
        "有君如是，何事不成。",
        "其形有毛，其形有羽，其形有角，其形有鱗。",
        "江上清風夜入夢",
        "行行重行行，與君生別離。",
    ]
    return {
        "sampling": {
            "temperature": 0.8,
            "top_k": 40,
            "seed": "12345 + prompt index",
            "max_new_tokens": 120,
            "bos": False,
        },
        "fingerprint": "7" * 64,
        "updates": step,
        "tokens": step * 8192,
        "quality_passed": False,
        "review_required": False,
        "rows": [
            {
                "prompt": R4_PROMPTS[i],
                "continuation": s,
                "generated_tokens": len(s),
                "ended_eos": True,
            }
            for i, s in enumerate(rows)
        ],
    }


def test_short_phrases_elude_old_rule():
    s = "日月光，\n日月光。"
    assert repeated_ngrams(s, 8)["rate"] == 0
    assert diagnose(s)["adjacent"] == [{"clause": "日月光", "at": 0, "count": 2}]
    assert diagnose("子曰：『可也。』可也！")["adjacent"][0]["clause"] == "可也"
    assert (
        diagnose(
            "其形有六形，其神有白色，其形有玄黃，其形有毛，其聲有角，其形有白色。"
        )["frames"][0]["prefix"]
        == "其形有"
    )
    assert diagnose("江上清風夜入夢，山間明月照歸舟。")["flags"] == []


def test_literary_repetition_is_review_only():
    lit = diagnose("知之者不如好之者，好之者不如樂之者。")
    assert not lit["adjacent"] and not lit["frames"]
    r = diagnose("子曰可也，子曰善也，子曰美也，子曰然也。")
    assert r["frames"] and r["review_required"]
    assert "quality_passed" not in r and "reject" not in r


def test_han_and_loops():
    assert han_only("A1𠀀𠀁甲乙㐀々〇\n，。") == "𠀀𠀁甲乙㐀〇"
    assert "no_han" in diagnose("。。。\n")["flags"]
    assert "tandem" in diagnose("山自高山自高山自高")["flags"]
    assert diagnose("風風雨雨，春風再起。")["flags"] == []
    assert not diagnose("大家皆曰可，百姓稱善，民和而歲豐。")["frames"]
    assert diagnose("上下五千年。上下五千年，上下五千年。")["adjacent"][0]["count"] == 3
    assert repeated_ngrams("甲乙丙丁，甲乙丙丁。", 4) == {
        "positions": 5,
        "excess": 1,
        "rate": 0.2,
    }


def test_audit_comparable_order_and_invariance(tmp_path):
    data = [panel(1000), panel(500)]
    before = deepcopy(data)
    result = audit(data)
    assert data == before
    assert [r["updates"] for r in result["panels"]] == [500, 1000]
    assert result["quality_passed"] is False and result["sample_count"] == 10
    assert result["panels"][0]["new_review"] is True
    assert result["panels"][0]["old_review"] is False
    counts = result["flags_by_prompt"]
    assert counts[R4_PROMPTS[0]]["adjacent"] == 2
    from scripts.classical_eval.panels import main

    p = tmp_path / "panel.json"
    p.write_text(json.dumps(panel()), encoding="utf-8")
    out = tmp_path / "report.json"
    with pytest.raises(ValueError, match="unexpected panel fingerprint"):
        main([str(p), "--fingerprint", "5" * 64, "--out", str(out)])
    main([str(p), "--fingerprint", "7" * 64, "--out", str(out)])
    assert json.loads(out.read_text()) == audit([panel()])
    with pytest.raises(FileExistsError):
        main([str(p), "--fingerprint", "7" * 64, "--out", str(p)])
    assert json.loads(p.read_text()) == panel()


@pytest.mark.parametrize(
    "mutation",
    [
        lambda p: p.update(fingerprint="9" * 64),
        lambda p: p.update(updates=500),
        lambda p: p["sampling"].update(top_k=50),
        lambda p: p["rows"][0].update(prompt="不同"),
        lambda p: p["rows"][0].update(generated_tokens=128),
        lambda p: p["rows"][0].update(ended_eos=False),
        lambda p: p["rows"].pop(),
        lambda p: p.update(tokens=-1),
    ],
)
def test_rejects_stale_or_incomparable_panels(mutation):
    p = panel(1000)
    mutation(p)
    with pytest.raises(ValueError):
        audit([panel(), p])


def test_review_priorities_and_single_char_run():
    assert diagnose("可也，可也。")["priority"] == "inspect"
    assert diagnose("天雷無妄。")["priority"] == "none"
    assert diagnose("都九江，都九江，都九江，都九江。")["priority"] == "loop"
    assert diagnose("善善善善善")["priority"] == "loop"
    assert diagnose("一一記之。")["priority"] == "none"
    assert diagnose("子曰甲，子曰乙，子曰丙，子曰丁。")["priority"] == "inspect"
    assert diagnose("子曰甲，子曰乙，子曰丙，子曰丁。")["flags"] == ["frames"]


def test_legacy_alerts_union_and_no_policy_drift():
    p = panel()
    p["flagged_prompts"] = [R4_PROMPTS[1]]
    p["review_required"] = True
    r = audit([p])
    assert r["panels"][0]["rows"][1]["legacy_flagged"]
    assert r["panels"][0]["rows"][1]["review_required"]
    assert r["panels"][0]["rows"][1]["priority"] == "inspect"
    p["flagged_prompts"] = ["不存在"]
    with pytest.raises(ValueError):
        audit([p])
    p = panel()
    p["sampling"]["bos"] = 0
    with pytest.raises(ValueError):
        audit([p])


def test_reject_arbitrary_prompt_series():
    p = panel()
    p["rows"][2]["prompt"] = "其他提示"
    with pytest.raises(ValueError, match="wrong R4 prompt"):
        audit([p])


def test_periodic_repeats_exact_unit_and_offsets():
    hits = find_periodic_repeats("ab甲乙甲乙甲乙cd")
    assert len(hits) == 1
    h = hits[0]
    assert h["unit"] == "甲乙"
    assert h["count"] == 3
    assert h["start"] == 2
    assert h["end"] == 8
    assert h["han"] == 6


def test_periodic_repeats_phase_selection_not_rotated():
    # "小者曰小" must be reported, never the rotated "者曰小小".
    hits = find_periodic_repeats("小者曰小，小者曰小，小者曰小")
    assert len(hits) == 1
    h = hits[0]
    assert h["unit"] == "小者曰小"
    assert h["count"] == 3
    assert h["start"] == 0
    assert h["end"] == 14
    assert h["han"] == 12
    assert h["level"] == "review"  # 12 Han >= 12


def test_periodic_repeats_hard_boundary_resets():
    for sep in ["\n\n", "\n 　\n", "\r\n\r\n", "【校】", "□", "1", "<eos>", "〓"]:
        text = "或有功者或有功者" + sep + "或有功者或有功者"
        assert find_periodic_repeats(text) == [], sep
    # a boundary between two halves of one run keeps each side below 3x
    text = "或有功者" + "【校】" + "或有功者"
    assert find_periodic_repeats(text) == []


def test_periodic_repeats_single_char_excluded():
    assert find_periodic_repeats("德" * 20) == []
    assert find_periodic_repeats("甲" * 30) == []


def test_periodic_repeats_short_vs_review_level():
    short = find_periodic_repeats("怒濤" * 3)
    assert len(short) == 1 and short[0]["level"] == "short" and short[0]["han"] == 6
    review = find_periodic_repeats("或有功者" * 3)
    assert len(review) == 1 and review[0]["level"] == "review" and review[0]["han"] == 12


def test_book_title_repeats_dense_same_title():
    text = (
        "\n日夜誦誦，\n其所為文者，\n非若《易》、\n《中庸》、\n《易》、\n《易》、\n《禮》、\n《春秋》、\n《易》、\n《禮》，\n《易》所謂大中也；"
    )
    hits = find_book_title_repeats(text)
    by_title = {h["title"]: h for h in hits if h["title"]}
    assert "易" in by_title
    h = by_title["易"]
    assert h["count"] >= 4
    assert h["start"] == text.find("《易》")
    assert h["end"] == text.rfind("《易》") + len("《易》")


def test_book_title_repeats_dense_pairs_window():
    # No title reaches 3x globally, but the window is dense with repeats.
    text = "故《易》之《詩》、《易》之《春秋》、《樂》之《詩》、《禮》之《樂》。"
    hits = find_book_title_repeats(text)
    assert hits
    h = hits[0]
    assert h["count"] >= 2
    assert sum(h["titles"].values()) >= 4
    assert len(h["titles"]) >= 2
    assert max(h["titles"].values()) >= 2


def test_book_title_repeats_no_false_positives():
    assert find_book_title_repeats("《易》") == []
    assert find_book_title_repeats("《易》之《詩》") == []
    assert find_book_title_repeats("《易》《詩》《禮》") == []
    assert find_book_title_repeats("无书目提及，只是普通文字。") == []


def test_alternating_templates_ababa():
    text = "大可以立，小可以立，大可以立，小可以立，大可以立"
    hits = find_alternating_templates(text)
    assert len(hits) == 1
    h = hits[0]
    assert h["kind"] == "alternating"
    assert h["unit"] == ["大可以立", "小可以立"]
    assert h["rounds"] == 2.5
    assert h["clauses"] == [
        "大可以立", "小可以立", "大可以立", "小可以立", "大可以立",
    ]
    assert h["indices"] == [0, 1, 2, 3, 4]


def test_alternating_templates_slotted_suffix_frame():
    text = "事在可立，理在可立，情在可立，势在可立"
    hits = find_alternating_templates(text)
    assert len(hits) == 1
    h = hits[0]
    assert h["kind"] == "slotted_suffix"
    assert h["suffix"] == "在可立"
    assert h["width"] == 3
    assert h["indices"] == [0, 1, 2, 3]


def test_alternating_templates_negatives():
    # Normal 2-clause classical parallelism: not a loop.
    assert find_alternating_templates("知之者不如好之者，好之者不如樂之者。") == []
    # Pure prefix frame already covered by _frames: not alternating.
    assert find_alternating_templates("子曰甲，子曰乙，子曰丙，子曰丁。") == []
    # Ordinary prose: no template loop.
    prose = ("君子之德，风也；小人之德，草也。草上之风，必偃。"
             "是故君子居宅，必正南北焉。")
    assert find_alternating_templates(prose) == []


def test_diagnose_new_fields_are_additive():
    d = diagnose("大可以立，小可以立，大可以立，小可以立，大可以立")
    assert "alternating_templates" in d and "alternating_template" in d["flags"]
    d = diagnose("非若《易》、《中庸》、《易》、《易》、《禮》。")
    assert "book_title_repeats" in d and "book_title_dense" in d["flags"]
    d = diagnose("或有功者或有功者或有功者")
    assert "periodic_repeats" in d and "periodic_review" in d["flags"]
    # all pre-existing keys untouched
    assert set(d.keys()) >= {
        "priority", "longest_identical_run", "han", "grams", "adjacent",
        "frames", "tandem", "flags", "review_required",
    }


def test_diagnose_catches_recorded_blindspots():
    # Step 10,000 prompt 2: dense 《易》 while rep8 was 0%.
    s10000 = (
        "\n日夜誦誦，\n不敢棄其本而去之。\n其所為文者，\n皆有所用其意，\n非若《易》、\n《中庸》、\n《易》、\n《易》、\n《禮》、\n《春秋》、\n《易》、\n《禮》，\n《易》所謂大中也；"
    )
    assert "book_title_dense" in diagnose(s10000)["flags"]
    # Step 11,000 prompt 2: dense book-title pairs.
    s11000 = "故《易》之《詩》、《易》之《春秋》、《樂》之《詩》、《禮》之《樂》、《春秋》之《禮》。"
    assert "book_title_dense" in diagnose(s11000)["flags"]
    # Step 11,500 prompt 4: alternating clause template.
    s11500 = "天下有道，大可以立，小可以立，大可以立，小可以立，大可以立"
    assert "alternating_template" in diagnose(s11500)["flags"]


def test_diagnose_keeps_existing_priority_assertions():
    assert diagnose("子曰甲，子曰乙，子曰丙，子曰丁。")["flags"] == ["frames"]
    assert diagnose("子曰甲，子曰乙，子曰丙，子曰丁。")["priority"] == "inspect"
    assert diagnose("日月光，\n日月光。")["flags"] == ["adjacent"]
    assert diagnose("江上清風夜入夢，山間明月照歸舟。")["flags"] == []
    assert diagnose("風風雨雨，春風再起。")["flags"] == []
