"""Offline, de-identified regression examples for the R4d raw-sample audit."""

import json
from copy import deepcopy

import pytest

from scripts.classical_eval.panels import (
    R4_PROMPTS,
    audit,
    diagnose,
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
