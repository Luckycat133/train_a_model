"""Tests for scripts.classical_eval.eval_cadence_planner."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.classical_eval.eval_cadence_planner import (
    BLIND_KEY_FORMAT,
    BLIND_PACKET_FORMAT,
    CADENCE_FORMAT,
    build_blind_review_packet,
    main,
    render_blind_review_markdown,
    select_eval_candidates,
    verify_blind_packet,
)

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64
FP_MAIN = "fp-synth-v1"
FP_OTHER = "fp-synth-v2"


def _sample_arm(tag: str, count: int = 3, *, prompt_override: dict[str, str] | None = None) -> list[dict]:
    rows = []
    for i in range(count):
        item_id = f"item-{i + 1:02d}"
        prompt = f"Prompt {i + 1} continuation"
        if prompt_override and item_id in prompt_override:
            prompt = prompt_override[item_id]
        rows.append({
            "item_id": item_id,
            "prompt": prompt,
            "continuation": f"{tag} continuation text for {item_id}",
            "seed": 100 + i,
        })
    return rows


def test_select_candidates_cadence_and_latest() -> None:
    ckpts = [
        {"updates": 500, "sha256": SHA_A, "fingerprint": FP_MAIN, "complete": True},
        {"updates": 1000, "sha256": SHA_B, "fingerprint": FP_MAIN, "complete": True},
        {"updates": 1500, "sha256": SHA_C, "fingerprint": FP_MAIN, "complete": True},
    ]
    plan = select_eval_candidates(ckpts, expected_fingerprint=FP_MAIN, cadence_steps=1000, include_latest=True)
    assert plan["format"] == CADENCE_FORMAT
    assert plan["quality_passed"] is False
    assert [c["updates"] for c in plan["selected"]] == [1000, 1500]
    assert plan["ineligible"] == []
    assert len(plan["plan_sha256"]) == 64


def test_select_candidates_skips_already_evaluated() -> None:
    ckpts = [
        {"updates": 1000, "sha256": SHA_A, "fingerprint": FP_MAIN, "complete": True},
        {"updates": 2000, "sha256": SHA_B, "fingerprint": FP_MAIN, "complete": True},
        {"updates": 2500, "sha256": SHA_C, "fingerprint": FP_MAIN, "complete": True},
    ]
    plan = select_eval_candidates(
        ckpts,
        expected_fingerprint=FP_MAIN,
        cadence_steps=1000,
        include_latest=True,
        already_evaluated_steps=[1000],
    )
    assert [c["updates"] for c in plan["selected"]] == [2000, 2500]
    assert [c["updates"] for c in plan["skipped_evaluated"]] == [1000]


def test_select_candidates_quarantines_ineligible() -> None:
    ckpts = [
        {"updates": 1000, "sha256": SHA_A, "fingerprint": FP_MAIN, "complete": False},
        {"updates": 2000, "sha256": "BADSHA", "fingerprint": FP_MAIN, "complete": True},
        {"updates": 3000, "sha256": SHA_B, "fingerprint": FP_OTHER, "complete": True},
        {"updates": 4000, "sha256": SHA_C, "fingerprint": FP_MAIN, "complete": True},
    ]
    plan = select_eval_candidates(ckpts, expected_fingerprint=FP_MAIN, cadence_steps=1000)
    assert [c["updates"] for c in plan["selected"]] == [4000]
    reasons_by_step = {item["updates"]: item["reasons"] for item in plan["ineligible"]}
    assert "incomplete" in reasons_by_step[1000]
    assert "invalid-sha256" in reasons_by_step[2000]
    assert "fingerprint-mismatch" in reasons_by_step[3000]


def test_select_candidates_rejects_bool_updates() -> None:
    ckpts = [
        {"updates": True, "sha256": SHA_A, "fingerprint": FP_MAIN, "complete": True},
    ]
    plan = select_eval_candidates(ckpts, cadence_steps=1000)
    assert plan["selected"] == []
    assert plan["ineligible"][0]["updates"] is None
    assert "invalid-updates" in plan["ineligible"][0]["reasons"]


def test_select_candidates_no_latest_flag() -> None:
    ckpts = [
        {"updates": 1000, "sha256": SHA_A, "fingerprint": FP_MAIN, "complete": True},
        {"updates": 1250, "sha256": SHA_B, "fingerprint": FP_MAIN, "complete": True},
    ]
    plan = select_eval_candidates(ckpts, cadence_steps=1000, include_latest=False)
    assert [c["updates"] for c in plan["selected"]] == [1000]


def test_blind_packet_deterministic_reproducibility() -> None:
    arm_a = _sample_arm("alpha")
    arm_b = _sample_arm("beta")
    pkt1, key1 = build_blind_review_packet(arm_a, arm_b, seed=42, arm_a_label="ctrl_run", arm_b_label="trt_run")
    pkt2, key2 = build_blind_review_packet(arm_a, arm_b, seed=42, arm_a_label="ctrl_run", arm_b_label="trt_run")
    assert pkt1 == pkt2
    assert key1 == key2
    assert pkt1["format"] == BLIND_PACKET_FORMAT
    assert key1["format"] == BLIND_KEY_FORMAT
    assert pkt1["quality_passed"] is False
    assert key1["quality_passed"] is False


def test_blind_packet_zero_arm_label_leak_and_markdown() -> None:
    arm_a = _sample_arm("alpha")
    arm_b = _sample_arm("beta")
    pkt, _ = build_blind_review_packet(arm_a, arm_b, seed=7, arm_a_label="secret_ctrl", arm_b_label="secret_trt")
    serialized = json.dumps(pkt, ensure_ascii=False)
    assert "secret_ctrl" not in serialized
    assert "secret_trt" not in serialized
    md = render_blind_review_markdown(pkt)
    assert "Candidate A" in md
    assert "Candidate B" in md
    assert "secret_ctrl" not in md
    assert "secret_trt" not in md


def test_blind_packet_rejects_unpaired_items() -> None:
    arm_a = _sample_arm("alpha", count=3)
    arm_b = _sample_arm("beta", count=2)
    with pytest.raises(ValueError, match="unpaired-items"):
        build_blind_review_packet(arm_a, arm_b)


def test_blind_packet_rejects_prompt_mismatch() -> None:
    arm_a = _sample_arm("alpha", count=2)
    arm_b = _sample_arm("beta", count=2, prompt_override={"item-02": "Different prompt"})
    with pytest.raises(ValueError, match="prompt-mismatch"):
        build_blind_review_packet(arm_a, arm_b)


def test_blind_packet_rejects_label_leak_in_content() -> None:
    arm_a = _sample_arm("alpha")
    arm_b = _sample_arm("beta")
    arm_b[0]["continuation"] = "leaked secret_trt text"
    with pytest.raises(ValueError, match="blind-label-leak"):
        build_blind_review_packet(arm_a, arm_b, arm_a_label="secret_ctrl", arm_b_label="secret_trt")


def test_verify_blind_packet_valid_and_tamper_detection() -> None:
    arm_a = _sample_arm("alpha")
    arm_b = _sample_arm("beta")
    pkt, key = build_blind_review_packet(arm_a, arm_b, seed=99)
    ok, errors = verify_blind_packet(pkt, key=key)
    assert ok is True
    assert errors == []

    tampered = json.loads(json.dumps(pkt))
    tampered["items"][0]["candidates"]["A"] = "mutated"
    ok_t, errors_t = verify_blind_packet(tampered, key=key)
    assert ok_t is False
    assert any("packet_sha256 mismatch" in e for e in errors_t)


def test_verify_blind_packet_key_mismatch_and_quality_flag() -> None:
    arm_a = _sample_arm("alpha")
    arm_b = _sample_arm("beta")
    pkt, key = build_blind_review_packet(arm_a, arm_b, seed=11)
    bad_key = json.loads(json.dumps(key))
    bad_key["packet_sha256"] = "0" * 64
    ok, errors = verify_blind_packet(pkt, key=bad_key)
    assert ok is False
    assert any("packet_sha256 does not match" in e for e in errors)

    pkt_bad_q = dict(pkt)
    pkt_bad_q["quality_passed"] = True
    ok_q, errors_q = verify_blind_packet(pkt_bad_q)
    assert ok_q is False
    assert any("quality_passed must be False" in e for e in errors_q)


def test_cli_select_candidates_exit_0_and_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ckpts_path = tmp_path / "ckpts.json"
    ckpts_path.write_text(
        json.dumps([{"updates": 1000, "sha256": SHA_A, "fingerprint": FP_MAIN, "complete": True}]),
        encoding="utf-8",
    )
    rc = main(["select-candidates", "--checkpoints", str(ckpts_path), "--cadence-steps", "1000"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["selected_count"] == 1

    rc_empty = main(["select-candidates", "--checkpoints", str(ckpts_path), "--cadence-steps", "5000", "--no-latest", "--already-evaluated", "1000"])
    assert rc_empty == 1


def test_cli_build_and_verify_packet_and_overwrite_exit_2(tmp_path: Path) -> None:
    arm_a_path = tmp_path / "arm_a.json"
    arm_b_path = tmp_path / "arm_b.json"
    arm_a_path.write_text(json.dumps(_sample_arm("alpha")), encoding="utf-8")
    arm_b_path.write_text(json.dumps(_sample_arm("beta")), encoding="utf-8")

    pkt_out = tmp_path / "packet.json"
    key_out = tmp_path / "key.json"
    md_out = tmp_path / "packet.md"

    rc = main([
        "build-blind-packet",
        "--arm-a", str(arm_a_path),
        "--arm-b", str(arm_b_path),
        "--packet-out", str(pkt_out),
        "--key-out", str(key_out),
        "--md-out", str(md_out),
    ])
    assert rc == 0
    assert pkt_out.exists() and key_out.exists() and md_out.exists()

    rc_verify = main(["verify-packet", "--packet", str(pkt_out), "--key", str(key_out)])
    assert rc_verify == 0

    # Exclusive overwrite refusal -> exit 2
    rc_dup = main([
        "build-blind-packet",
        "--arm-a", str(arm_a_path),
        "--arm-b", str(arm_b_path),
        "--packet-out", str(pkt_out),
        "--key-out", str(tmp_path / "key2.json"),
    ])
    assert rc_dup == 2


def test_cli_verify_invalid_exit_1(tmp_path: Path) -> None:
    pkt_path = tmp_path / "bad_packet.json"
    pkt_path.write_text(json.dumps({"format": BLIND_PACKET_FORMAT, "quality_passed": True}), encoding="utf-8")
    rc = main(["verify-packet", "--packet", str(pkt_path)])
    assert rc == 1


def test_cli_subprocess_smoke(tmp_path: Path) -> None:
    arm_a_path = tmp_path / "a.json"
    arm_b_path = tmp_path / "b.json"
    arm_a_path.write_text(json.dumps(_sample_arm("alpha", count=1)), encoding="utf-8")
    arm_b_path.write_text(json.dumps(_sample_arm("beta", count=1)), encoding="utf-8")
    pkt_out = tmp_path / "pkt.json"
    key_out = tmp_path / "key.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.classical_eval.eval_cadence_planner",
            "build-blind-packet",
            "--arm-a", str(arm_a_path),
            "--arm-b", str(arm_b_path),
            "--packet-out", str(pkt_out),
            "--key-out", str(key_out),
        ],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_select_candidates_quarantines_duplicate_steps() -> None:
    ckpts = [
        {"updates": 1000, "sha256": SHA_A, "fingerprint": FP_MAIN, "complete": True},
        {"updates": 1000, "sha256": SHA_B, "fingerprint": FP_MAIN, "complete": True},
        {"updates": 2000, "sha256": SHA_C, "fingerprint": FP_MAIN, "complete": True},
    ]
    plan = select_eval_candidates(ckpts, expected_fingerprint=FP_MAIN, cadence_steps=1000)
    assert [c["updates"] for c in plan["selected"]] == [2000]
    dup_items = [item for item in plan["ineligible"] if item["updates"] == 1000]
    assert len(dup_items) == 2
    assert all("duplicate-step" in item["reasons"] for item in dup_items)


def test_blind_packet_input_order_invariance_and_word_boundary() -> None:
    arm_a = _sample_arm("alpha", count=3)
    arm_b = _sample_arm("beta", count=3)
    # Short label "arm" should not false-positive on "harmony" or "alarm"
    arm_a[0]["continuation"] = "harmony and alarm text"
    pkt1, key1 = build_blind_review_packet(arm_a, arm_b, seed=55, arm_a_label="arm", arm_b_label="trt")
    pkt2, key2 = build_blind_review_packet(list(reversed(arm_a)), list(reversed(arm_b)), seed=55, arm_a_label="arm", arm_b_label="trt")
    assert pkt1 == pkt2
    assert key1 == key2


def test_blind_packet_rejects_duplicate_arm_labels() -> None:
    arm_a = _sample_arm("alpha", count=1)
    arm_b = _sample_arm("beta", count=1)
    with pytest.raises(ValueError, match="duplicate-arm-label"):
        build_blind_review_packet(arm_a, arm_b, arm_a_label="Control", arm_b_label="control")


def test_verify_blind_packet_invalid_key_assignments() -> None:
    arm_a = _sample_arm("alpha", count=1)
    arm_b = _sample_arm("beta", count=1)
    pkt, key = build_blind_review_packet(arm_a, arm_b, seed=13)
    bad_key = json.loads(json.dumps(key))
    bad_key["assignments"]["item-01"] = {"A": "control", "B": "control"}
    bad_key["key_sha256"] = "0" * 64
    # Recompute valid key_sha256 for tampered assignment payload
    from scripts.classical_eval.eval_cadence_planner import _compute_digest
    bad_key["key_sha256"] = _compute_digest(bad_key, "key_sha256")
    ok, errors = verify_blind_packet(pkt, key=bad_key)
    assert ok is False
    assert any("must be distinct" in e for e in errors)


def test_cli_build_blind_packet_rollback_on_existing_key_out(tmp_path: Path) -> None:
    arm_a_path = tmp_path / "arm_a.json"
    arm_b_path = tmp_path / "arm_b.json"
    arm_a_path.write_text(json.dumps(_sample_arm("alpha", count=1)), encoding="utf-8")
    arm_b_path.write_text(json.dumps(_sample_arm("beta", count=1)), encoding="utf-8")

    pkt_out = tmp_path / "packet.json"
    key_out = tmp_path / "key.json"
    key_out.write_text("existing", encoding="utf-8")

    rc = main([
        "build-blind-packet",
        "--arm-a", str(arm_a_path),
        "--arm-b", str(arm_b_path),
        "--packet-out", str(pkt_out),
        "--key-out", str(key_out),
    ])
    assert rc == 2
    assert not pkt_out.exists()
    assert key_out.read_text(encoding="utf-8") == "existing"

