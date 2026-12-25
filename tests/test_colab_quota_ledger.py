"""Unit and CLI tests for scripts/colab_r4/quota_ledger.py."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.colab_r4.quota_ledger import (
    LEDGER_SCHEMA_VERSION,
    SUMMARY_SCHEMA_VERSION,
    VALID_EVENT_KINDS,
    append_event,
    load_ledger,
    main,
    summarize_ledger,
    validate_event,
)


def _event(
    at: str,
    kind: str,
    explicit_limit: bool,
    *,
    source: str = "synthetic-runtime",
    evidence: str = "T4 GPU verified in runtime probe",
) -> dict:
    return {
        "at": at,
        "kind": kind,
        "explicit_limit": explicit_limit,
        "source": source,
        "evidence": evidence,
    }


def test_schema_constants_and_kinds() -> None:
    assert LEDGER_SCHEMA_VERSION == "t4-quota-ledger-v1"
    assert SUMMARY_SCHEMA_VERSION == "t4-quota-summary-v1"
    assert set(VALID_EVENT_KINDS) == {
        "t4_granted",
        "t4_observed",
        "disconnected",
        "limit",
        "no_attempt",
        "other",
    }


def test_validate_event_valid_records() -> None:
    assert validate_event(_event("2026-12-20T00:00:00Z", "t4_granted", False)) == []
    assert validate_event(_event("2026-12-20T01:00:00+08:00", "t4_observed", False)) == []
    assert (
        validate_event(
            _event("2026-12-20T02:00:00Z", "disconnected", False, evidence="runtime idle timeout")
        )
        == []
    )
    assert (
        validate_event(
            _event("2026-12-20T03:00:00Z", "limit", True, evidence="usage limit banner shown")
        )
        == []
    )
    assert (
        validate_event(
            _event("2026-12-20T04:00:00Z", "no_attempt", False, evidence="deferred check")
        )
        == []
    )
    assert (
        validate_event(
            _event("2026-12-20T05:00:00Z", "other", False, evidence="note")
        )
        == []
    )


def test_validate_event_rejects_naive_and_invalid_timestamp() -> None:
    naive_errs = validate_event(_event("2026-12-20T00:00:00", "t4_granted", False))
    assert any(e["code"] == "invalid-timestamp" for e in naive_errs)

    bad_errs = validate_event(_event("not-a-timestamp", "t4_granted", False))
    assert any(e["code"] == "invalid-timestamp" for e in bad_errs)


def test_validate_event_strict_explicit_limit_consistency() -> None:
    limit_false = validate_event(
        _event("2026-12-20T00:00:00Z", "limit", False, evidence="quota message")
    )
    assert any(e["code"] == "limit-requires-explicit-true" for e in limit_false)

    for kind in ("disconnected", "t4_granted", "t4_observed", "no_attempt"):
        errs = validate_event(_event("2026-12-20T00:00:00Z", kind, True))
        assert any(e["code"] == "non-limit-forbids-explicit-true" for e in errs)

    non_bool = validate_event(
        {
            "at": "2026-12-20T00:00:00Z",
            "kind": "other",
            "explicit_limit": "true",
            "source": "s1",
            "evidence": "note",
        }
    )
    assert any(e["code"] == "invalid-explicit-limit" for e in non_bool)


def test_validate_event_legacy_omitted_explicit_limit() -> None:
    legacy_limit = {
        "at": "2026-12-20T00:00:00Z",
        "kind": "limit",
        "source": "ui-check",
        "evidence": "usage limit banner shown",
    }
    assert validate_event(legacy_limit) == []

    for kind in ("t4_observed", "disconnected", "t4_granted", "no_attempt", "other"):
        ev = {
            "at": "2026-12-20T00:01:00Z",
            "kind": kind,
            "source": "probe",
            "evidence": "T4 runtime check",
        }
        assert validate_event(ev) == []


def test_append_event_rejects_duplicate_and_leaves_files_untouched(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    summary = tmp_path / "summary.json"
    ev = _event("2026-12-20T00:00:00Z", "t4_granted", False, source="s1", evidence="T4 ready")
    append_event(ledger, summary, ev)

    before_ledger = ledger.read_text(encoding="utf-8")
    before_summary = summary.read_text(encoding="utf-8")

    try:
        append_event(ledger, summary, dict(ev))
        assert False, "Expected duplicate-event QuotaLedgerError"
    except ValueError as exc:
        assert "duplicate-event" in str(exc)

    assert ledger.read_text(encoding="utf-8") == before_ledger
    assert summary.read_text(encoding="utf-8") == before_summary


def test_load_ledger_ordering_check_after_out_of_order_line(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    lines = [
        json.dumps(_event("2026-12-20T03:00:00Z", "t4_granted", False, source="s1")),
        json.dumps(_event("2026-12-20T01:00:00Z", "disconnected", False, source="s1", evidence="drop")),
        json.dumps(_event("2026-12-20T02:00:00Z", "t4_observed", False, source="s2", evidence="T4 back")),
    ]
    ledger.write_text("\n".join(lines) + "\n", encoding="utf-8")

    loaded = load_ledger(ledger)
    assert loaded["valid"] is False
    ooo_errors = [e for e in loaded["errors"] if e["code"] == "out-of-order-timestamp"]
    assert len(ooo_errors) == 2
    assert {e["line"] for e in ooo_errors} == {2, 3}


def test_z_suffix_timestamp_parsing_python_39_compat() -> None:
    summary = summarize_ledger(
        [
            _event("2026-12-20T00:00:00Z", "limit", True, source="s1", evidence="limit"),
            _event("2026-12-20T00:15:00Z", "t4_granted", False, source="s2", evidence="T4 ready"),
        ]
    )
    assert summary["valid"] is True
    assert summary["closed_observation_intervals"][0]["gap_minutes"] == 15.0


def test_non_limit_disconnect_streak_increment_and_reset() -> None:
    records = [
        _event("2026-12-20T00:00:00Z", "disconnected", False, source="s1", evidence="drop1"),
        _event("2026-12-20T00:05:00Z", "disconnected", False, source="s1", evidence="drop2"),
        _event("2026-12-20T00:10:00Z", "t4_granted", False, source="s1", evidence="T4 ready"),
        _event("2026-12-20T00:15:00Z", "disconnected", False, source="s1", evidence="drop3"),
        _event("2026-12-20T00:20:00Z", "limit", True, source="s1", evidence="limit"),
    ]
    assert summarize_ledger(records)["non_limit_disconnect_streak"] == 0

    records_ending_disconnect = records[:-1] + [
        _event("2026-12-20T00:20:00Z", "disconnected", False, source="s1", evidence="drop4"),
    ]
    assert summarize_ledger(records_ending_disconnect)["non_limit_disconnect_streak"] == 2


def test_cli_validate_and_append_error_exit_code_2(tmp_path: Path, capsys) -> None:
    bad_event = tmp_path / "bad_event.json"
    bad_event.write_text(
        json.dumps({"at": "2026-12-20T00:00:00Z", "kind": "limit", "explicit_limit": False}),
        encoding="utf-8",
    )
    rc_append = main([
        "append",
        "--ledger", str(tmp_path / "ledger.jsonl"),
        "--summary", str(tmp_path / "summary.json"),
        "--event-file", str(bad_event),
    ])
    assert rc_append == 2
    capsys.readouterr()

    bad_ledger = tmp_path / "bad_ledger.jsonl"
    bad_ledger.write_text(
        json.dumps({"at": "2026-12-20T00:00:00Z", "kind": "t4_granted", "explicit_limit": True, "source": "s", "evidence": "T4"}) + "\n",
        encoding="utf-8",
    )
    rc_validate = main(["validate", "--ledger", str(bad_ledger)])
    assert rc_validate == 2


def test_validate_event_device_evidence_gate() -> None:
    rec = _event("2026-12-20T00:00:00Z", "t4_granted", False, evidence="gpu session started")
    errs = validate_event(rec, require_device_evidence=True)
    assert any(e["code"] == "missing-t4-evidence" for e in errs)
    assert validate_event(rec, require_device_evidence=False) == []


def test_validate_event_rejects_missing_source_or_evidence() -> None:
    no_src = validate_event(_event("2026-12-20T00:00:00Z", "other", False, source="  "))
    assert any(e["code"] == "missing-source" for e in no_src)

    no_ev = validate_event(_event("2026-12-20T00:00:00Z", "other", False, evidence=""))
    assert any(e["code"] == "missing-evidence" for e in no_ev)


def test_load_ledger_corrupt_non_object_and_duplicates(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    lines = [
        json.dumps(_event("2026-12-20T00:00:00Z", "t4_granted", False, source="s1")),
        "{not-json",
        json.dumps([1, 2, 3]),
        json.dumps(_event("2026-12-20T00:00:00Z", "t4_granted", False, source="s1")),
        json.dumps(_event("2026-12-19T23:00:00Z", "disconnected", False, evidence="drop")),
    ]
    ledger.write_text("\n".join(lines) + "\n", encoding="utf-8")

    loaded = load_ledger(ledger)
    assert loaded["valid"] is False
    codes = {e["code"] for e in loaded["errors"]}
    assert "malformed-json" in codes
    assert "non-object-line" in codes
    assert "duplicate-event" in codes
    assert "out-of-order-timestamp" in codes


def test_load_ledger_missing_file(tmp_path: Path) -> None:
    loaded = load_ledger(tmp_path / "missing.jsonl")
    assert loaded["valid"] is False
    assert loaded["errors"][0]["code"] == "ledger-not-found"


def test_summarize_ledger_closed_interval_and_disconnect_streak() -> None:
    records = [
        _event("2026-12-20T00:00:00Z", "t4_granted", False, source="probe-a"),
        _event("2026-12-20T01:00:00Z", "disconnected", False, source="probe-a", evidence="idle"),
        _event("2026-12-20T01:30:00Z", "disconnected", False, source="probe-a", evidence="idle"),
        _event("2026-12-20T02:00:00Z", "limit", True, source="ui-check", evidence="limit hit"),
        _event("2026-12-20T02:45:00Z", "t4_observed", False, source="probe-b", evidence="T4 active"),
    ]
    summary = summarize_ledger(records, timezone_name="Asia/Shanghai")
    assert summary["valid"] is True
    assert summary["schema_version"] == SUMMARY_SCHEMA_VERSION
    assert summary["timezone"] == "Asia/Shanghai"
    assert summary["fixed_reset_time_known"] is False
    assert summary["counts"]["disconnected"] == 2
    assert summary["counts"]["limit"] == 1
    assert summary["non_limit_disconnect_streak"] == 0
    assert summary["open_negative_observations"] == []
    assert summary["closed_observation_intervals"] == [
        {
            "last_explicit_limit": "2026-12-20T02:00:00+00:00",
            "first_positive_evidence": "2026-12-20T02:45:00+00:00",
            "gap_minutes": 45.0,
            "basis": "observed_ledger_pair",
            "positive_source": "probe-b",
            "negative_source": "ui-check",
        }
    ]


def test_summarize_ledger_open_negative_and_disconnect_streak() -> None:
    records = [
        _event("2026-12-20T00:00:00Z", "limit", True, source="ui-1", evidence="limit banner"),
        _event("2026-12-20T01:00:00Z", "disconnected", False, source="ui-1", evidence="disconnect"),
        _event("2026-12-20T02:00:00Z", "disconnected", False, source="ui-1", evidence="disconnect"),
    ]
    summary = summarize_ledger(records)
    assert summary["open_negative_observations"] == ["2026-12-20T00:00:00+00:00"]
    assert summary["non_limit_disconnect_streak"] == 2
    assert summary["closed_observation_intervals"] == []


def test_summarize_ledger_determinism() -> None:
    records = [
        _event("2026-12-20T00:00:00Z", "limit", True, source="s1", evidence="limit"),
        _event("2026-12-20T00:10:00Z", "t4_granted", False, source="s2", evidence="T4 ready"),
    ]
    s1 = json.dumps(summarize_ledger(records), sort_keys=True)
    s2 = json.dumps(summarize_ledger(records), sort_keys=True)
    assert s1 == s2


def test_append_event_atomic_and_rejects_invalid(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    summary = tmp_path / "summary.json"

    ev1 = _event("2026-12-20T00:00:00Z", "limit", True, source="s1", evidence="limit notice")
    out1 = append_event(ledger, summary, ev1)
    assert out1["open_negative_observations"] == ["2026-12-20T00:00:00+00:00"]
    assert ledger.exists()
    assert summary.exists()

    ev2 = _event("2026-12-20T00:30:00Z", "t4_granted", False, source="s2", evidence="T4 granted")
    out2 = append_event(ledger, summary, ev2)
    assert len(out2["closed_observation_intervals"]) == 1
    assert out2["closed_observation_intervals"][0]["gap_minutes"] == 30.0

    # Invalid event must not mutate ledger or summary.
    before_ledger = ledger.read_text(encoding="utf-8")
    before_summary = summary.read_text(encoding="utf-8")
    bad_ev = _event("2026-12-20T01:00:00Z", "disconnected", True, evidence="bad flag")
    try:
        append_event(ledger, summary, bad_ev)
        assert False, "Expected QuotaLedgerError"
    except ValueError:
        pass
    assert ledger.read_text(encoding="utf-8") == before_ledger
    assert summary.read_text(encoding="utf-8") == before_summary


def test_append_event_rejects_out_of_order(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    summary = tmp_path / "summary.json"
    append_event(ledger, summary, _event("2026-12-20T02:00:00Z", "t4_granted", False))
    try:
        append_event(ledger, summary, _event("2026-12-20T01:00:00Z", "disconnected", False))
        assert False, "Expected out-of-order rejection"
    except ValueError:
        pass


def test_cli_validate_summarize_and_append(tmp_path: Path, capsys) -> None:
    ledger = tmp_path / "ledger.jsonl"
    summary = tmp_path / "summary.json"
    ev_file = tmp_path / "ev.json"
    ev_file.write_text(
        json.dumps(_event("2026-12-20T00:00:00Z", "t4_granted", False)),
        encoding="utf-8",
    )

    rc = main(["append", "--ledger", str(ledger), "--summary", str(summary), "--event-file", str(ev_file)])
    assert rc == 0
    capsys.readouterr()

    rc = main(["validate", "--ledger", str(ledger)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["valid"] is True

    out_summary = tmp_path / "out_summary.json"
    rc = main(["summarize", "--ledger", str(ledger), "--out", str(out_summary)])
    assert rc == 0
    assert out_summary.exists()


def test_cli_exit_code_2_on_errors(tmp_path: Path, capsys) -> None:
    bad_ledger = tmp_path / "bad.jsonl"
    bad_ledger.write_text("{broken\n", encoding="utf-8")

    rc = main(["validate", "--ledger", str(bad_ledger)])
    assert rc == 2
    capsys.readouterr()

    rc = main(["summarize", "--ledger", str(bad_ledger)])
    assert rc == 2
    capsys.readouterr()

    rc = main(
        [
            "append",
            "--ledger",
            str(tmp_path / "l.jsonl"),
            "--summary",
            str(tmp_path / "s.json"),
            "--event-json",
            '{"at":"bad","kind":"limit","explicit_limit":false}',
        ]
    )
    assert rc == 2
