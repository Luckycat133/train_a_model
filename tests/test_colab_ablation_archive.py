"""Tests for deterministic offline ablation artifact archiver and verifier."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest

from scripts.classical_eval.panel_regression import TREND_FORMAT as PANEL_TREND_FORMAT
from scripts.colab_r4.ablation_archive import (
    ARCHIVE_INDEX_FORMAT,
    ARCHIVE_VERIFY_FORMAT,
    inspect_ablation_archive,
    main as archive_main,
    pack_ablation_archive,
    verify_ablation_archive,
)
from scripts.colab_r4.ablation_dry_run_report import DRY_RUN_REPORT_FORMAT
from scripts.colab_r4.ablation_orchestrator import AUDIT_VERDICT_FORMAT
from scripts.colab_r4.ablation_plan import build_ablation_spec
from scripts.colab_r4.ablation_runner import WORKSPACE_FORMAT


def _make_fixtures(tmp_path: Path) -> dict[str, Path]:
    spec = build_ablation_spec(
        file_id="synth-parent-id",
        sha256="a" * 64,
        fingerprint="deadbeef01",
        updates=1200,
        tokens=2400000,
        source_run_id="run-parent-001",
        source_folder_id="folder-parent-001",
        control_run_id="run-ctrl-001",
        control_folder_id="folder-ctrl-001",
        treatment_run_id="run-treat-001",
        treatment_folder_id="folder-treat-001",
        budget_updates=200,
        han_local=True,
        unlikelihood_weight=0.1,
        epoch_window_shifts=[0, 1],
        allow_extra_window=False,
        data_identity="synth-corpus-v1",
    )
    spec_path = tmp_path / "ablation-spec.json"
    spec_path.write_text(json.dumps(spec, sort_keys=True), encoding="utf-8")

    manifest_obj = {
        "format": WORKSPACE_FORMAT,
        "spec_sha256": spec["spec_sha256"],
        "files": [{"path": "ablation-spec.json", "sha256": "b" * 64}],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_obj, sort_keys=True), encoding="utf-8")

    dry_run_obj = {
        "format": DRY_RUN_REPORT_FORMAT,
        "quality_passed": False,
        "source": {"source_run_id": "run-parent-001"},
    }
    dry_run_path = tmp_path / "dry-run.json"
    dry_run_path.write_text(json.dumps(dry_run_obj, sort_keys=True), encoding="utf-8")

    trend_obj = {
        "format": PANEL_TREND_FORMAT,
        "quality_passed": False,
        "checkpoint_ids": ["run-ctrl-001", "run-treat-001"],
    }
    trend_path = tmp_path / "trend.json"
    trend_path.write_text(json.dumps(trend_obj, sort_keys=True), encoding="utf-8")

    verdict_obj = {
        "format": AUDIT_VERDICT_FORMAT,
        "quality_passed": False,
        "spec_sha256": spec["spec_sha256"],
        "data_identity": "synth-corpus-v1",
        "arms": {
            "control": {"run_id": "run-ctrl-001"},
            "treatment": {"run_id": "run-treat-001"},
        },
    }
    verdict_path = tmp_path / "verdict.json"
    verdict_path.write_text(json.dumps(verdict_obj, sort_keys=True), encoding="utf-8")

    extra_path = tmp_path / "notes.md"
    extra_path.write_text("# Synthetic Notes\nOffline replay bundle.\n", encoding="utf-8")

    return {
        "spec": spec_path,
        "manifest": manifest_path,
        "dry_run": dry_run_path,
        "trend": trend_path,
        "verdict": verdict_path,
        "extra": extra_path,
    }


def test_deterministic_byte_identical_zip_reproducibility(tmp_path: Path) -> None:
    fx = _make_fixtures(tmp_path)
    zip_a = tmp_path / "bundle-a.zip"
    zip_b = tmp_path / "bundle-b.zip"

    receipt_a = pack_ablation_archive(
        zip_a,
        ablation_spec=fx["spec"],
        manifest=fx["manifest"],
        dry_run_report=fx["dry_run"],
        panel_trend=fx["trend"],
        audit_verdict=fx["verdict"],
        extra_artifacts=[fx["extra"]],
    )
    receipt_b = pack_ablation_archive(
        zip_b,
        ablation_spec=fx["spec"],
        manifest=fx["manifest"],
        dry_run_report=fx["dry_run"],
        panel_trend=fx["trend"],
        audit_verdict=fx["verdict"],
        extra_artifacts=[fx["extra"]],
    )

    assert receipt_a["index_sha256"] == receipt_b["index_sha256"]
    assert zip_a.read_bytes() == zip_b.read_bytes()

    with zipfile.ZipFile(zip_a, "r") as zf:
        for info in zf.infolist():
            assert info.date_time == (2020, 1, 1, 0, 0, 0)


def test_directory_and_zip_pack_verify_parity(tmp_path: Path) -> None:
    fx = _make_fixtures(tmp_path)
    dir_bundle = tmp_path / "bundle-dir"
    zip_bundle = tmp_path / "bundle.zip"

    dir_receipt = pack_ablation_archive(
        dir_bundle,
        ablation_spec=fx["spec"],
        manifest=fx["manifest"],
        dry_run_report=fx["dry_run"],
        panel_trend=fx["trend"],
        audit_verdict=fx["verdict"],
    )
    zip_receipt = pack_ablation_archive(
        zip_bundle,
        ablation_spec=fx["spec"],
        manifest=fx["manifest"],
        dry_run_report=fx["dry_run"],
        panel_trend=fx["trend"],
        audit_verdict=fx["verdict"],
    )

    assert dir_receipt["index_sha256"] == zip_receipt["index_sha256"]

    dir_report = verify_ablation_archive(dir_bundle)
    zip_report = verify_ablation_archive(zip_bundle)

    assert dir_report["format"] == ARCHIVE_VERIFY_FORMAT
    assert dir_report["valid"] is True
    assert zip_report["valid"] is True
    assert dir_report["index_sha256"] == zip_report["index_sha256"]
    assert dir_report["errors"] == []


def test_tampered_payload_and_missing_unexpected_detection(tmp_path: Path) -> None:
    fx = _make_fixtures(tmp_path)
    bundle = tmp_path / "bundle-dir"
    pack_ablation_archive(bundle, ablation_spec=fx["spec"], manifest=fx["manifest"])

    # Tamper with member payload.
    spec_file = bundle / "ablation-spec.json"
    spec_file.write_text(spec_file.read_text(encoding="utf-8") + " ", encoding="utf-8")
    tampered_report = verify_ablation_archive(bundle)
    assert tampered_report["valid"] is False
    assert any(e["code"] == "digest-mismatch" for e in tampered_report["errors"])

    # Restore and delete a member.
    bundle_missing = tmp_path / "bundle-missing"
    pack_ablation_archive(bundle_missing, ablation_spec=fx["spec"], manifest=fx["manifest"])
    (bundle_missing / "manifest.json").unlink()
    missing_report = verify_ablation_archive(bundle_missing)
    assert missing_report["valid"] is False
    assert any(e["code"] == "missing-artifact" for e in missing_report["errors"])

    # Add an unexpected file.
    bundle_extra = tmp_path / "bundle-extra"
    pack_ablation_archive(bundle_extra, ablation_spec=fx["spec"], manifest=fx["manifest"])
    (bundle_extra / "rogue.json").write_text("{}", encoding="utf-8")
    extra_report = verify_ablation_archive(bundle_extra)
    assert extra_report["valid"] is False
    assert any(e["code"] == "unexpected-artifact" for e in extra_report["errors"])


def test_zip_slip_path_traversal_rejected(tmp_path: Path) -> None:
    fx = _make_fixtures(tmp_path)
    good_zip = tmp_path / "good.zip"
    pack_ablation_archive(good_zip, ablation_spec=fx["spec"])

    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(good_zip, "r") as src, zipfile.ZipFile(evil_zip, "w") as dst:
        for item in src.infolist():
            dst.writestr(item, src.read(item.filename))
        dst.writestr("../escape.txt", "pwn")

    with pytest.raises(Exception):
        verify_ablation_archive(evil_zip)


def test_schema_and_run_id_mismatch_detection(tmp_path: Path) -> None:
    fx = _make_fixtures(tmp_path)
    bad_spec = tmp_path / "bad-spec.json"
    bad_spec.write_text(json.dumps({"format": "wrong-format"}), encoding="utf-8")

    bundle = tmp_path / "bad-bundle"
    pack_ablation_archive(bundle, ablation_spec=bad_spec, audit_verdict=fx["verdict"])
    report = verify_ablation_archive(bundle)
    assert report["valid"] is False
    assert any(e["code"] == "schema-mismatch" for e in report["errors"])

    # Cross-artifact spec_sha256 mismatch.
    other_spec = build_ablation_spec(
        file_id="synth-parent-id-2",
        sha256="c" * 64,
        fingerprint="cafebabe01",
        updates=1200,
        tokens=2400000,
        source_run_id="run-other-001",
        source_folder_id="folder-other-001",
        control_run_id="run-ctrl-other",
        control_folder_id="folder-ctrl-other",
        treatment_run_id="run-treat-other",
        treatment_folder_id="folder-treat-other",
        budget_updates=200,
        data_identity="synth-corpus-v2",
    )
    other_spec_path = tmp_path / "other-spec.json"
    other_spec_path.write_text(json.dumps(other_spec, sort_keys=True), encoding="utf-8")
    mismatch_bundle = tmp_path / "mismatch-bundle"
    pack_ablation_archive(mismatch_bundle, ablation_spec=other_spec_path, audit_verdict=fx["verdict"])
    mismatch_report = verify_ablation_archive(mismatch_bundle)
    assert mismatch_report["valid"] is False
    assert any(e["code"] in ("spec-sha-mismatch", "data-identity-mismatch") for e in mismatch_report["errors"])


def test_cli_pack_inspect_verify_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fx = _make_fixtures(tmp_path)
    out_zip = tmp_path / "cli-bundle.zip"

    rc = archive_main(
        [
            "pack",
            "--out",
            str(out_zip),
            "--ablation-spec",
            str(fx["spec"]),
            "--manifest",
            str(fx["manifest"]),
            "--dry-run-report",
            str(fx["dry_run"]),
            "--panel-trend",
            str(fx["trend"]),
            "--audit-verdict",
            str(fx["verdict"]),
            "--extra",
            str(fx["extra"]),
        ]
    )
    assert rc == 0
    pack_out = json.loads(capsys.readouterr().out)
    assert pack_out["format"] == ARCHIVE_INDEX_FORMAT

    rc_inspect = archive_main(["inspect", str(out_zip), "--markdown"])
    assert rc_inspect == 0
    md_out = capsys.readouterr().out
    assert "# Ablation Archive Inspection:" in md_out
    assert "ablation-spec.json" in md_out

    json_inspect = inspect_ablation_archive(out_zip, as_markdown=False)
    assert json.loads(json_inspect)["artifact_count"] == 6

    rc_verify = archive_main(["verify", str(out_zip)])
    assert rc_verify == 0
    verify_out = json.loads(capsys.readouterr().out)
    assert verify_out["valid"] is True
    assert verify_out["quality_passed"] is False

    # Verify CLI returns exit code 2 on missing archive.
    rc_missing = archive_main(["verify", str(tmp_path / "does-not-exist.zip")])
    assert rc_missing == 2
