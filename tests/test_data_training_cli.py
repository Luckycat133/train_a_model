"""Tests for inkcat.data, inkcat.training, and the inkcat CLI."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from inkcat.cli import main
from inkcat.data import SUPPORTED_DOMAINS, audit_jsonl_dataset, validate_record
from inkcat.training import (
    TRAINING_STAGES,
    build_checkpoint_manifest,
    build_training_plan,
)


def test_supported_domains() -> None:
    assert SUPPORTED_DOMAINS == (
        "classical",
        "multilingual",
        "vision",
        "tool_use",
        "reasoning_agent",
    )


def test_validate_record() -> None:
    assert validate_record(
        {"id": 1, "domain": "classical", "content": "床前明月光"}
    ) == []
    assert validate_record(
        {"id": "x", "domain": "vision", "content": "image here", "extra": True}
    ) == []
    errors = validate_record({"domain": "nope", "content": ""})
    assert any("id" in e for e in errors)
    assert any("domain" in e for e in errors)
    assert any("content" in e for e in errors)
    assert validate_record("not a dict") == ["record is not a JSON object"]


def test_audit_jsonl_dataset_basic(tmp_path) -> None:
    input_file = tmp_path / "data.jsonl"
    input_file.write_text(
        '{"id": 1, "domain": "classical", "content": "poem"}\n'
        '{"id": 2, "domain": "vision", "content": "<|image_start|>x<|image_end|>"}\n'
        '{"id": 3, "domain": "tool_use", "content": "<|tool_call|>{}<|/tool_call|>"}\n'
        '{"id": 4, "domain": "reasoning_agent", "content": "<|think|>t<|/think|>done"}\n'
        '{"id": 5, "domain": "multilingual", "content": "hello world"}\n',
        encoding="utf-8",
    )
    report = audit_jsonl_dataset(input_file)
    assert report["schema_version"] == "inkcat-dataset-audit-v2"
    assert report["quality_passed"] is False
    assert report["total_records"] == 5
    assert report["valid_records"] == 5
    assert report["error_records"] == 0
    assert report["domain_counts"]["classical"] == 1
    assert report["domain_counts"]["vision"] == 1
    assert report["vision_records"] == 1
    assert report["thinking_records"] == 1
    assert report["tool_records"] == 1
    assert len(report["sha256"]) == 64
    assert report["sha256"] == hashlib.sha256(input_file.read_bytes()).hexdigest()


def test_audit_rejects_symlink(tmp_path) -> None:
    input_file = tmp_path / "data.jsonl"
    input_file.write_text('{"id": 1, "domain": "classical", "content": "x"}\n')
    link = tmp_path / "link.jsonl"
    link.symlink_to(input_file)
    try:
        audit_jsonl_dataset(link)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for symlink input")


def test_audit_rejects_missing_file() -> None:
    try:
        audit_jsonl_dataset(Path("/nonexistent/inkcat.jsonl"))
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("expected FileNotFoundError")


def test_audit_rejects_non_finite_json(tmp_path) -> None:
    input_file = tmp_path / "bad.jsonl"
    input_file.write_text('{"id": 1, "domain": "classical", "content": "x", "score": NaN}\n')
    report = audit_jsonl_dataset(input_file)
    assert report["total_records"] == 1
    assert report["valid_records"] == 0
    assert report["error_records"] == 1
    assert any("non-finite" in e for e in report["errors"])


def test_audit_invalid_records(tmp_path) -> None:
    input_file = tmp_path / "bad.jsonl"
    input_file.write_text(
        'not json\n'
        '{"id": 1, "domain": "weird", "content": ""}\n'
        '{"id": 2, "domain": "classical", "content": "ok"}\n'
    )
    report = audit_jsonl_dataset(input_file)
    assert report["total_records"] == 3
    assert report["valid_records"] == 1
    assert report["error_records"] == 2
    assert len(report["errors"]) >= 2


def test_audit_atomic_write(tmp_path) -> None:
    input_file = tmp_path / "data.jsonl"
    input_file.write_text('{"id": 1, "domain": "classical", "content": "x"}\n')
    out_file = tmp_path / "out" / "report.json"
    report = audit_jsonl_dataset(input_file, out_file)
    assert out_file.exists()
    written = json.loads(out_file.read_text())
    assert written["schema_version"] == "inkcat-dataset-audit-v2"
    assert written == report


def test_training_stages() -> None:
    assert TRAINING_STAGES == (
        "pretrain",
        "vision_align",
        "sft",
        "rl_reasoning",
        "agent_sft",
    )


def test_build_training_plan() -> None:
    plan = build_training_plan(
        "inkcat-0.2-mini", "m5p-64g", stage="sft", lora_rank=8
    )
    assert plan["schema_version"] == "inkcat-training-plan-v2"
    assert plan["quality_passed"] is False
    assert plan["model_name"] == "inkcat-0.2-mini"
    assert plan["hardware_name"] == "m5p-64g"
    assert plan["stage"] == "sft"
    assert plan["effective_batch_tokens"] == 2 * 8 * 4096
    assert isinstance(plan["parameter_estimate"], int)
    assert plan["parameter_estimate"] > 0
    assert plan["recommended_backend"] == "mlx"
    assert "memory_estimate_gb" in plan
    assert plan["fits_hardware"] is True
    assert isinstance(plan["headroom_gb"], float)


def test_build_training_plan_validation() -> None:
    try:
        build_training_plan("unknown-model", "m5p-64g")
    except KeyError:
        pass
    else:
        raise AssertionError("expected KeyError for unknown model")
    try:
        build_training_plan("inkcat-0.2-mini", "unknown-hw")
    except KeyError:
        pass
    else:
        raise AssertionError("expected KeyError for unknown hardware")
    try:
        build_training_plan("inkcat-0.2-mini", "m5p-64g", stage="nope")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for unknown stage")


def test_build_checkpoint_manifest(tmp_path) -> None:
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"checkpoint-bytes")
    manifest = build_checkpoint_manifest(
        ckpt, model_name="inkcat-0.2-base", step=100, stage="sft", backend="mlx"
    )
    assert manifest["schema_version"] == "inkcat-checkpoint-manifest-v2"
    assert manifest["model_name"] == "inkcat-0.2-base"
    assert manifest["step"] == 100
    assert manifest["stage"] == "sft"
    assert manifest["backend"] == "mlx"
    assert manifest["sha256"] == hashlib.sha256(b"checkpoint-bytes").hexdigest()


def test_build_checkpoint_manifest_guards() -> None:
    ckpt = Path("/tmp/inkcat_manifest_target.pt")
    ckpt.write_bytes(b"x")
    link = Path("/tmp/inkcat_manifest_link.pt")
    if link.exists() or link.is_symlink():
        link.unlink()
    link.symlink_to(ckpt)
    try:
        try:
            build_checkpoint_manifest(
                link, model_name="x", step=1, stage="pretrain", backend="cpu"
            )
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError for symlink checkpoint")
        try:
            build_checkpoint_manifest(
                Path("/tmp/does-not-exist.pt"),
                model_name="x",
                step=1,
                stage="pretrain",
                backend="cpu",
            )
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("expected FileNotFoundError for missing checkpoint")
        try:
            build_checkpoint_manifest(
                ckpt, model_name="x", step=-1, stage="pretrain", backend="cpu"
            )
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError for negative step")
    finally:
        if link.exists() or link.is_symlink():
            link.unlink()
        if ckpt.exists():
            ckpt.unlink()


def test_cli_version() -> None:
    assert main(["--version"]) == 0


def test_cli_doctor_json() -> None:
    assert main(["doctor", "--json"]) == 0


def test_cli_plan_json() -> None:
    assert (
        main(["plan", "--model", "inkcat-0.2-mini", "--hardware", "m5p-64g", "--json"])
        == 0
    )
    assert (
        main(["plan", "--model", "inkcat-0.2-pro", "--hardware", "m2u-192g", "--json"])
        == 0
    )


def test_cli_vision_plan_json(tmp_path) -> None:
    assert main(["vision-plan", "--width", "448", "--height", "448", "--json"]) == 0


def test_cli_audit_data(tmp_path) -> None:
    input_file = tmp_path / "data.jsonl"
    input_file.write_text(
        '{"id": 1, "domain": "classical", "content": "x"}\n', encoding="utf-8"
    )
    out_file = tmp_path / "report.json"
    assert (
        main(["audit-data", "--input", str(input_file), "--out", str(out_file), "--json"])
        == 0
    )
    assert out_file.exists()


def test_cli_agent_demo_json() -> None:
    assert main(["agent-demo", "--json"]) == 0


def test_cli_no_command() -> None:
    assert main([]) == 2
