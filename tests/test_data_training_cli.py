"""Tests for inkcat.data, inkcat.training, inkcat.trainer_t4 (pure stdlib), and the inkcat CLI."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from inkcat.cli import main
from inkcat.data import SUPPORTED_DOMAINS, audit_jsonl_dataset, validate_record
from inkcat.trainer_t4 import cosine_lr_with_warmup
from inkcat.training import (
    TRAINING_STAGES,
    SUPPORTED_OPTIMIZERS,
    build_checkpoint_manifest,
    build_training_plan,
)
from inkcat.kernels import detect_t4_kernel_policy


def test_supported_domains() -> None:
    assert SUPPORTED_DOMAINS == (
        "classical",
        "multilingual",
        "vision",
        "tool_use",
        "reasoning_agent",
    )


def test_supported_optimizers() -> None:
    assert SUPPORTED_OPTIMIZERS == ("adamw", "adamw8bit", "adafactor", "sgd")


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


@pytest.mark.parametrize("alias", ["same", "symlink", "hardlink", "parent-symlink"])
def test_audit_output_cannot_alias_training_source(tmp_path, alias) -> None:
    data_dir = tmp_path / "dataset"
    data_dir.mkdir()
    source = data_dir / "train.jsonl"
    payload = b'{"id":1,"domain":"classical","content":"poem"}\n'
    source.write_bytes(payload)
    if alias == "same":
        output = source
    elif alias == "symlink":
        output = tmp_path / "report.json"
        output.symlink_to(source)
    elif alias == "hardlink":
        output = tmp_path / "report.json"
        os.link(source, output)
    else:
        linked_parent = tmp_path / "linked"
        linked_parent.symlink_to(data_dir, target_is_directory=True)
        output = linked_parent / source.name
    before = source.stat()

    with pytest.raises(ValueError, match="same file"):
        audit_jsonl_dataset(source, output)
    assert source.read_bytes() == payload
    assert os.path.samestat(before, source.stat())
    assert output.samefile(source)


def test_cli_audit_cannot_replace_its_training_input(tmp_path) -> None:
    source = tmp_path / "train.jsonl"
    payload = b'{"id":1,"domain":"classical","content":"poem"}\n'
    source.write_bytes(payload)
    with pytest.raises(ValueError, match="same file"):
        main(["audit-data", "--input", str(source), "--out", str(source), "--json"])
    assert source.read_bytes() == payload


@pytest.mark.parametrize("metadata", ["[NaN]", "[[Infinity]]", '{"scores":[-Infinity]}', "[1e999]"])
def test_audit_rejects_non_finite_numbers_at_every_depth(tmp_path, metadata) -> None:
    source = tmp_path / "train.jsonl"
    source.write_text(
        '{"id":1,"domain":"classical","content":"bad","metadata":' + metadata + '}\n'
        '{"id":2,"domain":"classical","content":"ok","metadata":[1.25,2]}\n',
        encoding="utf-8",
    )
    report = audit_jsonl_dataset(source)
    assert (report["total_records"], report["valid_records"], report["error_records"]) == (2, 1, 1)
    assert "non-finite" in report["errors"][0]
    assert "line 1" in report["errors"][0]


def test_audit_hashes_the_same_stream_it_validates(tmp_path, monkeypatch) -> None:
    source = tmp_path / "train.jsonl"
    payload = (
        '{"id":1,"domain":"classical","content":"床前"}\r\n'
        '\r\n{"id":2,"domain":"classical","content":"月光"}\r'
        '{"id":3,"domain":"classical","content":"写诗"}'
    ).encode("utf-8")
    source.write_bytes(payload)

    def no_eager_read(self):
        raise AssertionError("audit must not eagerly read the whole dataset")

    monkeypatch.setattr(Path, "read_bytes", no_eager_read)
    report = audit_jsonl_dataset(source)
    assert report["sha256"] == hashlib.sha256(payload).hexdigest()
    assert report["total_records"] == report["valid_records"] == 3
    assert report["quality_passed"] is False


def test_audit_changed_input_does_not_replace_existing_report(tmp_path, monkeypatch) -> None:
    import inkcat.publication as publication

    source = tmp_path / "train.jsonl"
    source.write_text('{"id":1,"domain":"classical","content":"old"}\n', encoding="utf-8")
    report_path = tmp_path / "report.json"
    report_path.write_text("existing report", encoding="utf-8")
    original_mkstemp = publication.tempfile.mkstemp

    def mkstemp_with_source_change(*args, **kwargs):
        fd, temp_name = original_mkstemp(*args, **kwargs)
        source.write_text('{"id":2,"domain":"classical","content":"new training sample"}\n', encoding="utf-8")
        return fd, temp_name

    monkeypatch.setattr(publication.tempfile, "mkstemp", mkstemp_with_source_change)
    with pytest.raises(ValueError, match="input changed"):
        audit_jsonl_dataset(source, report_path)
    assert report_path.read_text(encoding="utf-8") == "existing report"
    assert not list(tmp_path.glob("*.tmp"))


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
        "inkcat-0.2-t4-500m", "colab-t4-16g", stage="sft", lora_rank=0
    )
    assert plan["schema_version"] == "inkcat-training-plan-v2"
    assert plan["quality_passed"] is False
    assert plan["model_name"] == "inkcat-0.2-t4-500m"
    assert plan["hardware_name"] == "colab-t4-16g"
    assert plan["stage"] == "sft"
    assert plan["seq_len"] == plan["model_input_seq_len"] == 1024
    assert plan["effective_batch_tokens"] == 2 * 8 * 1024
    assert isinstance(plan["parameter_estimate"], int)
    assert plan["parameter_estimate"] > 0
    assert plan["recommended_backend"] == "torch-cuda"
    assert "memory_estimate_gb" in plan
    assert plan["fits_hardware"] is True
    assert isinstance(plan["headroom_gb"], float)
    assert plan["optimizer"] == "adamw"
    assert plan["chunked_ce"] is True


def test_build_training_plan_t4_defaults_to_fp16() -> None:
    # T4 has no bf16: precision must default to fp16, never bf16.
    plan = build_training_plan("inkcat-0.2-t4-500m", "colab-t4-16g")
    assert plan["precision"] == "fp16"
    assert plan["memory_estimate_gb"]["fits_hardware"] is True

    plan_m5p = build_training_plan("inkcat-0.2-3b", "m5p-64g")
    assert plan_m5p["precision"] == "bf16"  # M5P supports bf16


def test_build_training_plan_optimizer_and_chunked_ce() -> None:
    plan = build_training_plan(
        "inkcat-0.2-t4-1b",
        "colab-t4-16g",
        optimizer="adafactor",
        chunked_ce=True,
        seq_len=1024,
        micro_batch_size=1,
    )
    assert plan["optimizer"] == "adafactor"
    assert plan["chunked_ce"] is True
    assert plan["precision"] == "fp16"
    assert plan["fits_hardware"] is True
    assert plan["memory_estimate_gb"]["total_gb"] <= 12.75


def test_build_training_plan_no_chunked_ce() -> None:
    plan_chunked = build_training_plan(
        "inkcat-0.2-t4-500m", "colab-t4-16g", chunked_ce=True, seq_len=1024
    )
    plan_full = build_training_plan(
        "inkcat-0.2-t4-500m", "colab-t4-16g", chunked_ce=False, seq_len=1024
    )
    assert plan_full["memory_estimate_gb"]["logits_gb"] == (
        plan_chunked["memory_estimate_gb"]["logits_gb"] * 4.0
    )
    assert plan_full["memory_estimate_gb"]["total_gb"] > plan_chunked["memory_estimate_gb"]["total_gb"]


def test_build_training_plan_validation() -> None:
    try:
        build_training_plan("unknown-model", "m5p-64g")
    except KeyError:
        pass
    else:
        raise AssertionError("expected KeyError for unknown model")
    try:
        build_training_plan("inkcat-0.2-t4-500m", "unknown-hw")
    except KeyError:
        pass
    else:
        raise AssertionError("expected KeyError for unknown hardware")
    try:
        build_training_plan("inkcat-0.2-t4-500m", "m5p-64g", stage="nope")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for unknown stage")
    try:
        build_training_plan("inkcat-0.2-t4-500m", "m5p-64g", optimizer="badopt")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for unknown optimizer")


def test_build_checkpoint_manifest(tmp_path) -> None:
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"checkpoint-bytes")
    manifest = build_checkpoint_manifest(
        ckpt, model_name="inkcat-0.2-t4-1b", step=100, stage="sft", backend="torch-cuda"
    )
    assert manifest["schema_version"] == "inkcat-checkpoint-manifest-v2"
    assert manifest["model_name"] == "inkcat-0.2-t4-1b"
    assert manifest["step"] == 100
    assert manifest["stage"] == "sft"
    assert manifest["backend"] == "torch-cuda"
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


# -- pure-stdlib trainer_t4 bits ------------------------------------------------

def test_cosine_lr_with_warmup() -> None:
    # Warmup ramps linearly from 0 to peak_lr.
    assert cosine_lr_with_warmup(0, 100, 1000, 1e-3, 1e-5) == 0.0
    assert cosine_lr_with_warmup(50, 100, 1000, 1e-3, 1e-5) == 5e-4
    assert cosine_lr_with_warmup(100, 100, 1000, 1e-3, 1e-5) == 1e-3
    # Cosine decay floor at min_lr.
    assert cosine_lr_with_warmup(1000, 100, 1000, 1e-3, 1e-5) == 1e-5
    mid = cosine_lr_with_warmup(550, 100, 1000, 1e-3, 1e-5)
    assert 1e-5 <= mid <= 1e-3
    # No warmup edge case.
    assert cosine_lr_with_warmup(0, 0, 100, 1e-3, 1e-5) <= 1e-3


# -- kernels (pure-Python parts) -------------------------------------------------

def test_detect_t4_kernel_policy() -> None:
    policy = detect_t4_kernel_policy("Tesla T4", (7, 5))
    assert policy["is_t4"] is True
    assert policy["is_sm_75"] is True
    assert policy["compute_capability"] == (7, 5)
    assert policy["supports_fp16"] is True
    assert policy["supports_bf16"] is False
    assert policy["recommended_precision"] == "fp16"
    assert policy["preferred_sdpa_backend"] == "efficient_attention"
    assert policy["recommended_chunk_size"] == 256

    policy_cpu = detect_t4_kernel_policy("cpu", None)
    assert policy_cpu["is_t4"] is False
    assert policy_cpu["recommended_precision"] == "fp32"
    assert policy_cpu["preferred_sdpa_backend"] is None

    policy_ampere = detect_t4_kernel_policy("A100", (8, 0))
    assert policy_ampere["supports_bf16"] is True
    assert policy_ampere["preferred_sdpa_backend"] is None  # not a T4

    # string / float compute capabilities parse too
    assert detect_t4_kernel_policy("T4", "7.5")["compute_capability"] == (7, 5)
    assert detect_t4_kernel_policy("T4", 7.5)["compute_capability"] == (7, 5)


def test_cli_version() -> None:
    assert main(["--version"]) == 0


def test_cli_doctor_json() -> None:
    assert main(["doctor", "--json"]) == 0


def test_cli_plan_json() -> None:
    assert (
        main(["plan", "--model", "inkcat-0.2-t4-500m", "--hardware", "colab-t4-16g", "--json"])
        == 0
    )
    assert (
        main(["plan", "--model", "inkcat-0.2-t4-1b", "--hardware", "colab-t4-16g", "--optimizer", "adafactor", "--json"])
        == 0
    )
    assert (
        main(["plan", "--model", "inkcat-0.2-7b", "--hardware", "m2u-192g", "--json"])
        == 0
    )


def test_cli_plan_t4_precision_and_flags() -> None:
    import io
    import contextlib

    # T4 must default to fp16 (never bf16) even without --precision.
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = main(["plan", "--model", "inkcat-0.2-t4-500m", "--hardware", "colab-t4-16g", "--json"])
    assert rc == 0
    plan = json.loads(buf.getvalue())
    assert plan["precision"] == "fp16"
    assert plan["fits_hardware"] is True

    # --no-chunked-ce accepted.
    assert (
        main(
            [
                "plan",
                "--model",
                "inkcat-0.2-t4-1b",
                "--hardware",
                "colab-t4-16g",
                "--optimizer",
                "adafactor",
                "--no-chunked-ce",
                "--json",
            ]
        )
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
