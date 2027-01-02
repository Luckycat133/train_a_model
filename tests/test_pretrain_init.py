"""Tests for ``run_pretrain(..., init_checkpoint=...)`` and ``pretrain --init-checkpoint``.

Pure-stdlib tests run without PyTorch. Real CPU PyTorch tests gate on
``pytest.importorskip("torch")`` inside each test function.
"""
from __future__ import annotations

import array
import json
import math
import pickle
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from inkcat import colab_runner as runner
from inkcat.config import MODEL_PRESETS, ModelSpec
from inkcat.training_data import DEFAULT_SEED, PackedTokenWindowIndex, tokenizer_data_report

SRC_DIR = Path(__file__).resolve().parents[1] / "src"

TINY_SPEC = ModelSpec(
    name="inkcat-0.2-pt-init-tiny",
    vocab_size=64,
    hidden_size=16,
    num_layers=1,
    num_attention_heads=2,
    num_key_value_heads=1,
    intermediate_size=32,
    max_position_embeddings=32,
    tie_word_embeddings=True,
    vision_enabled=False,
)


def _write_vocab(tmp_path: Path, chars: str, name: str = "vocab.json") -> Path:
    vocab = ["<pad>", "<unk>", "<bos>", "<eos>", *list(chars)]
    path = tmp_path / name
    path.write_text(
        json.dumps(
            {"type": "unicode_character", "vocab": vocab, "normalization": "NFC"},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return path


def _make_packed_bin(
    path: Path,
    *,
    seq_len: int,
    num_windows: int,
    token_ids: list[int],
) -> Path:
    total = num_windows * (seq_len + 1)
    arr = array.array("H", [token_ids[i % len(token_ids)] for i in range(total)])
    if sys.byteorder != "little":
        arr.byteswap()
    path.write_bytes(arr.tobytes())
    return path


# ---------------------------------------------------------------------------
# Pure-stdlib tests (no torch required)
# ---------------------------------------------------------------------------


def test_pretrain_cli_parser_accepts_init_checkpoint_and_help() -> None:
    parser = runner._build_parser()
    parsed = parser.parse_args(
        [
            "pretrain",
            "--train-bin",
            "train_v2.bin",
            "--checkpoint-dir",
            "ckpts",
            "--status-file",
            "status.json",
            "--init-checkpoint",
            "stage1.pt",
        ]
    )
    assert parsed.command == "pretrain"
    assert parsed.init_checkpoint == "stage1.pt"

    parsed_default = parser.parse_args(
        [
            "pretrain",
            "--train-bin",
            "train_v2.bin",
            "--checkpoint-dir",
            "ckpts",
            "--status-file",
            "status.json",
        ]
    )
    assert parsed_default.init_checkpoint is None

    proc = subprocess.run(
        [sys.executable, "-m", "inkcat.colab_runner", "pretrain", "--help"],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(SRC_DIR)},
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--init-checkpoint" in proc.stdout


def test_pretrain_init_modules_import_with_zero_third_party_deps() -> None:
    code = (
        "import sys\n"
        "class _BlockTorch:\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name == 'torch' or name.startswith('torch.'):\n"
        "            raise ModuleNotFoundError('blocked torch')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockTorch())\n"
        "import inkcat.colab_runner as cr\n"
        "import inkcat.weight_artifacts as wa\n"
        "import inkcat.artifact_io as aio\n"
        "assert cr._HAS_TORCH is False\n"
        "args = cr._build_parser().parse_args([\n"
        "    'pretrain', '--train-bin', 'a.bin', '--checkpoint-dir', 'c',\n"
        "    '--status-file', 's.json', '--init-checkpoint', 'init.pt'\n"
        "])\n"
        "assert args.init_checkpoint == 'init.pt'\n"
        "assert hasattr(wa, 'load_weight_artifact') and hasattr(aio, 'read_torch_artifact')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(SRC_DIR)},
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_pretrain_rejects_status_file_aliasing_init_checkpoint_before_torch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "_require_torch", lambda: pytest.fail("alias check must precede torch"))
    shared = tmp_path / "same.pt"
    shared.write_bytes(b"placeholder")
    with pytest.raises(ValueError, match="aliases input"):
        runner.run_pretrain(
            MODEL_PRESETS["inkcat-0.2-t4-500m"],
            optimizer="sgd",
            train_bin=tmp_path / "missing.bin",
            init_checkpoint=shared,
            checkpoint_dir=tmp_path / "ckpts",
            status_file=shared,
            seq_len=4,
            val_windows=0,
        )
    assert not (tmp_path / "ckpts").exists()


def test_pretrain_cli_forwards_init_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict] = []

    def fake_run_pretrain(spec, **kwargs):
        captured.append({"spec": spec, **kwargs})
        return {"state": "completed", "step": 0, "quality_passed": False}

    monkeypatch.setattr(runner, "run_pretrain", fake_run_pretrain)
    rc = runner.main(
        [
            "pretrain",
            "--train-bin",
            str(tmp_path / "train.bin"),
            "--checkpoint-dir",
            str(tmp_path / "ckpts"),
            "--status-file",
            str(tmp_path / "status.json"),
            "--init-checkpoint",
            str(tmp_path / "stage1.pt"),
        ]
    )
    assert rc == 0
    assert captured[-1]["init_checkpoint"] == tmp_path / "stage1.pt"

    rc2 = runner.main(
        [
            "pretrain",
            "--train-bin",
            str(tmp_path / "train.bin"),
            "--checkpoint-dir",
            str(tmp_path / "ckpts"),
            "--status-file",
            str(tmp_path / "status.json"),
        ]
    )
    assert rc2 == 0
    assert captured[-1]["init_checkpoint"] is None


# ---------------------------------------------------------------------------
# Real CPU PyTorch tests
# ---------------------------------------------------------------------------


def _train_stage1(tmp_path: Path, *, seed: int = DEFAULT_SEED) -> tuple[Path, Path, Path]:
    vocab = _write_vocab(tmp_path, "春江花月夜秋山風雲", name="vocab_a.json")
    train_v1 = _make_packed_bin(
        tmp_path / "train_v1.bin",
        seq_len=4,
        num_windows=8,
        token_ids=[4, 5, 6, 7, 8, 9, 10, 11],
    )
    ckpt_dir = tmp_path / "stage1_ckpts"
    status_file = tmp_path / "stage1_status.json"
    result = runner.run_pretrain(
        TINY_SPEC,
        optimizer="adamw",
        train_bin=train_v1,
        tokenizer_path=vocab,
        checkpoint_dir=ckpt_dir,
        status_file=status_file,
        seq_len=4,
        micro_batch=1,
        grad_accum=1,
        lr=1e-2,
        min_lr=1e-3,
        warmup_steps=0,
        max_steps=2,
        save_every_steps=1,
        eval_every_steps=0,
        val_windows=0,
        keep_checkpoints=2,
        seed=seed,
        device="cpu",
    )
    assert result["step"] == 2
    assert result["initialization"] is None
    stage1_ckpt = Path(result["latest_checkpoint"])
    assert stage1_ckpt.name == "checkpoint_step_000002.pt"
    return stage1_ckpt, vocab, train_v1


def _window_loss(torch, state_dict: dict, train_bin: Path, *, seq_len: int, seed: int, window_idx: int) -> float:
    from inkcat.model import InkcatForCausalLM

    index = PackedTokenWindowIndex(train_bin, seq_len=seq_len, val_windows=0, seed=seed, vocab_size=TINY_SPEC.vocab_size)
    x, y = index.read_window(index.train_window_id(window_idx))
    full = x + [y[-1]]
    model = InkcatForCausalLM(TINY_SPEC)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    with torch.no_grad():
        ids = torch.tensor([full], dtype=torch.long)
        loss, _ = model(ids, labels=ids)
        return float(loss.item())


def test_pretrain_stage2_init_from_full_checkpoint_preserves_weights_and_fresh_optimizer(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    stage1_ckpt, vocab, _ = _train_stage1(tmp_path)
    stage1_bytes = stage1_ckpt.read_bytes()
    stage1_payload = torch.load(stage1_ckpt, map_location="cpu", weights_only=True)
    stage1_weights = stage1_payload["model_state_dict"]

    # Distinct Stage 2 corpus
    train_v2 = _make_packed_bin(
        tmp_path / "train_v2.bin",
        seq_len=4,
        num_windows=8,
        token_ids=[11, 10, 9, 8, 7, 6, 5, 4, 4, 11],
    )
    stage2_seed = 99
    expected_step1_loss = _window_loss(
        torch, stage1_weights, train_v2, seq_len=4, seed=stage2_seed, window_idx=0
    )

    # Control run WITHOUT init_checkpoint (random init, same seed)
    control = runner.run_pretrain(
        TINY_SPEC,
        optimizer="adamw",
        train_bin=train_v2,
        tokenizer_path=vocab,
        checkpoint_dir=tmp_path / "control_ckpts",
        status_file=tmp_path / "control_status.json",
        seq_len=4,
        micro_batch=1,
        grad_accum=1,
        lr=2e-4,
        min_lr=2e-5,
        warmup_steps=0,
        max_steps=1,
        save_every_steps=1,
        eval_every_steps=0,
        val_windows=0,
        seed=stage2_seed,
        device="cpu",
    )
    assert abs(control["train_loss"] - expected_step1_loss) > 1e-4

    # Stage 2 run step 0 -> 1 first to verify initial loss matches Stage 1 weights
    stage2_dir = tmp_path / "stage2_ckpts"
    stage2_status = tmp_path / "stage2_status.json"
    step1 = runner.run_pretrain(
        TINY_SPEC,
        optimizer="adamw",
        train_bin=train_v2,
        tokenizer_path=vocab,
        init_checkpoint=str(stage1_ckpt),  # verify str | Path accepted
        checkpoint_dir=stage2_dir,
        status_file=stage2_status,
        seq_len=4,
        micro_batch=1,
        grad_accum=1,
        lr=2e-4,
        min_lr=2e-5,
        warmup_steps=0,
        max_steps=2,
        session_steps=1,
        save_every_steps=1,
        eval_every_steps=0,
        val_windows=0,
        keep_checkpoints=2,
        seed=stage2_seed,
        device="cpu",
    )
    assert step1["step"] == 1
    assert step1["window_cursor"] == 1
    assert step1["tokens_seen"] == 4
    assert step1["rng_resume_basis"] == "fresh_seed"
    assert step1["resume_settings_basis"] == "fresh"
    assert step1["progress_basis"] == "fresh_commit_ledger"
    assert math.isclose(step1["train_loss"], expected_step1_loss, rel_tol=1e-5, abs_tol=1e-5)

    expected_init = {
        "source_format": "inkcat-t4-checkpoint-v1",
        "source_step": 2,
        "source_identity_basis": "model_spec_and_shape",
        "origin_identity_basis": "model_spec_and_shape",
        "origin_format": "inkcat-t4-checkpoint-v1",
        "tokenizer_verified": True,
    }
    assert step1["initialization"] == expected_init

    status_payload = json.loads(stage2_status.read_text(encoding="utf-8"))
    assert status_payload["initialization"] == expected_init
    assert status_payload["quality_passed"] is False

    ckpt1 = torch.load(stage2_dir / "checkpoint_step_000001.pt", map_location="cpu", weights_only=True)
    assert ckpt1["meta"]["initialization"] == expected_init
    assert ckpt1["step"] == 1
    # Fresh optimizer: AdamW step counters must be 1 (NOT Stage 1's 2 + 1 = 3)
    opt_steps = [int(state["step"].item()) for state in ckpt1["optimizer_state_dict"]["state"].values()]
    assert opt_steps and all(s == 1 for s in opt_steps)

    # Full fresh 0 -> 2 run in a separate dir also completes cleanly
    stage2_full_dir = tmp_path / "stage2_full_ckpts"
    stage2_full_status = tmp_path / "stage2_full_status.json"
    full = runner.run_pretrain(
        TINY_SPEC,
        optimizer="adamw",
        train_bin=train_v2,
        tokenizer_path=vocab,
        init_checkpoint=stage1_ckpt,
        checkpoint_dir=stage2_full_dir,
        status_file=stage2_full_status,
        seq_len=4,
        micro_batch=1,
        grad_accum=1,
        lr=2e-4,
        min_lr=2e-5,
        warmup_steps=0,
        max_steps=2,
        save_every_steps=1,
        eval_every_steps=0,
        val_windows=0,
        keep_checkpoints=2,
        seed=stage2_seed,
        device="cpu",
    )
    assert full["step"] == 2
    assert full["window_cursor"] == 2
    assert full["tokens_seen"] == 8
    assert full["initialization"] == expected_init
    assert math.isfinite(full["train_loss"])
    ckpt2 = torch.load(stage2_full_dir / "checkpoint_step_000002.pt", map_location="cpu", weights_only=True)
    opt_steps_2 = [int(state["step"].item()) for state in ckpt2["optimizer_state_dict"]["state"].values()]
    assert opt_steps_2 and all(s == 2 for s in opt_steps_2)

    # Stage 1 checkpoint file is byte-unchanged
    assert stage1_ckpt.read_bytes() == stage1_bytes


def test_pretrain_stage2_init_from_exported_fp16_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, private_mmap_expected
) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setitem(runner.MODEL_PRESETS, TINY_SPEC.name, TINY_SPEC)
    stage1_ckpt, vocab, _ = _train_stage1(tmp_path)

    fp16_weights = tmp_path / "stage1_fp16.pt"
    fp16_sidecar = tmp_path / "stage1_fp16.json"
    export_report = runner.export_fp16_weights(
        checkpoint=stage1_ckpt,
        output=fp16_weights,
        preset=TINY_SPEC.name,
        config_output=fp16_sidecar,
    )
    assert export_report["step"] == 2
    fp16_bytes = fp16_weights.read_bytes()
    fp16_payload = torch.load(fp16_weights, map_location="cpu", weights_only=True)
    assert all(t.dtype == torch.float16 for t in fp16_payload["model_state_dict"].values())

    train_v2 = _make_packed_bin(
        tmp_path / "train_v2.bin",
        seq_len=4,
        num_windows=8,
        token_ids=[9, 8, 7, 6, 5, 4, 10, 11],
    )

    real_load = torch.load
    seen_load_kwargs: list[dict] = []

    def spy_load(*args, **kwargs):
        seen_load_kwargs.append(dict(kwargs))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", spy_load)

    stage2_dir = tmp_path / "fp16_stage2_ckpts"
    stage2_status = tmp_path / "fp16_stage2_status.json"
    result = runner.run_pretrain(
        TINY_SPEC,
        optimizer="adamw",
        train_bin=train_v2,
        tokenizer_path=vocab,
        init_checkpoint=fp16_weights,
        checkpoint_dir=stage2_dir,
        status_file=stage2_status,
        seq_len=4,
        micro_batch=1,
        grad_accum=1,
        lr=2e-4,
        min_lr=2e-5,
        warmup_steps=0,
        max_steps=2,
        save_every_steps=1,
        eval_every_steps=0,
        val_windows=0,
        seed=123,
        device="cpu",
    )
    assert seen_load_kwargs == [{"map_location": "cpu", "weights_only": True, "mmap": private_mmap_expected}]
    assert result["step"] == 2
    assert result["window_cursor"] == 2
    assert result["tokens_seen"] == 8
    assert math.isfinite(result["train_loss"])

    expected_init = {
        "source_format": "inkcat-0.2-fp16-v1",
        "source_step": 2,
        "source_identity_basis": "model_spec_and_shape",
        "origin_identity_basis": "model_spec_and_shape",
        "origin_format": "inkcat-t4-checkpoint-v1",
        "tokenizer_verified": True,
    }
    assert result["initialization"] == expected_init
    status_payload = json.loads(stage2_status.read_text(encoding="utf-8"))
    assert status_payload["initialization"] == expected_init

    monkeypatch.setattr(torch, "load", real_load)
    saved = torch.load(stage2_dir / "checkpoint_step_000002.pt", map_location="cpu", weights_only=True)
    assert saved["meta"]["initialization"] == expected_init
    assert all(
        t.dtype == torch.float32 and bool(torch.isfinite(t).all())
        for t in saved["model_state_dict"].values()
    )
    assert fp16_weights.read_bytes() == fp16_bytes


def test_pretrain_stage2_resume_ignores_init_checkpoint_and_preserves_provenance(
    tmp_path: Path, private_mmap_expected
) -> None:
    torch = pytest.importorskip("torch")
    stage1_ckpt, vocab, _ = _train_stage1(tmp_path)
    stage1_payload = torch.load(stage1_ckpt, map_location="cpu", weights_only=True)
    stage1_weights = stage1_payload["model_state_dict"]

    train_v2 = _make_packed_bin(
        tmp_path / "train_v2.bin",
        seq_len=4,
        num_windows=8,
        token_ids=[11, 4, 10, 5, 9, 6, 8, 7],
    )
    stage2_dir = tmp_path / "stage2_ckpts"
    stage2_status = tmp_path / "stage2_status.json"
    common = dict(
        optimizer="adamw",
        train_bin=train_v2,
        tokenizer_path=vocab,
        init_checkpoint=stage1_ckpt,
        checkpoint_dir=stage2_dir,
        status_file=stage2_status,
        seq_len=4,
        micro_batch=1,
        grad_accum=1,
        lr=1e-2,
        min_lr=1e-3,
        warmup_steps=0,
        save_every_steps=1,
        eval_every_steps=0,
        val_windows=0,
        keep_checkpoints=2,
        seed=55,
        device="cpu",
    )

    first = runner.run_pretrain(TINY_SPEC, max_steps=1, **common)
    assert first["step"] == 1
    ckpt1_path = stage2_dir / "checkpoint_step_000001.pt"
    ckpt1_payload = torch.load(ckpt1_path, map_location="cpu", weights_only=True)
    ckpt1_weights = ckpt1_payload["model_state_dict"]

    # Expected loss on window 1 from Stage 2 step-1 weights vs Stage 1 weights
    expected_from_ckpt1 = _window_loss(torch, ckpt1_weights, train_v2, seq_len=4, seed=55, window_idx=1)
    loss_from_stage1_w1 = _window_loss(torch, stage1_weights, train_v2, seq_len=4, seed=55, window_idx=1)
    assert abs(expected_from_ckpt1 - loss_from_stage1_w1) > 1e-4

    # Resume with --init-checkpoint STILL passed (exact Colab restart pattern)
    resumed = runner.run_pretrain(TINY_SPEC, max_steps=2, **common)
    assert resumed["step"] == 2
    assert resumed["window_cursor"] == 2
    assert resumed["tokens_seen"] == 8
    assert resumed["checkpoint_read_basis"] == ("private_mmap" if private_mmap_expected else "eager_cpu")
    assert math.isclose(resumed["train_loss"], expected_from_ckpt1, rel_tol=1e-5, abs_tol=1e-5)
    assert resumed["initialization"] == first["initialization"]

    status_payload = json.loads(stage2_status.read_text(encoding="utf-8"))
    assert status_payload["initialization"] == first["initialization"]
    ckpt2 = torch.load(stage2_dir / "checkpoint_step_000002.pt", map_location="cpu", weights_only=True)
    assert ckpt2["meta"]["initialization"] == first["initialization"]

    # Resume conflict checks still apply even when init_checkpoint is passed:
    # switching train_bin on an already-started Stage 2 checkpoint_dir must be refused.
    other_bin = _make_packed_bin(
        tmp_path / "train_v3.bin",
        seq_len=4,
        num_windows=8,
        token_ids=[4, 4, 4, 4, 5, 5, 5, 5],
    )
    status_before = stage2_status.read_bytes()
    with pytest.raises(ValueError, match="resume data"):
        runner.run_pretrain(
            TINY_SPEC,
            max_steps=3,
            **{**common, "train_bin": other_bin},
        )
    assert stage2_status.read_bytes() == status_before


def test_pretrain_init_preserves_source_tokenizer_hash_without_stage2_tokenizer(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    stage1_ckpt, vocab_a, _ = _train_stage1(tmp_path)
    tok_a = runner.UnicodeCharTokenizer.from_file(vocab_a, target_vocab_size=TINY_SPEC.vocab_size)
    digest_a = tokenizer_data_report(tok_a)["tokenizer_sha256"]

    train_v2 = _make_packed_bin(
        tmp_path / "train_v2.bin",
        seq_len=4,
        num_windows=6,
        token_ids=[4, 5, 6, 7],
    )
    stage2_dir = tmp_path / "stage2_no_tok"
    stage2_status = tmp_path / "stage2_no_tok_status.json"
    result = runner.run_pretrain(
        TINY_SPEC,
        optimizer="sgd",
        train_bin=train_v2,
        tokenizer_path=None,
        init_checkpoint=stage1_ckpt,
        checkpoint_dir=stage2_dir,
        status_file=stage2_status,
        seq_len=4,
        micro_batch=1,
        grad_accum=1,
        max_steps=1,
        save_every_steps=1,
        eval_every_steps=0,
        val_windows=0,
        device="cpu",
    )
    assert result["initialization"]["tokenizer_verified"] is False
    saved = torch.load(stage2_dir / "checkpoint_step_000001.pt", map_location="cpu", weights_only=True)
    assert saved["meta"]["tokenizer_sha256"] == digest_a

    # Resuming Stage 2 later with a conflicting tokenizer must be rejected
    vocab_b = _write_vocab(tmp_path, "江春花月夜秋山風雲", name="vocab_b.json")
    with pytest.raises(ValueError, match="tokenizer"):
        runner.run_pretrain(
            TINY_SPEC,
            optimizer="sgd",
            train_bin=train_v2,
            tokenizer_path=vocab_b,
            checkpoint_dir=stage2_dir,
            status_file=stage2_status,
            seq_len=4,
            micro_batch=1,
            grad_accum=1,
            max_steps=2,
            save_every_steps=1,
            eval_every_steps=0,
            val_windows=0,
            device="cpu",
        )


_UNSAFE_REDUCE_CALLED = False


class _UnsafePayload:
    def __reduce__(self):
        return (_record_unsafe_call, ())


def _record_unsafe_call():
    global _UNSAFE_REDUCE_CALLED
    _UNSAFE_REDUCE_CALLED = True
    return {}


@pytest.mark.parametrize(
    "case,exc_type,match",
    [
        ("missing", FileNotFoundError, ""),
        ("empty", ValueError, "nonempty regular file"),
        ("corrupted_zip", RuntimeError, "zip|corrupted|central directory"),
        ("corrupted_non_zip", (ValueError, pickle.UnpicklingError, EOFError, RuntimeError), ""),
        ("wrong_preset", ValueError, "preset"),
        ("wrong_model_spec", ValueError, "model spec"),
        ("wrong_shape", ValueError, "shape"),
        ("nan_weight", ValueError, "finite"),
        ("wrong_tokenizer_hash", ValueError, "tokenizer"),
        ("unsafe_pickle", pickle.UnpicklingError, ""),
    ],
)
def test_pretrain_init_rejects_invalid_checkpoint_before_mutating_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    exc_type,
    match: str,
) -> None:
    global _UNSAFE_REDUCE_CALLED
    _UNSAFE_REDUCE_CALLED = False
    torch = pytest.importorskip("torch")
    from inkcat import model as model_module

    stage1_ckpt, vocab_a, _ = _train_stage1(tmp_path)
    vocab_b = _write_vocab(tmp_path, "江春花月夜秋山風雲", name="vocab_b.json")
    train_v2 = _make_packed_bin(
        tmp_path / "train_v2.bin",
        seq_len=4,
        num_windows=6,
        token_ids=[4, 5, 6, 7],
    )

    bad_ckpt = tmp_path / f"bad_{case}.pt"
    tokenizer_for_stage2 = vocab_a
    if case == "missing":
        pass
    elif case == "empty":
        bad_ckpt.write_bytes(b"")
    elif case == "corrupted_zip":
        bad_ckpt.write_bytes(b"PK\x03\x04corrupted zip archive bytes")
    elif case == "corrupted_non_zip":
        bad_ckpt.write_bytes(b"not a valid pytorch checkpoint at all")
    elif case == "unsafe_pickle":
        torch.save({"evil": _UnsafePayload()}, bad_ckpt)
    else:
        payload = torch.load(stage1_ckpt, map_location="cpu", weights_only=True)
        if case == "wrong_preset":
            payload["config"]["model_preset"] = "wrong-preset-same-shape"
        elif case == "wrong_model_spec":
            changed = replace(TINY_SPEC, max_position_embeddings=TINY_SPEC.max_position_embeddings * 2)
            payload["model_spec"]["max_position_embeddings"] = changed.max_position_embeddings
        elif case == "wrong_shape":
            payload["model_state_dict"]["embed_tokens.weight"] = payload["model_state_dict"]["embed_tokens.weight"][:-1]
        elif case == "nan_weight":
            payload["model_state_dict"]["embed_tokens.weight"][0, 0] = float("nan")
        elif case == "wrong_tokenizer_hash":
            tokenizer_for_stage2 = vocab_b
        torch.save(payload, bad_ckpt)

    def fail_model_alloc(*args, **kwargs):
        pytest.fail("invalid init_checkpoint reached model allocation")

    monkeypatch.setattr(model_module, "InkcatForCausalLM", fail_model_alloc)

    ckpt_dir = tmp_path / f"stage2_ckpts_{case}"
    status_file = tmp_path / f"stage2_status_{case}.json"
    with pytest.raises(exc_type, match=match or None):
        runner.run_pretrain(
            TINY_SPEC,
            optimizer="sgd",
            train_bin=train_v2,
            tokenizer_path=tokenizer_for_stage2,
            init_checkpoint=bad_ckpt,
            checkpoint_dir=ckpt_dir,
            status_file=status_file,
            seq_len=4,
            micro_batch=1,
            grad_accum=1,
            max_steps=1,
            save_every_steps=1,
            eval_every_steps=0,
            val_windows=0,
            device="cpu",
        )
    assert not ckpt_dir.exists()
    assert not status_file.exists()
    assert _UNSAFE_REDUCE_CALLED is False

    # Also verify pre-existing status_file is untouched when init_checkpoint is rejected
    prior_status = tmp_path / f"prior_status_{case}.json"
    prior_status.write_text('{"sentinel": true}\n', encoding="utf-8")
    prior_bytes = prior_status.read_bytes()
    with pytest.raises(exc_type, match=match or None):
        runner.run_pretrain(
            TINY_SPEC,
            optimizer="sgd",
            train_bin=train_v2,
            tokenizer_path=tokenizer_for_stage2,
            init_checkpoint=bad_ckpt,
            checkpoint_dir=ckpt_dir,
            status_file=prior_status,
            seq_len=4,
            micro_batch=1,
            grad_accum=1,
            max_steps=1,
            save_every_steps=1,
            eval_every_steps=0,
            val_windows=0,
            device="cpu",
        )
    assert not ckpt_dir.exists()
    assert prior_status.read_bytes() == prior_bytes
