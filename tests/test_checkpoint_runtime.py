"""Checkpoint contract and failure-path tests; no model training or PyTorch."""
from __future__ import annotations

import contextlib
import json
import os
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from inkcat import colab_runner as runner
from inkcat import trainer_t4 as training
from inkcat.config import MODEL_PRESETS, decoder_parameter_shapes


def test_checkpoint_selection_refuses_ambiguous_or_broken_higher_step(tmp_path):
    old = tmp_path / "checkpoint_step_000001.pt"
    old.write_bytes(b"published")
    (tmp_path / "checkpoint_step_000002.pt.tmp").write_bytes(b"partial")
    assert runner.find_latest_checkpoint(tmp_path) == old
    bad = tmp_path / "checkpoint_step_000003.pt"
    bad.mkdir()
    with pytest.raises(ValueError, match="checkpoint_step_000003.pt"):
        runner.find_latest_checkpoint(tmp_path)
    bad.rmdir()
    bad.touch()
    with pytest.raises(ValueError, match="checkpoint_step_000003.pt"):
        runner.find_latest_checkpoint(tmp_path)
    bad.unlink()
    bad.symlink_to(old)
    with pytest.raises(ValueError, match="checkpoint_step_000003.pt"):
        runner.prune_old_checkpoints(tmp_path, keep_last=1)
    assert old.read_bytes() == b"published"
    bad.unlink()
    duplicate = tmp_path / "checkpoint_step_1.pt"
    duplicate.write_bytes(b"duplicate")
    with pytest.raises(ValueError, match="duplicate.*step 1"):
        runner.find_latest_checkpoint(tmp_path)
    assert old.read_bytes() == b"published"
    assert duplicate.read_bytes() == b"duplicate"


def test_checkpoint_retention_zero_keeps_all_and_negative_is_invalid(tmp_path):
    files = [tmp_path / f"checkpoint_step_{i:06d}.pt" for i in range(3)]
    for path in files:
        path.write_bytes(b"published")
    assert runner.prune_old_checkpoints(tmp_path, keep_last=0) == []
    with pytest.raises(ValueError, match="keep_last"):
        runner.prune_old_checkpoints(tmp_path, keep_last=-1)
    assert all(path.exists() for path in files)


def test_checkpoint_directory_absence_is_not_permission_or_type_error(tmp_path, monkeypatch):
    missing = tmp_path / "missing"
    assert runner.find_latest_checkpoint(missing) is None
    ordinary = tmp_path / "ordinary"
    ordinary.write_bytes(b"not a directory")
    with pytest.raises(NotADirectoryError, match="checkpoint path is not a directory"):
        runner.find_latest_checkpoint(ordinary)
    dangling = tmp_path / "dangling"
    dangling.symlink_to(missing, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink target is missing"):
        runner.find_latest_checkpoint(dangling)
    original = Path.stat
    def denied(path, *args, **kwargs):
        if path == tmp_path:
            raise PermissionError("injected directory access failure")
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "stat", denied)
    with pytest.raises(PermissionError, match="injected directory access failure"):
        runner.find_latest_checkpoint(tmp_path)


class _Tensor:
    """Shape and copy boundary only; no numeric model computation."""
    def __init__(self, shape=(2, 3)):
        self.shape = shape

    def detach(self):
        return self

    def cpu(self):
        return self


class _Model:
    def __init__(self):
        self.loads = []
        self.state = {"embed.weight": _Tensor(), "norm.weight": _Tensor((3,))}

    def state_dict(self):
        return self.state

    def load_state_dict(self, state, *, strict):
        self.loads.append((state, strict))
        missing = list(self.state.keys() - state.keys())
        unexpected = list(state.keys() - self.state.keys())
        if strict and (missing or unexpected):
            raise RuntimeError("state mismatch")
        return missing, unexpected


class _Optimizer:
    def __init__(self):
        self.loads = []
        self.zeroed = False
        self.fail_load = False
        self.param_groups = [{"params": [_Tensor(), _Tensor((3,))], "lr": 0.001}]

    def state_dict(self):
        return {"state": {}, "param_groups": [{"params": [0, 1], "lr": 0.001}]}

    def load_state_dict(self, state):
        self.loads.append(state)
        if self.fail_load:
            raise RuntimeError("optimizer restore fault")

    def zero_grad(self, *, set_to_none):
        self.zeroed = set_to_none


@pytest.fixture
def checkpoint_io(monkeypatch, tmp_path):
    """Exercise the real save/load methods with an injected serializer boundary."""
    trainer = object.__new__(training.T4Trainer)
    trainer.config = training.T4TrainConfig(model_preset="inkcat-0.2-t4-500m", grad_accum_steps=2)
    trainer.model = _Model()
    trainer.optimizer = _Optimizer()
    trainer.scaler = None
    trainer.device = "cuda"
    trainer.global_step = 3
    trainer._micro_step = 6
    trainer._pending_micro_steps = 0
    trainer._running_tokens = 100
    trainer._running_loss_sum = 1.0
    trainer._step_loss_sum = 0.0
    trainer._start_time = 0.0
    trainer._checkpoint_restore_failed = False
    trainer._training_step_failed = False
    record = SimpleNamespace(saves=[], loads=[], payload={
        "schema_version": "inkcat-t4-checkpoint-v1",
        "step": 3,
        "model_state_dict": deepcopy(trainer.model.state_dict()),
        "optimizer_state_dict": deepcopy(trainer.optimizer.state_dict()),
        "scaler_state_dict": None,
        "config": {"model_preset": trainer.config.model_preset, "stage": "pretrain", "optimizer": "adamw",
                   "lr": 0.001, "min_lr": 0.0001},
        "meta": {"step": 3, "window_cursor": 12, "tokens_seen": 60, "seed": 7},
    })

    (tmp_path / "checkpoint_step_000003.pt").write_bytes(b"published")

    def load(handle, *, map_location, weights_only, mmap):
        assert mmap is False and handle.tell() == 0
        checkpoint = tmp_path / "checkpoint_step_000003.pt"
        assert os.path.samestat(os.fstat(handle.fileno()), checkpoint.stat())
        assert handle.read() == checkpoint.read_bytes()
        record.loads.append((handle, map_location, weights_only))
        return deepcopy(record.payload)

    def save(payload, handle):
        record.saves.append(payload)
        handle.write(b"new-checkpoint")

    monkeypatch.setattr(training, "_HAS_TORCH", True)
    monkeypatch.setattr(training, "torch", SimpleNamespace(load=load, save=save))
    return trainer, record


@pytest.mark.parametrize(("mutation", "error"), [
    (lambda p: p.pop("optimizer_state_dict"), "optimizer_state_dict"),
    (lambda p: p["config"].update(stage="sft"), "stage"),
    (lambda p: p["config"].update(optimizer="adafactor"), "optimizer"),
    (lambda p: p["config"].update(model_preset="inkcat-0.2-t4-1b"), "model_preset"),
    (lambda p: p.update(step=True), "step"),
    (lambda p: p.update(step=9), "filename"),
    (lambda p: p.update(schema_version="inkcat-0.2-fp16-v1"), "schema"),
    (lambda p: p["model_state_dict"].pop("norm.weight"), "model state"),
    (lambda p: p["model_state_dict"].update({"norm.weight": _Tensor((4,))}), "shape"),
    (lambda p: p["optimizer_state_dict"]["param_groups"][0].update(params=[0]), "optimizer.*group"),
    (lambda p: p["optimizer_state_dict"]["state"].update({99: {}}), "unknown parameter ID"),
    (lambda p: p["optimizer_state_dict"]["state"].update({0: {"exp_avg": _Tensor((3, 2))}}), "optimizer state shape"),
    (lambda p: p["optimizer_state_dict"]["state"].update({0: {"row": _Tensor((3,))}}), "optimizer state shape"),
    (lambda p: p["optimizer_state_dict"]["state"].update({1: {"col": _Tensor((3,))}}), "requires a matrix"),
    (lambda p: p["optimizer_state_dict"]["state"].update({0: {"step": _Tensor((2,))}}), "step.*scalar"),
])
def test_resume_preflight_rejects_incompatible_payload_before_state_mutation(checkpoint_io, tmp_path, mutation, error):
    trainer, record = checkpoint_io
    mutation(record.payload)
    with pytest.raises(ValueError, match=error):
        trainer.load_checkpoint(tmp_path / "checkpoint_step_000003.pt")
    assert trainer.model.loads == []
    assert trainer.optimizer.loads == []
    assert trainer.global_step == 3


def test_valid_v1_resume_restores_strictly_on_cpu_and_resets_accumulation(checkpoint_io, tmp_path):
    trainer, record = checkpoint_io
    trainer._micro_step = 7
    trainer._pending_micro_steps = 1
    trainer._step_loss_sum = 42.0
    restored = trainer.load_checkpoint(tmp_path / "checkpoint_step_000003.pt")
    assert restored["step"] == 3 and restored["meta"]["window_cursor"] == 12
    assert restored["missing_keys"] == restored["unexpected_keys"] == []
    assert record.loads[0][1:] == ("cpu", True)
    assert trainer.model.loads[0][1] is True
    assert trainer._micro_step == trainer._running_tokens == 0
    assert trainer._pending_micro_steps == 0
    assert trainer._step_loss_sum == trainer._running_loss_sum == 0
    assert trainer.optimizer.zeroed


def test_resume_accepts_legacy_positional_ids_factored_and_quantized_auxiliary_state(checkpoint_io, tmp_path):
    trainer, record = checkpoint_io
    optimizer = record.payload["optimizer_state_dict"]
    optimizer["param_groups"][0]["params"] = [9, 12]
    optimizer["state"] = {
        9: {"row": _Tensor((2,)), "col": _Tensor((3,)), "step": 3, "state1": _Tensor((6,))},
        12: {"exp_avg_sq": _Tensor((3,)), "absmax2": _Tensor((1,)), "qmap2": _Tensor((256,))},
    }
    assert trainer.load_checkpoint(tmp_path / "checkpoint_step_000003.pt")["step"] == 3


def test_partial_accumulation_and_failed_restore_cannot_publish(checkpoint_io, tmp_path):
    trainer, record = checkpoint_io
    target = tmp_path / "checkpoint_step_000003.pt"
    target.write_bytes(b"old")
    trainer._micro_step = 7
    trainer._pending_micro_steps = 1
    with pytest.raises(RuntimeError, match="accumulation"):
        trainer.save_checkpoint(target)
    trainer._micro_step = 6
    trainer._pending_micro_steps = 0
    trainer.optimizer.fail_load = True
    with pytest.raises(RuntimeError, match="optimizer restore fault"):
        trainer.load_checkpoint(target)
    with pytest.raises(RuntimeError, match="restore"):
        trainer.save_checkpoint(target)
    assert target.read_bytes() == b"old"
    assert record.saves == []
    trainer.optimizer.fail_load = False
    trainer.load_checkpoint(target)
    trainer.save_checkpoint(target)
    assert target.read_bytes() == b"new-checkpoint"


def test_atomic_checkpoint_serialization_failure_preserves_previous_file(checkpoint_io, tmp_path, monkeypatch):
    trainer, _ = checkpoint_io
    target = tmp_path / "checkpoint_step_000003.pt"
    target.write_bytes(b"old")

    def fail_save(payload, handle):
        handle.write(b"partial")
        raise OSError("injected write failure")

    monkeypatch.setattr(training.torch, "save", fail_save)
    with pytest.raises(OSError, match="injected write failure"):
        trainer.save_checkpoint(target)
    assert target.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [target]


@pytest.fixture
def session_io(monkeypatch, tmp_path):
    """Stub the numerical backend to test actual runner checkpoint/status orchestration."""
    inputs = tmp_path / "train.bin"
    inputs.write_bytes(b"".join(i.to_bytes(2, "little") for i in range(1, 31)))
    train_jsonl = tmp_path / "train.jsonl"
    train_jsonl.write_text(json.dumps({"messages": [
        {"role": "user", "content": "春"}, {"role": "assistant", "content": "月"}
    ]}) + "\n", encoding="utf-8")
    vocab = tmp_path / "vocab.json"
    vocab.write_text(json.dumps({"type": "unicode_character", "vocab": [
        "<pad>", "<unk>", "<bos>", "<eos>", "春", "月"
    ]}), encoding="utf-8")
    records = SimpleNamespace(saved=[], fail_save=False, fail_eval=False, loaded=None,
                              train_bin=inputs, train_jsonl=train_jsonl, batches=[], overflows=0,
                              fail_micro_at=None, concurrent_checkpoint=False)
    torch = SimpleNamespace(manual_seed=lambda *args: None, tensor=lambda x, **kwargs: x,
                            long=object(), no_grad=contextlib.nullcontext)

    class Model:
        def __init__(self, spec):
            pass

        def to(self, device):
            return self

        def eval(self):
            return None

        def train(self):
            return None

        def __call__(self, *args, **kwargs):
            if records.fail_eval:
                raise RuntimeError("injected eval failure")
            raise AssertionError("unexpected numerical evaluation")

    class Trainer:
        def __init__(self, config, model, optimizer, device):
            self.optimizer = optimizer
            self.global_step = 0
            self.accum = config.grad_accum_steps
            self.pending = 0
            self.pending_targets = 0

        def train_step(self, batch):
            records.batches.append(deepcopy(batch))
            if records.fail_micro_at == len(records.batches):
                raise RuntimeError("injected microbatch failure")
            rows = batch["labels"] if isinstance(batch, dict) else [feature["labels"] for feature in batch]
            tokens = sum(label != -100 for row in rows for label in row[1:])
            self.pending_targets += tokens
            self.pending += 1
            boundary = self.pending == self.accum
            stepped = False
            reason = None
            applied = 0
            if boundary:
                self.pending = 0
                if records.overflows:
                    records.overflows -= 1
                    reason = "amp_overflow"
                else:
                    self.global_step += 1
                    stepped = True
                    applied = self.pending_targets
                    if records.concurrent_checkpoint:
                        (ckpts / f"checkpoint_step_{self.global_step:06d}.pt").write_bytes(b"external checkpoint")
                self.pending_targets = 0
            return {"loss": 1.0, "tok_s": 1.0, "peak_vram_mb": 0.0, "tokens": tokens,
                    "stepped": stepped, "boundary": boundary, "skip_reason": reason,
                    "applied_tokens": applied}

        def save_checkpoint(self, path, *, step, meta, exclusive=False):
            assert exclusive is True
            if records.fail_save:
                raise OSError("injected checkpoint failure")
            records.saved.append((step, deepcopy(meta)))
            path.write_bytes(b"published")
            return path

        def restore_checkpoint(self, artifact):
            artifact.check()
            self.global_step = artifact.payload["step"]
            return {"step": self.global_step, "meta": deepcopy(artifact.payload["meta"])}

    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "inkcat.model", SimpleNamespace(InkcatForCausalLM=Model))
    monkeypatch.setattr(runner, "torch", torch)
    monkeypatch.setattr(runner, "_HAS_TORCH", True)
    monkeypatch.setattr(runner, "T4Trainer", Trainer)
    monkeypatch.setattr(runner, "build_t4_optimizer", lambda *a, **k: SimpleNamespace(param_groups=[{"lr": 0.001}]))
    monkeypatch.setattr(runner, "ChatSFTBatchCollator", lambda **k: lambda x: x)
    ckpts, status = tmp_path / "ckpts", tmp_path / "status.json"
    spec = MODEL_PRESETS["inkcat-0.2-t4-500m"]

    def load(handle, *, map_location, weights_only, mmap):
        assert map_location == "cpu" and weights_only is True and mmap is False
        assert handle.tell() == 0 and handle.read(1)
        payload = deepcopy(records.loaded)
        meta = payload["meta"]
        ledger = meta.get("progress_ledger")
        saved_config = {"model_preset": spec.name, "optimizer": "adamw",
                        "stage": "pretrain" if "window_cursor" in records.saved[-1][1] else "sft"}
        # This stub represents validated serializer metadata, not numerical
        # optimizer storage; retain the original runner ledger/cursor inputs.
        if ledger:
            current = training.T4TrainConfig(spec.name, stage=ledger["stage"],
                                              micro_batch_size=ledger["micro_batch"],
                                              grad_accum_steps=ledger["grad_accum"])
            saved_config["update_settings"] = training._update_settings(current)
            saved_config["stage"] = ledger["stage"]
        payload.update(schema_version="inkcat-t4-checkpoint-v1", config=saved_config,
                       model_state_dict={name: _Tensor(shape) for name, shape in decoder_parameter_shapes(spec).items()},
                       optimizer_state_dict={"state": {}, "param_groups": []})
        return payload
    torch.load = load


    def session(stage, **overrides):
        settings = dict(optimizer="adamw", checkpoint_dir=ckpts, status_file=status,
                        seq_len=4, micro_batch=1, grad_accum=1, max_steps=1,
                        save_every_steps=0, save_every_seconds=float("inf"), eval_every_steps=0,
                        seed=7, device="cpu")
        settings.update(overrides)
        if stage == "pretrain":
            settings.setdefault("val_windows", 1)
            return runner.run_pretrain(spec, train_bin=inputs, **settings)
        settings.setdefault("val_jsonl", None)
        return runner.run_sft(spec, train_jsonl=train_jsonl, tokenizer_path=vocab, init_checkpoint=None, **settings)

    return records, ckpts, status, session


@pytest.mark.parametrize("stage", ["pretrain", "sft"])
def test_session_always_publishes_target_checkpoint_before_completed(session_io, stage):
    records, ckpts, status, session = session_io
    result = session(stage)
    saved = ckpts / "checkpoint_step_000001.pt"
    assert saved.read_bytes() == b"published"
    assert result["latest_checkpoint"] == str(saved)
    report = json.loads(status.read_text())
    assert report["state"] == "completed"
    assert report["checkpoint_step"] == report["step"] == 1
    assert records.saved[0][0] == 1


def test_evaluation_failure_after_step_retains_published_checkpoint_and_reports_failure(session_io):
    records, ckpts, status, session = session_io
    records.fail_eval = True
    with pytest.raises(RuntimeError, match="injected eval failure"):
        session("pretrain", eval_every_steps=1)
    assert (ckpts / "checkpoint_step_000001.pt").read_bytes() == b"published"
    report = json.loads(status.read_text())
    assert report["state"] == "failed"
    assert report["checkpoint_step"] == 1
    assert "injected eval failure" in report["error"]


@pytest.mark.parametrize("stage", ["pretrain", "sft"])
def test_save_failure_does_not_claim_new_durable_step(session_io, stage):
    records, ckpts, status, session = session_io
    records.fail_save = True
    with pytest.raises(OSError, match="injected checkpoint failure"):
        session(stage, save_every_steps=1)
    assert not list(ckpts.glob("*.pt"))
    report = json.loads(status.read_text())
    assert report["state"] == "failed" and report["step"] == 1
    assert report["checkpoint_step"] is None
    assert report["latest_checkpoint"] is None


@pytest.mark.parametrize("stage", ["pretrain", "sft"])
def test_resume_uses_persisted_cursor_and_rejects_seed_or_data_drift(session_io, stage):
    records, ckpts, status, session = session_io
    session(stage)
    records.loaded = {"step": 1, "meta": deepcopy(records.saved[-1][1])}
    previous_status = status.read_bytes()
    with pytest.raises(ValueError, match="checkpoint seed"):
        session(stage, max_steps=2, seed=8)
    assert status.read_bytes() == previous_status

    path = records.train_bin if stage == "pretrain" else records.train_jsonl
    original = path.read_bytes()
    changed = b"\x02" + original[1:] if stage == "pretrain" else original.replace(b"\\u6708", b"\\u6625")
    assert len(changed) == len(original) and changed != original
    path.write_bytes(changed)
    with pytest.raises(ValueError, match="checkpoint resume data/window configuration differs"):
        session(stage, max_steps=2)
    assert status.read_bytes() == previous_status
    assert list(ckpts.glob("*.pt")) == [ckpts / "checkpoint_step_000001.pt"]
    path.write_bytes(original)

    cursor = "window_cursor" if stage == "pretrain" else "example_cursor"
    saved_meta = deepcopy(records.loaded["meta"])
    records.loaded["meta"].pop(cursor)
    with pytest.raises(ValueError, match=cursor):
        session(stage, max_steps=2)
    records.loaded["meta"] = saved_meta
    result = session(stage, max_steps=2, micro_batch=2)
    assert result["window_cursor"] == saved_meta[cursor] + 2
    assert result["step"] == 2


@pytest.mark.parametrize("stage", ["pretrain", "sft"])
def test_legacy_runner_checkpoint_resumes_with_explicit_fingerprint_warning(session_io, stage):
    records, _, _, session = session_io
    session(stage)
    legacy_meta = deepcopy(records.saved[-1][1])
    legacy_meta.pop("resume_context")
    legacy_meta.pop("step_basis")
    legacy_meta.pop("progress_ledger")
    records.loaded = {"step": 1, "meta": legacy_meta}
    with pytest.warns(RuntimeWarning, match="legacy checkpoint has no dataset fingerprint"):
        result = session(stage, max_steps=2)
    assert records.saved[-1][1]["resume_context"]["train_sha256"]
    assert result["step_basis"] == records.saved[-1][1]["step_basis"] == "legacy_plus_successful_updates"


def test_status_file_cannot_overwrite_numbered_checkpoint(session_io):
    records, ckpts, _, session = session_io
    ckpts.mkdir()
    checkpoint = ckpts / "checkpoint_step_000001.pt"
    checkpoint.write_bytes(b"old")
    with pytest.raises(ValueError, match="status file"):
        session("pretrain", status_file=checkpoint)
    assert checkpoint.read_bytes() == b"old"
    assert not records.saved


def test_failed_save_preserves_the_previous_resume_point(session_io):
    records, ckpts, status, session = session_io
    session("pretrain")
    records.loaded = {"step": 1, "meta": deepcopy(records.saved[-1][1])}
    records.fail_save = True
    with pytest.raises(OSError, match="injected checkpoint failure"):
        session("pretrain", max_steps=2)
    assert (ckpts / "checkpoint_step_000001.pt").read_bytes() == b"published"
    report = json.loads(status.read_text())
    assert report["state"] == "failed"
    assert report["step"] == 2 and report["checkpoint_step"] == 1


@pytest.mark.parametrize("stage", ["pretrain", "sft"])
def test_skipped_amp_window_replays_exact_samples_and_only_commits_success(session_io, stage):
    records, ckpts, status, session = session_io
    records.overflows = 1
    result = session(stage, grad_accum=2)
    assert records.batches[:2] == records.batches[2:]
    expected_targets = 8 if stage == "pretrain" else 4  # exact shifted labels for these fixtures
    assert result["step"] == 1 and result["window_cursor"] == 2 and result["tokens_seen"] == expected_targets
    assert result["session_target_tokens"] == 2 * expected_targets and result["session_applied_target_tokens"] == expected_targets
    assert result["session_update_attempts"] == 2 and result["session_skipped_updates"] == 1
    assert len(records.saved) == 1 and records.saved[0][0] == 1
    assert list(ckpts.glob("*.pt")) == [ckpts / "checkpoint_step_000001.pt"]
    report = json.loads(status.read_text())
    assert report["step_basis"] == "successful_optimizer_updates"
    assert report["session_skipped_updates"] == 1 and report["consecutive_overflows"] == 0


@pytest.mark.parametrize("stage", ["pretrain", "sft"])
def test_repeated_overflow_is_bounded_without_cursor_or_checkpoint_drift(session_io, monkeypatch, stage):
    records, ckpts, status, session = session_io
    monkeypatch.setattr(runner, "MAX_CONSECUTIVE_AMP_OVERFLOWS", 3)
    records.overflows = 10
    with pytest.raises(RuntimeError, match="3 consecutive AMP overflows"):
        session(stage)
    assert not list(ckpts.glob("*.pt"))
    assert len(records.batches) == 3 and records.batches[0] == records.batches[1] == records.batches[2]
    report = json.loads(status.read_text())
    assert report["state"] == "failed" and report["checkpoint_step"] is None
    assert report["step"] == report["tokens_seen"] == report["window_cursor"] == 0
    assert report["session_target_tokens"] == (12 if stage == "pretrain" else 6) and report["session_applied_target_tokens"] == 0


def test_midwindow_failure_reports_only_committed_progress(session_io):
    records, ckpts, status, session = session_io
    session("pretrain")
    records.loaded = {"step": 1, "meta": deepcopy(records.saved[-1][1])}
    records.fail_micro_at = len(records.batches) + 2
    with pytest.raises(RuntimeError, match="injected microbatch failure"):
        session("pretrain", max_steps=2, grad_accum=2)
    report = json.loads(status.read_text())
    assert report["state"] == "failed" and report["step"] == report["checkpoint_step"] == 1
    assert report["window_cursor"] == records.loaded["meta"]["window_cursor"]
    assert report["tokens_seen"] == records.loaded["meta"]["tokens_seen"]
    assert report["session_target_tokens"] == 4 and report["session_applied_target_tokens"] == 0
    assert list(ckpts.glob("*.pt")) == [ckpts / "checkpoint_step_000001.pt"]


def test_runner_rejects_unexpected_early_update_boundary():
    trainer = SimpleNamespace(global_step=0)

    def premature_step(batch):
        trainer.global_step += 1
        return {"boundary": True, "stepped": True, "tokens": 2, "applied_tokens": 2}

    trainer.train_step = premature_step
    with pytest.raises(RuntimeError, match="early accumulation boundary"):
        runner._collect_update_window(trainer, lambda cursor: ({}, cursor + 1), 0, 2, lambda metrics: None)


def test_post_update_metric_failure_keeps_runner_cursor_step_consistent(session_io, monkeypatch):
    records, _, status, session = session_io
    original = runner.validate_training_metrics
    def reject(metrics):
        original(metrics)
        if metrics.get("stepped"):
            raise RuntimeError("injected post-update metrics fault")
    monkeypatch.setattr(runner, "validate_training_metrics", reject)
    with pytest.raises(RuntimeError, match="post-update metrics fault"):
        session("pretrain")
    report = json.loads(status.read_text())
    assert report["state"] == "failed" and report["phase"] == "training"
    assert report["step"] == report["window_cursor"] == report["tokens_seen"] == 0
    assert report["observed_trainer_step"] == 1 and report["checkpoint_step"] is None
    assert not records.saved


def test_resume_rejects_tampered_new_commit_ledger_without_overwriting_prior_status(session_io):
    records, _, status, session = session_io
    session("pretrain")
    prior = status.read_bytes()
    records.loaded = {"step": 1, "meta": deepcopy(records.saved[-1][1])}
    records.loaded["meta"]["window_cursor"] += 1
    with pytest.raises(ValueError, match="cursor"):
        session("pretrain", max_steps=2)
    assert status.read_bytes() == prior
    assert len(records.saved) == 1


def test_no_update_requested_distinguished_from_completed_training(session_io):
    records, _, status, session = session_io
    report = session("pretrain", max_steps=0)
    assert report["state"] == "completed" and report["outcome"] == "no_updates_requested"
    assert report["step"] == 0 and report["checkpoint_step"] is None
    assert json.loads(status.read_text())["outcome"] == "no_updates_requested"
    assert not records.saved and not records.batches


def test_session_never_overwrites_detected_external_checkpoint_collision(session_io):
    records, ckpts, status, session = session_io
    records.concurrent_checkpoint = True
    with pytest.raises(RuntimeError, match="already-existing session checkpoint"):
        session("pretrain")
    assert (ckpts / "checkpoint_step_000001.pt").read_bytes() == b"external checkpoint"
    report = json.loads(status.read_text())
    assert report["state"] == "failed" and report["phase"] == "checkpoint_save"
    assert report["step"] == 1 and report["checkpoint_step"] is None
    assert not records.saved


def test_save_does_not_materialize_full_cpu_model_before_serializer(checkpoint_io, tmp_path):
    trainer, record = checkpoint_io
    def fail_cpu():
        pytest.fail("save eagerly copied a model tensor before the serializer")
    for tensor in trainer.model.state.values():
        tensor.cpu = fail_cpu
    path = trainer.save_checkpoint(tmp_path / "checkpoint_step_000003.pt")
    assert path.read_bytes() == b"new-checkpoint"
    assert record.saves[0]["model_state_dict"] == trainer.model.state
