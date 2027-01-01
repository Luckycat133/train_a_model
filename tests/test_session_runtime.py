"""Pure runner preflight, status, commit ledger and writer-lock boundaries."""
from __future__ import annotations

import contextlib
import json
import sys
from types import SimpleNamespace

import pytest

from inkcat import colab_runner as runner
from inkcat.config import MODEL_PRESETS


@pytest.mark.parametrize("kwargs,match", [
    ({"optimizer": "adamww"}, "optimizer"), ({"chunk_size": 0}, "chunk_size"),
    ({"warmup_steps": -1}, "warmup_steps"), ({"micro_batch": True}, "micro.batch"),
    ({"grad_accum": 1.5}, "grad.accum"), ({"seq_len": 4.5}, "seq_len"),
    ({"lr": "0.01"}, "lr"), ({"save_every_seconds": True}, "save_every_seconds"),
])
def test_training_options_fail_before_torch_dataset_or_outputs(tmp_path, monkeypatch, kwargs, match):
    monkeypatch.setattr(runner, "_require_torch", lambda: pytest.fail("invalid options reached torch"))
    settings = dict(optimizer="sgd", train_bin=tmp_path / "missing.bin", checkpoint_dir=tmp_path / "ckpts",
                    status_file=tmp_path / "status.json", seq_len=4, val_windows=0)
    settings.update(kwargs)
    with pytest.raises(ValueError, match=match):
        runner.run_pretrain(MODEL_PRESETS["inkcat-0.2-t4-500m"], **settings)
    assert not (tmp_path / "ckpts").exists() and not (tmp_path / "status.json").exists()


def test_status_destination_directory_refused_before_data_or_model(tmp_path, monkeypatch):
    status = tmp_path / "status.json"; status.mkdir()
    monkeypatch.setattr(runner, "_require_torch", lambda: pytest.fail("invalid status path reached torch"))
    with pytest.raises(ValueError, match="status file"):
        runner.run_pretrain(MODEL_PRESETS["inkcat-0.2-t4-500m"], optimizer="sgd", seq_len=4,
                            train_bin=tmp_path / "missing.bin", checkpoint_dir=tmp_path / "ckpts", status_file=status)


def test_model_setup_failure_replaces_stale_status_but_never_claims_verified_checkpoint(tmp_path, monkeypatch):
    train = tmp_path / "train.bin"
    train.write_bytes(b"".join(i.to_bytes(2,"little") for i in range(1,16)))
    status = tmp_path / "status.json"; status.write_text('{"state":"completed","step":999}')
    fake = SimpleNamespace(manual_seed=lambda *a: None, cuda=SimpleNamespace(is_available=lambda: False),
                           no_grad=contextlib.nullcontext)
    def fail(*args, **kwargs):
        raise RuntimeError("injected model initialization OOM")
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setitem(sys.modules, "inkcat.model", SimpleNamespace(InkcatForCausalLM=fail))
    monkeypatch.setattr(runner, "torch", fake)
    monkeypatch.setattr(runner, "_HAS_TORCH", True)
    with pytest.raises(RuntimeError, match="initialization OOM"):
        runner.run_pretrain(MODEL_PRESETS["inkcat-0.2-t4-500m"], optimizer="sgd", train_bin=train,
                            checkpoint_dir=tmp_path / "ckpts", status_file=status, seq_len=4, val_windows=0, device="cpu")
    report = json.loads(status.read_text())
    assert report["state"] == "failed" and report["phase"] == "model_initialization"
    assert report["step"] is None and report["checkpoint_step"] is None
    assert report["candidate_checkpoint"] is None and report["quality_passed"] is False
    assert not list((tmp_path / "ckpts").glob("*.pt"))


def test_same_host_writer_lock_excludes_shared_checkpoint_or_status_and_releases(tmp_path):
    from inkcat.session_runtime import session_writer_lock
    checkpoint = tmp_path / "ckpts"; status = tmp_path / "status.json"
    with session_writer_lock(checkpoint, status):
        with pytest.raises(RuntimeError, match="another training session"):
            with session_writer_lock(checkpoint, tmp_path / "other.json"):
                pytest.fail("overlapping checkpoint writer entered")
        with pytest.raises(RuntimeError, match="another training session"):
            with session_writer_lock(tmp_path / "other-ckpts", status):
                pytest.fail("overlapping status writer entered")
        with session_writer_lock(tmp_path / "unrelated", tmp_path / "unrelated.json"):
            pass
    with session_writer_lock(checkpoint, status):
        pass
    assert not checkpoint.exists() and not status.exists()


def test_cyclic_target_counter_and_segment_ledger_handle_changed_accumulation():
    from inkcat.session_runtime import CyclicTargetCounter, new_progress_ledger, verify_progress_ledger
    counter = CyclicTargetCounter([2, 5, 3])
    assert counter(0) == 0 and counter(2) == 7 and counter(10**12) == (10**12 // 3)*10 + 2
    ledger = new_progress_ledger("sft", step=3, cursor=6, tokens=20, micro_batch=2, grad_accum=2)
    meta = {"progress_ledger": ledger, "resume_context": {"train_sha256":"verified"}}
    assert verify_progress_ledger(meta, stage="sft", step=5, cursor=14, tokens=counter(14),
                                  target_counter=counter, token_basis="shifted_targets") == "verified_commit_ledger"
    with pytest.raises(ValueError, match="cursor"):
        verify_progress_ledger(meta, stage="sft", step=5, cursor=13, tokens=counter(13),
                               target_counter=counter, token_basis="shifted_targets")
    with pytest.raises(ValueError, match="target"):
        verify_progress_ledger(meta, stage="sft", step=5, cursor=14, tokens=counter(14)+1,
                               target_counter=counter, token_basis="shifted_targets")


def test_same_path_outputs_refused_without_creating_directory(tmp_path):
    output = tmp_path / "same"
    with pytest.raises(ValueError, match="status file.*checkpoint directory"):
        runner._validate_checkpoint_outputs(output, output, 2)
    assert not output.exists()


def test_writer_lock_excludes_independent_process_and_ignores_released_lockfile(tmp_path):
    import subprocess
    from inkcat.session_runtime import session_writer_lock
    checkpoint, status = tmp_path / "ckpts", tmp_path / "status.json"
    code = "from inkcat.session_runtime import session_writer_lock; import sys;\nwith session_writer_lock(sys.argv[1], sys.argv[2]): print('entered')"
    with session_writer_lock(checkpoint, status):
        blocked = subprocess.run([sys.executable, "-c", code, str(checkpoint), str(status)], capture_output=True, text=True)
        assert blocked.returncode != 0 and "another training session" in blocked.stderr
    allowed = subprocess.run([sys.executable, "-c", code, str(checkpoint), str(status)], capture_output=True, text=True)
    assert allowed.returncode == 0 and allowed.stdout.strip() == "entered"


def test_window_rejects_target_count_mismatch_before_commit():
    from inkcat.session_runtime import CyclicTargetCounter
    trainer = SimpleNamespace(global_step=0)
    def step(_batch):
        trainer.global_step += 1
        return {"tokens": 2, "stepped": True, "boundary": True, "applied_tokens": 2}
    trainer.train_step = step
    with pytest.raises(RuntimeError, match="target count"):
        runner._collect_update_window(trainer, lambda cursor: ({},cursor+1), 0, 1, lambda _m: None,
                                      micro_batch=1, target_counter=CyclicTargetCounter([4]))
    assert trainer.global_step == 1  # observed update remains distinct from runner commit
