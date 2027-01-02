"""Actual file publication order, no-clobber checkpoint and pair commits."""
from __future__ import annotations

import errno
import json
import os
import stat
from pathlib import Path

import pytest

from inkcat import colab_runner as runner
from inkcat.data import audit_jsonl_dataset


def _sync_spy(monkeypatch):
    events = []
    real_sync, real_replace = os.fsync, os.replace
    def sync(fd):
        events.append("directory_sync" if stat.S_ISDIR(os.fstat(fd).st_mode) else "file_sync")
        return real_sync(fd)
    def replace(src, dst, *args, **kwargs):
        events.append("replace")
        return real_replace(src, dst, *args, **kwargs)
    monkeypatch.setattr(os, "fsync", sync)
    monkeypatch.setattr(os, "replace", replace)
    return events


@pytest.mark.skipif(os.name == "nt", reason="POSIX directory sync")
@pytest.mark.parametrize("route", ["json", "audit"])
def test_single_file_publication_syncs_payload_then_name(tmp_path, monkeypatch, route):
    target = tmp_path / "out.json"
    source = tmp_path / "source.jsonl"
    source.write_text('{"id":1,"domain":"classical","content":"春"}\n', encoding="utf-8")
    events = _sync_spy(monkeypatch)
    if route == "json":
        runner.atomic_write_json(target, {"quality_passed": False, "value": 3})
    else:
        audit_jsonl_dataset(source, target)
    assert events == ["file_sync", "replace", "directory_sync"]
    assert json.loads(target.read_text())["quality_passed"] is False
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.skipif(os.name == "nt", reason="POSIX directory sync")
def test_real_directory_sync_error_reports_visible_commit_not_rollback(tmp_path, monkeypatch):
    target = tmp_path / "status.json"
    target.write_text('{"old":true}')
    real_sync = os.fsync
    def sync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(errno.EIO, "injected directory durability failure")
        return real_sync(fd)
    monkeypatch.setattr(os, "fsync", sync)
    with pytest.raises(RuntimeError, match="visible.*durability"):
        runner.atomic_write_json(target, {"new": True})
    assert json.loads(target.read_text()) == {"new": True}
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.skipif(os.name == "nt", reason="POSIX directory sync")
def test_filesystem_without_directory_sync_explicitly_warns(tmp_path, monkeypatch):
    target = tmp_path / "status.json"
    real_sync = os.fsync
    def sync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, "directory fsync unsupported")
        return real_sync(fd)
    monkeypatch.setattr(os, "fsync", sync)
    with pytest.warns(RuntimeWarning, match="directory.*durability"):
        runner.atomic_write_json(target, {"new": True})
    assert json.loads(target.read_text()) == {"new": True}


@pytest.fixture
def tiny_session(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from inkcat.config import ModelSpec
    spec = ModelSpec("inkcat-publication-tiny", 64, 16, 1, 2, 1, 32, 64, True, False)
    monkeypatch.setitem(runner.MODEL_PRESETS, spec.name, spec)
    vocab = tmp_path / "vocab.json"
    vocab.write_text(json.dumps({"type":"unicode_character", "vocab":[
        "<pad>","<unk>","<bos>","<eos>","春","月"
    ]}), encoding="utf-8")
    packed = tmp_path / "train.bin"
    packed.write_bytes(b"".join(i.to_bytes(2,"little") for i in [4,5,4,5,4] * 3))
    train = tmp_path / "sft.jsonl"
    train.write_text('{"messages":[{"role":"user","content":"春"},{"role":"assistant","content":"月"}]}\n',
                     encoding="utf-8")
    ckpts, status = tmp_path / "ckpts", tmp_path / "reports" / "status.json"
    def run(stage, **overrides):
        kw = dict(optimizer="sgd", checkpoint_dir=ckpts, status_file=status,
                  device="cpu", micro_batch=1, grad_accum=1, eval_every_steps=0,
                  save_every_steps=1, keep_checkpoints=1, max_steps=1, seed=13)
        kw.update(overrides)
        if stage == "pretrain":
            return runner.run_pretrain(spec, train_bin=packed, tokenizer_path=vocab, seq_len=4, val_windows=0, **kw)
        return runner.run_sft(spec, train_jsonl=train, val_jsonl=None, tokenizer_path=vocab,
                              init_checkpoint=None, seq_len=32, **kw)
    return torch, spec, run, ckpts, status


@pytest.mark.parametrize("stage", ["pretrain", "sft"])
def test_runner_never_clobbers_new_name_created_during_real_serialization(tiny_session, monkeypatch, stage):
    torch, _, run, ckpts, status = tiny_session
    destination = ckpts / "checkpoint_step_000001.pt"
    real_save = torch.save
    def save(*args, **kwargs):
        destination.write_bytes(b"independent writer")
        return real_save(*args, **kwargs)
    monkeypatch.setattr(torch, "save", save)
    with pytest.raises(RuntimeError, match="overwrite.*checkpoint"):
        run(stage)
    assert destination.read_bytes() == b"independent writer"
    report = json.loads(status.read_text())
    assert report["state"] == "failed" and report["phase"] == "checkpoint_save"
    assert report["checkpoint_step"] is None
    assert not list(ckpts.glob("*.tmp"))


def test_direct_checkpoint_replace_remains_supported(tiny_session):
    torch, spec, _, ckpts, _ = tiny_session
    from inkcat.model import InkcatForCausalLM
    from inkcat.trainer_t4 import T4TrainConfig, T4Trainer
    ckpts.mkdir()
    destination = ckpts / "checkpoint_step_000000.pt"
    destination.write_bytes(b"prior")
    trainer = T4Trainer(T4TrainConfig(spec.name, model_spec=spec, optimizer="sgd"), InkcatForCausalLM(spec))
    trainer.save_checkpoint(destination)
    assert torch.load(destination, weights_only=True, mmap=False)["step"] == 0


@pytest.mark.skipif(os.name == "nt", reason="POSIX directory sync")
def test_checkpoint_visible_but_unconfirmed_durability_keeps_previous_restart(tiny_session, monkeypatch):
    _, _, run, ckpts, status = tiny_session
    first = run("pretrain")
    old = Path(first["latest_checkpoint"])
    before = old.read_bytes()
    new = ckpts / "checkpoint_step_000002.pt"
    real_sync = os.fsync
    def sync(fd):
        info = os.fstat(fd)
        if stat.S_ISDIR(info.st_mode) and os.path.samestat(info, ckpts.stat()) and new.exists():
            raise OSError(errno.EIO, "injected checkpoint dir sync")
        return real_sync(fd)
    monkeypatch.setattr(os, "fsync", sync)
    with pytest.raises(RuntimeError, match="visible.*durability"):
        run("pretrain", max_steps=2)
    assert old.read_bytes() == before and new.is_file()
    failed = json.loads(status.read_text())
    assert failed["state"] == "failed" and failed["phase"] == "checkpoint_durability"
    assert failed["checkpoint_step"] == 2
    assert not list(ckpts.glob("*.tmp"))


@pytest.fixture
def pair(tiny_session, tmp_path):
    torch, spec, _, _, _ = tiny_session
    from inkcat.model import InkcatForCausalLM
    source = tmp_path / "raw.pt"
    torch.save(InkcatForCausalLM(spec).state_dict(), source)
    weights, config = tmp_path / "model.pt", tmp_path / "model.json"
    weights.write_bytes(b"previous-weights")
    config.write_bytes(b"previous-config")
    def export():
        return runner.export_fp16_weights(checkpoint=source, output=weights, config_output=config, preset=spec.name)
    return weights, config, export


def test_prior_sidecar_remains_present_until_atomic_new_sidecar_replace(pair, monkeypatch):
    weights, config, export = pair
    real_replace = os.replace
    def replace(src, dst, *args, **kwargs):
        if Path(dst) == config:
            assert config.read_bytes() == b"previous-config"
            assert weights.read_bytes() == b"previous-weights"
        return real_replace(src, dst, *args, **kwargs)
    monkeypatch.setattr(os, "replace", replace)
    export()
    assert runner.verify_fp16_sidecar(weights, config)["binding_verified"]


@pytest.mark.skipif(os.name == "nt", reason="POSIX directory sync")
@pytest.mark.parametrize("failed_commit", ["sidecar", "weights"])
def test_pair_directory_sync_failure_respects_visible_weights_commit(pair, monkeypatch, failed_commit):
    weights, config, export = pair
    prior_weights, prior_config = weights.read_bytes(), config.read_bytes()
    real_sync = os.fsync
    injected = False
    def sync(fd):
        nonlocal injected
        if stat.S_ISDIR(os.fstat(fd).st_mode) and not injected:
            changed_weights = weights.read_bytes() != prior_weights
            changed_config = config.exists() and config.read_bytes() != prior_config
            if changed_config and (changed_weights == (failed_commit == "weights")):
                injected = True
                raise OSError(errno.EIO, "injected pair dir sync")
        return real_sync(fd)
    monkeypatch.setattr(os, "fsync", sync)
    with pytest.raises(RuntimeError, match="visible.*durability"):
        export()
    assert injected
    if failed_commit == "sidecar":
        assert (weights.read_bytes(), config.read_bytes()) == (prior_weights, prior_config)
    else:
        # The visible new weights must not be paired with the old sidecar.
        assert weights.read_bytes() != prior_weights and config.read_bytes() != prior_config
        assert runner.verify_fp16_sidecar(weights, config)["binding_verified"]
    assert not list(weights.parent.glob("*.tmp"))


@pytest.mark.skipif(not __import__("sys").platform.startswith("linux"), reason="Linux renameat2 fallback")
def test_unsupported_hardlink_uses_atomic_linux_noreplace(tmp_path, monkeypatch):
    from inkcat.publication import publish_staged, stage_file
    target = tmp_path / "checkpoint.pt"
    staged = stage_file(target, lambda f: f.write(b"new"), binary=True)
    real_link = os.link
    def unsupported(*args, **kwargs):
        raise OSError(errno.EOPNOTSUPP, "hardlinks unavailable")
    monkeypatch.setattr(os, "link", unsupported)
    target.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        publish_staged(staged, target, exclusive=True)
    assert target.read_bytes() == b"existing" and staged.read_bytes() == b"new"
    target.unlink()
    publish_staged(staged, target, exclusive=True)
    assert target.read_bytes() == b"new" and not staged.exists()
    monkeypatch.setattr(os, "link", real_link)


@pytest.mark.skipif(os.name == "nt", reason="POSIX directory sync")
def test_permanent_sidecar_directory_failure_distinguishes_visible_rollback(pair, monkeypatch):
    weights, config, export = pair
    before = weights.read_bytes(), config.read_bytes()
    real_sync = os.fsync
    def sync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(errno.EIO, "permanent directory failure")
        return real_sync(fd)
    monkeypatch.setattr(os, "fsync", sync)
    with pytest.raises(RuntimeError, match="prior pair visibly restored.*rollback durability unconfirmed"):
        export()
    assert (weights.read_bytes(), config.read_bytes()) == before
    assert not list(weights.parent.glob("*.tmp"))


def test_synced_descriptor_replaced_at_staging_name_is_never_published(tmp_path, monkeypatch):
    target = tmp_path / "status.json"
    target.write_bytes(b"previous")
    real_sync = os.fsync
    replaced = False
    def sync(fd):
        nonlocal replaced
        real_sync(fd)
        if stat.S_ISREG(os.fstat(fd).st_mode) and not replaced:
            staged, = tmp_path.glob("*.tmp")
            replacement = tmp_path / "other"
            replacement.write_bytes(b"replacement not actually synced")
            os.replace(replacement, staged)
            replaced = True
    monkeypatch.setattr(os, "fsync", sync)
    with pytest.raises(ValueError, match="publication staging changed"):
        runner.atomic_write_json(target, {"new": True})
    assert replaced and target.read_bytes() == b"previous"
    assert not list(tmp_path.glob("*.tmp"))


def test_staging_identity_is_rechecked_again_at_commit(tmp_path):
    from inkcat.publication import publish_staged, stage_file, cleanup_stage

    target = tmp_path / "status.json"
    target.write_bytes(b"previous")
    staged = stage_file(target, lambda f: f.write(b"synced"), binary=True)
    replacement = tmp_path / "other"
    replacement.write_bytes(b"changed")
    os.replace(replacement, staged)
    try:
        with pytest.raises(ValueError, match="publication staging changed"):
            publish_staged(staged, target)
        assert target.read_bytes() == b"previous"
    finally:
        cleanup_stage(staged)
