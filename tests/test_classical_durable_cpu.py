"""Frozen-runner integration over real checkpoints and a fake Drive transport."""
import hashlib
import importlib.util
from pathlib import Path
import shutil
import sys
import types

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cpu = load('durable_cpu_fixture', ROOT / 'tests/test_classical_pretrain_cpu.py')
protocol = load('durable_protocol_fixture', ROOT / 'tests/test_drive_checkpointing.py')
adapter = load('durable_adapter_test', ROOT / 'scripts/pretrain_classical_durable.py')


def test_frozen_runner_cloud_resume_matches_continuous(tmp_path):
    packed = cpu.fixture(tmp_path)
    seed_out = tmp_path / 'seed'
    cpu.run(*cpu.command(packed, seed_out, 1, '--checkpoint-ratio', '0'))
    seed = cpu.latest(seed_out)
    checkpoint = torch.load(seed, weights_only=True)
    fingerprint = checkpoint['fingerprint']
    store, fake = protocol.store(tmp_path)
    # The API client's retry jitter must not perturb the training RNG stream.
    fake.jitter = True
    runner_path = ROOT / 'scripts/pretrain_classical.py'
    runner = adapter.frozen_runner(runner_path, hashlib.sha256(runner_path.read_bytes()).hexdigest())

    def arguments(limit):
        return ['--packed', str(packed), '--device', 'cpu', '--tiny',
            '--context', '8', '--batch', '2', '--accumulation', '3',
            '--max-updates', str(limit), '--seconds', '60', '--eval-batches', '1',
            '--generation-tokens', '2', '--checkpoint-ratio', '0']

    first = tmp_path / 'first-runtime'
    receipt = adapter.train_with_store(runner, arguments(2), store, first,
        seed_checkpoint=seed, fingerprint=fingerprint, save_every=1)
    assert receipt['updates'] == 2
    shutil.rmtree(first)  # Simulate loss of the entire Colab temporary output.
    resumed = tmp_path / 'replacement-runtime'
    receipt = adapter.train_with_store(runner, arguments(20), store, resumed,
        seed_checkpoint=seed, fingerprint=fingerprint, save_every=1)
    baseline = tmp_path / 'continuous'
    cpu.run(*cpu.command(packed, baseline, 20, '--checkpoint-ratio', '0'))
    saved = torch.load(cpu.latest(resumed), weights_only=True)
    full = torch.load(cpu.latest(baseline), weights_only=True)
    for key in saved:
        assert cpu.equal(saved[key], full[key]), key
    assert receipt['tokens'] == len(__import__('numpy').memmap(packed / 'train.bin', dtype='<u2', mode='r')) - 1
    assert store.latest_verified(fingerprint)['updates'] == saved['updates']


def test_frozen_runner_hash_refusal_and_owned_arguments(tmp_path):
    with pytest.raises(ValueError, match='SHA-256'):
        adapter.frozen_runner(ROOT / 'scripts/pretrain_classical.py', '0' * 64)
    for args in [['--out=elsewhere'], ['--checkpoint-every', '1000'], ['--resume', 'old.pt'],
                 ['--ou', 'elsewhere'], ['--o=elsewhere'], ['--checkpoint-e', '1000'],
                 ['--resu=old.pt']]:
        with pytest.raises(ValueError, match='owned'):
            adapter.train_with_store(None, args, None, tmp_path,
                seed_checkpoint=None, fingerprint='0' * 64)
    with pytest.raises(ValueError, match='250'):
        adapter.train_with_store(None, [], None, tmp_path, seed_checkpoint=None,
            fingerprint='0' * 64, save_every=1000)
    empty, transport = protocol.store(tmp_path / 'empty-cloud')
    with pytest.raises(ValueError, match='no verified cloud checkpoint'):
        adapter.train_with_store(None, [], empty, tmp_path / 'no-seed',
            seed_checkpoint=None, fingerprint='0' * 64)
    assert transport.create_ids == []


def test_frozen_runner_refuses_foreign_cached_model(monkeypatch, tmp_path):
    runner = ROOT / 'scripts/pretrain_classical.py'
    foreign = types.ModuleType('src.foreign_model')
    foreign.__file__ = str(tmp_path / 'another-model.py')
    monkeypatch.setitem(sys.modules, 'src.foreign_model', foreign)
    with pytest.raises(ValueError, match='cached model modules'):
        adapter.frozen_runner(runner, hashlib.sha256(runner.read_bytes()).hexdigest())
