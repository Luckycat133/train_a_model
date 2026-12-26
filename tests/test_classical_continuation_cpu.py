"""Real tiny Transformer stage migration and cross-epoch exact recovery.

The Drive transport is a fault-injecting API double; this is not live GPU proof.
"""
import importlib.util
import json
from pathlib import Path
import signal

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


cpu = load('continuation_cpu_fixture', ROOT / 'tests/test_classical_pretrain_cpu.py')
protocol = load('continuation_drive_fixture', ROOT / 'tests/test_drive_checkpointing.py')
runner = load('continuation_runner_test', ROOT / 'scripts/continue_classical.py')


def fixture(tmp_path):
    packed = cpu.fixture(tmp_path)
    parent_out = tmp_path / 'parent'
    cpu.run(*cpu.command(packed, parent_out, 1, '--checkpoint-ratio', '0'))
    parent = cpu.latest(parent_out); state = torch.load(parent, weights_only=True)
    meta = json.loads((packed / 'manifest.json').read_text())
    report = packed / 'admission.json'; report.write_text(json.dumps({'passed': True, 'data_identity': state['config']['data_identity'], 'scope': 'synthetic test fixture'}))
    approval = dict(data_identity=state['config']['data_identity'],
                    gates={k: True for k in ('corpus_audit', 'cpu_resume', 'gpu_resume', 'gpu_pilot')},
                    evidence={k: dict(file=report.name, sha256=runner.digest(report))
                              for k in ('corpus_audit', 'cpu_resume', 'gpu_resume', 'gpu_pilot')})
    (packed / 'training_approval.json').write_text(json.dumps(approval))
    plan = dict(format='classical-continuation-plan-v1', run_id='run',
                parent=dict(sha256=runner.digest(parent), fingerprint=state['fingerprint'],
                            tokenizer_sha256=meta['tokenizer_sha256'], model=state['config']['model']),
                data_identity=state['config']['data_identity'], epochs=2, context=8, batch=2,
                accumulation=3, seed=1729, learning_rate=.0001, warmup_updates=1,
                checkpoint_ratio=0, diagnosis='test explicit stage migration and epoch shuffle',
                max_validation_nll_increase=10, admission_report_sha256=runner.digest(report))
    plan_path = tmp_path / 'plan.json'; plan_path.write_text(json.dumps(plan))
    return packed, parent, plan_path


def args(fx, out, *extra):
    packed, parent, plan = fx
    return runner.parser().parse_args(list(map(str, ['--packed', packed, '--parent-checkpoint', parent,
        '--plan', plan, '--out', out, '--device', 'cpu', '--save-every', '2',
        '--eval-batches', '1', '--eval-every', '3', '--generation-tokens', '2', *extra])))


def test_real_cross_epoch_exact_resume_and_explicit_migration(tmp_path):
    fx = fixture(tmp_path)
    part, resumed, full = (tmp_path / name for name in ('part', 'resumed', 'full'))
    first = runner.train(args(fx, part, '--pilot-updates', '5'))
    assert first['stop_reason'] == 'pilot_boundary' and first['epoch'] == 1
    resumed_result = runner.train(args(fx, resumed, '--resume', cpu.latest(part), '--pilot-updates', '300'))
    full_result = runner.train(args(fx, full, '--pilot-updates', '300'))
    a = torch.load(cpu.latest(resumed), weights_only=True); b = torch.load(cpu.latest(full), weights_only=True)
    for key in a:
        assert cpu.equal(a[key], b[key]), key
    assert a['tokens'] == full_result['total_targets'] == resumed_result['total_targets']
    assert a['updates'] == a['config']['planned_updates'] == 8
    assert a['config']['migration'].startswith('model_weights_only')
    policy = a['config']['runtime_policy']
    assert policy['policy'] == 'classical-strict-determinism-v1'
    assert policy['device'] == 'cpu' and policy['deterministic_algorithms'] is True
    assert policy['warn_only'] is False and policy['cublas_workspace_config'] is None
    assert a['config']['source_hashes']['scripts/classical_runtime_policy.py'] == runner.digest(ROOT / 'scripts/classical_runtime_policy.py')
    parent = torch.load(fx[1], weights_only=True)
    assert a['fingerprint'] != parent['fingerprint']
    # Parent first update is provenance, not added to new-stage update/token counts.
    assert a['updates'] != parent['updates'] + a['config']['planned_updates']


def test_cloud_save_restore_preserves_training_rng(tmp_path):
    fx = fixture(tmp_path)
    store, fake = protocol.store(tmp_path); fake.jitter = True
    first = runner.train(args(fx, tmp_path / 'first', '--pilot-updates', '5'), store=store)
    assert first['last_cloud_receipt']['updates'] == 5
    runner.train(args(fx, tmp_path / 'cloud-resume', '--pilot-updates', '300'), store=store)
    runner.train(args(fx, tmp_path / 'continuous', '--pilot-updates', '300'))
    a = torch.load(cpu.latest(tmp_path / 'cloud-resume'), weights_only=True)
    b = torch.load(cpu.latest(tmp_path / 'continuous'), weights_only=True)
    for key in a:
        assert cpu.equal(a[key], b[key]), key


def test_cloud_resume_does_not_republish_initial_verified_point(tmp_path):
    fx = fixture(tmp_path); store, fake = protocol.store(tmp_path); fake.jitter = True
    first = runner.train(args(fx, tmp_path / 'first', '--pilot-updates', '2'), store=store)
    src = first['last_cloud_receipt']
    pin = runner.resume_pin(src)
    published = []
    publish = store.publish
    def capture(path, state):
        published.append(state['updates']); return publish(path, state)
    store.publish = capture
    out = tmp_path / 'resumed'
    wrong = runner.resume_pin({**src, 'file_id': src['file_id'] + 'other'})
    refused = tmp_path / 'refused'
    with pytest.raises(ValueError, match='expected Drive checkpoint'):
        runner.train(args(fx, refused, '--pilot-updates', '1', '--expected-cloud-point', wrong), store=store)
    assert not (refused / 'metrics.jsonl').exists()
    assert not list(refused.glob('restore-*.json')) and not published
    result = runner.train(args(fx, out, '--pilot-updates', '1', '--expected-cloud-point', pin), store=store)
    assert published == [3]  # New optimization must still cross the save barrier.
    assert result['updates_this_run'] == 1 and result['last_cloud_receipt']['updates'] == 3
    assert cpu.latest(out).is_file()
    stored, = out.glob('restore-*.json')
    actual = json.loads(stored.read_text())
    assert actual['file_id'] == src['file_id'] != result['last_cloud_receipt']['file_id']
    assert actual['updates'] == 2 and actual['fresh_download_sha256_verified'] is True
    assert runner.resume_pin(actual) == pin
    assert stored.name == 'restore-' + runner.digest(stored) + '.json'
    assert runner.digest(Path(actual['downloaded_path'])) == actual['sha256']
    assert runner.record_restore(out, actual) == stored
    stored.write_text('corrupt')
    with pytest.raises(ValueError, match='conflicting restore receipt'):
        runner.record_restore(out, actual)
    assert stored.read_text() == 'corrupt'


def test_cloud_resume_initial_signal_keeps_restored_checkpoint_without_upload(tmp_path, monkeypatch):
    fx = fixture(tmp_path); store, _ = protocol.store(tmp_path)
    first = runner.train(args(fx, tmp_path / 'first', '--pilot-updates', '1'), store=store)
    from src.model import SimpleTransformer
    forward = SimpleTransformer.forward
    sent = False
    def signal_at_baseline(self, *a, **kw):
        nonlocal sent
        if not sent:
            sent = True
            signal.raise_signal(signal.SIGTERM)
        return forward(self, *a, **kw)
    monkeypatch.setattr(SimpleTransformer, 'forward', signal_at_baseline)
    def unexpected_publish(*a, **kw):
        raise AssertionError('restored point must not be published again')
    store.publish = unexpected_publish
    out = tmp_path / 'signal'
    result = runner.train(args(fx, out, '--pilot-updates', '1'), store=store)
    assert result['stop_reason'] == 'signal' and result['updates_this_run'] == 0
    checkpoint = Path(result['checkpoint'])
    assert checkpoint.is_file() and cpu.latest(out) == checkpoint
    assert runner.digest(checkpoint) == result['checkpoint_sha256'] == first['last_cloud_receipt']['sha256']
    assert result['last_cloud_receipt']['file_id'] == first['last_cloud_receipt']['file_id']
    assert result['last_cloud_receipt']['fresh_download_sha256_verified'] is True


def test_cloud_resume_time_boundary_does_not_save_same_step_before_update(tmp_path):
    fx = fixture(tmp_path); store, _ = protocol.store(tmp_path)
    runner.train(args(fx, tmp_path / 'first', '--pilot-updates', '1'), store=store)
    published = []
    publish = store.publish
    def capture(path, state):
        published.append(state['updates']); return publish(path, state)
    store.publish = capture
    result = runner.train(args(fx, tmp_path / 'resumed', '--pilot-updates', '1',
                               '--save-every', '250', '--save-seconds', '.000001'), store=store)
    assert published == [2]
    assert result['updates'] == 2 and result['last_cloud_receipt']['updates'] == 2


def test_metadata_only_cloud_receipt_keeps_conservative_initial_save(tmp_path):
    fx = fixture(tmp_path); store, _ = protocol.store(tmp_path)
    runner.train(args(fx, tmp_path / 'first', '--pilot-updates', '1'), store=store)
    restore = store.restore_latest
    def metadata_only(*a, **kw):
        receipt = restore(*a, **kw)
        receipt.pop('fresh_download_sha256_verified', None)
        receipt.pop('downloaded_path', None)
        return receipt
    store.restore_latest = metadata_only
    published = []
    publish = store.publish
    def capture(path, state):
        published.append(state['updates']); return publish(path, state)
    store.publish = capture
    runner.train(args(fx, tmp_path / 'resumed', '--pilot-updates', '1'), store=store)
    assert published == [1, 2]
    assert not list((tmp_path / 'resumed').glob('restore-*.json'))


@pytest.mark.parametrize('changed', ['downloaded_path', 'sha256', 'bytes', 'complete'])
def test_cloud_reuse_rejects_inconsistent_receipt_without_initial_upload(tmp_path, changed):
    fx = fixture(tmp_path); store, _ = protocol.store(tmp_path)
    runner.train(args(fx, tmp_path / 'first', '--pilot-updates', '1'), store=store)
    restore = store.restore_latest
    def inconsistent_receipt(*a, **kw):
        receipt = restore(*a, **kw)
        receipt[changed] = {'downloaded_path': str(tmp_path / 'different.pt'), 'sha256': '0' * 64,
                            'bytes': 1, 'complete': False}[changed]
        return receipt
    store.restore_latest = inconsistent_receipt
    def unexpected_publish(*a, **kw):
        raise AssertionError('inconsistent verified receipt cannot trigger an upload')
    store.publish = unexpected_publish
    out = tmp_path / 'denied'
    with pytest.raises(ValueError, match='restored cloud checkpoint'):
        runner.train(args(fx, out, '--pilot-updates', '1'), store=store)
    assert not list(out.glob('checkpoint*.pt')) and not (out / 'latest.json').exists()
    assert not (out / 'result.json').exists()


def test_cloud_resume_corrupt_all_candidates_does_not_fall_back_to_warm_start(tmp_path):
    fx = fixture(tmp_path); store, fake = protocol.store(tmp_path)
    runner.train(args(fx, tmp_path / 'first', '--pilot-updates', '1'), store=store)
    fake.download_tamper.update(fake.objects)
    def unexpected_publish(*a, **kw):
        raise AssertionError('unrestorable cloud state cannot silently restart')
    store.publish = unexpected_publish
    out = tmp_path / 'denied'
    with pytest.raises(ValueError, match='no intact verified checkpoint'):
        runner.train(args(fx, out, '--pilot-updates', '1'), store=store)
    assert not (out / 'latest.json').exists() and not (out / 'result.json').exists()


@pytest.mark.parametrize('conflict', ['different_bytes', 'symlink'])
def test_cloud_reuse_never_replaces_conflicting_canonical_checkpoint(tmp_path, conflict):
    # File adoption is separate from torch.load/state validation in train().
    resume = tmp_path / 'download.pt'; resume.write_bytes(b'verified download')
    out = tmp_path / 'out'; out.mkdir()
    canonical = out / 'checkpoint_step_000002_attempt_000002.pt'
    if conflict == 'symlink':
        canonical.symlink_to(resume)
    else:
        canonical.write_bytes(b'other local checkpoint')
    before = canonical.lstat()
    receipt = dict(complete=True, fresh_download_sha256_verified=True,
                   fingerprint='same-stage', updates=2, attempts=2, tokens=32,
                   downloaded_path=str(resume.resolve()), bytes=resume.stat().st_size,
                   sha256=runner.digest(resume))
    with pytest.raises(ValueError, match='symlink|existing local checkpoint'):
        runner.reused_cloud_checkpoint(resume, receipt, out, fingerprint='same-stage',
                                       updates=2, attempts=2, tokens=32)
    assert canonical.lstat() == before and not (out / 'latest.json').exists()


def test_network_chunk_cli_bounds_are_separate_from_training_identity(tmp_path):
    fx = fixture(tmp_path)
    first = args(fx, tmp_path / 'default', '--pilot-updates', '1')
    second = args(fx, tmp_path / 'smaller', '--pilot-updates', '1', '--drive-chunk-mib', '8')
    assert first.drive_chunk_mib == 64 and second.drive_chunk_mib == 8
    assert runner.prepare(first)[2] == runner.prepare(second)[2]
    for value in ('0', '65', '-1', '.25', 'True'):
        with pytest.raises(SystemExit):
            args(fx, tmp_path / 'bad', '--pilot-updates', '1', '--drive-chunk-mib', value)


def test_upload_failure_stops_before_next_update(tmp_path):
    fx = fixture(tmp_path); store, fake = protocol.store(tmp_path)
    publish = store.publish
    def fail_after_two(path, state):
        if state['updates'] >= 2:
            fake.fault = 'wrong_md5'
        return publish(path, state)
    store.publish = fail_after_two
    out = tmp_path / 'failed'
    with pytest.raises(ValueError, match='MD5'):
        runner.train(args(fx, out, '--pilot-updates', '300'), store=store)
    status = json.loads((out / 'status.json').read_text())
    assert status['state'] == 'failed' and status['updates'] == 2
    assert store.last_receipt['updates'] == 0
    assert not (out / 'result.json').exists()
    assert not list(out.glob('checkpoint_step_000003*'))


@pytest.mark.parametrize('field', ['sha256', 'fingerprint', 'tokenizer_sha256', 'model'])
def test_parent_identity_mismatch_rejected(tmp_path, field):
    fx = fixture(tmp_path); plan = json.loads(fx[2].read_text())
    if field == 'model':
        plan['parent']['model']['d_model'] *= 2
    else:
        plan['parent'][field] = '0' * 64
    fx[2].write_text(json.dumps(plan))
    with pytest.raises((ValueError, RuntimeError)):
        runner.train(args(fx, tmp_path / 'denied', '--pilot-updates', '1'))
    assert not list((tmp_path / 'denied').glob('checkpoint*.pt'))


def test_gate_receipt_tamper_and_changed_stage_refused(tmp_path):
    fx = fixture(tmp_path); out = tmp_path / 'part'
    runner.train(args(fx, out, '--pilot-updates', '1'))
    plan = json.loads(fx[2].read_text()); plan['learning_rate'] *= 2; fx[2].write_text(json.dumps(plan))
    with pytest.raises(ValueError, match='stage/data/source/runtime'):
        runner.train(args(fx, tmp_path / 'changed', '--resume', cpu.latest(out), '--pilot-updates', '300'))
    (fx[0] / 'admission.json').write_text('{"passed":false}')
    with pytest.raises(ValueError, match='evidence SHA'):
        runner.prepare(args(fx, tmp_path / 'tampered', '--pilot-updates', '300'))


def test_time_save_barrier_without_waiting_for_step_interval(tmp_path, monkeypatch):
    fx = fixture(tmp_path); store, _ = protocol.store(tmp_path)
    counts = []
    publish = store.publish
    def capture(path, state):
        counts.append(state['updates']); return publish(path, state)
    store.publish = capture
    a = args(fx, tmp_path / 'timed', '--pilot-updates', '3', '--save-every', '250', '--save-seconds', '.000001')
    runner.train(a, store=store)
    assert {0, 1, 2, 3} <= set(counts)


def test_signal_during_save_does_not_advance_another_update(tmp_path):
    fx = fixture(tmp_path); store, _ = protocol.store(tmp_path)
    publish = store.publish
    def stop_on_save(path, state):
        receipt = publish(path, state)
        if state['updates'] == 2:
            signal.raise_signal(signal.SIGTERM)
        return receipt
    store.publish = stop_on_save
    result = runner.train(args(fx, tmp_path / 'signal', '--pilot-updates', '300'), store=store)
    assert result['stop_reason'] == 'signal' and result['updates'] == 2
    assert result['last_cloud_receipt']['updates'] == 2


def test_restored_quality_guard_stops_before_next_update(tmp_path):
    fx = fixture(tmp_path); out = tmp_path / 'part'
    runner.train(args(fx, out, '--pilot-updates', '1'))
    state = torch.load(cpu.latest(out), weights_only=True)
    # Explicit fault injection into the local checkpoint tests the stored guard.
    state['initial_validation']['nll'] = -100
    checkpoint = tmp_path / 'guarded.pt'; torch.save(state, checkpoint)
    result = runner.train(args(fx, tmp_path / 'guard', '--resume', checkpoint, '--pilot-updates', '300'))
    assert result['stop_reason'] == 'quality_guard' and result['updates'] == 1


def test_evaluation_identity_and_direct_prepare_validation(tmp_path):
    fx = fixture(tmp_path)
    a = args(fx, tmp_path / 'a', '--pilot-updates', '1')
    b = args(fx, tmp_path / 'b', '--pilot-updates', '2')
    assert runner.prepare(a)[2] == runner.prepare(b)[2]
    b.eval_batches += 1
    assert runner.prepare(a)[2] != runner.prepare(b)[2]
    b.generation_tokens = 0
    with pytest.raises(ValueError, match='positive evaluation'):
        runner.prepare(b)


def test_full_stage_cannot_promote_arbitrary_passed_receipts(tmp_path):
    fx = fixture(tmp_path)
    a = args(fx, tmp_path / 'gate', '--full-stage')
    with pytest.raises(ValueError, match='CPU resume evidence'):
        runner.prepare(a)
    approval_path = fx[0] / 'training_approval.json'
    approval = json.loads(approval_path.read_text())
    report = fx[0] / 'cpu_receipt.json'
    report.write_text(json.dumps(dict(passed=True, **runner.cpu_resume_evidence_sources(),
                                     command='pytest tests/test_classical_continuation_cpu.py', exit_code=0)))
    approval['evidence']['cpu_resume'] = dict(file=report.name, sha256=runner.digest(report))
    approval_path.write_text(json.dumps(approval))
    with pytest.raises(ValueError, match='GPU evidence'):
        runner.prepare(a)


def test_gpu_evidence_binds_stage_runtime_and_actual_resume_counters(tmp_path):
    fx = fixture(tmp_path)
    _, config, fingerprint, *_ = runner.prepare(args(fx, tmp_path / 'proof', '--pilot-updates', '1'))
    approval = json.loads((fx[0] / 'training_approval.json').read_text())
    report = dict(passed=True, fingerprint=fingerprint, data_identity=config['data_identity'],
                  device='cuda', torch_version=config['torch_version'], finite_loss=True, updates=4,
                  cloud_checkpoint=dict(complete=True, fingerprint=fingerprint, updates=4,
                                        file_id='synthetic-transport-test-only', bytes=1, sha256='a'*64),
                  fresh_download_sha256_verified=True, full_state_restored=True,
                  restored_updates=2, actual_optimizer_updates_after_restore=2)
    path = fx[0] / 'gpu_test_receipt.json'
    def write_report():
        path.write_text(json.dumps(report))
        approval['evidence']['gpu_resume'] = dict(file=path.name, sha256=runner.digest(path))
    write_report()
    runner.checked_evidence(fx[0], approval, 'gpu_resume', fingerprint=fingerprint, config=config)
    report['actual_optimizer_updates_after_restore'] = 0; write_report()
    with pytest.raises(ValueError, match='actual optimizer progress'):
        runner.checked_evidence(fx[0], approval, 'gpu_resume', fingerprint=fingerprint, config=config)
    report['actual_optimizer_updates_after_restore'] = 2
    report['fingerprint'] = 'f'*64; write_report()
    with pytest.raises(ValueError, match='this stage/runtime'):
        runner.checked_evidence(fx[0], approval, 'gpu_resume', fingerprint=fingerprint, config=config)


def test_prepare_cpu_preserves_cuda_environment_and_fingerprints_policy(tmp_path, monkeypatch):
    fx = fixture(tmp_path)
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG', 'unrelated-cpu-only-setting')
    _, config, fingerprint, *_ = runner.prepare(args(fx, tmp_path / 'prepared', '--pilot-updates', '1'))
    import os
    assert os.environ['CUBLAS_WORKSPACE_CONFIG'] == 'unrelated-cpu-only-setting'
    assert config['runtime_policy']['policy'] == 'classical-strict-determinism-v1'
    assert config['source_hashes']['scripts/classical_runtime_policy.py'] == runner.digest(ROOT / 'scripts/classical_runtime_policy.py')
    assert fingerprint == __import__('hashlib').sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


@pytest.mark.parametrize('field', ['determinism_policy', 'runtime_policy_sha256', 'sampler_sha256', 'test_source_hashes'])
def test_cpu_resume_receipt_must_bind_policy_and_executed_test_sources(tmp_path, field):
    fx = fixture(tmp_path)
    approval = json.loads((fx[0] / 'training_approval.json').read_text())
    report = dict(passed=True, **runner.cpu_resume_evidence_sources(),
                  command='pytest tests/test_classical_runtime_policy.py tests/test_classical_continuation_cpu.py', exit_code=0)
    path = fx[0] / 'cpu_policy_receipt.json'
    def write_report():
        path.write_text(json.dumps(report))
        approval['evidence']['cpu_resume'] = dict(file=path.name, sha256=runner.digest(path))
    write_report()
    runner.checked_evidence(fx[0], approval, 'cpu_resume')
    report[field] = {} if field == 'test_source_hashes' else 'old-policy'
    write_report()
    with pytest.raises(ValueError, match='strict runtime policy'):
        runner.checked_evidence(fx[0], approval, 'cpu_resume')


def test_checkpoint_without_current_policy_is_not_exact_resume(tmp_path):
    fx = fixture(tmp_path); part = tmp_path / 'part'
    runner.train(args(fx, part, '--pilot-updates', '1'))
    state = torch.load(cpu.latest(part), weights_only=True)
    del state['config']['runtime_policy']
    state['fingerprint'] = __import__('hashlib').sha256(json.dumps(state['config'], sort_keys=True).encode()).hexdigest()
    legacy = tmp_path / 'old-runtime-policy.pt'; torch.save(state, legacy)
    with pytest.raises(ValueError, match='stage/data/source/runtime mismatch'):
        runner.train(args(fx, tmp_path / 'denied', '--resume', legacy, '--pilot-updates', '1'))


@pytest.mark.parametrize("flash", [True, False])
def test_document_attention_eos_isolates_but_lf_preserves_context(flash):
    from src.model import SimpleTransformer
    torch.manual_seed(17)
    model = SimpleTransformer(vocab_size=24, d_model=32, nhead=4, num_layers=2,
                              dim_feedforward=64, mode="modern", dropout=0.).eval()
    for block in model.transformer_blocks:
        block.attention.use_flash_attention = flash
    ids = torch.tensor([[8, 9, 3, 10, 11, 6, 4, 3, 3, 5],
                        [4, 5, 3, 10, 11, 6, 4, 3, 3, 5]])
    logits = runner.stage_logits(model, ids, True)
    torch.testing.assert_close(logits[0, 2:], logits[1, 2:], atol=0, rtol=0)
    assert not torch.allclose(*runner.stage_logits(model, ids, False)[:, 4])
    assert torch.isfinite(logits).all()
    changed = ids.clone()
    changed[:, 4] = 12
    other = runner.stage_logits(model, changed, True)
    torch.testing.assert_close(logits[:, :4], other[:, :4], atol=0, rtol=0)
    assert not torch.allclose(logits[:, 6], other[:, 6])
    # No gradient through prior document tokens. Use untied output.
    model.untie_weights()
    runner.stage_logits(model, ids[:1], True)[0, 6].sum().backward()
    grad = model.embedding.weight.grad
    assert grad[[8, 9]].abs().sum() == 0 and grad[11].abs().sum() > 0


def test_isolated_resume_rejects_attention_switch(tmp_path):
    import numpy as np
    fx = fixture(tmp_path)
    packed, _, path = fx
    plan = json.loads(path.read_text())
    with (packed / 'train.bin').open('r+b') as f:
        ids = np.fromfile(f, dtype='<u2')
        ids[2::5] = 3
        f.seek(0)
        ids.tofile(f)
    manifest = json.loads((packed / 'manifest.json').read_text())
    manifest['bin_hashes']['train'] = runner.digest(packed / 'train.bin')
    (packed / 'manifest.json').write_text(json.dumps(manifest))
    plan['data_identity'] = runner.data_identity(manifest)
    report = packed / 'admission.json'
    report.write_text(json.dumps(dict(passed=True, data_identity=plan['data_identity'])))
    approval = json.loads((packed / 'training_approval.json').read_text())
    approval['data_identity'] = plan['data_identity']
    plan['admission_report_sha256'] = runner.digest(report)
    approval['evidence']['corpus_audit']['sha256'] = runner.digest(report)
    (packed / 'training_approval.json').write_text(json.dumps(approval))
    def set_policy(value):
        plan['isolate_documents'] = value
        path.write_text(json.dumps(plan))
    set_policy('false')
    with pytest.raises(ValueError, match='boolean'):
        runner.prepare(args(fx, tmp_path/'bad', '--pilot-updates', 1))
    set_policy(True)
    a, b = tmp_path/'full', tmp_path/'resumed'
    runner.train(args(fx, a, '--pilot-updates', 8))
    runner.train(args(fx, b, '--pilot-updates', 3))
    mid = cpu.latest(b)
    set_policy(False)
    with pytest.raises(ValueError, match='mismatch'):
        runner.train(args(fx, tmp_path/'wrong', '--pilot-updates', 5, '--resume', mid))
    set_policy(True)
    runner.train(args(fx, b, '--pilot-updates', 5, '--resume', mid))
    assert cpu.equal(torch.load(cpu.latest(a), weights_only=True),
                     torch.load(cpu.latest(b), weights_only=True))


def test_logged_cross_entropy_excludes_auxiliary_loss(tmp_path, monkeypatch):
    fx = fixture(tmp_path)
    plan = json.loads(fx[2].read_text())
    # Epoch 6 places the single-target tail in update 25, alongside five full windows.
    plan.update(epochs=10, seed=1731, repetition_weight=.125, repetition_ngram=1)
    fx[2].write_text(json.dumps(plan))
    out = tmp_path/'loss-parts'
    # Exercise the actual retry loop using a deterministic skip at the logging boundary.
    real_update = runner.optimizer_update
    skipped = False
    calls = 0

    def update(model, optimizer, scheduler, scaler, window, nvalid, loss_fn, **options):
        nonlocal calls, skipped
        calls += 1
        if calls == 25:
            assert nvalid == 41
            original_step = scaler.step

            def step(opt):
                nonlocal skipped
                if not skipped:
                    skipped = True
                    return None
                return original_step(opt)

            monkeypatch.setattr(scaler, 'get_scale', lambda: 1.0 if skipped else 2.0)
            monkeypatch.setattr(scaler, 'step', step)
        return real_update(model, optimizer, scheduler, scaler, window, nvalid, loss_fn, **options)

    def auxiliary(logits, x, y, **options):
        assert x.device.type == y.device.type == 'cpu'
        # If an abandoned attempt leaks into the log, this multiplies the penalty by 10.
        scale = 10 if calls == 25 and not skipped else 1
        return logits.new_tensor(scale * float((y != -100).sum()))
    monkeypatch.setattr(runner, 'optimizer_update', update)
    monkeypatch.setattr(runner, 'repetition_loss', auxiliary)
    runner.train(args(fx, out, '--pilot-updates', 25, '--eval-every', 30, '--save-every', 30))
    row, = [r for r in map(json.loads, (out/'metrics.jsonl').read_text().splitlines()) if 'train_nll' in r]
    assert skipped and (row['updates'], row['attempts'], row['tokens']) == (25, 26, 1103)
    assert row['weighted_repetition_per_target'] == pytest.approx(.125)
    assert row['train_objective'] == pytest.approx(row['train_nll'] + .125)


def test_variable_window_count_restores_inside_and_after_extra_epoch(tmp_path):
    # 177 targets at width 6 need 30/31/30 rows, eight batches in each epoch.
    fx = fixture(tmp_path)
    plan = json.loads(fx[2].read_text())
    plan.update(epochs=3, context=6, batch=4, accumulation=3, allow_extra_window=True,
                epoch_window_shifts=[0, 5, 3])
    fx[2].write_text(json.dumps(plan))
    split, baseline = tmp_path / 'split', tmp_path / 'baseline'
    runner.train(args(fx, split, '--pilot-updates', 4))
    mid = cpu.latest(split)
    state = torch.load(mid, weights_only=True)
    assert state['epoch'] == 1 and state['config']['updates_per_epoch'] == 3
    assert state['sampler_state']['allow_extra_window'] is True
    assert len(state['sampler_state']['permutation']) == 31
    assert state['sampler_state']['cursor'] == 12
    wrong = tmp_path / 'changed.pt'
    torch.save({**state, 'sampler_state': dict(state['sampler_state'], allow_extra_window=False)}, wrong)
    with pytest.raises(ValueError, match='config does not match'):
        runner.train(args(fx, tmp_path / 'wrong', '--pilot-updates', 1, '--resume', wrong))
    runner.train(args(fx, split, '--pilot-updates', 2, '--resume', mid))
    boundary = cpu.latest(split)
    exhausted = torch.load(boundary, weights_only=True)
    assert exhausted['tokens'] == 354 and exhausted['sampler_state']['cursor'] == 31
    result = runner.train(args(fx, split, '--pilot-updates', 3, '--resume', boundary))
    runner.train(args(fx, baseline, '--pilot-updates', 9))
    assert result['stage_complete'] and result['windows_this_epoch'] == 30
    assert result['updates'] == 9 and result['tokens'] == 531
    assert cpu.equal(torch.load(cpu.latest(split), weights_only=True),
                     torch.load(cpu.latest(baseline), weights_only=True))


def test_shifted_epochs_match_continuous_state_and_reject_wrong_cursor(tmp_path):
    fx = fixture(tmp_path)
    plan = json.loads(fx[2].read_text())
    plan.update(epochs=3, epoch_window_shifts=[0, 3, 7])
    fx[2].write_text(json.dumps(plan))
    x, y, z = (tmp_path / name for name in ('one', 'two', 'all'))
    runner.train(args(fx, x, '--pilot-updates', 5))
    mid = cpu.latest(x)
    state = torch.load(mid, weights_only=True)
    assert state['epoch'] == 1 and state['sampler_state']['window_shift'] == 3
    assert state['config']['plan']['epoch_window_shifts'] == [0, 3, 7]
    for i, patch in enumerate([
        dict(tokens=state['tokens'] + 1),
        dict(attempts=state['updates'] * runner.DEFAULT_MAX_UPDATE_ATTEMPTS + 1),
        dict(sampler_state=dict(state['sampler_state'], window_shift=0)),
        dict(sampler_state=dict(state['sampler_state'], cursor=0)),
    ]):
        corrupt = tmp_path / f'bad-{i}.pt'
        torch.save({**state, **patch}, corrupt)
        with pytest.raises(ValueError, match='restored|config does not match'):
            runner.train(args(fx, tmp_path / f'wrong-{i}', '--pilot-updates', 1, '--resume', corrupt))
    fx[2].write_text(json.dumps(dict(plan, epoch_window_shifts=[0, 3, 4])))
    with pytest.raises(ValueError, match='mismatch'):
        runner.train(args(fx, tmp_path/'other-plan', '--pilot-updates', 1, '--resume', mid))
    fx[2].write_text(json.dumps(plan))
    runner.train(args(fx, y, '--pilot-updates', 3, '--resume', mid))
    boundary = cpu.latest(y)
    exhausted = torch.load(boundary, weights_only=True)
    assert exhausted['epoch'] == 1 and exhausted['tokens'] == 2 * 177
    result = runner.train(args(fx, y, '--pilot-updates', 5, '--resume', boundary))
    runner.train(args(fx, z, '--pilot-updates', 12))
    assert result['stage_complete'] and result['window_shift'] == 7
    assert result['tokens'] == 3 * 177 and result['updates'] == 12
    assert cpu.equal(torch.load(cpu.latest(y), weights_only=True),
                     torch.load(cpu.latest(z), weights_only=True))
