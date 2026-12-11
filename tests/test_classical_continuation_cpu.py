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


@pytest.mark.parametrize('field', ['determinism_policy', 'runtime_policy_sha256', 'test_source_hashes'])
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
