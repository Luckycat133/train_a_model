"""Explicit weights-only stage migration and exact within-stage continuation.

The historical one-pass v2 runner is untouched. A versioned plan identifies the
parent, admitted data and new schedule; execution/pilot limits do not change it.
Drive saves are synchronous commit barriers, never background best effort.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pretrain_classical import (DEFAULT_MAX_UPDATE_ATTEMPTS, data_identity, digest,
                                native_precision, optimizer_update, write_json)
from classical_runtime_policy import POLICY, configure_runtime_policy
from src.corpus.repetition import (  # noqa: E402
    DEFAULT_REPETITION_NGRAM,
    DEFAULT_REPETITION_WINDOW,
    DEFAULT_REPETITION_WEIGHT,
    repetition_options,
    repetition_loss,
    validate_repetition_config,
)


def resume_pin(receipt):
    """Bind the approved cloud identity, independently of where it will download."""
    if not isinstance(receipt, dict) or receipt.get('complete') is not True:
        raise ValueError('expected a complete Drive receipt')
    keys = ('file_id', 'folder_id', 'name', 'run_id', 'fingerprint', 'sha256', 'md5',
            'updates', 'attempts', 'tokens', 'bytes')
    if any(k not in receipt for k in keys):
        raise ValueError('incomplete Drive resume identity')
    identity = {k: receipt[k] for k in keys}
    if (not all(isinstance(identity[k], str) and identity[k] for k in keys[:7])
            or not all(type(identity[k]) is int and identity[k] >= 0 for k in keys[7:])
            or identity['bytes'] == 0 or identity['attempts'] < identity['updates']
            or not re.fullmatch('[a-f0-9]{64}', identity['sha256'])
            or not re.fullmatch('[a-f0-9]{32}', identity['md5'])):
        raise ValueError('invalid Drive resume identity')
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def check_resume_pin(pin, receipt):
    if pin is None:
        return
    if (not receipt or receipt.get('fresh_download_sha256_verified') is not True
            or pin != resume_pin(receipt)):
        raise ValueError('expected Drive checkpoint changed or was not restored; reconcile before updating')


def record_restore(out, receipt):
    """Persist only the receipt from an actual restore after local adoption."""
    payload = (json.dumps(receipt, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n').encode()
    name = 'restore-' + hashlib.sha256(payload).hexdigest() + '.json'
    path = out / name
    with tempfile.NamedTemporaryFile(dir=out, prefix='.restore-') as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
        try:
            os.link(f.name, path)
        except FileExistsError:
            if path.is_symlink() or not path.is_file() or path.read_bytes() != payload:
                raise ValueError('conflicting restore receipt') from None
    print('DRIVE_CHECKPOINT_RESTORED', payload.decode().rstrip('\n'), flush=True)
    return path


def reused_cloud_checkpoint(resume, receipt, out, *, fingerprint, updates, attempts, tokens):
    """Adopt exact downloaded bytes as the initial point without serializing.

    This is only for a complete Drive receipt whose download was independently
    SHA-256 checked. Link on the local filesystem and publish latest.json only
    after file/receipt/state checks; never overwrite a different local point.
    """
    if (receipt.get('complete') is not True or
            receipt.get('fresh_download_sha256_verified') is not True or
            receipt.get('fingerprint') != fingerprint or
            any(receipt.get(k) != v for k, v in
                [('updates', updates), ('attempts', attempts), ('tokens', tokens)]) or
            Path(receipt.get('downloaded_path', '')).resolve() != resume.resolve()):
        raise ValueError('restored cloud checkpoint receipt/path/state mismatch')
    if (type(receipt.get('bytes')) is not int or receipt['bytes'] < 1 or
            resume.stat().st_size != receipt['bytes'] or digest(resume) != receipt.get('sha256')):
        raise ValueError('restored cloud checkpoint file differs from verified SHA-256/size')
    path = out / f'checkpoint_step_{updates:06d}_attempt_{attempts:06d}.pt'
    if path.is_symlink():
        raise ValueError('refusing a symlink checkpoint destination')
    if path.exists():
        if not path.is_file() or digest(path) != receipt['sha256']:
            raise ValueError('existing local checkpoint differs from verified cloud point')
    else:
        os.link(resume, path)
    write_json(out / 'latest.json', {'checkpoint': path.name, 'updates': updates, 'sha256': receipt['sha256']})
    return path


def drive_chunk_mib(value):
    from drive_checkpointing import checked_chunk_bytes
    chunk_mib = int(value)
    checked_chunk_bytes(chunk_mib * 1024 * 1024)
    return chunk_mib


def cpu_resume_evidence_sources():
    """Source identities required alongside an actually executed CPU receipt."""
    return dict(script_sha256=digest(__file__), determinism_policy=POLICY,
        runtime_policy_sha256=digest(ROOT / 'scripts/classical_runtime_policy.py'),
        sampler_sha256=digest(ROOT / 'src/corpus/sampling.py'),
        test_source_hashes={name: digest(ROOT / name) for name in
            ('tests/test_classical_runtime_policy.py', 'tests/test_classical_continuation_cpu.py',
             'tests/test_classical_windows.py', 'tests/test_classical_window_capacity.py')})


def checked_evidence(packed, approval, gate, *, fingerprint=None, config=None):
    if approval.get('gates', {}).get(gate) is not True:
        raise ValueError('missing stage gate: ' + gate)
    item = approval.get('evidence', {}).get(gate, {})
    path = (packed / item.get('file', '')).resolve()
    if not path.is_relative_to(packed.resolve()) or not path.is_file():
        raise ValueError('gate evidence must be a file inside packed: ' + gate)
    if digest(path) != item.get('sha256'):
        raise ValueError('gate evidence SHA-256 mismatch: ' + gate)
    report = json.loads(path.read_text())
    if report.get('passed') is not True:
        raise ValueError('gate evidence did not pass: ' + gate)
    if gate == 'corpus_audit' and report.get('data_identity') != approval['data_identity']:
        raise ValueError('corpus audit evidence belongs to different data')
    if gate == 'cpu_resume':
        sources = cpu_resume_evidence_sources()
        if (any(report.get(k) != sources[k] for k in
                ('script_sha256', 'determinism_policy', 'runtime_policy_sha256', 'sampler_sha256')) or
                not isinstance(report.get('test_source_hashes'), dict) or
                any(report['test_source_hashes'].get(name) != value for name, value in sources['test_source_hashes'].items()) or
                report.get('exit_code') != 0
                or not isinstance(report.get('command'), str) or not report['command'].strip()):
            raise ValueError('CPU resume evidence must bind current source, strict runtime policy, tests and executed command')
    if gate in ('gpu_resume', 'gpu_pilot'):
        checkpoint = report.get('cloud_checkpoint', {})
        if (report.get('fingerprint') != fingerprint or report.get('data_identity') != config['data_identity']
                or report.get('device') != 'cuda' or report.get('torch_version') != config['torch_version']
                or report.get('finite_loss') is not True or type(report.get('updates')) is not int
                or report['updates'] < 1 or checkpoint.get('complete') is not True
                or checkpoint.get('fingerprint') != fingerprint or checkpoint.get('updates') != report['updates']
                or not isinstance(checkpoint.get('file_id'), str) or not checkpoint['file_id']
                or type(checkpoint.get('bytes')) is not int or checkpoint['bytes'] < 1
                or not re.fullmatch('[0-9a-f]{64}', str(checkpoint.get('sha256', '')))
                or report.get('fresh_download_sha256_verified') is not True):
            raise ValueError('GPU evidence must bind this stage/runtime and complete cloud readback: ' + gate)
        if gate == 'gpu_resume':
            restored, advanced = report.get('restored_updates'), report.get('actual_optimizer_updates_after_restore')
            if (report.get('full_state_restored') is not True or type(restored) is not int or restored < 0
                    or type(advanced) is not int or advanced < 1 or restored + advanced != report['updates']):
                raise ValueError('GPU resume evidence must prove actual optimizer progress after full-state restore')
    return item['sha256']


def document_mask(ids):
    """EOS is the first input for the next document, not its last target.

    The preceding token still predicts EOS. Model attention intersects this
    same-document mask with its causal mask. LF and unknowns stay in context.
    """
    segment = (ids == 3).cumsum(dim=1)
    return segment[:, :, None] == segment[:, None, :]


def stage_logits(model, ids, isolate):
    if isolate:
        return model(ids, attention_mask=document_mask(ids))
    return model(ids)


def prepare(args):
    runtime_policy = configure_runtime_policy(args.device)
    import numpy as np
    import torch
    for name, module in list(sys.modules.items()):
        if name == 'src' or name.startswith('src.'):
            filename = getattr(module, '__file__', None)
            if filename is None or not Path(filename).resolve().is_relative_to(ROOT / 'src'):
                raise ValueError('cached model modules belong to another source tree: ' + name)
    from src.corpus.sampling import TokenWindowSampler
    if min(args.eval_batches, args.eval_every, args.generation_tokens) < 1:
        raise ValueError('positive evaluation intervals and generation length required')
    packed = Path(args.packed)
    plan = json.loads(Path(args.plan).read_text())
    required = {'format', 'run_id', 'parent', 'data_identity', 'epochs', 'context',
                'batch', 'accumulation', 'seed', 'learning_rate', 'warmup_updates',
                'checkpoint_ratio', 'diagnosis', 'admission_report_sha256'}
    if not required <= plan.keys() or plan['format'] != 'classical-continuation-plan-v1':
        raise ValueError('invalid continuation plan')
    for k in ('epochs', 'context', 'batch', 'accumulation', 'warmup_updates'):
        if type(plan[k]) is not int or plan[k] < 1:
            raise ValueError('positive integer plan field required: ' + k)
    if (type(plan['seed']) is not int or not isinstance(plan['run_id'], str) or not plan['run_id']
            or not isinstance(plan['diagnosis'], str) or not plan['diagnosis'].strip()):
        raise ValueError('run identity, seed and diagnosis are required')
    if (not math.isfinite(plan['learning_rate']) or plan['learning_rate'] <= 0
            or not math.isfinite(plan['checkpoint_ratio']) or not 0 <= plan['checkpoint_ratio'] <= 1):
        raise ValueError('invalid learning rate or checkpoint ratio')
    if not math.isfinite(plan.get('max_validation_nll_increase', .35)) or plan.get('max_validation_nll_increase', .35) <= 0:
        raise ValueError('validation guard increase must be finite and positive')
    if not 1 <= args.save_every <= 250 or not 0 < args.save_seconds <= 300:
        raise ValueError('save interval must be <=250 updates and <=300 seconds')
    if args.pilot_updates is not None and not 1 <= args.pilot_updates <= 300:
        raise ValueError('pilot_updates must be between 1 and 300')
    if not args.full_stage and args.pilot_updates is None:
        raise ValueError('choose an explicit pilot limit or --full-stage')
    meta = json.loads((packed / 'manifest.json').read_text())
    codec = json.loads((packed / 'tokenizer.json').read_text())
    vocab = codec['vocab']
    if (sorted(vocab.values()) != list(range(len(vocab))) or len(vocab) >= 65536
            or [vocab.get(k) for k in ('<pad>', '<unk>', '<bos>', '<eos>')] != [0, 1, 2, 3]):
        raise ValueError('invalid frozen character vocabulary')
    for split in ('train', 'validation', 'test'):
        if digest(packed / (split + '.bin')) != meta['bin_hashes'][split]:
            raise ValueError('corrupt packed split: ' + split)
    if digest(packed / 'tokenizer.json') != meta['tokenizer_sha256']:
        raise ValueError('tokenizer hash mismatch')
    parent = plan['parent']
    isolate = plan.get('isolate_documents', False)
    if type(isolate) is not bool:
        raise ValueError('isolate_documents must be a boolean')
    if isolate and parent['model'].get('mode') != 'modern':
        raise ValueError('document isolation requires explicit modern attention')
    if plan['context'] > parent['model']['max_len']:
        raise ValueError('stage context exceeds parent model maximum length')
    if (meta['tokenizer_sha256'] != parent['tokenizer_sha256']
            or parent['model']['vocab_size'] != len(vocab)):
        raise ValueError('stage must retain the parent vocabulary and model shape')
    if data_identity(meta) != plan['data_identity']:
        raise ValueError('stage plan data identity mismatch')
    approval = json.loads((packed / 'training_approval.json').read_text())
    if approval.get('data_identity') != plan['data_identity']:
        raise ValueError('approval belongs to different data')
    if checked_evidence(packed, approval, 'corpus_audit') != plan['admission_report_sha256']:
        raise ValueError('plan admission report mismatch')
    data = {}
    for split in ('train', 'validation', 'test'):
        data[split] = np.memmap(packed / (split + '.bin'), dtype='<u2', mode='r')
        if len(data[split]) <= plan['context'] + 1 or int(data[split].max()) >= len(vocab):
            raise ValueError('invalid packed token range/length: ' + split)
    if meta['counts']['train']['unknown_fraction'] >= .01:
        raise ValueError('training OOV exceeds one percent')
    device = torch.device(runtime_policy['device'])
    dtype = native_precision(torch, device)
    sampler = TokenWindowSampler.for_epoch(len(data['train']), plan, 0)
    per_epoch = math.ceil(sampler.n_windows / (plan['batch'] * plan['accumulation']))
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    if args.revision and revision != args.revision:
        raise ValueError('source revision mismatch')
    config = dict(format='classical-continuation-state-v1', plan=plan,
                  migration='model_weights_only; optimizer/scheduler/scaler/data_cursor/RNG reset',
                  model=parent['model'], planned_updates=per_epoch * plan['epochs'],
                  updates_per_epoch=per_epoch, source_revision=revision,
                  max_validation_nll_increase=plan.get('max_validation_nll_increase', .35),
                  evaluation=dict(batches=args.eval_batches, every_updates=args.eval_every,
                                  generation_tokens=args.generation_tokens, seed=8675309),
                  source_hashes={str(p.relative_to(ROOT)): digest(p) for p in
                      [ROOT / 'scripts/continue_classical.py', ROOT / 'scripts/pretrain_classical.py',
                       ROOT / 'scripts/drive_checkpointing.py', ROOT / 'scripts/classical_runtime_policy.py',
                       *sorted((ROOT / 'src').rglob('*.py'))]},
                  runtime_policy=runtime_policy,
                  torch_version=str(torch.__version__), device=device.type, precision=str(dtype),
                  data_identity=plan['data_identity'], tokenizer_sha256=meta['tokenizer_sha256'])
    rep_weight, rep_ngram, rep_window = validate_repetition_config(
        plan.get('repetition_weight', DEFAULT_REPETITION_WEIGHT),
        plan.get('repetition_ngram', DEFAULT_REPETITION_NGRAM),
        plan.get('repetition_window', DEFAULT_REPETITION_WINDOW),
    )
    scope = plan.get('repetition_scope', 'all')
    options = repetition_options(vocab, scope=scope, weight=rep_weight, ngram=rep_ngram)
    if options['han_ids'] is not None:
        if rep_ngram > plan['context']:
            raise ValueError(f'{scope} requires repetition_ngram <= context')
        config['repetition_scope'] = scope
    if isolate:
        config['attention_policy'] = 'causal-eos-start-v1'
    if rep_weight > 0:
        config['repetition_weight'] = rep_weight
        config['repetition_ngram'] = rep_ngram
        config['repetition_window'] = rep_window
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if args.full_stage:
        for gate in ('cpu_resume', 'gpu_resume', 'gpu_pilot'):
            checked_evidence(packed, approval, gate, fingerprint=fingerprint, config=config)
    return plan, config, fingerprint, vocab, data, device, dtype


def train(args, *, store=None):
    plan, config, fingerprint, vocab, data, device, dtype = prepare(args)
    import numpy as np
    import torch
    import torch.nn.functional as F
    from src.model import SimpleTransformer
    from src.corpus.sampling import TokenWindowSampler
    from drive_checkpointing import checkpoint_guard
    if store is not None and store.run_id != plan['run_id']:
        raise ValueError('Drive store run identity mismatch')
    expected_resume = getattr(args, 'expected_cloud_point', None)
    if expected_resume is not None and (store is None or not re.fullmatch('[a-f0-9]{64}', expected_resume)):
        raise ValueError('--expected-cloud-point requires a Drive store and a lowercase SHA-256 pin')
    isolate = plan.get('isolate_documents', False)
    rep_options = repetition_options(
        vocab, scope=config.get('repetition_scope', 'all'),
        weight=config.get('repetition_weight', DEFAULT_REPETITION_WEIGHT),
        ngram=config.get('repetition_ngram', DEFAULT_REPETITION_NGRAM),
    )
    cuda = device.type == 'cuda'
    torch.set_num_threads(2)
    torch.manual_seed(plan['seed']); random.seed(plan['seed']); np.random.seed(plan['seed'])
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if (out / 'config.json').exists() and json.loads((out / 'config.json').read_text()) != config:
        raise ValueError('output directory belongs to a different stage/config')
    resume = Path(args.resume) if args.resume else None
    receipt = None
    if store is not None:
        if resume is not None:
            raise ValueError('Drive discovery owns resume; do not supply --resume')
        restore = Path(tempfile.mkdtemp(prefix='restore-', dir=out)) / 'checkpoint.pt'
        receipt = store.restore_latest(fingerprint, restore)
        if receipt is not None:
            resume = restore
    check_resume_pin(expected_resume, receipt)
    if resume is None and list(out.glob('checkpoint*.pt')):
        raise ValueError('existing local checkpoint requires explicit resume')
    # Network retry jitter during cloud discovery cannot change stage-zero RNG.
    torch.manual_seed(plan['seed']); random.seed(plan['seed']); np.random.seed(plan['seed'])
    model = SimpleTransformer(**config['model']).to(device)
    if not cuda and sum(p.numel() for p in model.parameters()) > 1_000_000:
        raise ValueError('large-model CPU training is prohibited; use an available GPU')
    model.gradient_checkpointing = plan['checkpoint_ratio'] > 0
    model.set_gradient_checkpointing_ratio(plan['checkpoint_ratio'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=plan['learning_rate'], weight_decay=.1, fused=cuda)
    warmup = min(plan['warmup_updates'], config['planned_updates'])
    def lr_scale(step):
        if step < warmup:
            return (step + 1) / warmup
        phase = min(1, (step - warmup) / max(1, config['planned_updates'] - warmup))
        return .1 + .9 * .5 * (1 + math.cos(math.pi * phase))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    scaler = torch.amp.GradScaler('cuda', enabled=cuda and dtype == torch.float16, init_scale=1024)
    epoch = updates = attempts = tokens = 0
    initial_validation = None
    sampler = TokenWindowSampler.for_epoch(len(data['train']), plan, epoch)
    if resume is not None:
        state = torch.load(resume, map_location='cpu', weights_only=True)
        if state.get('fingerprint') != fingerprint or state.get('config') != config:
            raise ValueError('resume stage/data/source/runtime mismatch')
        if receipt is not None and any(state[k] != receipt[k] for k in ('updates', 'attempts', 'tokens')):
            raise ValueError('Drive receipt counters differ from restored state')
        epoch, updates, attempts, tokens = (state[k] for k in ('epoch', 'updates', 'attempts', 'tokens'))
        initial_validation = state['initial_validation']
        if not 0 <= epoch < plan['epochs'] or not 0 <= updates <= config['planned_updates']:
            raise ValueError('invalid restored stage progress')
        if attempts > updates * DEFAULT_MAX_UPDATE_ATTEMPTS:
            raise ValueError('restored optimizer attempts exceed retry budget')
        sampler = TokenWindowSampler.for_epoch(len(data['train']), plan, epoch)
        sampler.restore_progress(state['sampler_state'], epoch=epoch, updates=updates,
                                 attempts=attempts, tokens=tokens, accumulation=plan['accumulation'])
        model.load_state_dict(state['model_state_dict'], strict=True)
        optimizer.load_state_dict(state['optimizer_state_dict'])
        scheduler.load_state_dict(state['scheduler_state_dict']); scaler.load_state_dict(state['scaler_state_dict'])
        random.setstate(state['python_rng_state']); torch.set_rng_state(state['cpu_rng_state'])
        ns = state['numpy_rng_state']; np.random.set_state((ns[0], np.array(ns[1], dtype=np.uint32), *ns[2:]))
        if cuda:
            torch.cuda.set_rng_state_all(state['cuda_rng_state'])
        del state
    else:
        if args.parent_checkpoint is None or digest(args.parent_checkpoint) != plan['parent']['sha256']:
            raise ValueError('explicit parent checkpoint SHA-256 mismatch')
        parent = torch.load(args.parent_checkpoint, map_location='cpu', weights_only=True)
        if (parent.get('fingerprint') != plan['parent']['fingerprint']
                or parent['config']['model'] != config['model']):
            raise ValueError('parent fingerprint/model mismatch')
        model.load_state_dict(parent['model_state_dict'], strict=True)
        if any(not torch.isfinite(v).all().item() for v in model.state_dict().values() if v.is_floating_point()):
            raise ValueError('nonfinite parent model weights')
        del parent
    reuse_restored_point = (receipt is not None and
        receipt.get('fresh_download_sha256_verified') is True and initial_validation is not None)
    if expected_resume is not None and not reuse_restored_point:
        raise ValueError('pinned Drive checkpoint has no reusable validation baseline')
    write_json(out / 'config.json', config)
    stopped = []
    def request_stop(signum, _frame):
        stopped.append(signum)
    old_handlers = {s: signal.signal(s, request_stop) for s in (signal.SIGTERM, signal.SIGINT)}
    started = time.monotonic(); start_updates = updates; start_tokens = tokens
    last_save_time = started; last_saved_updates = updates
    step_times = []
    log = (out / 'metrics.jsonl').open('a', encoding='utf-8', buffering=1)
    def record(value):
        if 'epoch_window_shifts' in plan:
            value['window_shift'] = sampler.window_shift
            if sampler.allow_extra_window:
                value['windows_this_epoch'] = sampler.n_windows
        value.update(updates=updates, attempts=attempts, tokens=tokens, epoch=epoch,
                     remaining_windows=sampler.remaining, fingerprint=fingerprint,
                     elapsed_seconds=time.monotonic() - started)
        log.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        write_json(out / 'status.json', value)
        print('METRIC', json.dumps(value, ensure_ascii=False), flush=True)
    def save():
        nonlocal last_save_time, last_saved_updates
        path = out / f'checkpoint_step_{updates:06d}_attempt_{attempts:06d}.pt'
        ns = np.random.get_state()
        state = dict(fingerprint=fingerprint, config=config, model_state_dict=model.state_dict(),
                     optimizer_state_dict=optimizer.state_dict(), scheduler_state_dict=scheduler.state_dict(),
                     scaler_state_dict=scaler.state_dict(), updates=updates, attempts=attempts, tokens=tokens,
                     epoch=epoch, initial_validation=initial_validation,
                     sampler_state=sampler.state_dict(), python_rng_state=random.getstate(),
                     numpy_rng_state=(ns[0], ns[1].tolist(), *ns[2:]), cpu_rng_state=torch.get_rng_state(),
                     cuda_rng_state=torch.cuda.get_rng_state_all() if cuda else [])
        temporary = path.with_suffix('.tmp'); torch.save(state, temporary)
        with temporary.open('rb') as f:
            os.fsync(f.fileno())
        os.replace(temporary, path)
        write_json(out / 'latest.json', {'checkpoint': path.name, 'updates': updates, 'sha256': digest(path)})
        last_save_time = time.monotonic(); last_saved_updates = updates
        return path
    def autocast():
        return torch.autocast('cuda', dtype=dtype) if cuda else nullcontext()
    def evaluate():
        model.eval(); rng = np.random.default_rng(8675309); total = count = 0
        with torch.inference_mode(), autocast():
            for _ in range(args.eval_batches):
                starts = rng.integers(0, len(data['validation']) - plan['context'], size=plan['batch'])
                x = torch.from_numpy(np.stack([data['validation'][i:i + plan['context']].astype(np.int64) for i in starts])).to(device)
                y = torch.from_numpy(np.stack([data['validation'][i + 1:i + plan['context'] + 1].astype(np.int64) for i in starts])).to(device)
                total += F.cross_entropy(stage_logits(model, x, isolate).float().flatten(0, 1), y.flatten(), reduction='sum').item()
                count += y.numel()
        if not math.isfinite(total):
            raise FloatingPointError('nonfinite validation loss')
        return dict(nll=total / count, perplexity=math.exp(min(80, total / count)), tokens=count)
    def generate():
        model.eval(); rows = []; inverse = {v: k for k, v in vocab.items()}
        with torch.random.fork_rng(devices=[device.index or 0] if cuda else []), torch.inference_mode():
            for i, prompt in enumerate(('天地玄黃，', '學而時習之，', '昔者莊周夢為胡蝶，', '山川異域，', '春江潮水連海平，')):
                torch.manual_seed(12345 + i); ids = [vocab.get(c, 1) for c in prompt]; new = []
                for _ in range(args.generation_tokens):
                    with autocast():
                        logits = model(torch.tensor([ids[-plan['context']:]], device=device))[0, -1].float() / .8
                    logits[:3] = -torch.inf
                    values, indices = logits.topk(min(40, len(vocab) - 3))
                    token = int(indices[torch.multinomial(values.softmax(-1), 1)])
                    if token == 3:
                        break
                    ids.append(token); new.append(inverse[token])
                rows.append(dict(prompt=prompt, continuation=''.join(new),
                                 generated_tokens=len(new), ended_eos=token == 3))
        return rows
    try:
        with checkpoint_guard(store, out) if store is not None else nullcontext():
            # Persist explicit migration before consuming any newly admitted token.
            baseline = evaluate()
            if initial_validation is None:
                initial_validation = baseline
            if reuse_restored_point:
                checkpoint = reused_cloud_checkpoint(resume, receipt, out,
                    fingerprint=fingerprint, updates=updates, attempts=attempts, tokens=tokens)
                record_restore(out, receipt)
                last_save_time = time.monotonic()
            else:
                checkpoint = save()
            write_json(out / 'resumed_baseline.json', {'validation': baseline, 'samples': generate(), 'resume_from': str(resume) if resume else None})
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            record({'state': 'running', 'validation': baseline, 'migration': resume is None})
            quality_guard = baseline['nll'] > initial_validation['nll'] + config['max_validation_nll_increase']
            while updates < config['planned_updates'] and not stopped and not quality_guard:
                if args.pilot_updates is not None and updates - start_updates >= args.pilot_updates:
                    break
                if updates != last_saved_updates and time.monotonic() - last_save_time >= args.save_seconds:
                    checkpoint = save()
                if stopped:
                    break
                if not sampler.remaining:
                    # A completed epoch checkpoint retains the exhausted sampler.
                    # The next one is rebuilt from its own deterministic epoch seed.
                    epoch += 1
                    sampler = TokenWindowSampler.for_epoch(len(data['train']), plan, epoch)
                model.train(); window = []; nvalid = 0
                for _ in range(plan['accumulation']):
                    try:
                        x, y, valid = sampler.next_batch(data['train'])
                    except StopIteration:
                        break
                    window.append((x, y)); nvalid += int(valid.sum())
                if nvalid <= 0:
                    raise ValueError('empty optimizer window')
                if cuda:
                    torch.cuda.synchronize()
                step_start = time.monotonic()
                rep_weight = float(config.get('repetition_weight', DEFAULT_REPETITION_WEIGHT))
                rep_ngram = int(config.get('repetition_ngram', DEFAULT_REPETITION_NGRAM))
                rep_window = int(config.get('repetition_window', DEFAULT_REPETITION_WINDOW))
                log_components = rep_weight > 0 and (updates + 1) % 25 == 0
                loss_parts = []

                def loss_fn(x, y):  # noqa: B023
                    x_cpu, y_cpu = torch.from_numpy(x), torch.from_numpy(y)
                    x_t = x_cpu.to(device)
                    y_t = y_cpu.to(device)
                    with autocast():
                        logits = stage_logits(model, x_t, isolate).float()
                    loss = F.cross_entropy(logits.flatten(0, 1), y_t.flatten(),
                                           ignore_index=-100, reduction='sum')
                    if rep_weight > 0:  # noqa: B023
                        penalty = rep_weight * repetition_loss(  # noqa: B023
                            logits, x_cpu, y_cpu, ngram=rep_ngram, window=rep_window, **rep_options)  # noqa: B023
                        if log_components:  # noqa: B023
                            loss_parts.append((loss.detach(), penalty.detach()))  # noqa: B023
                        loss = loss + penalty
                    return loss
                loss, retries = optimizer_update(model, optimizer, scheduler, scaler, window, nvalid, loss_fn, cuda=cuda)
                updates += 1; attempts += retries; tokens += nvalid
                if cuda:
                    torch.cuda.synchronize()
                step_times.append(time.monotonic() - step_start)
                if (updates - last_saved_updates >= args.save_every
                        or time.monotonic() - last_save_time >= args.save_seconds
                        or not sampler.remaining):
                    checkpoint = save()
                if updates % 25 == 0:
                    objective = {'train_nll': loss}
                    if log_components:
                        # AMP may retry the same window. Count the last successful pass only.
                        ce, penalties = zip(*loss_parts[-len(window):])
                        nll = sum(v.item() for v in ce) / nvalid
                        objective = dict(train_nll=nll, train_objective=loss,
                                         weighted_repetition_per_target=sum(v.item() for v in penalties) / nvalid)
                    record(dict(state='running', **objective, learning_rate=scheduler.get_last_lr()[0],
                                tokens_per_second=(tokens - start_tokens) / (time.monotonic() - started),
                                peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30 if cuda else 0))
                if updates % args.eval_every == 0:
                    validation = evaluate()
                    record(dict(state='running', validation=validation, samples=generate()))
                    if validation['nll'] > initial_validation['nll'] + config['max_validation_nll_increase']:
                        quality_guard = True
                        break
            if last_saved_updates != updates:
                checkpoint = save()
            final = evaluate()
            quality_guard = quality_guard or final['nll'] > initial_validation['nll'] + config['max_validation_nll_increase']
            complete = updates == config['planned_updates']
            if complete and tokens != plan['epochs'] * (len(data['train']) - 1):
                raise ValueError('multi-epoch target coverage mismatch')
            inference = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save(dict(model_config=config['model'], model_state_dict=inference, updates=updates,
                            fingerprint=fingerprint, tokenizer_sha256=config['tokenizer_sha256']), out / 'inference_fp16.pt')
            result = dict(state='stage_complete' if complete else 'paused', stage_complete=complete,
                          stop_reason='quality_guard' if quality_guard else 'stage_complete' if complete else 'signal' if stopped else 'pilot_boundary',
                          quality_guard_triggered=quality_guard,
                          signals=stopped, checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint),
                          validation_before=baseline, validation_after=final,
                          initial_validation=initial_validation, samples_after=generate(),
                          sampling=dict(temperature=.8, top_k=40, max_new_tokens=args.generation_tokens,
                                        seed='12345 + prompt index', bos=False),
                          tokens_this_run=tokens - start_tokens, updates_this_run=updates - start_updates,
                          total_targets=plan['epochs'] * (len(data['train']) - 1),
                          parameters=sum(p.numel() for p in model.parameters()),
                          peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30 if cuda else 0,
                          peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30 if cuda else 0,
                          mean_optimizer_attempt_seconds=sum(step_times) / max(1, len(step_times)),
                          parent=plan['parent'], resume_from=str(resume) if resume else None,
                          last_cloud_receipt=store.last_receipt if store is not None else None)
            record(result); write_json(out / 'result.json', result)
            return result
    except BaseException as exc:
        # Never try another optimizer update after an upload/numerical failure.
        record(dict(state='failed', error_type=type(exc).__name__, error=str(exc),
                    last_cloud_receipt=store.last_receipt if store is not None else None))
        raise
    finally:
        log.close()
        for signum, handler in old_handlers.items():
            signal.signal(signum, handler)


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--plan', required=True, type=Path)
    p.add_argument('--packed', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--parent-checkpoint', type=Path)
    p.add_argument('--resume', type=Path)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    p.add_argument('--revision')
    p.add_argument('--pilot-updates', type=int)
    p.add_argument('--full-stage', action='store_true')
    p.add_argument('--save-every', type=int, default=250)
    p.add_argument('--save-seconds', type=float, default=300)
    p.add_argument('--eval-batches', type=int, default=8)
    p.add_argument('--eval-every', type=int, default=500)
    p.add_argument('--generation-tokens', type=int, default=120)
    p.add_argument('--folder-id')
    p.add_argument('--expected-cloud-point', help='Require the pinned Drive receipt identity before any update')
    p.add_argument('--journal-dir', type=Path)
    p.add_argument('--drive-chunk-mib', type=drive_chunk_mib, default=64,
                   help='Drive transfer chunk size in whole MiB, 1..64 (default: 64); hashing stays at 8 MiB')
    return p


def main():
    args = parser().parse_args()
    if args.eval_batches < 1 or args.eval_every < 1:
        raise ValueError('positive evaluation intervals required')
    store = None
    if args.folder_id:
        import google.auth
        from drive_checkpointing import DriveCheckpointStore, build_drive_service
        if not args.journal_dir:
            raise ValueError('--journal-dir is required with Drive')
        credentials, _ = google.auth.default()
        plan = json.loads(args.plan.read_text())
        store = DriveCheckpointStore(build_drive_service(credentials), args.folder_id, plan['run_id'], args.journal_dir,
                                     chunk_bytes=args.drive_chunk_mib * 1024 * 1024)
    train(args, store=store)


if __name__ == '__main__':
    main()
