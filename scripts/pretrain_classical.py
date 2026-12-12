"""Bounded classical-Chinese experiment using train_a_model's SimpleTransformer.

Character codec and disk-mapped shuffled windows are experiment adapters. This
does not modify the repository's CLI/trainer. No corpus is downloaded here.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import sys
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()

def write_json(path, data):
    p = Path(path)
    temp = p.with_suffix(p.suffix + '.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temp, p)

def pack(corpus):
    import numpy as np
    corpus = Path(corpus)
    sealed = json.loads((corpus / 'manifest.json').read_text())
    if not sealed['snapshot'] == 'classical-training-snapshot-v1':
        raise ValueError('a sealed classical snapshot is required')
    for split in ('train', 'validation', 'test'):
        if not digest(corpus / f'{split}.jsonl') == sealed['files'][split]['sha256']:
            raise ValueError('snapshot modified')
    destination = corpus / 'packed'
    destination.mkdir(exist_ok=True)
    if (destination / 'manifest.json').exists():
        old = json.loads((destination / 'manifest.json').read_text())
        for split in ('train', 'validation', 'test'):
            if not digest(corpus / f'{split}.jsonl') == old['source_hashes'][split]:
                raise ValueError("validation failed: digest(corpus / f'{split}.jsonl') == old['source_hashes'][split]")
            if not digest(destination / f'{split}.bin') == old['bin_hashes'][split]:
                raise ValueError("validation failed: digest(destination / f'{split}.bin') == old['bin_hashes'][split]")
        if not digest(destination / 'tokenizer.json') == old['tokenizer_sha256']:
            raise ValueError("validation failed: digest(destination / 'tokenizer.json') == old['tokenizer_sha256']")
        return destination
    counts = Counter()
    with (corpus / 'train.jsonl').open(encoding='utf-8') as f:
        for line in f:
            counts.update(json.loads(line)['text'])
    chars = [c for c, n in sorted(counts.items(), key=lambda x: (-x[1], x[0])) if n >= 2][:29996]
    vocab = {c: i for i, c in enumerate(['<pad>', '<unk>', '<bos>', '<eos>', *chars])}
    write_json(destination / 'tokenizer.json', {'type': 'unicode_character', 'vocab': vocab, 'fit_split': 'train', 'normalization': 'NFC'})
    meta = {'vocab_size': len(vocab), 'codec': 'one Unicode character per token plus document EOS', 'dtype': 'uint16', 'snapshot_sha256': digest(corpus / 'manifest.json'), 'training_gate_ready': False, 'counts': {}, 'source_hashes': {}, 'bin_hashes': {}}
    for split in ('train', 'validation', 'test'):
        n_tokens = n_unknown = documents = 0
        with (corpus / f'{split}.jsonl').open(encoding='utf-8') as source, (destination / f'{split}.bin').open('wb') as target:
            for line in source:
                text = json.loads(line)['text']
                ids = np.fromiter((vocab.get(c, 1) for c in text), dtype=np.uint16, count=len(text))
                target.write(ids.tobytes())
                target.write(np.array([3], dtype=np.uint16).tobytes())
                n_tokens += len(ids) + 1
                n_unknown += int((ids == 1).sum())
                documents += 1
        meta['counts'][split] = {'tokens': n_tokens, 'unknown': n_unknown, 'unknown_fraction': n_unknown / max(1, n_tokens), 'documents': documents}
        meta['source_hashes'][split] = digest(corpus / f'{split}.jsonl')
        meta['bin_hashes'][split] = digest(destination / f'{split}.bin')
    meta['tokenizer_sha256'] = digest(destination / 'tokenizer.json')
    write_json(destination / 'manifest.json', meta)
    print('PACK_COMPLETE', json.dumps(meta, ensure_ascii=False), flush=True)
    return destination

def data_identity(meta):
    return hashlib.sha256(json.dumps({k: meta[k] for k in ('bin_hashes', 'tokenizer_sha256', 'source_hashes')}, sort_keys=True).encode()).hexdigest()

def native_precision(torch, device):
    if device.type != 'cuda':
        return torch.float32
    if torch.cuda.get_device_capability(device)[0] < 8:
        return torch.float16
    try:
        native = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        native = torch.cuda.is_bf16_supported()
    return torch.bfloat16 if native else torch.float16

DEFAULT_MAX_UPDATE_ATTEMPTS = 8


def optimizer_update(model, optimizer, scheduler, scaler, window, nvalid, loss_fn, *, cuda=False,
                     max_retries=DEFAULT_MAX_UPDATE_ATTEMPTS):
    """Retry an AMP-skipped update with the same tokens and dropout RNG.

    Only successful updates consume the data window or advance the scheduler.
    The bounded retry prevents repeated numerical failure from spinning forever.
    """
    import torch
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if cuda else []
    for attempt in range(1, max_retries + 1):
        optimizer.zero_grad(set_to_none=True)
        loss_total = 0.0
        for x, y in window:
            loss = loss_fn(x, y)
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite train loss')
            scaler.scale(loss / nvalid).backward()
            loss_total += loss.item()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=not scaler.is_enabled())
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= old_scale:
            scheduler.step()
            return (loss_total / nvalid, attempt)
        torch.set_rng_state(cpu_rng)
        if cuda:
            torch.cuda.set_rng_state_all(cuda_rng)
    raise FloatingPointError('AMP repeatedly skipped the same token window')

def train(args):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import subprocess
    from contextlib import nullcontext
    import numpy as np
    import torch
    import torch.nn.functional as F
    from src.model import SimpleTransformer
    from src.corpus.sampling import TokenWindowSampler
    if min(args.context, args.batch, args.accumulation, args.max_updates, args.eval_batches, args.checkpoint_every, args.eval_every) < 1 or args.seconds <= 0:
        raise ValueError('positive training budgets and dimensions required')
    if not math.isfinite(args.checkpoint_ratio) or not 0 <= args.checkpoint_ratio <= 1:
        raise ValueError('checkpoint ratio must be finite and between 0 and 1')
    if args.epochs != 1:
        raise ValueError('this full-pass runner supports exactly one epoch')
    if not args.full_corpus and args.max_updates > 300:
        raise ValueError('pilot is limited to 300 optimizer updates')
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available() else 'cpu' if args.device == 'auto' else args.device)
    if device.type == 'cuda' and (not torch.cuda.is_available()):
        raise ValueError('requested CUDA is unavailable')
    cuda = device.type == 'cuda'
    dtype = native_precision(torch, device)

    def autocast():
        return torch.autocast('cuda', dtype=dtype) if cuda else nullcontext()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    if cuda:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    root = Path(__file__).resolve().parent.parent
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    if args.revision and args.revision != revision:
        raise ValueError('model source revision mismatch')
    packed = Path(args.packed)
    meta = json.loads((packed / 'manifest.json').read_text())
    codec = json.loads((packed / 'tokenizer.json').read_text())
    vocab = codec['vocab']
    if not (sorted(vocab.values()) == list(range(len(vocab))) and len(vocab) < 65536):
        raise ValueError('validation failed: sorted(vocab.values()) == list(range(len(vocab))) and len(vocab) < 65536')
    if not [vocab[k] for k in ('<pad>', '<unk>', '<bos>', '<eos>')] == [0, 1, 2, 3]:
        raise ValueError("validation failed: [vocab[k] for k in ('<pad>', '<unk>', '<bos>', '<eos>')] == [0, 1, 2, 3]")
    for split in ('train', 'validation', 'test'):
        if not digest(packed / f'{split}.bin') == meta['bin_hashes'][split]:
            raise ValueError('corrupt ' + split)
    if not digest(packed / 'tokenizer.json') == meta['tokenizer_sha256']:
        raise ValueError('tokenizer mismatch')
    if args.full_corpus:
        approval = json.loads((packed / 'training_approval.json').read_text())
        if not approval['data_identity'] == data_identity(meta):
            raise ValueError('approval belongs to different data')
        if not all((approval['gates'].get(k) is True for k in ('corpus_audit', 'cpu_resume', 'gpu_resume', 'gpu_pilot'))):
            raise ValueError('full-pass gates are incomplete')
    train_data = np.memmap(packed / 'train.bin', dtype='<u2', mode='r')
    eval_data = np.memmap(packed / 'validation.bin', dtype='<u2', mode='r')
    if not (len(train_data) > args.context + 1 and len(eval_data) > args.context + 1):
        raise ValueError('validation failed: len(train_data) > args.context + 1 and len(eval_data) > args.context + 1')
    if not (int(train_data.max()) < len(vocab) and int(eval_data.max()) < len(vocab)):
        raise ValueError('validation failed: int(train_data.max()) < len(vocab) and int(eval_data.max()) < len(vocab)')
    if not meta['counts']['train']['unknown_fraction'] < 0.01:
        raise ValueError("validation failed: meta['counts']['train']['unknown_fraction'] < 0.01")
    sampler = TokenWindowSampler(len(train_data), args.context, args.batch, args.seed)
    planned = math.ceil(sampler.n_windows / (args.batch * args.accumulation))
    arch = dict(vocab_size=len(vocab), d_model=32 if args.tiny else 768, nhead=4 if args.tiny else 12, num_layers=1 if args.tiny else 12, dim_feedforward=64 if args.tiny else 3072, dropout=0.1, max_len=max(1024, args.context), use_weight_tying=True, mode='modern')
    config = dict(model=arch, context=args.context, batch=args.batch, accumulation=args.accumulation, learning_rate=args.lr, planned_updates=planned, warmup_updates=min(1000, max(1, int(planned * 0.02))), seed=args.seed, precision=str(dtype), source_revision=revision, torch_version=str(torch.__version__), device=device.type, data_identity=data_identity(meta), script_sha256=digest(__file__), sampler_sha256=digest(root / 'src/corpus/sampling.py'), gradient_checkpointing=args.checkpoint_ratio > 0, gradient_checkpointing_ratio=args.checkpoint_ratio)
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'config.json').exists():
        if not json.loads((out / 'config.json').read_text()) == config:
            raise ValueError('output directory belongs to another config')
    if not args.resume and list(out.glob('checkpoint*.pt')):
        raise ValueError('existing checkpoint requires explicit resume')
    model = SimpleTransformer(**arch).to(device)
    model.gradient_checkpointing = args.checkpoint_ratio > 0
    model.set_gradient_checkpointing_ratio(args.checkpoint_ratio)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, fused=cuda)
    warmup = config['warmup_updates']

    def lr_scale(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, (step - warmup) / max(1, planned - warmup))))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    scaler = torch.amp.GradScaler('cuda', enabled=cuda and dtype == torch.float16, init_scale=1024)
    updates = attempts = tokens = 0
    if args.resume:
        s = torch.load(args.resume, map_location='cpu', weights_only=True)
        if not s['fingerprint'] == fingerprint:
            raise ValueError('resume corpus/config/source/runtime mismatch')
        model.load_state_dict(s['model_state_dict'])
        optimizer.load_state_dict(s['optimizer_state_dict'])
        scheduler.load_state_dict(s['scheduler_state_dict'])
        scaler.load_state_dict(s['scaler_state_dict'])
        sampler.load_state_dict(s['sampler_state'])
        updates = s['updates']
        attempts = s['attempts']
        tokens = s['tokens']
        random.setstate(s['python_rng_state'])
        torch.set_rng_state(s['cpu_rng_state'])
        ns = s['numpy_rng_state']
        np.random.set_state((ns[0], np.array(ns[1], dtype=np.uint32), ns[2], ns[3], ns[4]))
        if cuda:
            torch.cuda.set_rng_state_all(s['cuda_rng_state'])
        del s
    write_json(out / 'config.json', config)

    def evaluate():
        model.eval()
        rng = np.random.default_rng(8675309)
        total = 0.0
        n = 0
        with torch.inference_mode(), autocast():
            for _ in range(args.eval_batches):
                starts = rng.integers(0, len(eval_data) - args.context - 1, size=args.batch)
                x = torch.from_numpy(np.stack([eval_data[i:i + args.context].astype(np.int64) for i in starts])).to(device)
                y = torch.from_numpy(np.stack([eval_data[i + 1:i + args.context + 1].astype(np.int64) for i in starts])).to(device)
                total += F.cross_entropy(model(x).float().flatten(0, 1), y.flatten(), reduction='sum').item()
                n += y.numel()
        if not math.isfinite(total):
            raise ValueError('validation failed: math.isfinite(total)')
        return {'nll': total / n, 'perplexity': math.exp(min(80, total / n)), 'tokens': n}
    inverse = {v: k for k, v in vocab.items()}

    def generate():
        model.eval()
        rows = []
        with torch.random.fork_rng(devices=[device.index or 0] if cuda else []), torch.inference_mode():
            torch.manual_seed(12345)
            for prompt in ('天地玄黃，', '學而時習之，', '春江潮水連海平，'):
                ids = [vocab.get(c, 1) for c in prompt]
                new = []
                for _ in range(args.generation_tokens):
                    with autocast():
                        logits = model(torch.tensor([ids[-args.context:]], device=device))[0, -1].float() / 0.8
                    logits[:3] = -torch.inf
                    values, indices = logits.topk(min(40, len(vocab) - 3))
                    token = int(indices[torch.multinomial(values.softmax(-1), 1)])
                    if token == 3:
                        break
                    ids.append(token)
                    new.append(inverse[token])
                rows.append({'prompt': prompt, 'continuation': ''.join(new)})
        return rows
    initial = evaluate()
    before = generate()
    write_json(out / ('resumed_baseline.json' if args.resume else 'baseline.json'), {'validation': initial, 'samples': before})
    log = (out / 'metrics.jsonl').open('a', buffering=1, encoding='utf-8')
    started = time.monotonic()
    start_tokens = tokens
    step_times = []

    def record(value):
        value.update(updates=updates, attempts=attempts, tokens=tokens, remaining_windows=sampler.remaining)
        log.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        write_json(out / 'status.json', value)
        print('METRIC', json.dumps(value, ensure_ascii=False), flush=True)

    def save():
        path = out / f'checkpoint_step_{updates:06d}_attempt_{attempts:06d}.pt'
        ns = np.random.get_state()
        state = dict(fingerprint=fingerprint, config=config, model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(), scheduler_state_dict=scheduler.state_dict(), scaler_state_dict=scaler.state_dict(), updates=updates, attempts=attempts, tokens=tokens, sampler_state=sampler.state_dict(), python_rng_state=random.getstate(), numpy_rng_state=(ns[0], ns[1].tolist(), ns[2], ns[3], ns[4]), cpu_rng_state=torch.get_rng_state(), cuda_rng_state=torch.cuda.get_rng_state_all() if cuda else [])
        tmp = path.with_suffix('.tmp')
        torch.save(state, tmp)
        os.replace(tmp, path)
        write_json(out / 'latest.json', {'checkpoint': path.name, 'updates': updates})
        return path
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    record({'state': 'running', 'elapsed_seconds': 0, 'validation': initial})
    last_eval = last_save = -1
    target_updates = planned if args.full_corpus else args.max_updates
    while sampler.remaining and updates < target_updates and (time.monotonic() - started < args.seconds):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        window = []
        nvalid = 0
        for _ in range(args.accumulation):
            try:
                x, y, valid = sampler.next_batch(train_data)
            except StopIteration:
                break
            window.append((x, y))
            nvalid += int(valid.sum())
        if not nvalid > 0:
            raise ValueError('validation failed: nvalid > 0')
        if cuda:
            torch.cuda.synchronize()
        t = time.monotonic()

        def loss_fn(x, y):
            x = torch.from_numpy(x).to(device)
            y = torch.from_numpy(y).to(device)
            with autocast():
                return F.cross_entropy(model(x).float().flatten(0, 1), y.flatten(), ignore_index=-100, reduction='sum')
        train_nll, retries = optimizer_update(model, optimizer, scheduler, scaler, window, nvalid, loss_fn, cuda=cuda)
        attempts += retries
        tokens += nvalid
        updates += 1
        if cuda:
            torch.cuda.synchronize()
        step_times.append(time.monotonic() - t)
        if attempts % 25 == 0:
            record({'state': 'running', 'elapsed_seconds': time.monotonic() - started, 'train_nll': train_nll, 'learning_rate': scheduler.get_last_lr()[0], 'tokens_per_second': (tokens - start_tokens) / (time.monotonic() - started), 'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else 0})
        if updates and updates % args.eval_every == 0 and (updates != last_eval):
            record({'state': 'running', 'elapsed_seconds': time.monotonic() - started, 'validation': evaluate()})
            last_eval = updates
        if updates and updates % args.checkpoint_every == 0 and (updates != last_save):
            save()
            last_save = updates
    checkpoint = save()
    final = evaluate()
    samples = generate()
    weights = out / 'inference_fp16.pt'
    inference = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in model.state_dict().items()}
    inference['output_layer.weight'] = inference['embedding.weight']
    torch.save({'model_config': arch, 'model_state_dict': inference, 'updates': updates, 'fingerprint': fingerprint, 'tokenizer_sha256': meta['tokenizer_sha256']}, weights)
    stop_reason = 'pass_complete' if sampler.remaining == 0 else 'update_budget' if updates >= target_updates else 'time_budget'
    result = dict(state='complete' if sampler.remaining == 0 else 'paused', stop_reason=stop_reason, budget_truncated=sampler.remaining != 0, elapsed_seconds=time.monotonic() - started, parameters=sum((p.numel() for p in model.parameters())), validation_before=initial, validation_after=final, samples_before=before, samples_after=samples, checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint), inference_weights_sha256=digest(weights), precision=str(dtype), peak_allocated_gib=torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else 0, peak_reserved_gib=torch.cuda.max_memory_reserved() / 2 ** 30 if cuda else 0, pass_complete=sampler.remaining == 0, total_targets=len(train_data) - 1, tokens_this_run=tokens - start_tokens, mean_optimizer_attempt_seconds=sum(step_times[2:]) / max(1, len(step_times[2:])), resume_from=args.resume)
    if result['pass_complete']:
        if not tokens == len(train_data) - 1:
            raise ValueError('full pass coverage mismatch')
    write_json(out / 'result.json', {**result, 'updates': updates, 'attempts': attempts, 'tokens': tokens})
    record(result)
    log.close()

def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('pack')
    q.add_argument('--corpus', required=True)
    q = sub.add_parser('train')
    q.add_argument('--packed', required=True)
    q.add_argument('--out', required=True)
    q.add_argument('--revision', default=None)
    q.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    q.add_argument('--epochs', type=int, default=1)
    q.add_argument('--full-corpus', action='store_true')
    q.add_argument('--generation-tokens', type=int, default=80)
    q.add_argument('--seconds', type=float, default=600)
    q.add_argument('--max-updates', type=int, default=300)
    q.add_argument('--context', type=int, default=256)
    q.add_argument('--batch', type=int, default=2)
    q.add_argument('--accumulation', type=int, default=4)
    q.add_argument('--seed', type=int, default=1729)
    q.add_argument('--lr', type=float, default=0.0003)
    q.add_argument('--eval-batches', type=int, default=32)
    q.add_argument('--eval-every', type=int, default=250)
    q.add_argument('--checkpoint-every', type=int, default=2000)
    q.add_argument('--resume')
    q.add_argument('--checkpoint-ratio', type=float, default=1.0)
    q.add_argument('--tiny', action='store_true')
    a = p.parse_args()
    if a.command == 'pack':
        pack(a.corpus)
    else:
        train(a)
if __name__ == '__main__':
    main()
