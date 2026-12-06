"""Run a frozen classical trainer with synchronous, verified Drive checkpoints.

Authenticate with Colab's official auth.authenticate_user() before invoking
this wrapper. It uses application-default credentials and never stores tokens.
The frozen model runner, its source hashes and its resume fingerprint remain
unchanged; this adapter only adds a cloud commit barrier at checkpoint saves.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from drive_checkpointing import DriveCheckpointStore, checkpoint_guard


def frozen_runner(path, expected_sha256):
    path = Path(path).resolve()
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError('frozen training runner SHA-256 mismatch')
    source_root = path.parent.parent
    expected_src = source_root / 'src'
    for name, loaded in list(sys.modules.items()):
        if name == 'src' or name.startswith('src.'):
            filename = getattr(loaded, '__file__', None)
            if filename is None or not Path(filename).resolve().is_relative_to(expected_src):
                raise ValueError('cached model modules do not belong to the frozen source: ' + name)
    # Do not inherit a different project from a notebook's sys.path ordering.
    sys.path.insert(0, str(source_root))
    spec = importlib.util.spec_from_file_location('frozen_classical_runner', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def train_with_store(runner, arguments, store, local_out, *, seed_checkpoint,
                     fingerprint, save_every=250):
    """Choose verified cloud recovery, then synchronously publish every save.

    Only the latest server-verified state is resumed. A one-time seed checkpoint
    is published before training when this run has no server-verified object.
    Model and optimizer RNG are restored by the frozen runner, as usual.
    """
    import torch
    if type(save_every) is not int or not 1 <= save_every <= 250:
        raise ValueError('save_every must be between 1 and 250 optimizer updates')
    forbidden = {'--out', '--checkpoint-every', '--resume'}
    arguments = list(map(str, arguments))
    if any(arg.startswith('--') and any(
            name.startswith(arg.split('=', 1)[0]) for name in forbidden)
            for arg in arguments):
        raise ValueError('out, checkpoint interval and resume are owned by the durable wrapper')
    local_out = Path(local_out).resolve()
    local_out.mkdir(parents=True, exist_ok=True)
    # Each launch has a separate local folder. Cloud discovery owns continuity;
    # stale output files and mutable local latest.json do not choose recovery.
    resume_dir = Path(tempfile.mkdtemp(prefix='restore-', dir=local_out))
    resume = resume_dir / 'checkpoint.pt'
    receipt = store.restore_latest(fingerprint, resume)
    if receipt is None:
        if seed_checkpoint is None:
            raise ValueError('no verified cloud checkpoint; provide an explicitly verified seed')
        state = torch.load(seed_checkpoint, map_location='cpu', weights_only=True)
        if state.get('fingerprint') != fingerprint:
            raise ValueError('seed checkpoint fingerprint mismatch')
        receipt = store.publish(seed_checkpoint, state)
        del state
        store.download(receipt, resume)
    checked = torch.load(resume, map_location='cpu', weights_only=True)
    if (checked.get('fingerprint') != fingerprint or
            checked.get('updates') != receipt['updates'] or
            checked.get('attempts') != receipt['attempts'] or
            checked.get('tokens') != receipt['tokens']):
        raise ValueError('restored checkpoint state differs from verified Drive receipt')
    del checked
    print('DRIVE_RESUME_VERIFIED', json.dumps(receipt), flush=True)
    argv = [str(runner.__file__), 'train', '--out', str(local_out),
            '--checkpoint-every', str(save_every), '--resume', str(resume),
            *map(str, arguments)]
    old_argv = sys.argv
    try:
        sys.argv = argv
        with checkpoint_guard(store, local_out):
            runner.main()
    finally:
        sys.argv = old_argv
    return store.last_receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runner', type=Path, required=True)
    parser.add_argument('--runner-sha256', required=True)
    parser.add_argument('--folder-id', required=True)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--journal-dir', type=Path, required=True)
    parser.add_argument('--local-out', type=Path, required=True)
    parser.add_argument('--seed-checkpoint', type=Path)
    parser.add_argument('--fingerprint', required=True)
    parser.add_argument('--save-every', type=int, default=250)
    parser.add_argument('training_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    training_args = args.training_args
    if training_args and training_args[0] == '--':
        training_args = training_args[1:]
    # Official Google client dependencies are optional outside this adapter.
    import google.auth
    import google_auth_httplib2
    import httplib2
    from googleapiclient.discovery import build
    credentials, _ = google.auth.default()
    http = google_auth_httplib2.AuthorizedHttp(credentials, http=httplib2.Http(timeout=120))
    service = build('drive', 'v3', http=http, cache_discovery=False)
    store = DriveCheckpointStore(service, args.folder_id, args.run_id, args.journal_dir)
    runner = frozen_runner(args.runner, args.runner_sha256)
    receipt = train_with_store(runner, training_args, store, args.local_out,
        seed_checkpoint=args.seed_checkpoint, fingerprint=args.fingerprint,
        save_every=args.save_every)
    print('DRIVE_LAST_VERIFIED', json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
