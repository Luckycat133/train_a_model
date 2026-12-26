"""Real CPU checkpoints over a fake Drive API transport, not a live Drive test."""
import copy
import hashlib
import importlib.util
from pathlib import Path
import random
import re
import sys
import types

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.corpus.sampling import TokenWindowSampler
from src.model import SimpleTransformer

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('drive_checkpointing_test', ROOT / 'scripts/drive_checkpointing.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
DriveCheckpointStore = module.DriveCheckpointStore
checkpoint_guard = module.checkpoint_guard
FP = hashlib.sha256(b'test-frozen-configuration').hexdigest()


class Missing(Exception):
    resp = type('Response', (), {'status': 404})()


class Execute:
    def __init__(self, fn):
        self.fn = fn
    def execute(self, num_retries=0):
        return self.fn()


class FakeDrive:
    """API protocol double. Stores real torch.save bytes, with fault injection."""
    def __init__(self):
        self.objects = {}
        self.generated = 0
        self.create_ids = []
        self.fault = None
        self.download_tamper = set()
        self.jitter = False
        self.commit_response_lost = False
    def files(self):
        return self
    def generateIds(self, **kwargs):
        def generate():
            self.generated += 1
            return {'ids': ['file-' + str(self.generated)]}
        return Execute(generate)
    def get(self, fileId, **kwargs):
        def get():
            if fileId not in self.objects:
                raise Missing(fileId)
            return copy.deepcopy(self.objects[fileId]['meta'])
        return Execute(get)
    def _upload(self, file_id, media, body=None):
        drive = self
        class Upload:
            def next_chunk(self, num_retries=0):
                if drive.jitter:
                    random.random(); np.random.random(); torch.rand(1)
                fault = drive.fault
                drive.fault = None
                if fault == 'disconnect':
                    raise ConnectionError('upload disconnected before commit')
                data = Path(media).read_bytes()
                meta = copy.deepcopy(body or drive.objects[file_id]['meta'])
                meta.update(id=file_id, size=str(len(data)), md5Checksum=hashlib.md5(data).hexdigest())
                if fault in ('wrong_md5', 'response_lost_wrong_md5'):
                    meta['md5Checksum'] = '0' * 32
                if fault == 'response_lost_wrong_props':
                    meta['appProperties']['sha256'] = 'a' * 64
                drive.objects[file_id] = dict(data=data, meta=meta)
                if fault in ('response_lost', 'response_lost_wrong_md5', 'response_lost_wrong_props'):
                    raise TimeoutError('accepted bytes but response lost')
                return None, copy.deepcopy(meta)
        return Upload()
    def create(self, body, media_body, **kwargs):
        self.create_ids.append(body['id'])
        return self._upload(body['id'], media_body, body)
    def update(self, fileId, body=None, media_body=None, **kwargs):
        if media_body is not None:
            return self._upload(fileId, media_body)
        def update():
            self.objects[fileId]['meta'].update(copy.deepcopy(body))
            if self.commit_response_lost:
                self.commit_response_lost = False
                raise TimeoutError('commit applied but response lost')
            return copy.deepcopy(self.objects[fileId]['meta'])
        return Execute(update)
    def list(self, q, **kwargs):
        run_id = re.search(r"key='run_id' and value='([^']+)'", q).group(1)
        return Execute(lambda: {'files': [copy.deepcopy(item['meta']) for item in self.objects.values()
            if item['meta'].get('appProperties', {}).get('run_id') == run_id
            and item['meta'].get('appProperties', {}).get('complete') == 'true']})
    def get_media(self, fileId):
        return fileId
    def downloader(self, output, request):
        drive = self
        class Download:
            def next_chunk(self, num_retries=0):
                data = drive.objects[request]['data']
                if request in drive.download_tamper:
                    data = data[:-1] + bytes([data[-1] ^ 1])
                output.write(data)
                return None, True
        return Download()


def store(tmp_path):
    fake = FakeDrive()
    value = DriveCheckpointStore(fake, 'folder', 'run', tmp_path / 'journal',
        media_factory=lambda path: path, downloader_factory=fake.downloader)
    return value, fake


def test_default_network_chunk_is_64mib_but_hash_reads_stay_small(tmp_path, monkeypatch):
    class _FakeMediaFileUpload:
        def __init__(self, filename, mimetype=None, chunksize=0, resumable=False):
            self._filename = filename
            self._mimetype = mimetype
            self._chunksize = chunksize
            self._resumable = resumable
        def chunksize(self):
            return self._chunksize
        def resumable(self):
            return self._resumable
        def has_stream(self):
            return False

    fake_http = types.ModuleType('googleapiclient.http')
    fake_http.MediaFileUpload = _FakeMediaFileUpload
    fake_pkg = types.ModuleType('googleapiclient')
    fake_pkg.http = fake_http
    monkeypatch.setitem(sys.modules, 'googleapiclient', fake_pkg)
    monkeypatch.setitem(sys.modules, 'googleapiclient.http', fake_http)

    publisher = DriveCheckpointStore(FakeDrive(), 'folder', 'run', tmp_path / 'journal')
    path = tmp_path / 'small.bin'; path.write_bytes(b'network chunk configuration')
    media = publisher._media(path)
    assert media.chunksize() == 64 * 1024 * 1024 and media.resumable()
    assert media.has_stream() is False  # Retries replay a bounded bytes chunk.
    assert module.CHUNK_BYTES == 8 * 1024 * 1024


@pytest.mark.parametrize('chunk_bytes', [256 * 1024, 1024 * 1024, 8 * 1024 * 1024, 64 * 1024 * 1024])
def test_network_chunk_size_can_be_explicitly_selected(tmp_path, chunk_bytes, monkeypatch):
    class _FakeMediaFileUpload:
        def __init__(self, filename, mimetype=None, chunksize=0, resumable=False):
            self._filename = filename
            self._mimetype = mimetype
            self._chunksize = chunksize
            self._resumable = resumable
        def chunksize(self):
            return self._chunksize
        def resumable(self):
            return self._resumable
        def has_stream(self):
            return False

    fake_http = types.ModuleType('googleapiclient.http')
    fake_http.MediaFileUpload = _FakeMediaFileUpload
    fake_pkg = types.ModuleType('googleapiclient')
    fake_pkg.http = fake_http
    monkeypatch.setitem(sys.modules, 'googleapiclient', fake_pkg)
    monkeypatch.setitem(sys.modules, 'googleapiclient.http', fake_http)

    publisher = DriveCheckpointStore(FakeDrive(), 'folder', 'run', tmp_path / 'journal', chunk_bytes=chunk_bytes)
    path = tmp_path / 'small.bin'; path.write_bytes(b'chunk configuration')
    assert publisher._media(path).chunksize() == chunk_bytes


@pytest.mark.parametrize('chunk_bytes', [True, False, 0, -1, 256 * 1024 - 1,
    256 * 1024 + 1, 64 * 1024 * 1024 + 256 * 1024, 1.0, '67108864'])
def test_invalid_network_chunks_rejected_before_cloud_calls(tmp_path, chunk_bytes):
    fake = FakeDrive()
    with pytest.raises(ValueError, match='chunk'):
        DriveCheckpointStore(fake, 'folder', 'run', tmp_path / 'journal', chunk_bytes=chunk_bytes)
    assert fake.generated == 0 and not fake.objects


def test_download_uses_configured_network_chunks_and_preserves_integrity(tmp_path, monkeypatch):
    publisher, fake = store(tmp_path)
    path, state = checkpoint(tmp_path)
    receipt = publisher.publish(path, state)
    publisher.downloader_factory = None
    publisher.chunk_bytes = 32 * 1024 * 1024
    observed = []
    def downloader(output, request, *, chunksize):
        observed.append(chunksize)
        return fake.downloader(output, request)
    fake_http = types.ModuleType('googleapiclient.http')
    fake_http.MediaIoBaseDownload = downloader
    fake_pkg = types.ModuleType('googleapiclient')
    fake_pkg.http = fake_http
    monkeypatch.setitem(sys.modules, 'googleapiclient', fake_pkg)
    monkeypatch.setitem(sys.modules, 'googleapiclient.http', fake_http)
    destination = tmp_path / 'restored.pt'
    publisher.download(receipt, destination)
    assert observed == [32 * 1024 * 1024] and destination.read_bytes() == path.read_bytes()


def equal(a, b):
    if torch.is_tensor(a):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


def experiment(saved=None):
    random.seed(12); np.random.seed(12); torch.manual_seed(12)
    torch.set_num_threads(1)
    model = SimpleTransformer(vocab_size=20, d_model=16, nhead=4,
        num_layers=1, dim_feedforward=32, dropout=.1, max_len=64)
    model.gradient_checkpointing = False
    model.set_gradient_checkpointing_ratio(0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=.97)
    sampler = TokenWindowSampler(129, 8, 2, 12)
    progress = dict(updates=0, attempts=0, tokens=0)
    if saved is not None:
        model.load_state_dict(saved['model_state_dict'])
        optimizer.load_state_dict(saved['optimizer_state_dict'])
        scheduler.load_state_dict(saved['scheduler_state_dict'])
        sampler.load_state_dict(saved['sampler_state'])
        random.setstate(saved['python_rng_state'])
        ns = saved['numpy_rng_state']
        np.random.set_state((ns[0], np.array(ns[1], dtype=np.uint32), ns[2], ns[3], ns[4]))
        torch.set_rng_state(saved['cpu_rng_state'])
        progress.update({k: saved[k] for k in progress})
    def step():
        model.train()
        x, y, valid = sampler.next_batch(np.arange(129, dtype=np.uint16) % 20)
        # Exercise every restored RNG family in actual parameter updates.
        scale = .9 + .05 * random.random() + .05 * float(np.random.random())
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(torch.from_numpy(x)).flatten(0, 1), torch.from_numpy(y).flatten(), ignore_index=-100)
        (loss * scale).backward()
        optimizer.step(); scheduler.step()
        progress['updates'] += 1; progress['attempts'] += 1; progress['tokens'] += int(valid.sum())
    def snapshot():
        ns = np.random.get_state()
        return dict(fingerprint=FP, config={'test': 'real-tiny-transformer'},
            model_state_dict=copy.deepcopy(model.state_dict()), optimizer_state_dict=copy.deepcopy(optimizer.state_dict()),
            scheduler_state_dict=copy.deepcopy(scheduler.state_dict()), scaler_state_dict={},
            sampler_state=sampler.state_dict(), python_rng_state=random.getstate(),
            numpy_rng_state=(ns[0], ns[1].tolist(), ns[2], ns[3], ns[4]),
            cpu_rng_state=torch.get_rng_state(), cuda_rng_state=[], **progress)
    return step, snapshot


def checkpoint(tmp_path, step=1, fingerprint=FP):
    path = tmp_path / f'checkpoint_step_{step:06d}_attempt_{step:06d}.pt'
    # Protocol-only fixtures use real serialization but no training claim.
    state = {k: {} for k in module.STATE_KEYS}
    state.update(fingerprint=fingerprint, updates=step, attempts=step, tokens=step * 16)
    torch.save(state, path)
    return path, state


def test_real_training_cloud_protocol_restore_matches_continuous(tmp_path):
    publisher, fake = store(tmp_path)
    fake.jitter = True
    out = tmp_path / 'run'; out.mkdir()
    step, snapshot = experiment()
    step(); step()
    source = out / 'checkpoint_step_000002_attempt_000002.tmp'
    original_save = torch.save
    with checkpoint_guard(publisher, out):
        torch.save(snapshot(), source)
    assert torch.save is original_save
    source.unlink()  # Simulate a deleted Colab local disk checkpoint.
    restored = tmp_path / 'restored.pt'
    receipt = publisher.restore_latest(FP, restored)
    assert receipt['updates'] == 2 and receipt['rejected'] == []
    saved = torch.load(restored, map_location='cpu', weights_only=True)
    step, snapshot = experiment(saved)
    step(); step(); step()
    resumed = snapshot()
    step, snapshot = experiment()
    for _ in range(5): step()
    continuous = snapshot()
    assert resumed.keys() == continuous.keys()
    for key in resumed:
        assert equal(resumed[key], continuous[key]), key
    assert fake.generated == 1


def test_disconnected_upload_stops_and_reuses_preallocated_id(tmp_path):
    publisher, fake = store(tmp_path)
    path, state = checkpoint(tmp_path)
    fake.fault = 'disconnect'
    with pytest.raises(ConnectionError, match='upload disconnected') as failed:
        publisher.publish(path, state)
    assert isinstance(failed.value.__cause__, ValueError)
    assert publisher.latest_verified(FP) is None
    receipt = publisher.publish(path, state)
    assert fake.generated == 1 and fake.create_ids == ['file-1', 'file-1']
    assert receipt['file_id'] == 'file-1'
    assert publisher.publish(path, state) == receipt
    assert fake.generated == 1


def test_unknown_accepted_upload_checks_same_id_before_any_new_create(tmp_path):
    publisher, fake = store(tmp_path)
    path, state = checkpoint(tmp_path)
    fake.fault = 'response_lost'
    receipt = publisher.publish(path, state)
    assert receipt['complete'] and fake.generated == 1 and len(fake.create_ids) == 1


@pytest.mark.parametrize('fault', ['response_lost_wrong_md5', 'response_lost_wrong_props'])
def test_lost_response_with_unverified_content_keeps_original_failure(tmp_path, fault):
    publisher, fake = store(tmp_path)
    path, state = checkpoint(tmp_path)
    fake.fault = fault
    with pytest.raises(TimeoutError, match='response lost') as failed:
        publisher.publish(path, state)
    assert isinstance(failed.value.__cause__, ValueError)
    assert publisher.last_receipt is None
    assert fake.objects['file-1']['meta']['appProperties']['complete'] == 'false'
    assert publisher.latest_verified(FP) is None


def test_failed_recovery_lookup_preserves_original_upload_error(tmp_path, monkeypatch):
    publisher, fake = store(tmp_path)
    path, state = checkpoint(tmp_path)
    fake.fault = 'disconnect'
    get = publisher._get
    calls = 0
    def lookup(file_id):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise PermissionError('recovery metadata access failed')
        return get(file_id)
    monkeypatch.setattr(publisher, '_get', lookup)
    with pytest.raises(ConnectionError, match='upload disconnected') as failed:
        publisher.publish(path, state)
    assert isinstance(failed.value.__cause__, PermissionError)
    assert publisher.last_receipt is None and not fake.objects


def test_lost_commit_response_stops_then_resolves_same_object(tmp_path):
    publisher, fake = store(tmp_path)
    path, state = checkpoint(tmp_path)
    fake.commit_response_lost = True
    with pytest.raises(TimeoutError): publisher.publish(path, state)
    receipt = publisher.publish(path, state)
    assert receipt['complete'] and fake.generated == 1 and len(fake.create_ids) == 1


def test_wrong_server_md5_never_commits(tmp_path):
    publisher, fake = store(tmp_path)
    path, state = checkpoint(tmp_path)
    fake.fault = 'wrong_md5'
    with pytest.raises(ValueError, match='MD5 mismatch'): publisher.publish(path, state)
    assert fake.objects['file-1']['meta']['appProperties']['complete'] == 'false'
    assert publisher.latest_verified(FP) is None


def test_incomplete_and_foreign_fingerprint_are_never_restored(tmp_path):
    publisher, fake = store(tmp_path)
    path, state = checkpoint(tmp_path)
    first = publisher.publish(path, state)
    other_path, other_state = checkpoint(tmp_path, 20, hashlib.sha256(b'other').hexdigest())
    publisher.publish(other_path, other_state)
    path2, state2 = checkpoint(tmp_path, 30)
    latest = publisher.publish(path2, state2)
    fake.objects[latest['file_id']]['meta']['appProperties']['complete'] = 'false'
    found = publisher.latest_verified(FP)
    assert found['file_id'] == first['file_id']
    assert found['rejected'][0]['file_id'] == 'file-2'
    assert 'fingerprint' in found['rejected'][0]['reason']
    with pytest.raises(ValueError, match='fingerprint'):
        publisher.download({**first, 'fingerprint': '0' * 64}, tmp_path / 'bad.pt')


@pytest.mark.parametrize('corruption', ['server_metadata', 'download_content'])
def test_corrupt_newest_falls_back_to_older_intact_checkpoint(tmp_path, corruption):
    publisher, fake = store(tmp_path)
    path, state = checkpoint(tmp_path)
    first = publisher.publish(path, state)
    path2, state2 = checkpoint(tmp_path, 2)
    latest = publisher.publish(path2, state2)
    if corruption == 'server_metadata':
        fake.objects[latest['file_id']]['meta']['md5Checksum'] = 'a' * 32
    else:
        fake.download_tamper.add(latest['file_id'])
    destination = tmp_path / 'restored.pt'
    result = publisher.restore_latest(FP, destination)
    assert result['file_id'] == first['file_id']
    assert result['rejected'] and result['rejected'][0]['file_id'] == latest['file_id']
    assert destination.read_bytes() == path.read_bytes()
    assert not list(tmp_path.glob('.drive-checkpoint-*'))


def test_download_never_overwrites_and_checks_changed_identity(tmp_path):
    publisher, fake = store(tmp_path)
    path, state = checkpoint(tmp_path)
    receipt = publisher.publish(path, state)
    destination = tmp_path / 'existing.pt'; destination.write_bytes(b'keep')
    with pytest.raises(FileExistsError): publisher.download(receipt, destination)
    assert destination.read_bytes() == b'keep'
    fake.objects[receipt['file_id']]['meta']['appProperties']['tokens'] = '999'
    with pytest.raises(ValueError, match='changed'): publisher.download(receipt, tmp_path / 'changed.pt')


def test_empty_run_returns_none_but_all_corrupt_candidates_raise(tmp_path):
    publisher, fake = store(tmp_path)
    target = tmp_path / 'empty.pt'
    assert publisher.restore_latest(FP, target) is None
    assert not target.exists()
    path, state = checkpoint(tmp_path)
    receipt = publisher.publish(path, state)
    fake.download_tamper.add(receipt['file_id'])
    with pytest.raises(ValueError, match='no intact'):
        publisher.restore_latest(FP, target)
    assert publisher.last_rejections and not target.exists()


def test_guard_failure_stops_before_any_further_optimizer_update(tmp_path):
    publisher, fake = store(tmp_path)
    fake.fault = 'disconnect'
    step, snapshot = experiment()
    original_save = torch.save
    with pytest.raises(ConnectionError, match='upload disconnected'):
        with checkpoint_guard(publisher, tmp_path):
            for _ in range(5):
                step()
                current = snapshot()
                if current['updates'] == 2:
                    torch.save(current, tmp_path / 'checkpoint_step_000002_attempt_000002.tmp')
    assert snapshot()['updates'] == 2
    assert torch.save is original_save and publisher.latest_verified(FP) is None


def test_guard_transparent_exports_nested_refusal_and_rng(tmp_path):
    publisher, fake = store(tmp_path)
    step, snapshot = experiment(); step()
    before = snapshot()
    fake.jitter = True
    original_save = torch.save
    with checkpoint_guard(publisher, tmp_path):
        with pytest.raises(RuntimeError, match='nested'):
            with checkpoint_guard(publisher, tmp_path): pass
        torch.save({'model_state_dict': before['model_state_dict']}, tmp_path / 'inference_fp16.pt')
        assert fake.generated == 0
        torch.save(before, tmp_path / 'checkpoint_step_000001_attempt_000001.tmp')
        after = snapshot()
    assert torch.save is original_save
    for key in ('python_rng_state', 'numpy_rng_state', 'cpu_rng_state', 'cuda_rng_state'):
        assert equal(before[key], after[key]), key
    assert fake.generated == 1


def test_guard_refuses_incomplete_state_or_counter_filename_mismatch(tmp_path):
    publisher, fake = store(tmp_path)
    with checkpoint_guard(publisher, tmp_path):
        with pytest.raises(ValueError, match='incomplete'):
            torch.save({'updates': 1}, tmp_path / 'checkpoint_step_000001_attempt_000001.tmp')
        _, state = checkpoint(tmp_path)
        with pytest.raises(ValueError, match='counters'):
            torch.save(state, tmp_path / 'checkpoint_step_000002_attempt_000002.tmp')
    assert fake.generated == 0
