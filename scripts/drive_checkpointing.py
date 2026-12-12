"""Synchronous, server-verified Drive checkpoints for a frozen training runner.

The Drive API, rather than a mounted Drive filesystem cache, is the commit
boundary. A completed immutable file is discoverable only after the server's
size and MD5 match the local file. SHA-256 is checked again on restoration.
No files are deleted. Credentials are supplied by the caller, never persisted.

``checkpoint_guard`` temporarily wraps torch.save in one training process;
nesting/concurrent guards are rejected. It must surround the main-thread call
to the frozen runner. Other model code and its checkpoint fingerprint stay
unchanged. CPU fake-transport tests are not evidence of a live Drive upload.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import threading


CHUNK_BYTES = 8 * 1024 * 1024  # Bounded hashing I/O, independent of network chunks.
TRANSFER_CHUNK_BYTES = 64 * 1024 * 1024
MIN_TRANSFER_CHUNK_BYTES = 256 * 1024
MAX_TRANSFER_CHUNK_BYTES = 64 * 1024 * 1024
FIELDS = 'id,name,size,md5Checksum,appProperties,parents,trashed'
STATE_KEYS = frozenset(('fingerprint', 'config', 'model_state_dict',
    'optimizer_state_dict', 'scheduler_state_dict', 'scaler_state_dict',
    'updates', 'attempts', 'tokens', 'sampler_state', 'python_rng_state',
    'numpy_rng_state', 'cpu_rng_state', 'cuda_rng_state'))
_guard_lock = threading.Lock()


def checked_chunk_bytes(value):
    """Drive chunks are 256 KiB multiples; cap buffering at 64 MiB/request."""
    if (type(value) is not int or not MIN_TRANSFER_CHUNK_BYTES <= value <= MAX_TRANSFER_CHUNK_BYTES
            or value % MIN_TRANSFER_CHUNK_BYTES):
        raise ValueError('chunk_bytes must be an integer 256 KiB multiple between 256 KiB and 64 MiB')
    return value


def build_drive_service(credentials, timeout=120):
    """Build the official Drive transport with resumable-upload 308 handling.

    Google uses 308 as upload progress, without a redirect Location. Its
    build_http configures that exception while retaining TLS verification and
    ordinary redirects. Set the per-client timeout without global socket state.
    """
    import google_auth_httplib2
    from googleapiclient.discovery import build
    from googleapiclient.http import build_http
    http = build_http()
    http.timeout = timeout
    authorized = google_auth_httplib2.AuthorizedHttp(credentials, http=http)
    return build('drive', 'v3', http=authorized, cache_discovery=False)


def _hashes(path):
    sha = hashlib.sha256()
    md5 = hashlib.md5()
    size = 0
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(CHUNK_BYTES), b''):
            sha.update(block)
            md5.update(block)
            size += len(block)
    return dict(sha256=sha.hexdigest(), md5=md5.hexdigest(), bytes=size)


def _json_atomic(path, value):
    path = Path(path)
    fd, temp = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as output:
            json.dump(value, output, sort_keys=True, ensure_ascii=False)
            output.write('\n')
            output.flush()
            os.fsync(output.fileno())
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def _status(error):
    return getattr(getattr(error, 'resp', None), 'status', None)


class _InvalidCheckpoint(ValueError):
    """An individual object failed verification and may be skipped."""


def _check_snapshot(before, after):
    # A verified ID is immutable. A second valid identity is a conflict,
    # distinct from an object that failed a size, checksum or metadata check.
    if any(before[key] != after[key] for key in
           ('file_id', 'fingerprint', 'sha256', 'md5', 'bytes', 'updates', 'attempts', 'tokens')):
        raise ValueError('checkpoint changed since discovery: ' + before['file_id'])


class DriveCheckpointStore:
    """Drive v3 store; ``service`` is an authenticated discovery client.

    ``media_factory(path)`` and ``downloader_factory(fd, request)`` are optional
    transport seams for offline protocol tests. Production uses the official
    google-api-python-client resumable uploader/downloader, with three bounded
    transport retries per request/chunk. A failed save raises to its caller.
    """

    def __init__(self, service, folder_id, run_id, journal_dir, *,
                 media_factory=None, downloader_factory=None, chunk_bytes=TRANSFER_CHUNK_BYTES):
        self.chunk_bytes = checked_chunk_bytes(chunk_bytes)
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', run_id):
            raise ValueError('run_id must be 1..80 ASCII letters/digits/_/-')
        if not re.fullmatch(r'[A-Za-z0-9_-]+', folder_id):
            raise ValueError('a raw Drive folder ID is required')
        self.service = service
        self.folder_id = folder_id
        self.run_id = run_id
        self.journal_dir = Path(journal_dir)
        self.journal_dir.mkdir(parents=True, exist_ok=True)
        self.media_factory = media_factory
        self.downloader_factory = downloader_factory
        self.last_receipt = None
        self.last_rejections = []

    def _get(self, file_id):
        try:
            return self.service.files().get(fileId=file_id, fields=FIELDS).execute(num_retries=3)
        except Exception as error:
            if _status(error) == 404:
                return None
            raise

    def _media(self, path):
        if self.media_factory is not None:
            return self.media_factory(path)
        from googleapiclient.http import MediaFileUpload
        class ReplayableChunkUpload(MediaFileUpload):
            # The pinned SDK retries the same consumed _StreamSlice after 503
            # without rewinding it. Its public non-stream interface instead
            # reads getbytes(offset, chunk_size) once and retries immutable
            # bytes. The file is still read in bounded chunks, never in full.
            def has_stream(self):
                return False
        return ReplayableChunkUpload(str(path), mimetype='application/octet-stream',
                                     chunksize=checked_chunk_bytes(self.chunk_bytes), resumable=True)

    def _receipt(self, metadata, fingerprint, *, require_complete=True):
        if metadata is None or metadata.get('trashed'):
            raise ValueError('checkpoint is missing or trashed')
        props = metadata.get('appProperties', {})
        if (props.get('run_id') != self.run_id or
                props.get('fingerprint') != fingerprint or
                self.folder_id not in metadata.get('parents', [])):
            raise ValueError('checkpoint run, fingerprint or folder mismatch')
        if require_complete and props.get('complete') != 'true':
            raise ValueError('checkpoint has no verified commit marker')
        for name, length in [('sha256', 64), ('md5', 32)]:
            if not re.fullmatch(r'[0-9a-f]{' + str(length) + '}', props.get(name, '')):
                raise ValueError('invalid checkpoint digest: ' + name)
        numbers = {k: int(props[k]) for k in ('bytes', 'step', 'attempts', 'tokens')}
        if min(numbers.values()) < 0 or numbers['bytes'] == 0:
            raise ValueError('invalid checkpoint counters or size')
        if (int(metadata.get('size', -1)) != numbers['bytes'] or
                metadata.get('md5Checksum') != props['md5']):
            raise ValueError('Drive server checkpoint size/MD5 mismatch')
        return dict(file_id=metadata['id'], name=metadata['name'],
            bytes=numbers['bytes'], md5=props['md5'], sha256=props['sha256'],
            updates=numbers['step'], attempts=numbers['attempts'],
            tokens=numbers['tokens'], fingerprint=fingerprint,
            run_id=self.run_id, folder_id=self.folder_id, complete=True)

    def publish(self, path, state):
        """Upload and commit one complete checkpoint, or raise without progress.

        A journal records a pre-generated Drive ID before uploading. On retry,
        the same ID is inspected first, including an upload whose response was
        lost. No fresh ID is allocated for that same checkpoint content.
        """
        if not isinstance(state, dict) or not STATE_KEYS <= state.keys():
            raise ValueError('a complete training checkpoint is required')
        path = Path(path)
        info = _hashes(path)
        fingerprint = state['fingerprint']
        if not isinstance(fingerprint, str) or not re.fullmatch(r'[0-9a-f]{64}', fingerprint):
            raise ValueError('checkpoint fingerprint must be SHA-256')
        counters = {k: state[k] for k in ('updates', 'attempts', 'tokens')}
        if any(type(n) is not int or n < 0 for n in counters.values()):
            raise ValueError('invalid checkpoint counters')
        name = f"checkpoint_step_{state['updates']:06d}_attempt_{state['attempts']:06d}.pt"
        props = dict(run_id=self.run_id, fingerprint=fingerprint,
            step=str(state['updates']), attempts=str(state['attempts']),
            tokens=str(state['tokens']), sha256=info['sha256'], md5=info['md5'],
            bytes=str(info['bytes']), complete='false')
        identity = hashlib.sha256(json.dumps([self.folder_id, self.run_id,
            fingerprint, info['sha256']], sort_keys=True).encode()).hexdigest()
        journal_path = self.journal_dir / (identity + '.json')
        if journal_path.exists():
            journal = json.loads(journal_path.read_text(encoding='utf-8'))
            if journal.get('identity') != identity:
                raise ValueError('checkpoint upload journal identity mismatch')
            file_id = journal['file_id']
        else:
            file_id = self.service.files().generateIds(count=1, space='drive', type='files').execute(num_retries=3)['ids'][0]
            journal = dict(identity=identity, file_id=file_id, state='allocated', **info)
            _json_atomic(journal_path, journal)
        existing = self._get(file_id)
        if existing is not None:
            old = existing.get('appProperties', {})
            if any(old.get(k) != v for k, v in props.items() if k != 'complete'):
                raise ValueError('preallocated Drive ID belongs to different checkpoint')
            if existing.get('md5Checksum') is not None:
                receipt = self._receipt(existing, fingerprint, require_complete=False)
                if old.get('complete') == 'true':
                    _json_atomic(journal_path, {**journal, 'state': 'verified', 'receipt': receipt})
                    self.last_receipt = receipt
                    return receipt
                request = None
            else:
                request = self.service.files().update(fileId=file_id,
                    media_body=self._media(path), fields=FIELDS)
        else:
            request = self.service.files().create(
                body=dict(id=file_id, name=name, parents=[self.folder_id], appProperties=props),
                media_body=self._media(path), fields=FIELDS)
        if request is not None:
            try:
                response = None
                while response is None:
                    _, response = request.next_chunk(num_retries=3)
            except Exception as upload_error:
                # An accepted upload can lose its response. Check its exact ID;
                # a partial/absent or corrupt object does not count as success.
                try:
                    recovered = self._get(file_id)
                    self._receipt(recovered, fingerprint, require_complete=False)
                    if any(recovered.get('appProperties', {}).get(k) != v
                           for k, v in props.items() if k != 'complete'):
                        raise ValueError('uploaded checkpoint identity differs from local state')
                except Exception as verification_error:
                    # Keep the transport failure primary. Missing/incomplete
                    # metadata is evidence of failed recovery, not its cause.
                    raise upload_error from verification_error
        verified = self._get(file_id)
        self._receipt(verified, fingerprint, require_complete=False)
        self.service.files().update(fileId=file_id,
            body={'appProperties': {**props, 'complete': 'true'}}, fields=FIELDS).execute(num_retries=3)
        receipt = self._receipt(self._get(file_id), fingerprint)
        _json_atomic(journal_path, {**journal, 'state': 'verified', 'receipt': receipt})
        self.last_receipt = receipt
        return receipt

    def _listed_files(self):
        query = (f"'{self.folder_id}' in parents and trashed = false and "
            f"appProperties has {{ key='run_id' and value='{self.run_id}' }} and "
            "appProperties has { key='complete' and value='true' }")
        seen = set()
        page_token = None
        while True:
            args = dict(q=query, fields='nextPageToken,incompleteSearch,files(' + FIELDS + ')', pageSize=1000)
            if page_token:
                args['pageToken'] = page_token
            page = self.service.files().list(**args).execute(num_retries=3)
            if (not isinstance(page, dict) or page.get('incompleteSearch', False) is not False
                    or not isinstance(page.get('files'), list)):
                raise ValueError('incomplete or invalid Drive checkpoint search')
            yield from page['files']
            page_token = page.get('nextPageToken')
            if page_token is None:
                return
            if not isinstance(page_token, str) or not page_token.strip() or page_token in seen:
                raise ValueError('invalid or repeated Drive checkpoint page token')
            seen.add(page_token)

    def _fresh_receipt(self, file_id, fingerprint):
        metadata = self._get(file_id)  # Transport errors must propagate unchanged.
        try:
            receipt = self._receipt(metadata, fingerprint)
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise _InvalidCheckpoint(str(error)) from error
        if receipt['file_id'] != file_id:
            raise ValueError('checkpoint ID changed since discovery: ' + file_id)
        return receipt

    def latest_verified(self, fingerprint, *, exclude_ids=()):
        """Select the highest intact (update, attempt) from a complete listing.

        Refresh unknown ranks and all peers at the winning rank. Normally only
        the newest file needs a GET. No eligible objects returns None, whereas
        an all-rejected listing, ambiguous commit or failed search raises.
        """
        self.last_rejections = []
        candidates = {}
        excluded = set(exclude_ids)
        for item in self._listed_files():
            file_id = item.get('id') if isinstance(item, dict) else None
            if not isinstance(file_id, str) or not file_id:
                self.last_rejections.append(dict(file_id=None, reason='missing Drive file ID'))
                continue
            if file_id in excluded:
                continue
            # Partial list projections have no trustworthy rank. Fetch them
            # first, even if their advertised step appears far behind.
            try:
                advertised = item['appProperties']['fingerprint']
                listed = self._receipt(item, advertised) if advertised else None
            except (ValueError, KeyError, TypeError, AttributeError):
                listed = None
            previous = candidates.get(file_id)
            if previous and listed:
                _check_snapshot(previous, listed)
            candidates[file_id] = previous or listed

        def rank(receipt):
            return receipt['updates'], receipt['attempts']

        def priority(file_id):
            listed = candidates[file_id]
            return listed is None, rank(listed) if listed else (), file_id

        best = []
        for file_id in sorted(candidates, key=priority, reverse=True):
            listed = candidates[file_id]
            if best and listed and rank(listed) < rank(best[0]):
                break
            if listed and listed['fingerprint'] != fingerprint:
                # A fully listed foreign run cannot qualify. Avoid one GET
                # per foreign object when an earlier stage shares the folder.
                self.last_rejections.append(dict(file_id=file_id, reason='checkpoint fingerprint mismatch'))
                continue
            try:
                receipt = self._fresh_receipt(file_id, fingerprint)
            except _InvalidCheckpoint as error:
                self.last_rejections.append(dict(file_id=file_id, reason=str(error)))
                continue
            if listed:
                _check_snapshot(listed, receipt)
            if not best or rank(receipt) > rank(best[0]):
                best = [receipt]
            elif rank(receipt) == rank(best[0]):
                best.append(receipt)
        if not best:
            if self.last_rejections:
                raise ValueError('no intact verified checkpoint for this fingerprint')
            return None
        if len({(r['sha256'], r['md5'], r['bytes'], r['tokens']) for r in best}) != 1:
            raise ValueError(f"conflicting checkpoints at {rank(best[0])}: " +
                             ', '.join(r['file_id'] for r in best))
        winner = max(best, key=lambda r: r['file_id'])
        return {**winner, 'rejected': list(self.last_rejections)}

    def restore_latest(self, fingerprint, destination):
        """Restore newest intact content, explicitly reporting bad candidates.

        Only integrity/identity failures fall back. An empty run returns None;
        a run with rejected candidates but no intact checkpoint raises. A
        transport/access error propagates; destinations are never overwritten.
        """
        if Path(destination).exists():
            raise FileExistsError(destination)
        rejected = []
        excluded = set()
        while True:
            try:
                receipt = self.latest_verified(fingerprint, exclude_ids=excluded)
            except ValueError:
                self.last_rejections = rejected + self.last_rejections
                raise
            rejected.extend(self.last_rejections)
            excluded.update(r['file_id'] for r in self.last_rejections)
            if receipt is None:
                self.last_rejections = rejected
                if rejected:
                    raise ValueError('no intact verified checkpoint for this fingerprint')
                return None
            try:
                self.download(receipt, destination)
            except _InvalidCheckpoint as error:
                rejected.append(dict(file_id=receipt['file_id'], reason=str(error)))
                excluded.add(receipt['file_id'])
                continue
            self.last_rejections = rejected
            restored = {**receipt, 'rejected': rejected,
                        'fresh_download_sha256_verified': True,
                        'downloaded_path': str(Path(destination).resolve())}
            self.last_receipt = restored
            return restored

    def download(self, receipt, destination):
        """Download one verified object and atomically publish without overwrite."""
        fresh = self._fresh_receipt(receipt['file_id'], receipt['fingerprint'])
        _check_snapshot(receipt, fresh)
        destination = Path(destination)
        if destination.exists():
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix='.drive-checkpoint-', dir=destination.parent)
        try:
            with os.fdopen(fd, 'wb') as output:
                request = self.service.files().get_media(fileId=receipt['file_id'])
                if self.downloader_factory is None:
                    from googleapiclient.http import MediaIoBaseDownload
                    downloader = MediaIoBaseDownload(output, request, chunksize=checked_chunk_bytes(self.chunk_bytes))
                else:
                    downloader = self.downloader_factory(output, request)
                done = False
                while not done:
                    _, done = downloader.next_chunk(num_retries=3)
                output.flush()
                os.fsync(output.fileno())
            if _hashes(temporary) != {k: fresh[k] for k in ('sha256', 'md5', 'bytes')}:
                raise _InvalidCheckpoint('downloaded checkpoint SHA-256/MD5/size mismatch')
            os.link(temporary, destination)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return destination


@contextmanager
def checkpoint_guard(publisher, local_out):
    """Block training at each full checkpoint until Drive verification succeeds.

    Only the frozen runner's checkpoint ``.tmp`` files in this exact directory
    are intercepted. Model-only inference exports pass through. Upload code,
    including HTTP retry jitter, cannot consume training RNG state.
    """
    import torch
    if not _guard_lock.acquire(blocking=False):
        raise RuntimeError('checkpoint_guard cannot be nested or concurrent')
    original_save = torch.save
    owner = threading.get_ident()
    local_out = Path(local_out).resolve()
    def guarded_save(obj, file, *args, **kwargs):
        path = Path(file) if isinstance(file, (str, os.PathLike)) else None
        match = re.fullmatch(r'checkpoint_step_(\d+)_attempt_(\d+)\.tmp', path.name) if path else None
        if not match or path.resolve().parent != local_out:
            return original_save(obj, file, *args, **kwargs)
        if threading.get_ident() != owner:
            raise RuntimeError('checkpoint saving must run in the guard owner thread')
        if not isinstance(obj, dict) or not STATE_KEYS <= obj.keys():
            raise ValueError('refusing an incomplete training checkpoint')
        if (obj['updates'], obj['attempts']) != tuple(map(int, match.groups())):
            raise ValueError('checkpoint filename and state counters disagree')
        py_rng = random.getstate()
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
        numpy = sys.modules.get('numpy')
        np_rng = numpy.random.get_state() if numpy is not None else None
        try:
            result = original_save(obj, file, *args, **kwargs)
            with path.open('rb') as source:
                os.fsync(source.fileno())
            receipt = publisher.publish(path, obj)
            print('DRIVE_CHECKPOINT_VERIFIED', json.dumps(receipt, sort_keys=True), flush=True)
            return result
        finally:
            random.setstate(py_rng)
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
            if np_rng is not None:
                numpy.random.set_state(np_rng)
    try:
        torch.save = guarded_save
        yield publisher
    finally:
        torch.save = original_save
        _guard_lock.release()
