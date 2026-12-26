"""Drive discovery over in-memory metadata and plain bytes. No SDK or training stack."""
from copy import deepcopy
import hashlib
import importlib.util
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('drive_discovery', ROOT / 'scripts/drive_checkpointing.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

FP = hashlib.sha256(b'configuration').hexdigest()


def point(file_id, step, data=b'valid', *, attempts=None):
    attempts = step if attempts is None else attempts
    md5 = hashlib.md5(data).hexdigest()
    return dict(id=file_id, name=f'checkpoint_step_{step:06d}_attempt_{attempts:06d}.pt',
        parents=['folder'], trashed=False, size=str(len(data)), md5Checksum=md5,
        appProperties=dict(run_id='run', fingerprint=FP, complete='true',
            step=str(step), attempts=str(attempts), tokens=str(16 * step),
            bytes=str(len(data)), md5=md5, sha256=hashlib.sha256(data).hexdigest()))


class Drive:
    def __init__(self):
        self.pages = {None: {'files': []}}
        self.objects = {}
        self.data = {}
        self.gets = []
        self.lists = []
        self.downloads = []

    def files(self):
        return self

    def add(self, *points):
        self.pages[None]['files'].extend(points)
        self.objects.update({p['id']: deepcopy(p) for p in points})

    def list(self, **args):
        self.lists.append(args)
        # Fail fast if an implementation attempts to follow a token loop.
        if len(self.lists) > 10:
            raise AssertionError('pagination loop')
        return SimpleNamespace(execute=lambda **_: self.pages[args.get('pageToken')])

    def get(self, fileId, **kwargs):
        def execute(**_):
            self.gets.append(fileId)
            obj = self.objects[fileId]
            if isinstance(obj, list):
                obj = obj.pop(0)
            if isinstance(obj, Exception):
                raise obj
            return deepcopy(obj)
        return SimpleNamespace(execute=execute)

    def get_media(self, fileId):
        return fileId

    def downloader(self, output, request):
        def next_chunk(**_):
            self.downloads.append(request)
            obj = self.data[request]
            if isinstance(obj, Exception):
                raise obj
            output.write(obj)
            return None, True
        return SimpleNamespace(next_chunk=next_chunk)


class DiscoveryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name) / 'restored.bin'
        self.drive = Drive()
        self.store = module.DriveCheckpointStore(self.drive, 'folder', 'run',
            Path(temp.name) / 'journal', downloader_factory=self.drive.downloader)

    def test_only_true_empty_returns_none(self):
        self.assertIsNone(self.store.latest_verified(FP))
        self.assertIsNone(self.store.restore_latest(FP, self.out))
        foreign = point('foreign', 5080)
        foreign['appProperties']['fingerprint'] = 'b' * 64
        self.drive.add(foreign)
        for fn in (lambda: self.store.latest_verified(FP),
                   lambda: self.store.restore_latest(FP, self.out)):
            with self.assertRaisesRegex(ValueError, 'no intact'):
                fn()
            self.assertEqual(self.store.last_rejections[0]['file_id'], 'foreign')
        self.assertFalse(self.out.exists())

    def test_incomplete_or_malformed_search_is_not_empty_or_final(self):
        self.drive.add(point('old', 10))
        self.drive.pages[None]['nextPageToken'] = 'page'
        for bad in ({'files': [], 'incompleteSearch': True}, {},
                    {'files': None}, {'files': [], 'nextPageToken': 'page'}):
            with self.subTest(page=bad):
                self.drive.pages['page'] = bad
                self.drive.lists.clear()
                with self.assertRaisesRegex(ValueError, 'Drive'):
                    self.store.latest_verified(FP)
                self.assertFalse(self.drive.gets)
                self.assertTrue(all('incompleteSearch' in call['fields'] for call in self.drive.lists))

    def test_conflict_at_winning_rank_across_pages_does_not_fall_back(self):
        a, b = point('a', 5168, b'A'), point('b', 5168, b'B')
        self.drive.add(point('old', 5068), a)
        self.drive.pages[None]['nextPageToken'] = 'p'
        self.drive.pages['p'] = {'files': [b]}
        self.drive.objects['b'] = b
        with self.assertRaisesRegex(ValueError, 'conflict'):
            self.store.restore_latest(FP, self.out)
        self.assertCountEqual(self.drive.gets, ['a', 'b'])
        self.assertFalse(self.drive.downloads)
        self.assertFalse(self.out.exists())

    def test_identical_replicas_and_distinct_attempts(self):
        self.drive.add(point('old', 20, b'old'), point('a', 20, attempts=21),
                       point('z', 20, attempts=21), point('z', 20, attempts=21))
        self.assertEqual(self.store.latest_verified(FP)['file_id'], 'z')
        self.assertCountEqual(self.drive.gets, ['a', 'z'])

    def test_invalid_tied_metadata_cannot_mask_valid_peer(self):
        self.drive.add(point('z', 10, b'bad'), point('a', 10))
        self.drive.objects['z']['md5Checksum'] = '0' * 32
        result = self.store.latest_verified(FP)
        self.assertEqual(result['file_id'], 'a')
        self.assertEqual(result['rejected'][0]['file_id'], 'z')

    def test_refresh_cannot_change_valid_list_identity(self):
        self.drive.add(point('old', 9), point('top', 10))
        for changed in (point('top', 8), point('top', 10, attempts=11),
                        point('top', 10, b'other'), point('wrong-id', 10)):
            with self.subTest(changed=changed):
                self.drive.objects['top'] = changed
                with self.assertRaisesRegex(ValueError, 'changed'):
                    self.store.latest_verified(FP)

    def test_incomplete_list_metadata_is_refreshed_and_ranked_by_fresh_counts(self):
        self.drive.add(point('mid', 9), point('top', 10))
        self.drive.pages[None]['files'][1] = {'id': 'top'}
        self.assertEqual(self.store.latest_verified(FP)['file_id'], 'top')
        self.drive.objects['top'] = point('top', 8)
        self.assertEqual(self.store.latest_verified(FP)['file_id'], 'mid')

    def test_same_id_relisted_with_new_valid_identity_is_a_conflict(self):
        self.drive.add(point('a', 9), point('a', 10))
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.store.latest_verified(FP)

    def test_healthy_history_only_refreshes_latest(self):
        self.drive.add(*(point('file-'+str(i), i) for i in range(500)))
        others = [point('foreign-'+str(i), i) for i in range(500, 800)]
        for item in others:
            item['appProperties']['fingerprint'] = 'b' * 64
        self.drive.add(*others)
        self.assertEqual(self.store.latest_verified(FP)['updates'], 499)
        self.assertEqual(self.drive.gets, ['file-499'])

    def test_mixed_failures_do_not_lose_or_duplicate_rejections(self):
        self.drive.add(point('bad-meta', 30), point('bad-data', 20), point('older', 10))
        self.drive.objects['bad-meta']['md5Checksum'] = '0' * 32
        self.drive.data.update({'bad-data': b'corrupt', 'older': b'valid'})
        restored = self.store.restore_latest(FP, self.out)
        self.assertEqual(restored['file_id'], 'older')
        self.assertEqual([r['file_id'] for r in restored['rejected']], ['bad-meta', 'bad-data'])
        self.assertEqual(self.drive.gets.count('bad-meta'), 1)

    def test_corrupt_bytes_then_all_metadata_invalid_is_not_empty(self):
        self.drive.add(point('bad-data', 20), point('older', 10))
        self.drive.data['bad-data'] = b'corrupt'
        self.drive.objects['older']['md5Checksum'] = '0' * 32
        with self.assertRaisesRegex(ValueError, 'no intact'):
            self.store.restore_latest(FP, self.out)
        self.assertEqual([r['file_id'] for r in self.store.last_rejections], ['bad-data', 'older'])
        self.assertFalse(self.out.exists())

    def test_corrupt_bytes_fall_back_and_report_but_transport_errors_propagate(self):
        self.drive.add(point('old', 9), point('new', 10))
        for error in (TimeoutError('transport'), PermissionError('forbidden'), ValueError('decode')):
            self.drive.data['new'] = error
            with self.assertRaises(type(error)):
                self.store.restore_latest(FP, self.out)
            self.assertFalse(self.out.exists())
            self.assertNotIn('old', self.drive.downloads)
        self.drive.data.update(new=b'corrupt', old=b'valid')
        restored = self.store.restore_latest(FP, self.out)
        self.assertEqual(restored['file_id'], 'old')
        self.assertTrue(restored['fresh_download_sha256_verified'])
        self.assertEqual(restored['rejected'][0]['file_id'], 'new')
        self.assertEqual(self.out.read_bytes(), b'valid')

    def test_metadata_transport_errors_are_not_corruption(self):
        self.drive.add(point('old', 9), point('new', 10))
        for error in (TimeoutError('transport'), ValueError('response decode')):
            self.drive.objects['new'] = error
            with self.assertRaisesRegex(type(error), str(error)):
                self.store.latest_verified(FP)
            self.assertNotIn('old', self.drive.gets)

    def test_changed_identity_on_download_recheck_is_not_bad_bytes(self):
        self.drive.add(point('old', 9), point('new', 10))
        self.drive.objects['new'] = [point('new', 10), point('new', 10, b'changed')]
        self.drive.data['old'] = b'valid'
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.store.restore_latest(FP, self.out)
        self.assertFalse(self.drive.downloads)
        self.assertFalse(self.out.exists())


if __name__ == '__main__':
    unittest.main()
