"""Real CLI database merge/quality/index workflow and missing-file guard."""
import json
import subprocess
import sys
from pathlib import Path

from src.corpus.store import CorpusStore


def cli(database, *args):
    return subprocess.run([sys.executable, '-m', 'src.corpus', '--db', str(database), *args],
        cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)


def test_catalog_cli_merge_quality_and_index(tmp_path):
    target, incoming = tmp_path/'target.db', tmp_path/'incoming.db'
    for db, sid, status in [(target, 'approved', 'approved'), (incoming, 'review', 'review')]:
        with CorpusStore(db) as store:
            store.add_source(sid, url='https://example.org/'+sid, revision='r1', license_name='CC0', status=status)
            store.ingest(source_id=sid, record_id='text', work_id='book',
                original_text='學而時習之。', clean_text='學而時習之。', pipeline_version='classical-clean-v2')
    merged = cli(target, 'merge', '--incoming', str(incoming))
    assert merged.returncode == 0, merged.stderr
    assert json.loads(merged.stdout)['merged_documents'] == 1
    audited = cli(target, 'audit')
    assert audited.returncode == 0, audited.stderr
    assert json.loads(audited.stdout)['documents'] == 2
    quality = cli(target, 'quality')
    assert quality.returncode == 0, quality.stderr
    indexed = cli(target, 'index')
    assert indexed.returncode == 0, indexed.stderr
    report = json.loads(indexed.stdout)
    assert report['candidate_rows'] == 2
    assert report['unique_groups'] == 1
    assert report['training_admission_changed'] is False
    with CorpusStore(target) as store:
        assert len(list(store.iter_documents(admitted_only=True))) == 1


def test_catalog_cli_never_creates_missing_audit_database(tmp_path):
    missing = tmp_path/'missing.db'
    result = cli(missing, 'audit')
    assert result.returncode != 0
    assert not missing.exists()
