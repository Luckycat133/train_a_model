"""Real SQLite -> sealed files -> read-only audit integration and tamper refusal."""
import importlib.util
import json
from pathlib import Path
import pytest
from src.corpus.store import CorpusStore
from src.corpus.snapshot import export_snapshot

spec=importlib.util.spec_from_file_location('snapshot_audit',Path(__file__).parents[1]/'scripts/audit_classical_snapshot.py')
audit_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit_module)

def prepare(tmp_path):
    db=tmp_path/'data.sqlite3';out=tmp_path/'sealed'
    with CorpusStore(db) as store:
        store.add_source('approved',url='https://example.org/public',revision='fixed1',license_name='MIT',status='approved')
        store.add_source('review',url='https://example.org/review',revision='fixed2',license_name='review')
        for i in range(800):
            text='天地玄黃'+''.join(chr(0x4e00+int(x)) for x in f'{i:03}')+'宇宙洪荒'
            store.ingest(source_id='approved',record_id=str(i),work_id='work'+str(i),original_text=text,clean_text=text,pipeline_version='v1')
        for source,record,flags in [('approved','quarantine',['modern_translation']),('review','pending',[])]:
            store.ingest(source_id=source,record_id=record,work_id=record,original_text='【译文】现代汉语',clean_text='【译文】现代汉语',pipeline_version='v1',flags=flags)
        with store.transaction():export_snapshot(store,out)
    return db,out

def test_real_store_to_snapshot_and_readonly_audit(tmp_path):
    db,out=prepare(tmp_path)
    report=audit_module.audit(db,out)
    assert report['passed'] and sum(report['documents'].values())==800
    assert report['quarantined_records']==1
    assert report['modern_translation_flagged_records']==1
    assert set(report['documents'])=={'train','validation','test'}

def test_snapshot_tamper_fails_before_training(tmp_path):
    db,out=prepare(tmp_path)
    with (out/'validation.jsonl').open('a') as f:f.write('{}\n')
    with pytest.raises(ValueError):audit_module.audit(db,out)

def test_source_approval_revocation_invalidates_snapshot(tmp_path):
    db,out=prepare(tmp_path)
    with CorpusStore(db) as store:store.set_source_status('approved','rejected')
    with pytest.raises(ValueError):audit_module.audit(db,out)
