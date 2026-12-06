"""Snapshot admission cannot bypass catalogue quality overlays."""
import pytest
from src.corpus.store import CorpusStore
from src.corpus.quality import audit_quality
from src.corpus.snapshot import export_snapshot


def make(path):
    with CorpusStore(path) as store:
        for sid in ['approved', 'review']:
            store.add_source(sid, url='https://example.org/'+sid, revision='r1', license_name='CC0', status=sid)
        for sid, rid, text in [('approved','good','學而時習之，不亦說乎。'),
                               ('approved','gaiji','學而&ZX-111ab1;時習之。'),
                               ('review','good','天地玄黃，宇宙洪荒。')]:
            store.ingest(source_id=sid, record_id=rid, work_id=sid, original_text=text,
                clean_text=text, pipeline_version='classical-clean-v2')
    return path


def test_admission_excludes_gaiji_but_search_retains_original_and_review(tmp_path):
    db = make(tmp_path/'corpus.db')
    audit_quality(db)
    with CorpusStore(db) as store:
        assert [r['record_id'] for r in store.iter_documents(admitted_only=True)] == ['good']
        assert len(list(store.iter_documents())) == 3
        assert len(store.search('&ZX-111ab1;')) == 1
        assert len(store.search('宇宙洪荒')) == 1
    # Supply enough independent works for the exporter's nonempty split gate.
    with CorpusStore(db) as store:
        for i in range(300):
            text = '君子和而不同，學文第' + str(i) + '章。'
            store.ingest(source_id='approved', record_id='extra-'+str(i), work_id='work-'+str(i),
                original_text=text,clean_text=text,pipeline_version='classical-clean-v2')
    audit_quality(db)
    with CorpusStore(db) as store:
        report = export_snapshot(store, tmp_path/'snapshot', near_dedup=False)
    # The sealed output itself must never contain the placeholder.
    text = ''.join(p.read_text() for p in (tmp_path/'snapshot').rglob('*.jsonl'))
    assert '&ZX-' not in text
    assert '宇宙洪荒' not in text
    assert '學而時習之' in text


def test_new_document_invalidates_quality_admission(tmp_path):
    db = make(tmp_path/'corpus.db')
    audit_quality(db)
    with CorpusStore(db) as store:
        store.ingest(source_id='approved', record_id='later', work_id='new',
            original_text='君子不器。',clean_text='君子不器。',pipeline_version='classical-clean-v2')
        with pytest.raises(ValueError):
            list(store.iter_documents(admitted_only=True))


def test_legacy_database_without_overlay_retains_sealed_contract(tmp_path):
    db = make(tmp_path/'corpus.db')
    with CorpusStore(db) as store:
        assert len(list(store.iter_documents(admitted_only=True))) == 2


def test_source_status_change_invalidates_exact_without_invalidating_quality(tmp_path):
    from src.corpus.merge import build_exact_index
    import sqlite3
    db = make(tmp_path/'corpus.db')
    audit_quality(db)
    build_exact_index(db,progress_every=0)
    with CorpusStore(db) as store:
        store.set_source_status('approved','rejected')
        assert list(store.iter_documents(admitted_only=True)) == []
    with sqlite3.connect(db) as conn:
        assert conn.execute('select count(*) from exact_unique_candidates').fetchone()[0] == 0
        assert conn.execute("select value from exact_index_metadata where key='state'").fetchone()[0] == 'stale'
        assert conn.execute("select value from quality_audit_metadata where key='state'").fetchone()[0] == 'ready'


def test_ingest_invalidates_both_layers_but_idempotent_ingest_retains_them(tmp_path):
    from src.corpus.merge import build_exact_index
    import sqlite3
    db = make(tmp_path/'corpus.db')
    audit_quality(db)
    build_exact_index(db,progress_every=0)
    with CorpusStore(db) as store:
        store.ingest(source_id='approved',record_id='good',work_id='approved',
            original_text='學而時習之，不亦說乎。',clean_text='學而時習之，不亦說乎。',pipeline_version='classical-clean-v2')
    with sqlite3.connect(db) as conn:
        assert conn.execute("select value from exact_index_metadata where key='state'").fetchone()[0] == 'ready'
    with CorpusStore(db) as store:
        store.ingest(source_id='approved',record_id='new',work_id='new',
            original_text='君子不器。',clean_text='君子不器。',pipeline_version='classical-clean-v2')
    with sqlite3.connect(db) as conn:
        for table in ['exact_index_metadata','quality_audit_metadata']:
            assert conn.execute("select value from "+table+" where key='state'").fetchone()[0] == 'stale'
        assert conn.execute('select count(*) from exact_unique_candidates').fetchone()[0] == 0


def test_concurrent_ingest_after_validation_cannot_admit_unannotated_text(tmp_path,monkeypatch):
    import src.corpus.quality as quality
    import sqlite3
    db = make(tmp_path/'corpus.db')
    with sqlite3.connect(db) as conn:
        conn.execute('pragma journal_mode=WAL')
    audit_quality(db)
    validate = quality.validate_quality
    inserted = False
    def validate_then_write(conn):
        nonlocal inserted
        report = validate(conn)
        if not inserted:
            inserted = True
            with CorpusStore(db) as writer:
                writer.ingest(source_id='approved',record_id='racing',work_id='new',
                    original_text='漏檢&ZX-1118e9;正文。',clean_text='漏檢&ZX-1118e9;正文。',pipeline_version='classical-clean-v2')
        return report
    monkeypatch.setattr(quality,'validate_quality',validate_then_write)
    with CorpusStore(db) as store:
        rows = list(store.iter_documents(admitted_only=True))
    assert all(r['record_id'] != 'racing' for r in rows)


def test_metadata_only_quality_table_is_not_bypassed_by_admission(tmp_path):
    import sqlite3
    db = make(tmp_path/'corpus.db')
    with sqlite3.connect(db) as conn:
        conn.execute('create table quality_audit_metadata(key text primary key,value text)')
    with CorpusStore(db) as store:
        with pytest.raises(ValueError,match='incomplete quality overlay'):
            list(store.iter_documents(admitted_only=True))
