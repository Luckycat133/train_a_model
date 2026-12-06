"""Real SQLite provenance merging and exact-index transaction regressions."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3

import pytest

from src.corpus.merge import audit_database, build_exact_index, merge_database
from src.corpus.store import CorpusStore


def database(path, sources):
    with CorpusStore(path) as store:
        for sid, status, docs in sources:
            store.add_source(sid,url='https://example.org/'+sid,revision='fixed',
                license_name='CC-BY-SA-4.0',status=status,metadata={'kind':'fixture'})
            for rid, text in docs:
                store.ingest(source_id=sid,record_id=rid,work_id=sid,
                    original_text=text,clean_text=text,pipeline_version='classical-clean-v2')
    return path


def logical(path):
    with sqlite3.connect(path) as c:
        rows={t:c.execute('SELECT * FROM '+t+' ORDER BY 1').fetchall() for t in ['sources','documents']}
    return hashlib.sha256(json.dumps(rows,ensure_ascii=False).encode()).hexdigest()


def mutate(path, sql, values=()):
    with sqlite3.connect(path) as c:c.execute(sql,values)


def test_cross_source_merge_is_idempotent_and_incoming_unchanged(tmp_path):
    target=database(tmp_path/'target.db',[('first','approved',[('1','學而時習之')])])
    incoming=database(tmp_path/'incoming.db',[('second','review',[('1','天地玄黃')])])
    incoming_sha=hashlib.sha256(incoming.read_bytes()).hexdigest()
    result=merge_database(target,incoming)
    assert result['merged_sources']==1 and result['merged_documents']==1
    assert result['target_audit']['sources_by_status']=={'approved':1,'review':1}
    state=logical(target)
    second=merge_database(target,incoming)
    assert second['merged_sources']==second['merged_documents']==0
    assert logical(target)==state
    assert hashlib.sha256(incoming.read_bytes()).hexdigest()==incoming_sha


@pytest.mark.parametrize('kind',['source_metadata','source_status','document_metadata','original_hash','clean_hash',
                                'valid_original_conflict','valid_clean_conflict'])
def test_conflicts_roll_back_even_preceding_source_inserts(tmp_path,kind):
    target=database(tmp_path/'target.db',[('z-existing','approved',[('1','學而時習之')])])
    incoming=database(tmp_path/'incoming.db',[
        ('a-new','review',[('1','天地玄黃')]),
        ('z-existing','approved',[('1','學而時習之')])])
    if kind=='source_metadata':
        mutate(incoming,"UPDATE sources SET metadata='{}' WHERE source_id='z-existing'")
    elif kind=='source_status':
        mutate(incoming,"UPDATE sources SET status='review' WHERE source_id='z-existing'")
    elif kind=='document_metadata':
        mutate(incoming,"UPDATE documents SET metadata='{\"edited\":true}' WHERE source_id='z-existing'")
    elif kind=='original_hash':
        mutate(incoming,"UPDATE documents SET original_text='改動原文' WHERE source_id='z-existing'")
    elif kind=='clean_hash':
        mutate(incoming,"UPDATE documents SET clean_sha256=? WHERE source_id='z-existing'",('0'*64,))
    elif kind=='valid_original_conflict':
        mutate(incoming,"UPDATE documents SET original_text=?,original_sha256=? WHERE source_id='z-existing'",
            ('異本文字',hashlib.sha256('異本文字'.encode()).hexdigest()))
    else:
        mutate(incoming,"UPDATE documents SET clean_text=?,clean_sha256=? WHERE source_id='z-existing'",
            ('異本文字',hashlib.sha256('異本文字'.encode()).hexdigest()))
    before=logical(target)
    with pytest.raises(ValueError):merge_database(target,incoming)
    assert logical(target)==before
    with sqlite3.connect(target) as c:
        assert not c.execute("SELECT 1 FROM sources WHERE source_id='a-new'").fetchone()
        assert c.execute("SELECT status FROM sources WHERE source_id='z-existing'").fetchone()[0]=='approved'


def paragraph_database(path):
    body='天地玄黃\n\n學而時習之'
    raw='#+TITLE: 測試古籍\n<pb:1>¶'+body
    with CorpusStore(path) as store:
        store.add_source('parent-source',url='https://example.org/source',revision='pinned',
            license_name='CC-BY-SA-4.0',status='review')
        parent=store.ingest(source_id='parent-source',record_id='file#original',work_id='book',
            original_text=raw,clean_text=None,pipeline_version='classical-clean-v2+kanripo-paragraph-v1',
            flags=['provenance_only'],metadata={'prepared_sha256':hashlib.sha256(body.encode()).hexdigest()})
        child=store.ingest(source_id='parent-source',record_id='file#paragraph:0:4',work_id='book',
            original_text=body[:4],clean_text=body[:4],pipeline_version='classical-clean-v2+kanripo-paragraph-v1',
            metadata={'parent_doc_id':parent,'prepared_offsets':[0,4]})
    return parent,child


def test_valid_parent_hash_and_offsets_preserved(tmp_path):
    target=database(tmp_path/'target.db',[])
    incoming=tmp_path/'paragraphs.db';parent,child=paragraph_database(incoming)
    result=merge_database(target,incoming)
    assert result['target_audit']['original_parents']==1
    assert result['target_audit']['derived_paragraphs']==1
    with sqlite3.connect(target) as c:
        metadata=json.loads(c.execute('SELECT metadata FROM documents WHERE doc_id=?',(child,)).fetchone()[0])
    assert metadata=={'parent_doc_id':parent,'prepared_offsets':[0,4]}


def test_review_source_is_never_upgraded_by_merge(tmp_path):
    target=database(tmp_path/'target.db',[('shared','review',[('1','學而時習之')])])
    incoming=database(tmp_path/'incoming.db',[('shared','approved',[('1','學而時習之')])])
    before=logical(target)
    with pytest.raises(ValueError,match='immutable sources conflict'):merge_database(target,incoming)
    assert logical(target)==before


def test_differing_timestamps_do_not_rewrite_original_provenance(tmp_path):
    target=database(tmp_path/'target.db',[('shared','review',[('1','學而時習之')])])
    incoming=database(tmp_path/'incoming.db',[('shared','review',[('1','學而時習之')])])
    mutate(incoming,"UPDATE sources SET created_at='2000-01-01'")
    mutate(incoming,"UPDATE documents SET created_at='2000-01-01'")
    before=logical(target)
    result=merge_database(target,incoming)
    assert result['merged_sources']==result['merged_documents']==0
    assert logical(target)==before


@pytest.mark.parametrize('kind',['missing_source','missing_parent','offset','parent_sha','wrong_work'])
def test_foreign_key_and_paragraph_corruption_refused(tmp_path,kind):
    target=database(tmp_path/'target.db',[('original','approved',[('1','既存原文')])])
    incoming=tmp_path/'paragraphs.db';parent,child=paragraph_database(incoming)
    if kind=='missing_source':
        mutate(incoming,'DELETE FROM sources')
    elif kind=='missing_parent':
        mutate(incoming,'DELETE FROM documents WHERE doc_id=?',(parent,))
    elif kind=='parent_sha':
        mutate(incoming,'UPDATE documents SET metadata=? WHERE doc_id=?',
            (json.dumps({'prepared_sha256':'0'*64}),parent))
    elif kind=='wrong_work':
        mutate(incoming,"UPDATE documents SET work_id='another-book' WHERE doc_id=?",(child,))
    else:
        mutate(incoming,'UPDATE documents SET metadata=? WHERE doc_id=?',
            (json.dumps({'parent_doc_id':parent,'prepared_offsets':[0,3]}),child))
    before=logical(target)
    with pytest.raises(ValueError):merge_database(target,incoming)
    assert logical(target)==before


def test_exact_index_preserves_originals_and_prefers_approved(tmp_path):
    path=database(tmp_path/'index.db',[
        ('a-review','review',[('1','学而时习之！'),('2','天地玄黄。')]),
        ('b-approved','approved',[('1','學而時習之。')]),
        ('c-rejected','rejected',[('1','不可納入索引')])])
    before=logical(path)
    with sqlite3.connect(path) as c:
        approved=c.execute("SELECT doc_id FROM documents WHERE source_id='b-approved'").fetchone()[0]
    result=build_exact_index(path,progress_every=0)
    assert result['candidate_rows']==3 and result['unique_groups']==2 and result['exact_duplicate_rows']==1
    assert result['training_admission_changed'] is False and result['near_dedup_performed'] is False
    assert result['quality_audit_applied'] is False and result['quality_identity'] is None
    with sqlite3.connect(path) as c:
        group=c.execute('SELECT representative_doc_id,copies FROM exact_duplicate_groups').fetchone()
        assert group==(approved,2)
        assert c.execute('SELECT COUNT(*) FROM exact_unique_candidates').fetchone()[0]==2
        first=c.execute('SELECT * FROM exact_fingerprints ORDER BY doc_id').fetchall()
    second=build_exact_index(path,progress_every=0)
    with sqlite3.connect(path) as c:
        assert c.execute('SELECT * FROM exact_fingerprints ORDER BY doc_id').fetchall()==first
    assert logical(path)==before and second==result


def test_exact_representative_stable_within_status_and_quarantine_excluded(tmp_path):
    path=database(tmp_path/'index.db',[
        ('review','review',[('a','天地玄黃'),('b','天地玄黃！')])])
    with CorpusStore(path) as store:
        store.ingest(source_id='review',record_id='isolated',work_id='review',
            original_text='天地玄黃',clean_text='天地玄黃',pipeline_version='classical-clean-v2',flags=['review_flag'])
    result=build_exact_index(path,progress_every=0)
    assert result['candidate_rows']==2
    with sqlite3.connect(path) as c:
        minimum=c.execute("SELECT MIN(doc_id) FROM documents WHERE is_quarantined=0").fetchone()[0]
        assert {r[0] for r in c.execute('SELECT representative_doc_id FROM exact_fingerprints')}=={minimum}


def test_merge_invalidates_existing_derived_index(tmp_path):
    target=database(tmp_path/'target.db',[('old','approved',[('1','天地玄黃')])])
    incoming=database(tmp_path/'incoming.db',[('new','review',[('1','宇宙洪荒')])])
    build_exact_index(target,progress_every=0)
    merge_database(target,incoming)
    with sqlite3.connect(target) as c:
        assert c.execute('SELECT COUNT(*) FROM exact_fingerprints').fetchone()[0]==0
        assert c.execute("SELECT value FROM exact_index_metadata WHERE key='state'").fetchone()[0]=='stale'
    assert build_exact_index(target,progress_every=0)['candidate_rows']==2


def test_index_failure_keeps_previous_index_and_source_tables(tmp_path):
    path=database(tmp_path/'index.db',[('source','review',[('1','天地玄黃')])])
    build_exact_index(path,progress_every=0)
    with CorpusStore(path) as store:
        store.ingest(source_id='source',record_id='punctuation',work_id='source',
            original_text='。。。',clean_text='。。。',pipeline_version='classical-clean-v2')
    with sqlite3.connect(path) as c:
        # Public mutation already invalidated the old index. A failed rebuild
        # must preserve that safe empty/stale state, not revive old candidates.
        previous=c.execute('SELECT * FROM exact_fingerprints').fetchall()
        assert previous == []
    before=logical(path)
    with pytest.raises(ValueError,match='empty canonical'):
        build_exact_index(path,progress_every=0)
    with sqlite3.connect(path) as c:
        assert c.execute('SELECT * FROM exact_fingerprints').fetchall()==previous
        assert c.execute("SELECT value FROM exact_index_metadata WHERE key='state'").fetchone()[0]=='stale'
    assert logical(path)==before


@pytest.mark.parametrize('alias',['same','symlink','hardlink'])
def test_same_database_alias_refused_without_changes(tmp_path,alias):
    path=database(tmp_path/'data.db',[('source','review',[('1','天地玄黃')])])
    other=tmp_path/'alias.db'
    if alias=='same':other=path
    elif alias=='symlink':other.symlink_to(path)
    else:os.link(path,other)
    before=hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match='different database files'):merge_database(path,other)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==before


def test_audit_read_only_and_corrupt_hash_rejected(tmp_path):
    path=database(tmp_path/'audit.db',[('source','review',[('1','天地玄黃')])])
    before=hashlib.sha256(path.read_bytes()).hexdigest()
    assert audit_database(path)['passed']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==before
    mutate(path,"UPDATE documents SET clean_sha256='broken'")
    with pytest.raises(ValueError,match='clean text hash'):audit_database(path)


def quality_overlay(path, excluded_record='2'):
    """Persist the documented overlay contract without changing source records."""
    from src.corpus.quality import RULE_VERSION
    with sqlite3.connect(path) as c:
        c.execute('CREATE TABLE quality_annotations(doc_id TEXT PRIMARY KEY,clean_sha256 TEXT,'
            'rule_version TEXT,flags TEXT,reasons TEXT,candidate_excluded INTEGER NOT NULL '
            'CHECK(candidate_excluded IN(0,1)))')
        c.execute('CREATE TABLE quality_audit_metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)')
        h=hashlib.sha256()
        total=excluded=0
        for doc_id,sha,rid in c.execute('SELECT doc_id,clean_sha256,record_id FROM documents '
                'WHERE clean_text IS NOT NULL ORDER BY doc_id').fetchall():
            exclude=int(rid==excluded_record)
            flags=['candidate_excluded'] if exclude else []
            reasons=[{'code':'fixture-quality-exclusion'}] if exclude else []
            values=[doc_id,sha,RULE_VERSION,flags,reasons,exclude]
            h.update(json.dumps(values,ensure_ascii=False,sort_keys=True,
                separators=(',',':')).encode()+b'\n')
            c.execute('INSERT INTO quality_annotations VALUES (?,?,?,?,?,?)',
                (doc_id,sha,RULE_VERSION,json.dumps(flags),json.dumps(reasons),exclude))
            total+=1
            excluded+=exclude
        identity=h.hexdigest()
        c.executemany('INSERT INTO quality_audit_metadata VALUES (?,?)',[
            ('state','ready'),('report',json.dumps({'rule_version':RULE_VERSION,
                'quality_identity':identity,'annotation_rows':total,'excluded_rows':excluded}))])
    return identity


def test_exact_quality_excludes_candidates_and_binds_identity(tmp_path):
    from src.corpus.quality import RULE_VERSION
    path=database(tmp_path/'quality.db',[('source','review',[
        ('1','天地玄黃'),('2','宇宙洪荒'),('3','天地玄黃！')])])
    before=logical(path)
    identity=quality_overlay(path)
    result=build_exact_index(path,progress_every=0)
    assert result['quality_audit_applied'] is True
    assert result['quality_identity']==identity and result['quality_rule_version']==RULE_VERSION
    assert result['quality_annotation_rows']==3 and result['quality_excluded_rows']==1
    assert result['candidate_rows']==2 and result['unique_groups']==1
    assert build_exact_index(path,progress_every=0)==result
    assert logical(path)==before


@pytest.mark.parametrize('kind',['stale','missing','sha','tampered_exclusion','version','orphan'])
def test_invalid_quality_refuses_reindex_and_preserves_prior_index(tmp_path,kind):
    path=database(tmp_path/'quality.db',[('source','review',[('1','天地玄黃'),('2','宇宙洪荒')])])
    quality_overlay(path)
    build_exact_index(path,progress_every=0)
    with sqlite3.connect(path) as c:
        previous=c.execute('SELECT * FROM exact_fingerprints').fetchall()
    if kind=='stale':mutate(path,"UPDATE quality_audit_metadata SET value='stale' WHERE key='state'")
    elif kind=='missing':mutate(path,'DELETE FROM quality_annotations WHERE doc_id=(SELECT MIN(doc_id) FROM documents)')
    elif kind=='sha':mutate(path,"UPDATE quality_annotations SET clean_sha256='broken'")
    elif kind=='tampered_exclusion':mutate(path,'UPDATE quality_annotations SET candidate_excluded=1-candidate_excluded')
    elif kind=='version':mutate(path,"UPDATE quality_annotations SET rule_version='another-version'")
    else:
        mutate(path,"INSERT INTO quality_annotations VALUES ('orphan','sha','test-quality-v1','[]','[]',0)")
    with pytest.raises(ValueError,match='quality'):
        build_exact_index(path,progress_every=0)
    with sqlite3.connect(path) as c:
        assert c.execute('SELECT * FROM exact_fingerprints').fetchall()==previous


def test_merge_invalidates_quality_before_reindex(tmp_path):
    target=database(tmp_path/'target.db',[('old','approved',[('1','天地玄黃')])])
    incoming=database(tmp_path/'incoming.db',[('new','review',[('1','宇宙洪荒')])])
    quality_overlay(target)
    build_exact_index(target,progress_every=0)
    merge_database(target,incoming)
    with sqlite3.connect(target) as c:
        assert c.execute("SELECT value FROM quality_audit_metadata WHERE key='state'").fetchone()[0]=='stale'
        assert c.execute('SELECT COUNT(*) FROM exact_fingerprints').fetchone()[0]==0
    with pytest.raises(ValueError,match='quality audit is stale'):
        build_exact_index(target,progress_every=0)


def test_real_quality_audit_and_exact_index_rebuild_contract(tmp_path):
    from src.corpus.quality import audit_quality
    path=database(tmp_path/'real-quality.db',[('source','review',[
        ('1','天地玄黃'),('2','原文&KR123abc;缺字'),('3','學而時習之')])])
    before=logical(path)
    quality=audit_quality(path)
    assert quality['excluded_rows']==1
    first=build_exact_index(path,progress_every=0)
    assert first['candidate_rows']==2 and first['quality_identity']==quality['quality_identity']
    audit_quality(path)
    with sqlite3.connect(path) as c:
        assert c.execute('SELECT COUNT(*) FROM exact_fingerprints').fetchone()[0]==0
        assert c.execute("SELECT value FROM exact_index_metadata WHERE key='state'").fetchone()[0]=='stale'
    assert build_exact_index(path,progress_every=0)==first
    assert logical(path)==before
