"""Opt-in preparation preserves physical prose lines without page paragraphs."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

from src.corpus.sources import (kanripo_records, ingest_tree, _ingest_paragraphs,
                                rebuild_kanripo_prepared)
from src.corpus.store import CorpusStore
from src.corpus.merge import audit_database, merge_database
from src.corpus.snapshot import export_snapshot

ROOT = Path(__file__).parents[1]
VERSION = 'kanripo-page-aware-v2'
PIPELINE = 'classical-clean-v2+kanripo-paragraph-page-aware-v2'
WITNESS = ('一定夫役以杜騷擾各鄉溝洫圩岸雖有長短廣狭不¶\n'
           '<pb:KR3d0007_WYG_014-16a>¶\n'
           '齊然不過為一圩之田而設也故田少則圩必小田多¶\n'
           '則圩必大而環圩之溝洫因之')


def source(tmp_path, body, *, crlf=False):
    root = tmp_path / 'KR3d0007'
    root.mkdir()
    raw = '#+TITLE: 農政全書\n' + body
    if crlf:
        raw = raw.replace('\n', '\r\n')
    (root / 'KR3d0007_014.txt').write_bytes(raw.encode())
    return root, raw


def records(db):
    with sqlite3.connect(db) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute('SELECT * FROM documents ORDER BY record_id')]


def ingest_records(db, record, sid='fixture', status='review'):
    with CorpusStore(db) as store:
        store.add_source(sid, url='https://example.org/'+sid, revision='fixed',
                         license_name='review', status=status)
        return _ingest_paragraphs(store, sid, record)


def test_real_page_witness_is_opt_in_and_legacy_identity_is_preserved(tmp_path):
    root, raw = source(tmp_path, WITNESS)
    old = next(kanripo_records(root))
    new = next(kanripo_records(root, page_aware=True))
    expected_old = WITNESS.replace('<pb:KR3d0007_WYG_014-16a>', '').replace('¶', '')
    assert old['prepared_text'] == expected_old
    assert old['original_text'] == raw == new['original_text']
    assert old['metadata'] == {'path':'KR3d0007_014.txt', 'book':'農政全書',
        'source_preprocessing':'mandoku header/page/line markers removed; body and original retained'}
    assert '不\n\n齊' in old['prepared_text']
    assert '不\n齊' in new['prepared_text']
    assert new['metadata']['source_preparation_version'] == VERSION
    old_db, new_db = tmp_path/'old.db', tmp_path/'new.db'
    assert ingest_records(old_db, old) == 3  # parent and two print pages
    assert ingest_records(new_db, new) == 2
    old_rows, new_rows = records(old_db), records(new_db)
    assert {r['pipeline_version'] for r in old_rows} == {'classical-clean-v2+kanripo-paragraph-v1'}
    old_parent = next(r for r in old_rows if r['record_id'].endswith('#original'))
    assert json.loads(old_parent['metadata']) == {**old['metadata'],
        'prepared_sha256':hashlib.sha256(expected_old.encode()).hexdigest()}
    expected_id = hashlib.sha256(json.dumps(['fixture','KR3d0007_014.txt#original',
        'classical-clean-v2+kanripo-paragraph-v1'],ensure_ascii=False,
        sort_keys=True,separators=(',', ':')).encode()).hexdigest()
    assert old_parent['doc_id'] == expected_id
    assert {r['pipeline_version'] for r in new_rows} == {PIPELINE}
    parent = next(r for r in new_rows if r['record_id'].endswith('#original'))
    child = next(r for r in new_rows if '#paragraph:' in r['record_id'])
    assert parent['original_sha256'] == hashlib.sha256(raw.encode()).hexdigest()
    metadata = json.loads(child['metadata'])
    start, end = metadata['prepared_offsets']
    assert child['original_text'] == new['prepared_text'][start:end]
    assert metadata['parent_doc_id'] == parent['doc_id']
    assert audit_database(old_db)['passed'] and audit_database(new_db)['passed']
    assert audit_database(new_db)['sources_by_status'] == {'review':1}
    with CorpusStore(new_db) as store:
        assert list(store.iter_documents(admitted_only=True)) == []


@pytest.mark.parametrize('body,expected,paragraphs', [
    ('甲¶\n<pb:x>¶\n乙', '甲\n乙', 1),
    ('甲\n\n<pb:x>¶\n乙', '甲\n\n乙', 2),
    ('甲\n<pb:x>¶\n\n乙', '甲\n\n乙', 2),
    ('甲\n <pb:x>¶ \t\n<pb:y>¶\n乙', '甲\n乙', 1),
    ('甲<pb:x>¶乙', '甲乙', 1),
    ('甲\n<pb:x>¶&KR0001;', '甲\n&KR0001;', 1),
    ('甲\n<pb:x>¶', '甲\n', 1),
    ('<pb:x>¶\n#+AUTHOR: 作者\n<pb:y>¶\n', '', 0),
    ('* 詩題\n天蒼蒼¶\n野茫茫¶\n\n* 算式\n甲＋乙＝丙\n一／二',
     '詩題\n天蒼蒼\n野茫茫\n\n算式\n甲＋乙＝丙\n一／二', 2),
    ('甲\n*\n\n乙', '甲\n\n\n乙', 2),
])
def test_only_marker_line_is_removed(tmp_path, body, expected, paragraphs):
    root, _ = source(tmp_path, body)
    record = next(kanripo_records(root, page_aware=True))
    assert record['prepared_text'] == expected
    db = tmp_path/'data.db'
    assert ingest_records(db, record) == paragraphs+1
    assert audit_database(db)['passed']
    if '&KR0001;' in expected:
        assert 'unresolved_gaiji' in record['flags']
        assert any('unresolved_gaiji' in json.loads(r['flags']) for r in records(db))


def test_crlf_raw_and_prepared_offsets_are_exact(tmp_path):
    root, raw = source(tmp_path, '甲¶\n<pb:x>¶\n乙\n\n丙\n丁', crlf=True)
    assert '\r' not in next(kanripo_records(root))['original_text']  # old universal newlines
    record = next(kanripo_records(root, page_aware=True))
    assert record['original_text'] == raw
    assert record['prepared_text'] == '甲\r\n乙\r\n\r\n丙\r\n丁'
    db = tmp_path/'data.db'
    assert ingest_records(db, record) == 3
    for row in records(db):
        meta = json.loads(row['metadata'])
        if 'parent_doc_id' in meta:
            a,b = meta['prepared_offsets']
            assert row['original_text'] == record['prepared_text'][a:b]
            assert '\r' not in row['clean_text']
            assert 'crlf_normalize' in {op['op'] for op in meta['operations']}
    assert audit_database(db)['passed']


@pytest.mark.parametrize('kind,paragraphs', [('poetry',True), ('niutrans',True), ('kanripo',False)])
def test_invalid_api_and_cli_flags_fail_before_source_or_database_access(tmp_path, kind, paragraphs):
    with CorpusStore(tmp_path/'api.db') as store:
        with pytest.raises(ValueError, match='page-aware.*Kanripo.*paragraph'):
            ingest_tree(store,kind,tmp_path/'missing',paragraphs=paragraphs,kanripo_page_aware=True)
        assert store.list_sources() == []
    db = tmp_path/'never-created'/'cli.db'
    cmd = [sys.executable,'-m','src.corpus','--db',str(db),'ingest','--kind',kind,
           '--root',str(tmp_path/'missing'),'--kanripo-page-aware']
    if paragraphs: cmd.append('--paragraphs')
    run = subprocess.run(cmd,cwd=ROOT,capture_output=True,text=True)
    assert run.returncode == 2 and 'page-aware' in run.stderr
    assert not db.exists() and not db.parent.exists()


def test_pinned_tree_ingestion_is_idempotent_and_versions_merge(tmp_path):
    root, _ = source(tmp_path, WITNESS)
    for args in [('init','-q'), ('add','.'),
                 ('-c','user.name=Fixture','-c','user.email=fixture@example.org','commit','-qm','fixture')]:
        subprocess.run(['git',*args],cwd=root,check=True,capture_output=True)
    old_db, new_db = tmp_path/'old.db', tmp_path/'new.db'
    with CorpusStore(old_db) as store:
        ingest_tree(store,'kanripo',root,paragraphs=True)
    with CorpusStore(new_db) as store:
        one=ingest_tree(store,'kanripo',root,paragraphs=True,kanripo_page_aware=True)
        two=ingest_tree(store,'kanripo',root,paragraphs=True,kanripo_page_aware=True)
        assert one == two and one['status'] == 'review'
    assert len(records(new_db)) == 2
    assert merge_database(old_db,new_db)['target_audit']['derived_paragraphs'] == 3
    assert audit_database(old_db)['original_parents'] == 2
    with CorpusStore(old_db) as store:
        store.set_source_status(one['source_id'],'approved')
        with pytest.raises(ValueError,match='mixed cleaning strategies within one source'):
            export_snapshot(store,tmp_path/'mixed')
    cli_db=tmp_path/'cli.db'
    run=subprocess.run([sys.executable,'-m','src.corpus','--db',str(cli_db),
        'ingest','--kind','kanripo','--root',str(root),'--paragraphs','--kanripo-page-aware'],
        cwd=ROOT,capture_output=True,text=True)
    assert run.returncode == 0,run.stderr
    assert json.loads(run.stdout)['records'] == 2
    assert audit_database(cli_db)['passed']


@pytest.mark.parametrize('pipeline,marker', [
    ('classical-clean-v2+kanripo-paragraph-v9',None),
    ('unknown-clean-prefix+kanripo-paragraph-v1',None),
    ('unknown-clean-prefix+kanripo-paragraph-page-aware-v2',VERSION),
    (None,None), (42,None), ([],None),
    ('classical-clean-v2+kanripo-paragraph-v1',VERSION),
    ('classical-clean-v2+kanripo-paragraph-page-aware-v2','unknown-v9'),
])
def test_unknown_or_conflicting_pipeline_dispatch_is_rejected(pipeline,marker):
    metadata={} if marker is None else {'source_preparation_version':marker}
    with pytest.raises(ValueError,match='preparation version'):
        rebuild_kanripo_prepared(WITNESS,pipeline,metadata)


def test_parent_child_pipeline_mismatch_cannot_pass_provenance(tmp_path):
    root, _ = source(tmp_path,WITNESS)
    db=tmp_path/'data.db'
    ingest_records(db,next(kanripo_records(root,page_aware=True)))
    with sqlite3.connect(db) as conn:
        did,sid,rid=conn.execute("SELECT doc_id,source_id,record_id FROM documents WHERE record_id LIKE '%#paragraph:%'").fetchone()
        legacy='classical-clean-v2+kanripo-paragraph-v1'
        new_id=hashlib.sha256(json.dumps([sid,rid,legacy],ensure_ascii=False,
            sort_keys=True,separators=(',', ':')).encode()).hexdigest()
        conn.execute('UPDATE documents SET pipeline_version=?,doc_id=? WHERE doc_id=?',(legacy,new_id,did))
    with pytest.raises(ValueError,match='paragraph provenance mismatch'):
        audit_database(db)


@pytest.mark.parametrize('marker', [None, 'unknown-v9', 'kanripo-legacy-v1'])
def test_v2_parent_missing_or_conflicting_version_fails_closed(tmp_path, marker):
    root, _ = source(tmp_path, WITNESS)
    db = tmp_path/'data.db'
    ingest_records(db,next(kanripo_records(root,page_aware=True)))
    with sqlite3.connect(db) as conn:
        did, encoded = conn.execute("SELECT doc_id,metadata FROM documents WHERE record_id LIKE '%#original'").fetchone()
        meta=json.loads(encoded)
        if marker is None: meta.pop('source_preparation_version')
        else: meta['source_preparation_version']=marker
        conn.execute('UPDATE documents SET metadata=? WHERE doc_id=?',(json.dumps(meta),did))
    with pytest.raises(ValueError,match='preparation version'):
        audit_database(db)


@pytest.mark.parametrize('page_aware', [False,True])
def test_sealed_snapshot_audit_replays_stored_version_and_direct_script(tmp_path,page_aware):
    root, _ = source(tmp_path,WITNESS)
    db,out=tmp_path/'data.db',tmp_path/'sealed'
    with CorpusStore(db) as store:
        store.add_source('base',url='https://example.org/base',revision='fixed',license_name='review',status='approved')
        for i in range(800):
            text='天地玄黃'+''.join(chr(0x4e00+int(x)) for x in f'{i:03}')+'宇宙洪荒'
            store.ingest(source_id='base',record_id=str(i),work_id='work'+str(i),
                original_text=text,clean_text=text,pipeline_version='classical-clean-v2')
        store.add_source('paragraph',url='https://example.org/p',revision='fixed',license_name='review',status='approved')
        _ingest_paragraphs(store,'paragraph',next(kanripo_records(root,page_aware=page_aware)))
        with store.transaction():export_snapshot(store,out)
    run=subprocess.run([sys.executable,str(ROOT/'scripts/audit_classical_snapshot.py'),
        '--db',str(db),'--snapshot',str(out),'--out',str(tmp_path/'audit.json')],
        cwd=tmp_path,capture_output=True,text=True)
    assert run.returncode == 0,run.stderr
    assert json.loads((tmp_path/'audit.json').read_text())['passed']
    spec=importlib.util.spec_from_file_location('page_audit',ROOT/'scripts/audit_classical_snapshot.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    with sqlite3.connect(db) as conn:
        did,encoded=conn.execute("SELECT doc_id,metadata FROM documents WHERE source_id='paragraph' AND record_id LIKE '%#original'").fetchone()
        meta=json.loads(encoded);meta['source_preparation_version']='unknown-v9'
        conn.execute('UPDATE documents SET metadata=? WHERE doc_id=?',(json.dumps(meta),did))
    with pytest.raises(ValueError,match='preparation version'):module.audit(db,out)


@pytest.mark.parametrize('page_aware', [False,True])
def test_same_unknown_prefix_in_parent_and_child_is_rejected_by_both_audits(tmp_path,page_aware):
    root, _=source(tmp_path,WITNESS)
    db,out=tmp_path/'unknown.db',tmp_path/'sealed'
    with CorpusStore(db) as store:
        store.add_source('base',url='https://example.org/base',revision='fixed',license_name='review',status='approved')
        for i in range(800):
            text='天地玄黃'+''.join(chr(0x4e00+int(x)) for x in f'{i:03}')+'宇宙洪荒'
            store.ingest(source_id='base',record_id=str(i),work_id='work'+str(i),
                original_text=text,clean_text=text,pipeline_version='classical-clean-v2')
        store.add_source('paragraph',url='https://example.org/p',revision='fixed',license_name='review',status='approved')
        _ingest_paragraphs(store,'paragraph',next(kanripo_records(root,page_aware=page_aware)))
    # Preserve every immutable identity and parent pointer consistently; a
    # parent/child mismatch or stale doc_id cannot mask unknown-version acceptance.
    with sqlite3.connect(db) as conn:
        rows=conn.execute('SELECT doc_id,source_id,record_id,pipeline_version,metadata FROM documents').fetchall()
        remap={}
        for did,sid,rid,pipeline,meta in rows:
            pipeline=pipeline.replace('classical-clean-v2','unknown-clean-prefix',1)
            new_id=hashlib.sha256(json.dumps([sid,rid,pipeline],ensure_ascii=False,
                sort_keys=True,separators=(',', ':')).encode()).hexdigest()
            remap[did]=new_id
            conn.execute('UPDATE documents SET doc_id=?,pipeline_version=? WHERE doc_id=?',(new_id,pipeline,did))
        for did,sid,rid,pipeline,encoded in rows:
            meta=json.loads(encoded)
            if 'parent_doc_id' in meta:
                meta['parent_doc_id']=remap[meta['parent_doc_id']]
                conn.execute('UPDATE documents SET metadata=? WHERE doc_id=?',(json.dumps(meta),remap[did]))
        assert conn.execute('PRAGMA foreign_key_check').fetchall() == []
        assert conn.execute("SELECT COUNT(DISTINCT pipeline_version) FROM documents WHERE source_id='paragraph'").fetchone()[0] == 1
    with CorpusStore(db) as store:
        with store.transaction():export_snapshot(store,out)
    with pytest.raises(ValueError,match='preparation version'):audit_database(db)
    target=tmp_path/'target.db'
    with CorpusStore(target):pass
    with pytest.raises(ValueError,match='preparation version'):merge_database(target,db)
    assert records(target) == []
    run=subprocess.run([sys.executable,str(ROOT/'scripts/audit_classical_snapshot.py'),
        '--db',str(db),'--snapshot',str(out),'--out',str(tmp_path/'audit.json')],
        cwd=tmp_path,capture_output=True,text=True)
    assert run.returncode == 1 and 'preparation version' in run.stderr
    assert not (tmp_path/'audit.json').exists()


@pytest.mark.parametrize('page_aware', [False,True])
@pytest.mark.parametrize('offsets', [[-4,4], [False,4], [0,True], [0], [0,4,4],
                                    '0:4', None, [0,5], [0,0], [0.0,4]])
def test_sealed_snapshot_rejects_db_only_offset_corruption(tmp_path,page_aware,offsets):
    root, _=source(tmp_path,'甲乙丙丁')
    db,out=tmp_path/'data.db',tmp_path/'sealed'
    with CorpusStore(db) as store:
        store.add_source('base',url='https://example.org/base',revision='fixed',license_name='review',status='approved')
        for i in range(800):
            text='天地玄黃'+''.join(chr(0x4e00+int(x)) for x in f'{i:03}')+'宇宙洪荒'
            store.ingest(source_id='base',record_id=str(i),work_id='work'+str(i),
                original_text=text,clean_text=text,pipeline_version='classical-clean-v2')
        store.add_source('paragraph',url='https://example.org/p',revision='fixed',license_name='review',status='approved')
        _ingest_paragraphs(store,'paragraph',next(kanripo_records(root,page_aware=page_aware)))
        with store.transaction():export_snapshot(store,out)
    frozen={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
    spec=importlib.util.spec_from_file_location('offset_audit',ROOT/'scripts/audit_classical_snapshot.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert audit_database(db)['passed'] and module.audit(db,out)['passed']
    with sqlite3.connect(db) as conn:
        row=conn.execute("SELECT doc_id,original_text,clean_text,metadata FROM documents WHERE source_id='paragraph' AND record_id LIKE '%#paragraph:%'").fetchone()
        did,original,clean,encoded=row
        meta=json.loads(encoded)
        assert original == clean == '甲乙丙丁' and meta['prepared_offsets'] == [0,4]
        meta['prepared_offsets']=offsets
        conn.execute('UPDATE documents SET metadata=? WHERE doc_id=?',(json.dumps(meta),did))
        assert conn.execute('SELECT original_text,clean_text FROM documents WHERE doc_id=?',(did,)).fetchone() == (original,clean)
    # Sealed manifest and split rows/text are untouched: only DB offsets change.
    assert frozen == {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
    message='invalid paragraph prepared offsets|paragraph provenance mismatch'
    with pytest.raises(ValueError,match=message):audit_database(db)
    with pytest.raises(ValueError,match=message):module.audit(db,out)
    if offsets == [-4,4]:
        run=subprocess.run([sys.executable,str(ROOT/'scripts/audit_classical_snapshot.py'),
            '--db',str(db),'--snapshot',str(out),'--out',str(tmp_path/'audit.json')],
            cwd=tmp_path,capture_output=True,text=True)
        assert run.returncode == 1 and 'paragraph provenance mismatch' in run.stderr
        assert not (tmp_path/'audit.json').exists()


@pytest.mark.parametrize('page_aware', [False,True])
@pytest.mark.parametrize('corruption', ['delete_parent','null_parent','list_parent',
    'number_parent','dict_parent','delete_offsets','unknown_pipeline_without_parent',
    'known_pipeline_without_record_marker','unknown_pipeline_without_record_marker',
    'record_marker_without_paragraph_pipeline'])
def test_declared_paragraph_cannot_drop_required_provenance(tmp_path,page_aware,corruption):
    root, _=source(tmp_path,'甲乙丙丁')
    db,out=tmp_path/'data.db',tmp_path/'sealed'
    with CorpusStore(db) as store:
        store.add_source('base',url='https://example.org/base',revision='fixed',license_name='review',status='approved')
        for i in range(800):
            text='天地玄黃'+''.join(chr(0x4e00+int(x)) for x in f'{i:03}')+'宇宙洪荒'
            store.ingest(source_id='base',record_id=str(i),work_id='work'+str(i),
                original_text=text,clean_text=text,pipeline_version='classical-clean-v2')
        store.add_source('paragraph',url='https://example.org/p',revision='fixed',license_name='review',status='approved')
        record=next(kanripo_records(root,page_aware=page_aware))
        _ingest_paragraphs(store,'paragraph',record)
        with store.transaction():export_snapshot(store,out)
    spec=importlib.util.spec_from_file_location('required_parent_audit',ROOT/'scripts/audit_classical_snapshot.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    assert audit_database(db)['passed'] and module.audit(db,out)['passed']
    if corruption in ('unknown_pipeline_without_parent','known_pipeline_without_record_marker',
                      'unknown_pipeline_without_record_marker','record_marker_without_paragraph_pipeline'):
        # Reuse a valid seal and point one sealed row at the consistently stored
        # unknown identity; hashes/counts are rebuilt before the corruption test.
        prefix='classical-clean-v2' if corruption == 'known_pipeline_without_record_marker' else 'unknown-clean-prefix'
        pipeline=prefix+('+kanripo-paragraph-page-aware-v2' if page_aware else '+kanripo-paragraph-v1')
        if corruption == 'record_marker_without_paragraph_pipeline':pipeline='classical-clean-v2'
        with sqlite3.connect(db) as conn:
            did,sid,rid,encoded=conn.execute("SELECT doc_id,source_id,record_id,metadata FROM documents WHERE source_id='paragraph' AND record_id LIKE '%#paragraph:%'").fetchone()
            if corruption.endswith('without_record_marker'):rid='derived-without-marker'
            new_id=hashlib.sha256(json.dumps([sid,rid,pipeline],ensure_ascii=False,
                sort_keys=True,separators=(',', ':')).encode()).hexdigest()
            meta=json.loads(encoded);meta.pop('parent_doc_id')
            conn.execute('UPDATE documents SET doc_id=?,record_id=?,pipeline_version=?,metadata=? WHERE doc_id=?',
                (new_id,rid,pipeline,json.dumps(meta),did))
        for split in ('train','validation','test'):
            path=out/(split+'.jsonl');lines=[json.loads(line) for line in path.read_text().splitlines()]
            for row in lines:
                if row['doc_id'] == did:row.update(doc_id=new_id,pipeline_version=pipeline)
            path.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in lines))
        manifest=json.loads((out/'manifest.json').read_text())
        for split in ('train','validation','test'):
            manifest['files'][split]['sha256']=hashlib.sha256((out/(split+'.jsonl')).read_bytes()).hexdigest()
        (out/'manifest.json').write_text(json.dumps(manifest))
    else:
        frozen={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
        with sqlite3.connect(db) as conn:
            did,encoded=conn.execute("SELECT doc_id,metadata FROM documents WHERE source_id='paragraph' AND record_id LIKE '%#paragraph:%'").fetchone()
            meta=json.loads(encoded)
            if corruption == 'delete_parent':meta.pop('parent_doc_id')
            elif corruption == 'delete_offsets':meta.pop('prepared_offsets')
            else:meta['parent_doc_id']={'null_parent':None,'list_parent':[],
                'number_parent':42,'dict_parent':{}}[corruption]
            conn.execute('UPDATE documents SET metadata=? WHERE doc_id=?',(json.dumps(meta),did))
        assert frozen == {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
    message='preparation version|parent document ID|invalid paragraph prepared offsets'
    with pytest.raises(ValueError,match=message):audit_database(db)
    with pytest.raises(ValueError,match=message):module.audit(db,out)
    target=tmp_path/'target.db'
    with CorpusStore(target):pass
    with pytest.raises(ValueError,match=message):merge_database(target,db)
    assert records(target) == []
    if corruption == 'delete_parent':
        run=subprocess.run([sys.executable,str(ROOT/'scripts/audit_classical_snapshot.py'),
            '--db',str(db),'--snapshot',str(out),'--out',str(tmp_path/'audit.json')],
            cwd=tmp_path,capture_output=True,text=True)
        assert run.returncode == 1 and 'invalid parent document ID' in run.stderr
        assert not (tmp_path/'audit.json').exists()
