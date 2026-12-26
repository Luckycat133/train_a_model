"""Regression gates for derived review annotations; no production corpus writes."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3

import pytest

ROOT = Path(__file__).parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location('quality_test_' + name,
        ROOT / 'src' / 'corpus' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


quality = load('quality')
CorpusStore = load('store').CorpusStore


def corpus(path, texts, *, book='初學記'):
    ids = []
    with CorpusStore(path) as store:
        store.add_source('s', url='https://example.org/fixed', revision='fixed',
            license_name='review', status='review')
        parent = store.ingest(source_id='s', record_id='parent', work_id='book',
            original_text='原始古籍', clean_text=None, pipeline_version='test',
            flags=['provenance_only'], metadata={'book': book})
        for index, text in enumerate(texts):
            ids.append(store.ingest(source_id='s', record_id=str(index), work_id='book',
                original_text=text, clean_text=text, pipeline_version='test',
                metadata={'parent_doc_id': parent}))
    return ids


def annotations(path):
    with sqlite3.connect(path) as conn:
        return {r[0]: dict(clean_sha256=r[1], rule_version=r[2], flags=json.loads(r[3]),
            reasons=json.loads(r[4]), candidate_excluded=r[5]) for r in conn.execute(
            'SELECT doc_id,clean_sha256,rule_version,flags,reasons,candidate_excluded '
            'FROM quality_annotations ORDER BY doc_id')}


def originals(path):
    with sqlite3.connect(path) as conn:
        return [conn.execute('SELECT * FROM ' + t + ' ORDER BY 1').fetchall()
            for t in ('sources', 'documents')]


def test_real_zx_miss_kr_and_unknown_entity_preserved(tmp_path):
    texts = ['孔以玉虬&ZX-111ab1;漏水入兩壺', '簴雕&KR1667;業升堂',
        '異本&UNKNOWN.foo;未解', '天地&amp;玄黃 &lt; &nbsp; &NotEqualTilde; &#19968;']
    db = tmp_path / 'data.db'
    ids = corpus(db, texts)
    before = originals(db)
    result = quality.audit_quality(db)
    rows = annotations(db)
    assert 'unresolved_gaiji' in rows[ids[0]]['flags']
    assert 'unresolved_gaiji' in rows[ids[1]]['flags']
    assert 'unresolved_entity' in rows[ids[2]]['flags']
    assert [rows[i]['candidate_excluded'] for i in ids] == [1, 1, 1, 0]
    assert rows[ids[3]]['flags'] == []
    assert '&ZX-111ab1;' in json.dumps(rows[ids[0]]['reasons'])
    assert originals(db) == before
    assert result['annotation_rows'] == 4 and result['excluded_rows'] == 3


def test_placeholder_short_poem_and_body_mentions_are_not_metadata(tmp_path):
    texts = ['牛缺以無⬤招患', '春眠不覺曉\n處處聞啼鳥\n夜來風雨聲\n花落知多少',
        '古文有序，今讀卷第一而論其義，非止卷終而已。', '短歌', '(古注/此為舊注)學而時習之']
    db = tmp_path / 'data.db'
    ids = corpus(db, texts)
    quality.audit_quality(db)
    rows = annotations(db)
    assert rows[ids[0]]['candidate_excluded'] == 1
    assert 'placeholder_review' in rows[ids[0]]['flags']
    assert all(rows[i]['flags'] == [] for i in ids[1:])


def test_only_clear_contents_and_whole_volume_records_are_excluded(tmp_path):
    texts = ['初學記目錄\n卷一\n天第一\n地第二',
        '鏡九\n鏡臺十\n舟十一\n車十二\n燈十三\n燭十四',
        '初學記卷第十一', '初學記卷第十一(終)',
        '天地玄黃\n初學記卷第十一', '初學記卷第十一\n天地玄黃',
        '天下之書雖有卷一，其道一也', '天地卷一', '序曰古之君子有四德']
    db = tmp_path / 'data.db'
    ids = corpus(db, texts)
    quality.audit_quality(db)
    rows = annotations(db)
    assert 'possible_contents' in rows[ids[0]]['flags']
    assert 'possible_contents' in rows[ids[1]]['flags']
    assert 'volume_heading' in rows[ids[2]]['flags']
    assert 'volume_end' in rows[ids[3]]['flags']
    assert [rows[i]['candidate_excluded'] for i in ids] == [1, 0, 1, 1, 0, 0, 0, 0, 0]
    assert 'volume_heading' in rows[ids[4]]['flags']


def test_idempotent_complete_annotations_and_stable_identity(tmp_path):
    db = tmp_path / 'data.db'
    corpus(db, ['天地玄黃', '', '幽人&ZX-111ab1;不語'])
    original = originals(db)
    first = quality.audit_quality(db, sample_limit=1)
    rows = annotations(db)
    second = quality.audit_quality(db, sample_limit=1)
    assert first == second and rows == annotations(db)
    assert originals(db) == original
    with sqlite3.connect(db) as conn:
        assert quality.validate_quality(conn) == first
        identity = hashlib.sha256()
        for row in conn.execute('SELECT * FROM quality_annotations ORDER BY doc_id'):
            value = [row[0], row[1], row[2], json.loads(row[3]), json.loads(row[4]), row[5]]
            identity.update(json.dumps(value, ensure_ascii=False, sort_keys=True,
                separators=(',', ':')).encode() + b'\n')
        assert first['quality_identity'] == identity.hexdigest()
    assert first['annotation_rows'] == 3


def test_failed_rebuild_rolls_back_annotations_metadata_and_index(tmp_path):
    db = tmp_path / 'data.db'
    ids = corpus(db, ['天地玄黃', '玄鳥&ZX-111ab1;'])
    quality.audit_quality(db)
    before = annotations(db)
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE exact_fingerprints(doc_id TEXT PRIMARY KEY)')
        conn.execute('INSERT INTO exact_fingerprints VALUES (?)', (ids[0],))
        conn.execute('CREATE TABLE exact_index_metadata(key TEXT PRIMARY KEY,value TEXT)')
        conn.execute("INSERT INTO exact_index_metadata VALUES ('state','ready')")
        metadata = conn.execute('SELECT * FROM quality_audit_metadata ORDER BY key').fetchall()
        # Even if this row is encountered last, earlier derived writes must roll back.
        conn.execute('UPDATE documents SET clean_sha256=? WHERE doc_id=(SELECT MAX(doc_id) FROM '
            'documents WHERE clean_text IS NOT NULL)', ('corrupt',))
    with pytest.raises(ValueError, match='clean text hash'):
        quality.audit_quality(db)
    assert annotations(db) == before
    with sqlite3.connect(db) as conn:
        assert conn.execute('SELECT * FROM quality_audit_metadata ORDER BY key').fetchall() == metadata
        assert conn.execute('SELECT * FROM exact_fingerprints').fetchall() == [(ids[0],)]
        assert conn.execute("SELECT value FROM exact_index_metadata WHERE key='state'").fetchone()[0] == 'ready'


def test_successful_rebuild_invalidates_index_atomically(tmp_path):
    db = tmp_path / 'data.db'
    ids = corpus(db, ['天地玄黃'])
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE exact_fingerprints(doc_id TEXT PRIMARY KEY)')
        conn.execute('INSERT INTO exact_fingerprints VALUES (?)', (ids[0],))
        conn.execute('CREATE TABLE exact_index_metadata(key TEXT PRIMARY KEY,value TEXT)')
        conn.execute("INSERT INTO exact_index_metadata VALUES ('state','ready')")
    quality.audit_quality(db)
    with sqlite3.connect(db) as conn:
        assert conn.execute('SELECT COUNT(*) FROM exact_fingerprints').fetchone()[0] == 0
        assert conn.execute("SELECT value FROM exact_index_metadata WHERE key='state'").fetchone()[0] == 'stale'


@pytest.mark.parametrize('mutation', [
    "UPDATE quality_audit_metadata SET value='stale' WHERE key='state'",
    'DELETE FROM quality_annotations WHERE rowid=(SELECT MIN(rowid) FROM quality_annotations)',
    "UPDATE quality_annotations SET clean_sha256='different'",
    "UPDATE quality_annotations SET rule_version='older'",
    "UPDATE quality_annotations SET flags='[]',candidate_excluded=0,reasons='[]'",
    "UPDATE documents SET clean_sha256='changed' WHERE clean_text IS NOT NULL",
])
def test_stale_or_tampered_annotations_refused_read_only(tmp_path, mutation):
    db = tmp_path / 'data.db'
    corpus(db, ['天地&ZX-111ab1;'])
    quality.audit_quality(db)
    with sqlite3.connect(db) as conn:
        conn.execute(mutation)
    before = db.read_bytes()
    with sqlite3.connect(db) as conn:
        with pytest.raises(ValueError):
            quality.validate_quality(conn)
    assert db.read_bytes() == before


def test_without_annotations_validation_is_optional_and_missing_path_not_created(tmp_path):
    db = tmp_path / 'data.db'
    corpus(db, ['天地玄黃'])
    with sqlite3.connect(db) as conn:
        assert quality.validate_quality(conn) is None
    missing = tmp_path / 'missing.db'
    with pytest.raises(FileNotFoundError):
        quality.audit_quality(missing)
    assert not missing.exists()


def test_numeric_verse_without_contents_heading_remains_a_candidate(tmp_path):
    db = tmp_path / 'verse.db'
    ids = corpus(db, ['把酒問青天一\n明月照江心二\n孤舟逢夜雨三\n往事付浮雲四'])
    quality.audit_quality(db)
    row = annotations(db)[ids[0]]
    assert row['candidate_excluded'] == 0
    assert 'candidate_excluded' not in row['flags']


@pytest.mark.parametrize('book,text', [
    ('宋文鑒', '皇朝文鑑巻第十六'),
    ('武林舊事', '武林舊事巻三'),
    ('皇朝文鑑', '皇朝文鑑巻第十六'),
])
def test_actual_maki_volume_variant_and_edition_alias(tmp_path, book, text):
    db = tmp_path / 'volumes.db'
    ids = corpus(db, [text, '今論' + text + '之義，學者宜審。'], book=book)
    quality.audit_quality(db)
    rows = annotations(db)
    assert rows[ids[0]]['candidate_excluded'] == 1
    assert 'volume_heading' in rows[ids[0]]['flags']
    assert rows[ids[1]]['flags'] == []


def test_existing_old_commentary_quarantine_is_unchanged(tmp_path):
    db = tmp_path / 'commentary.db'
    ids = corpus(db, ['(左傳曰邾隱公來朝子貢觀焉/以禮觀之二君皆有死亡焉)'])
    with sqlite3.connect(db) as conn:
        conn.execute('UPDATE documents SET flags=?,is_quarantined=1 WHERE doc_id=?',
            (json.dumps(['collation_dense', 'conservative_isolate']), ids[0]))
    before = originals(db)
    quality.audit_quality(db)
    assert originals(db) == before
    assert annotations(db)[ids[0]]['flags'] == []


def test_failed_first_audit_rolls_back_new_overlay_tables(tmp_path):
    db = tmp_path / 'broken.db'
    corpus(db, ['天地玄黃'])
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE documents SET clean_sha256='broken' WHERE clean_text IS NOT NULL")
    with pytest.raises(ValueError, match='clean text hash'):
        quality.audit_quality(db)
    with sqlite3.connect(db) as conn:
        assert quality.validate_quality(conn) is None
        assert not conn.execute("SELECT name FROM sqlite_master WHERE name LIKE 'quality_%'").fetchall()


@pytest.mark.parametrize('table', ['quality_annotations', 'quality_audit_metadata'])
def test_one_sided_overlay_is_refused(tmp_path, table):
    db = tmp_path / 'partial.db'
    corpus(db, ['天地玄黃'])
    with sqlite3.connect(db) as conn:
        conn.execute('CREATE TABLE ' + table + '(placeholder TEXT)')
        with pytest.raises(ValueError, match='incomplete quality overlay'):
            quality.validate_quality(conn)


@pytest.mark.parametrize('text,book,expected', [
    ('一去二三里\n煙村四五家\n亭臺六七座\n八九十枝花', '含卷字的書名', ([], [], 0)),
    ('\n短歌一\n短歌二\n\n短歌三\n短歌四\n', '詩集', (
        ['possible_contents'], [dict(flag='possible_contents',
            detail='Numbered lines without a contents heading; review only, retained as a candidate.',
            lines=[2, 3, 5, 6])], 0)),
    ('初學記目　錄\n卷一\n天第一\n地第二', '初學記', (
        ['possible_contents', 'volume_heading', 'candidate_excluded'], [
            dict(flag='possible_contents', detail='Explicit contents heading with only enumerated entries.',
                lines=[1, 2, 3, 4]),
            dict(flag='volume_heading', detail='Entire line matches a volume marker; mixed body is retained.',
                lines=[2], examples=['卷一']),
            dict(flag='candidate_excluded',
                detail='Derived exclusion candidate only; original text and flags are unchanged.')], 1)),
    ('短歌一\n短歌二\n短歌三', '目錄', ([], [], 0)),
])
def test_structural_review_output_keeps_exact_reasons_and_line_positions(text, book, expected):
    assert quality._annotate(text, book) == expected
