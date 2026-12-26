"""Merge provenance databases and index exact candidate duplicates.

This module never approves sources, deletes text, or creates a training split.
The exact index includes review candidates and is not a training-admission gate.
Near duplicates and book/edition identity require separate review.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sqlite3

from .snapshot import _OpenCC, _canonical_for_exact
from .sources import (rebuild_kanripo_prepared, is_kanripo_paragraph_child,
                      kanripo_heading_index, check_kanripo_heading,
                      kanripo_paragraph_preparation_version)


SOURCES = ('source_id', 'url', 'revision', 'license_name', 'status', 'metadata', 'created_at')
DOCUMENTS = ('doc_id', 'source_id', 'record_id', 'work_id', 'original_text',
    'clean_text', 'original_sha256', 'clean_sha256', 'pipeline_version', 'flags',
    'metadata', 'is_quarantined', 'created_at')
INDEX_VERSION = 'classical-exact-index-v2'


def _path(path):
    result = Path(path).resolve(strict=True)
    if not result.is_file():
        raise ValueError('an existing SQLite database file is required')
    return result


def _connect(path, *, readonly=False):
    conn = sqlite3.connect(path.as_uri() + ('?mode=ro' if readonly else '?mode=rw'),
        uri=True, isolation_level=None, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA foreign_keys=ON')
    return conn


def _json(value, expected, label):
    try:
        result = json.loads(value)
    except (TypeError, ValueError) as error:
        raise ValueError('invalid JSON: ' + label) from error
    if not isinstance(result, expected):
        raise ValueError('invalid JSON shape: ' + label)
    return result


def _schema(conn):
    for table, columns in [('sources', SOURCES), ('documents', DOCUMENTS)]:
        actual = tuple(r['name'] for r in conn.execute('PRAGMA table_info(' + table + ')'))
        if actual != columns:
            raise ValueError('unsupported provenance schema: ' + table)


def _has_table(conn, name):
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (name,)).fetchone() is not None


def _quality_identity(conn):
    """Use the shared validator so admission and exact indexing agree."""
    from .quality import validate_quality
    report = validate_quality(conn)
    if report is None:
        return None
    return {key: report[key] for key in (
        'rule_version', 'quality_identity', 'annotation_rows', 'excluded_rows')}


def _identity(row, columns):
    return tuple(_json(row[c], dict if c == 'metadata' else list, c)
                 if c in ('flags', 'metadata') else row[c]
                 for c in columns if c != 'created_at')


def _source_identity(conn):
    h = hashlib.sha256()
    counts = {}
    for row in conn.execute('SELECT * FROM sources ORDER BY source_id'):
        if row['status'] not in ('review', 'approved', 'rejected'):
            raise ValueError('invalid source status: ' + row['source_id'])
        counts[row['status']] = counts.get(row['status'], 0) + 1
        data = dict(zip(SOURCES[:-1], _identity(row, SOURCES)))
        h.update(json.dumps(data, ensure_ascii=False, sort_keys=True,
            separators=(',', ':')).encode('utf-8') + b'\n')
    return h.hexdigest(), counts


def _audit(conn):
    _schema(conn)
    if conn.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
        raise ValueError('SQLite quick_check failed')
    if conn.execute('PRAGMA foreign_key_check').fetchone() is not None:
        raise ValueError('provenance foreign-key violation')
    source_ids = {r[0] for r in conn.execute('SELECT source_id FROM sources')}
    source_identity, statuses = _source_identity(conn)

    @lru_cache(maxsize=32)
    def parent_body(parent_id):
        row = conn.execute('SELECT * FROM documents WHERE doc_id=?', (parent_id,)).fetchone()
        if row is None or _json(row['flags'], list, 'parent flags') != ['provenance_only']:
            raise ValueError('missing provenance parent: ' + str(parent_id))
        metadata = _json(row['metadata'], dict, 'parent metadata')
        if row['clean_text'] is not None or 'parent_doc_id' in metadata:
            raise ValueError('invalid original provenance parent')
        body = rebuild_kanripo_prepared(row['original_text'], row['pipeline_version'], metadata)
        if hashlib.sha256(body.encode()).hexdigest() != metadata.get('prepared_sha256'):
            raise ValueError('parent prepared-body hash mismatch: ' + parent_id)
        layout = kanripo_heading_index(row['original_text'], body, row['pipeline_version'], metadata)
        return body, row['source_id'], row['work_id'], row['pipeline_version'], layout, row['record_id']

    rows = parents = paragraphs = 0
    # Keep normal source-file paragraph records adjacent so the bounded parent
    # cache parses each large prepared body once instead of per shuffled child.
    for row in conn.execute('SELECT * FROM documents ORDER BY source_id,record_id,pipeline_version'):
        rows += 1
        if row['source_id'] not in source_ids:
            raise ValueError('document source is missing')
        if not isinstance(row['original_text'], str):
            raise ValueError('original text must be Unicode')
        if hashlib.sha256(row['original_text'].encode()).hexdigest() != row['original_sha256']:
            raise ValueError('original text hash mismatch: ' + row['doc_id'])
        clean = row['clean_text']
        clean_sha = hashlib.sha256(clean.encode()).hexdigest() if isinstance(clean, str) else None
        if (clean is not None and not isinstance(clean, str)) or clean_sha != row['clean_sha256']:
            raise ValueError('clean text hash mismatch: ' + row['doc_id'])
        flags = _json(row['flags'], list, 'document flags')
        metadata = _json(row['metadata'], dict, 'document metadata')
        if any(not isinstance(f, str) for f in flags) or row['is_quarantined'] != bool(flags):
            raise ValueError('document quarantine/flags mismatch')
        stable_id = hashlib.sha256(json.dumps([row['source_id'], row['record_id'],
            row['pipeline_version']], ensure_ascii=False, sort_keys=True,
            separators=(',', ':')).encode()).hexdigest()
        if stable_id != row['doc_id']:
            raise ValueError('document ID does not match immutable identity')
        if 'provenance_only' in flags:
            parents += 1
            parent_body(row['doc_id'])
        declared_child = is_kanripo_paragraph_child(row['record_id'], row['pipeline_version'], flags)
        if declared_child:
            kanripo_paragraph_preparation_version(row['pipeline_version'])
        if declared_child or 'parent_doc_id' in metadata:
            paragraphs += 1
            pid = metadata.get('parent_doc_id')
            if not isinstance(pid, str):
                raise ValueError('invalid parent document ID')
            body, source_id, work_id, pipeline, layout, parent_record = parent_body(pid)
            offsets = metadata.get('prepared_offsets')
            if (not isinstance(offsets, list) or len(offsets) != 2 or
                    any(type(x) is not int for x in offsets)):
                raise ValueError('invalid paragraph prepared offsets')
            start, end = offsets
            if (not 0 <= start < end <= len(body) or body[start:end] != row['original_text'] or
                    source_id != row['source_id'] or work_id != row['work_id'] or
                    pipeline != row['pipeline_version']):
                raise ValueError('paragraph provenance mismatch: ' + row['doc_id'])
            check_kanripo_heading(layout, parent_record, row['record_id'], metadata, flags, start, end)
    return dict(passed=True, documents=rows, original_parents=parents,
        derived_paragraphs=paragraphs, sources=len(source_ids), sources_by_status=statuses,
        source_identity=source_identity, all_text_hashes_verified=True,
        parent_body_hashes_and_offsets_verified=True)


def audit_database(database):
    """Read-only text, foreign-key and paragraph-provenance audit."""
    conn = _connect(_path(database), readonly=True)
    try:
        conn.execute('BEGIN')
        return _audit(conn)
    finally:
        conn.close()


def merge_database(target, incoming):
    """Atomically merge into an existing disposable target copy.

    Both input databases must use CorpusStore's exact source/document schema.
    Same identities may recur only with identical content and provenance;
    timestamps are historical and are not used to resolve conflicts.
    """
    target, incoming = _path(target), _path(incoming)
    if os.path.samefile(target, incoming):
        raise ValueError('target and incoming must be different database files')
    destination = _connect(target)
    source = _connect(incoming, readonly=True)
    try:
        destination.execute('BEGIN IMMEDIATE')
        source.execute('BEGIN')
        _audit(destination)
        _audit(source)
        added = {}
        for table, columns, key in [('sources', SOURCES, 'source_id'),
                                    ('documents', DOCUMENTS, 'doc_id')]:
            count = 0
            query = 'SELECT * FROM ' + table + ' WHERE ' + key + '=?'
            insert = ('INSERT INTO ' + table + ' (' + ','.join(columns) + ') VALUES (' +
                ','.join('?' for _ in columns) + ')')
            for row in source.execute('SELECT * FROM ' + table + ' ORDER BY ' + key):
                existing = destination.execute(query, (row[key],)).fetchone()
                if existing is not None:
                    if _identity(existing, columns) != _identity(row, columns):
                        raise ValueError('immutable ' + table + ' conflict: ' + row[key])
                    continue
                destination.execute(insert, tuple(row[c] for c in columns))
                count += 1
            added[table] = count
        # All documents now exist, including parents that may sort after children.
        result = _audit(destination)
        if any(added.values()):
            if _has_table(destination, 'exact_fingerprints'):
                destination.execute('DELETE FROM exact_fingerprints')
                destination.execute("INSERT OR REPLACE INTO exact_index_metadata(key,value) VALUES ('state','stale')")
            if _has_table(destination, 'quality_audit_metadata'):
                destination.execute("INSERT OR REPLACE INTO quality_audit_metadata(key,value) VALUES ('state','stale')")
        destination.commit()
        return dict(merged_sources=added['sources'], merged_documents=added['documents'],
            target_audit=result, incoming=str(incoming), target=str(target),
            source_statuses_changed=False)
    except BaseException:
        destination.rollback()
        raise
    finally:
        source.close()
        destination.close()


def build_exact_index(database, *, progress_every=10000):
    """Index canonical exact candidates; do not approve or remove any record.

    Fingerprints reuse the snapshot implementation. The only in-memory text is
    the current document; SQLite stages groups and representative selection.
    """
    if type(progress_every) is not int or progress_every < 0:
        raise ValueError('progress_every must be a nonnegative integer')
    path = _path(database)
    conn = _connect(path)
    try:
        conn.execute('BEGIN IMMEDIATE')
        audit = _audit(conn)
        quality = _quality_identity(conn)
        cc = _OpenCC()
        conn.execute('CREATE TEMP TABLE fingerprint_stage(doc_id TEXT PRIMARY KEY, '
            'canonical_sha256 TEXT NOT NULL,status TEXT NOT NULL,clean_chars INTEGER NOT NULL,'
            'canonical_chars INTEGER NOT NULL)')
        total = 0
        input_hash = hashlib.sha256(audit['source_identity'].encode())
        input_hash.update(json.dumps(quality, sort_keys=True, separators=(',', ':')).encode() + b'\n')
        quality_join = 'JOIN quality_annotations q USING(doc_id) ' if quality is not None else ''
        quality_where = 'AND q.candidate_excluded=0 ' if quality is not None else ''
        sql = ("SELECT d.doc_id,d.clean_text,d.clean_sha256,s.status FROM documents d "
            "JOIN sources s USING(source_id) " + quality_join + "WHERE s.status IN ('approved','review') "
            "AND d.is_quarantined=0 AND d.clean_text IS NOT NULL AND d.clean_text!='' " +
            quality_where + "ORDER BY d.doc_id")
        for row in conn.execute(sql):
            canonical = _canonical_for_exact(row['clean_text'], cc)
            if not canonical:
                raise ValueError('empty canonical candidate: ' + row['doc_id'])
            fingerprint = hashlib.sha256(canonical.encode()).hexdigest()
            conn.execute('INSERT INTO fingerprint_stage VALUES (?,?,?,?,?)',
                (row['doc_id'], fingerprint, row['status'], len(row['clean_text']), len(canonical)))
            input_hash.update(json.dumps([row['doc_id'], row['clean_sha256'], row['status']],
                separators=(',', ':')).encode() + b'\n')
            total += 1
            if progress_every and total % progress_every == 0:
                print('EXACT_INDEX_PROGRESS', total, flush=True)
        conn.execute('CREATE INDEX temp.fingerprint_stage_hash ON fingerprint_stage(canonical_sha256)')
        conn.execute("CREATE TEMP TABLE fingerprint_groups AS SELECT canonical_sha256, "
            "COALESCE(MIN(CASE WHEN status='approved' THEN doc_id END),MIN(doc_id)) AS representative_doc_id "
            "FROM fingerprint_stage GROUP BY canonical_sha256")
        conn.execute('CREATE UNIQUE INDEX temp.fingerprint_groups_hash ON fingerprint_groups(canonical_sha256)')
        conn.execute('CREATE TABLE IF NOT EXISTS exact_fingerprints('
            'doc_id TEXT PRIMARY KEY REFERENCES documents(doc_id),canonical_sha256 TEXT NOT NULL,'
            'representative_doc_id TEXT NOT NULL REFERENCES documents(doc_id),status TEXT NOT NULL,'
            'clean_chars INTEGER NOT NULL,canonical_chars INTEGER NOT NULL)')
        conn.execute('CREATE INDEX IF NOT EXISTS exact_fingerprints_hash ON exact_fingerprints(canonical_sha256)')
        conn.execute('CREATE INDEX IF NOT EXISTS exact_fingerprints_representative ON exact_fingerprints(representative_doc_id)')
        conn.execute('DELETE FROM exact_fingerprints')
        conn.execute('INSERT INTO exact_fingerprints SELECT f.doc_id,f.canonical_sha256,'
            'g.representative_doc_id,f.status,f.clean_chars,f.canonical_chars FROM fingerprint_stage f '
            'JOIN fingerprint_groups g USING(canonical_sha256)')
        conn.execute('DROP VIEW IF EXISTS exact_duplicate_groups')
        conn.execute('CREATE VIEW exact_duplicate_groups AS SELECT canonical_sha256,'
            'representative_doc_id,COUNT(*) AS copies FROM exact_fingerprints '
            'GROUP BY canonical_sha256,representative_doc_id HAVING COUNT(*)>1')
        conn.execute('DROP VIEW IF EXISTS exact_unique_candidates')
        conn.execute('CREATE VIEW exact_unique_candidates AS SELECT d.*,f.canonical_sha256,'
            'f.status AS source_status FROM exact_fingerprints f JOIN documents d USING(doc_id) '
            'WHERE f.doc_id=f.representative_doc_id')
        groups, chars, canonical_chars = conn.execute('SELECT COUNT(*),COALESCE(SUM(clean_chars),0),'
            'COALESCE(SUM(canonical_chars),0) FROM exact_fingerprints '
            'WHERE doc_id=representative_doc_id').fetchone()
        statuses = {row['status']: dict(candidate_rows=row['n'], candidate_clean_characters=row['chars'])
            for row in conn.execute('SELECT status,COUNT(*) n,SUM(clean_chars) chars '
                'FROM exact_fingerprints GROUP BY status')}
        for row in conn.execute('SELECT status,COUNT(*) n,SUM(clean_chars) chars FROM exact_fingerprints '
                'WHERE doc_id=representative_doc_id GROUP BY status'):
            statuses[row['status']].update(unique_rows=row['n'],unique_clean_characters=row['chars'])
        for value in statuses.values():
            value.setdefault('unique_rows', 0)
            value.setdefault('unique_clean_characters', 0)
        result = dict(version=INDEX_VERSION, state='ready', candidate_rows=total,
            unique_groups=groups, exact_duplicate_rows=total-groups,
            unique_clean_characters=chars, unique_canonical_characters=canonical_chars,
            sources_by_status= audit['sources_by_status'], candidates_by_status=statuses,
            source_identity=audit['source_identity'], input_identity=input_hash.hexdigest(),
            quality_audit_applied=quality is not None,
            quality_identity=quality['quality_identity'] if quality is not None else None,
            quality_rule_version=quality['rule_version'] if quality is not None else None,
            quality_annotation_rows=quality['annotation_rows'] if quality is not None else 0,
            quality_excluded_rows=quality['excluded_rows'] if quality is not None else 0,
            representative_policy='approved before review, then lexicographic doc_id',
            training_admission_changed=False, near_dedup_performed=False)
        conn.execute('CREATE TABLE IF NOT EXISTS exact_index_metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL)')
        conn.execute('DELETE FROM exact_index_metadata')
        conn.executemany('INSERT INTO exact_index_metadata VALUES (?,?)',
            [('state','ready'),('report',json.dumps(result,ensure_ascii=False,sort_keys=True))])
        conn.commit()
        return result
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()
