"""Rebuildable review annotations over immutable classical-corpus documents.

The audit never edits sources, text, existing cleaning flags, or quarantine.
Unknown named entities and explicit missing-glyph placeholders are exclusion
candidates. Clear standalone contents/volume records are structural candidates;
old commentary, short poems, and merely mentioning a volume are not rejected.
This is a conservative rule audit, not a language-quality approval.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
from html.entities import html5
import json
from pathlib import Path
import re
import sqlite3

RULE_VERSION = 'classical-quality-v1'
# One row for every document with non-null clean_text, including empty strings.
ANNOTATION_COLUMNS = ('doc_id', 'clean_sha256', 'rule_version', 'flags', 'reasons',
    'candidate_excluded')
_ENTITY = re.compile(r'&([A-Za-z][A-Za-z0-9_.:\-]*);')
_GAIJI = re.compile(r'(?:KR[0-9A-Za-z]+|ZX-[0-9A-Za-z]+)\Z', re.I)
_NUMERAL = r'(?:[0-9]+|[一二三四五六七八九十百千〇零壹貳贰參叁肆伍陸陆柒捌玖兩两廿卅卌]+|[上中下首末])'
_VOLUME = r'[卷巻](?:第)?' + _NUMERAL + r'(?:之' + _NUMERAL + r')?'
_STRUCTURAL_MARKER = re.compile(r'[卷巻終终]|目[錄录]')
_ENTRY = re.compile(r'(?:' + _VOLUME + r'|第' + _NUMERAL + r'[章篇回卷][^，。！？；：]{0,30}'
    r'|[^，。！？；：()（）]{1,36}第' + _NUMERAL + r'|[^，。！？；：()（）]{1,24}' + _NUMERAL + r')\Z')


def _dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def _json(value, expected, label):
    try:
        result = json.loads(value)
    except (TypeError, ValueError) as error:
        raise ValueError('invalid quality JSON: ' + label) from error
    if not isinstance(result, expected):
        raise ValueError('invalid quality JSON shape: ' + label)
    return result


def _has_table(conn, name):
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
        (name,)).fetchone() is not None


def _schema(conn):
    columns = tuple(row[1] for row in conn.execute('PRAGMA table_info(quality_annotations)'))
    if columns != ANNOTATION_COLUMNS:
        raise ValueError('unsupported quality annotation schema')
    columns = tuple(row[1] for row in conn.execute('PRAGMA table_info(quality_audit_metadata)'))
    if columns != ('key', 'value'):
        raise ValueError('unsupported quality metadata schema')


def _quality_identity(conn):
    """Hash sorted decoded annotation rows; shared with independent consumers."""
    digest = hashlib.sha256()
    count = excluded = 0
    for row in conn.execute('SELECT ' + ','.join(ANNOTATION_COLUMNS) +
            ' FROM quality_annotations ORDER BY doc_id'):
        doc_id, clean_sha, version, flags_json, reasons_json, candidate = row
        flags = _json(flags_json, list, 'flags')
        reasons = _json(reasons_json, list, 'reasons')
        if any(not isinstance(x, str) for x in flags) or len(flags) != len(set(flags)):
            raise ValueError('invalid quality flags')
        if any(not isinstance(x, dict) for x in reasons):
            raise ValueError('invalid quality reasons')
        if (type(candidate) is not int or candidate not in (0, 1) or
                bool(candidate) != ('candidate_excluded' in flags)):
            raise ValueError('invalid quality candidate exclusion')
        if version != RULE_VERSION:
            raise ValueError('stale quality rule version; rerun quality audit')
        digest.update(_dump([doc_id, clean_sha, version, flags, reasons, candidate]).encode() + b'\n')
        count += 1
        excluded += candidate
    return digest.hexdigest(), count, excluded


def validate_quality(conn):
    """Read-only validate the complete, current overlay; return its report or None.

    Without an overlay, legacy consumers keep their prior behavior. A partial or
    stale overlay fails closed. The supplied connection may use tuples or Rows;
    no connection settings, transaction, or database contents are changed here.
    A caller doing subsequent reads should hold its own read transaction.
    """
    annotations = _has_table(conn, 'quality_annotations')
    metadata = _has_table(conn, 'quality_audit_metadata')
    if not annotations and not metadata:
        return None
    if not annotations or not metadata:
        raise ValueError('incomplete quality overlay; rerun quality audit')
    _schema(conn)
    state = conn.execute("SELECT value FROM quality_audit_metadata WHERE key='state'").fetchone()
    report_row = conn.execute("SELECT value FROM quality_audit_metadata WHERE key='report'").fetchone()
    if state is None or state[0] != 'ready' or report_row is None:
        raise ValueError('quality audit is stale; rerun quality audit')
    report = _json(report_row[0], dict, 'report')
    if report.get('rule_version') != RULE_VERSION:
        raise ValueError('stale quality rule version; rerun quality audit')
    missing = conn.execute('SELECT d.doc_id FROM documents d LEFT JOIN quality_annotations q '
        'ON q.doc_id=d.doc_id WHERE d.clean_text IS NOT NULL AND '
        '(q.doc_id IS NULL OR q.clean_sha256 IS NOT d.clean_sha256) LIMIT 1').fetchone()
    orphan = conn.execute('SELECT q.doc_id FROM quality_annotations q LEFT JOIN documents d '
        'ON d.doc_id=q.doc_id WHERE d.doc_id IS NULL OR d.clean_text IS NULL LIMIT 1').fetchone()
    if missing is not None or orphan is not None:
        raise ValueError('quality annotations are incomplete or have stale text hashes; rerun quality audit')
    identity, count, excluded = _quality_identity(conn)
    if (report.get('quality_identity') != identity or
            type(report.get('annotation_rows')) is not int or report['annotation_rows'] != count or
            type(report.get('excluded_rows')) is not int or report['excluded_rows'] != excluded):
        raise ValueError('quality identity or counts mismatch; rerun quality audit')
    return report


def _compact(text):
    return re.sub(r'\s+', '', text)


@lru_cache(maxsize=128)
def _book_patterns(title):
    # The fixed source's catalogue title and printed edition title differ for
    # this observed work. Keep this explicit rather than accepting any prefix.
    aliases = {'宋文鑒', '宋文鑑', '宋文鉴', '皇朝文鑒', '皇朝文鑑', '皇朝文鉴'}
    titles = aliases if title in aliases else ({title} if title else set())
    prefix = '(?:' + '|'.join(re.escape(t) for t in sorted(titles)) + ')?' if titles else ''
    volume = re.compile(prefix + _VOLUME + r'\Z')
    end = re.compile(prefix + r'(?:' + _VOLUME + r')?(?:[（(]?[終终][)）]?|[卷巻][終终]|全[書书][終终])\Z')
    contents = re.compile(prefix + r'目[錄录](?:[^，。！？；：]{0,24}[版本])?\Z')
    return titles, volume, end, contents


def _structural(text, book):
    """Use whole lines and known parent title, never arbitrary shortness/序."""
    lines = [(number, _compact(line)) for number, line in enumerate(text.splitlines(), 1)
        if line.strip()]
    if not lines:
        return [], [], False
    # Without these mandatory tokens, no book-specific structural regex can
    # match. Check compacted lines so whitespace inside 目 錄 remains equivalent.
    if not any(_STRUCTURAL_MARKER.search(line) for _, line in lines):
        if len(lines) >= 4 and all(_ENTRY.fullmatch(line) for _, line in lines):
            return ['possible_contents'], [dict(flag='possible_contents',
                detail='Numbered lines without a contents heading; review only, retained as a candidate.',
                lines=[n for n, _ in lines])], False
        return [], [], False
    title = _compact(book) if isinstance(book, str) else ''
    titles, volume, end, contents = _book_patterns(title)
    # Only an explicit contents heading, optionally followed by an edition name
    # ending in 版/本, establishes an exclusion candidate. Numbered lines alone
    # are review hints, since short verse can also end in numerals.
    headings = [(n, line) for n, line in lines if contents.fullmatch(line)]
    entries = [(n, line) for n, line in lines if _ENTRY.fullmatch(line)]
    non_heading = [(n, line) for n, line in lines if not contents.fullmatch(line)]
    explicit_contents = bool(headings) and all(_ENTRY.fullmatch(line) for _, line in non_heading)
    inferred_contents = not headings and len(entries) >= 4 and len(entries) == len(lines)
    flags, reasons = [], []
    if explicit_contents or inferred_contents:
        flags.append('possible_contents')
        reasons.append(dict(flag='possible_contents', detail=('Explicit contents heading with only enumerated entries.' if explicit_contents else
                'Numbered lines without a contents heading; review only, retained as a candidate.'),
            lines=[n for n, _ in lines]))
    volume_lines = [(n, line) for n, line in lines if volume.fullmatch(line)]
    end_lines = [(n, line) for n, line in lines if end.fullmatch(line)]
    for flag, matches in [('volume_heading', volume_lines), ('volume_end', end_lines)]:
        if matches:
            flags.append(flag)
            reasons.append(dict(flag=flag, detail='Entire line matches a volume marker; mixed body is retained.',
                lines=[n for n, _ in matches], examples=[line for _, line in matches[:3]]))
    # A separate known book-title line is allowed; no author/preface guesswork.
    pure_volume = bool(volume_lines or end_lines) and all(
        volume.fullmatch(line) or end.fullmatch(line) or line in titles
        for _, line in lines)
    return flags, reasons, bool(explicit_contents or pure_volume)


def _annotate(text, book):
    flags, reasons, candidate = [], [], False
    entities = defaultdict(Counter)
    for match in _ENTITY.finditer(text):
        name = match.group(1)
        if name + ';' in html5:
            continue
        flag = 'unresolved_gaiji' if _GAIJI.fullmatch(name) else 'unresolved_entity'
        entities[flag][match.group(0)] += 1
    for flag in sorted(entities):
        counts = entities[flag]
        flags.append(flag)
        reasons.append(dict(flag=flag, detail='Unknown named entity preserved verbatim; glyph resolution required.',
            occurrences=sum(counts.values()), tokens=sorted(counts)[:10], unique_tokens=len(counts)))
        candidate = True
    placeholders = text.count('⬤')
    if placeholders:
        flags.append('placeholder_review')
        reasons.append(dict(flag='placeholder_review', detail='U+2B24 may denote a missing glyph; verify the source edition.',
            token='⬤', occurrences=placeholders))
        candidate = True
    structural_flags, structural_reasons, structural_candidate = _structural(text, book)
    flags.extend(structural_flags)
    reasons.extend(structural_reasons)
    candidate = candidate or structural_candidate
    if candidate:
        flags.append('candidate_excluded')
        reasons.append(dict(flag='candidate_excluded', detail='Derived exclusion candidate only; original text and flags are unchanged.'))
    return flags, reasons, int(candidate)


def audit_quality(path, *, sample_limit=5):
    """Stream clean documents into an atomic, idempotent review overlay.

    Every clean-text hash is checked before annotating. The replacement table and
    metadata become visible together; errors preserve the previous overlay and
    exact index. Successful rebuilds invalidate any existing exact index.
    Returns bounded per-flag samples and complete rule counts, not approval.
    """
    if type(sample_limit) is not int or not 0 <= sample_limit <= 100:
        raise ValueError('sample_limit must be an integer from 0 to 100')
    database = Path(path).resolve(strict=True)
    if not database.is_file():
        raise ValueError('an existing SQLite database file is required')
    conn = sqlite3.connect(database.as_uri() + '?mode=rw', uri=True,
        isolation_level=None, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute('PRAGMA foreign_keys=ON')
    try:
        conn.execute('BEGIN IMMEDIATE')
        required = {'doc_id', 'record_id', 'source_id', 'clean_text', 'clean_sha256', 'metadata'}
        if not required.issubset({row[1] for row in conn.execute('PRAGMA table_info(documents)')}):
            raise ValueError('unsupported documents schema for quality audit')
        conn.execute('CREATE TABLE IF NOT EXISTS quality_annotations('
            'doc_id TEXT PRIMARY KEY REFERENCES documents(doc_id),clean_sha256 TEXT NOT NULL,'
            'rule_version TEXT NOT NULL,flags TEXT NOT NULL,reasons TEXT NOT NULL,'
            'candidate_excluded INTEGER NOT NULL CHECK(candidate_excluded IN(0,1)))')
        conn.execute('CREATE TABLE IF NOT EXISTS quality_audit_metadata('
            'key TEXT PRIMARY KEY,value TEXT NOT NULL)')
        _schema(conn)
        conn.execute('DELETE FROM quality_annotations')

        @lru_cache(maxsize=32)
        def parent_book(parent_id):
            row = conn.execute('SELECT metadata FROM documents WHERE doc_id=?', (parent_id,)).fetchone()
            if row is None:
                raise ValueError('quality audit cannot resolve parent: ' + str(parent_id))
            metadata = _json(row[0], dict, 'parent metadata')
            return metadata.get('book') or metadata.get('title')

        counts, samples = Counter(), defaultdict(list)
        annotated = excluded = flagged = clean_chars = excluded_chars = 0
        for row in conn.execute('SELECT doc_id,source_id,record_id,clean_text,clean_sha256,metadata '
                'FROM documents WHERE clean_text IS NOT NULL ORDER BY doc_id'):
            text = row['clean_text']
            if not isinstance(text, str) or hashlib.sha256(text.encode()).hexdigest() != row['clean_sha256']:
                raise ValueError('clean text hash mismatch: ' + row['doc_id'])
            metadata = _json(row['metadata'], dict, 'document metadata')
            book = metadata.get('book') or metadata.get('title')
            if not book and metadata.get('parent_doc_id'):
                parent_id = metadata['parent_doc_id']
                if not isinstance(parent_id, str):
                    raise ValueError('invalid parent document ID for quality audit')
                book = parent_book(parent_id)
            flags, reasons, candidate = _annotate(text, book)
            conn.execute('INSERT INTO quality_annotations VALUES (?,?,?,?,?,?)',
                (row['doc_id'], row['clean_sha256'], RULE_VERSION, _dump(flags), _dump(reasons), candidate))
            annotated += 1
            flagged += bool(flags)
            excluded += candidate
            clean_chars += len(text)
            excluded_chars += candidate * len(text)
            counts.update(flags)
            for flag in flags:
                if len(samples[flag]) < sample_limit:
                    samples[flag].append(dict(doc_id=row['doc_id'], source_id=row['source_id'],
                        record_id=row['record_id'], clean_sha256=row['clean_sha256'],
                        preview=text[:200], flags=flags, candidate_excluded=bool(candidate)))
        identity, identity_rows, identity_excluded = _quality_identity(conn)
        assert (identity_rows, identity_excluded) == (annotated, excluded)
        result = dict(rule_version=RULE_VERSION, state='ready', quality_identity=identity,
            annotation_rows=annotated, excluded_rows=excluded, flagged_rows=flagged,
            clean_characters=clean_chars, excluded_clean_characters=excluded_chars,
            flags=dict(sorted(counts.items())), samples=dict(sorted(samples.items())),
            original_documents_changed=False, source_statuses_changed=False,
            language_quality_approved=False)
        conn.execute('DELETE FROM quality_audit_metadata')
        conn.executemany('INSERT INTO quality_audit_metadata VALUES (?,?)',
            [('state', 'ready'), ('report', _dump(result))])
        validate_quality(conn)
        if _has_table(conn, 'exact_fingerprints'):
            conn.execute('DELETE FROM exact_fingerprints')
            conn.execute('CREATE TABLE IF NOT EXISTS exact_index_metadata('
                'key TEXT PRIMARY KEY,value TEXT NOT NULL)')
            conn.execute("INSERT OR REPLACE INTO exact_index_metadata(key,value) VALUES ('state','stale')")
        conn.commit()
        return result
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()
