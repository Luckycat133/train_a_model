"""Read-only invariant audit of a sealed snapshot against the provenance database."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import unicodedata
import sys
from functools import lru_cache
from opencc import OpenCC

# Keep the documented direct-script invocation usable from outside the checkout.
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.corpus.sources import (rebuild_kanripo_prepared, is_kanripo_paragraph_child,
                                kanripo_heading_index, check_kanripo_heading,
                                kanripo_paragraph_preparation_version)

def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def audit(database, snapshot):
    database = Path(database).resolve()
    snapshot = Path(snapshot).resolve()
    manifest = json.loads((snapshot / 'manifest.json').read_text())
    if not manifest['snapshot'] == 'classical-training-snapshot-v1':
        raise ValueError("validation failed: manifest['snapshot'] == 'classical-training-snapshot-v1'")
    cc = OpenCC('t2s')
    seen = {}
    groups = {}
    works = {}
    fingerprints = {}
    counts = {}
    chars = {}
    conn = sqlite3.connect(database.as_uri() + '?mode=ro', uri=True)
    @lru_cache(maxsize=128)
    def parent_body(parent_id):
        parent = conn.execute('SELECT original_text,metadata,source_id,work_id,flags,pipeline_version,record_id FROM documents WHERE doc_id=?',(parent_id,)).fetchone()
        if parent is None or json.loads(parent[4]) != ['provenance_only']:
            raise ValueError('missing provenance parent')
        body = rebuild_kanripo_prepared(parent[0],parent[5],json.loads(parent[1]))
        if hashlib.sha256(body.encode()).hexdigest()!=json.loads(parent[1])['prepared_sha256']:
            raise ValueError('parent prepared-body hash mismatch')
        layout = kanripo_heading_index(parent[0], body, parent[5], json.loads(parent[1]))
        return body,parent[2],parent[3],parent[5],layout,parent[6]
    try:
        if not conn.execute('PRAGMA quick_check').fetchone()[0] == 'ok':
            raise ValueError("validation failed: conn.execute('PRAGMA quick_check').fetchone()[0] == 'ok'")
        registry = {s['source_id']: s for s in manifest['source_registry']}
        for sid, s in registry.items():
            row = conn.execute('SELECT url,revision,license_name,status FROM sources WHERE source_id=?', (sid,)).fetchone()
            if not row == (s['url'], s['revision'], s['license_name'], 'approved'):
                raise ValueError(sid)
        for split in ('train', 'validation', 'test'):
            p = snapshot / f'{split}.jsonl'
            if not sha(p) == manifest['files'][split]['sha256']:
                raise ValueError(split)
            counts[split] = chars[split] = 0
            with p.open() as f:
                for line in f:
                    d = json.loads(line)
                    did = d['doc_id']
                    text = d['text']
                    if not (did not in seen and d['split'] == split):
                        raise ValueError(did)
                    seen[did] = split
                    row = conn.execute('SELECT d.clean_text,d.clean_sha256,d.work_id,d.source_id,d.pipeline_version,d.is_quarantined,s.status FROM documents d JOIN sources s USING(source_id) WHERE doc_id=?', (did,)).fetchone()
                    if not row == (text, d['clean_sha256'], d['work_id'], d['source_id'], d['pipeline_version'], 0, 'approved'):
                        raise ValueError(did)
                    original, metadata, record_id = conn.execute('SELECT original_text,metadata,record_id FROM documents WHERE doc_id=?',(did,)).fetchone()
                    metadata = json.loads(metadata)
                    declared_child = is_kanripo_paragraph_child(record_id,d['pipeline_version'])
                    if declared_child:
                        kanripo_paragraph_preparation_version(d['pipeline_version'])
                    if declared_child or 'parent_doc_id' in metadata:
                        pid = metadata.get('parent_doc_id')
                        if not isinstance(pid, str):
                            raise ValueError('invalid parent document ID')
                        body,source_id,work_id,pipeline,layout,parent_record = parent_body(pid)
                        offsets = metadata.get('prepared_offsets')
                        if (not isinstance(offsets, list) or len(offsets) != 2 or
                                any(type(x) is not int for x in offsets)):
                            raise ValueError('invalid paragraph prepared offsets')
                        start,end = offsets
                        if (not 0 <= start < end <= len(body) or original != body[start:end] or
                                source_id != d['source_id'] or work_id != d['work_id'] or
                                pipeline != d['pipeline_version']):
                            raise ValueError('paragraph provenance mismatch: '+did)
                        # A sealed sample must always be admissible under the recorded policy.
                        check_kanripo_heading(layout, parent_record, record_id, metadata, (), start, end)
                    if not d['source_id'] in registry:
                        raise ValueError("validation failed: d['source_id'] in registry")
                    if not hashlib.sha256(text.encode()).hexdigest() == d['clean_sha256']:
                        raise ValueError(did)
                    if not not any((x in text for x in ('【译文】', '【譯文】', '白話譯文', '现代汉语翻译', '译文：', '譯文：', '译文:', '譯文:'))):
                        raise ValueError(did)
                    canonical = ''.join((c for c in unicodedata.normalize('NFC', cc.convert(text)) if not c.isspace() and unicodedata.category(c)[0] not in 'PZ'))
                    fp = hashlib.sha256(canonical.encode()).hexdigest()
                    if not fp not in fingerprints:
                        raise ValueError(('duplicate retained', did, fingerprints.get(fp)))
                    fingerprints[fp] = did
                    for mapping, key in ((groups, d['split_group']), (works, d['work_id'])):
                        if key:
                            if not (key not in mapping or mapping[key] == split):
                                raise ValueError(('split leakage', key))
                            mapping[key] = split
                    counts[split] += 1
                    chars[split] += len(text)
            if not counts[split] == manifest['files'][split]['count']:
                raise ValueError("validation failed: counts[split] == manifest['files'][split]['count']")
            if not chars[split] == manifest['files'][split]['chars']:
                raise ValueError("validation failed: chars[split] == manifest['files'][split]['chars']")
        quarantined = conn.execute('SELECT COUNT(*) FROM documents WHERE is_quarantined=1').fetchone()[0]
        modern = conn.execute("SELECT COUNT(*) FROM documents WHERE flags LIKE '%modern_translation%'").fetchone()[0]
        return {'audit': 'classical-snapshot-invariants-v1', 'passed': True, 'snapshot_sha256': sha(snapshot / 'manifest.json'), 'database_sha256': sha(database), 'documents': counts, 'characters': chars, 'quarantined_records': quarantined, 'modern_translation_flagged_records': modern, 'checks': ['database quick_check', 'all file hashes and counts', 'all rows match approved unquarantined database source, pipeline and text SHA', 'source registry matches database', 'no duplicate canonical text retained', 'no work/split_group crosses partitions', 'no known modern translation markers'], 'limitations': ['Heuristic cleaning does not establish philological correctness.', 'MinHash candidate recall is probabilistic; this audit does not prove exhaustive near-duplicate detection.', 'The catalogue is not a completeness guarantee for all classical texts.']}
    finally:
        conn.close()
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--db', required=True)
    p.add_argument('--snapshot', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    result = audit(a.db, a.snapshot)
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(result, ensure_ascii=False))
