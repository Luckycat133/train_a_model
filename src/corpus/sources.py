"""Read pinned, local public-source trees. Never download or execute their code."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import re
import subprocess
try:
    from opencc import OpenCC
except ImportError:  # pragma: no cover
    OpenCC = None
from .cleaning import clean_text


class _FallbackOpenCC:
    def __init__(self, _config: str = "t2s") -> None:
        pass

    def convert(self, text: str) -> str:
        return text


CANONICAL = OpenCC('t2s') if OpenCC is not None else _FallbackOpenCC('t2s')
POETRY_DIRS = {'全唐诗','宋词','元曲','五代诗词','曹操诗集','楚辞','四书五经','论语','诗经','幽梦影','纳兰性德','蒙学'}
BOOK_ALIASES = {'daxue':'大学','zhongyong':'中庸','mengzi':'孟子','lunyu':'论语','shijing':'诗经','chuci':'楚辞','youmengying':'幽梦影','guwenguanzhi':'古文观止','qianziwen':'千字文','sanzijing-traditional':'三字经'}
BOOK_DIRS={'四书五经','论语','诗经','楚辞','幽梦影','蒙学'}
KANRIPO_LEGACY = 'kanripo-legacy-v1'
KANRIPO_PAGE_AWARE = 'kanripo-page-aware-v2'
HEADING_POLICY = 'kanripo-org-standalone-v1'
HEADING_FLAG = 'kanripo_heading_only'
KANRIPO_PARAGRAPH_VERSIONS = {
    'classical-clean-v2+kanripo-paragraph-v1': KANRIPO_LEGACY,
    'classical-clean-v2+kanripo-paragraph-page-aware-v2': KANRIPO_PAGE_AWARE,
}

def prepare_kanripo_text(raw, version=KANRIPO_LEGACY):
    """Replay explicit source preparation; legacy operations remain byte-stable.

    Page-aware preparation removes only standalone page-marker lines and their
    own line endings. It does not infer prose boundaries or join physical lines.
    Offsets into this result are Unicode character offsets, before clean_text.
    """
    if version not in (KANRIPO_LEGACY, KANRIPO_PAGE_AWARE):
        raise ValueError('unsupported Kanripo preparation version: '+str(version))
    body = re.sub(r'^#.*(?:\n|$)', '', raw, flags=re.M)
    if version == KANRIPO_PAGE_AWARE:
        body = re.sub(r'^[ \t]*<pb:[^>\r\n]+>[ \t¶]*(?:\r?\n|\Z)', '', body, flags=re.M)
    body = re.sub(r'<pb:[^>]+>', '', body).replace('¶', '')
    heading = r'^\*+\s*' if version == KANRIPO_LEGACY else r'^\*+[ \t]*'
    return re.sub(heading, '', body, flags=re.M)

def kanripo_paragraph_preparation_version(pipeline_version):
    """Resolve only complete, supported paragraph pipeline identities."""
    if not isinstance(pipeline_version, str):
        raise ValueError('unsupported Kanripo preparation version: pipeline identity must be a string')
    version = KANRIPO_PARAGRAPH_VERSIONS.get(pipeline_version)
    if version is None:
        raise ValueError('unsupported Kanripo preparation version')
    return version

def is_kanripo_paragraph_child(record_id, pipeline_version, flags=()):
    """Declared derived identity must not depend on optional metadata keys."""
    return ('#paragraph:' in record_id or
        (isinstance(pipeline_version, str) and
         re.search(r'(?:^|\+)kanripo-paragraph(?:-|$)', pipeline_version) is not None and
         flags != ['provenance_only']))

def rebuild_kanripo_prepared(raw, pipeline_version, metadata):
    """Fail closed on unknown or contradictory stored preparation identities."""
    version = kanripo_paragraph_preparation_version(pipeline_version)
    marker = metadata.get('source_preparation_version')
    if (version == KANRIPO_PAGE_AWARE and marker != version) or (
            version == KANRIPO_LEGACY and marker not in (None, version)):
        raise ValueError('unsupported or conflicting Kanripo preparation version')
    return prepare_kanripo_text(raw, version)

def identity(text):
    text=CANONICAL.convert(text)
    return re.sub(r'[\W_]+','',text,flags=re.UNICODE)

def work_id(book='',author='',title='',text=''):
    key=('book',identity(book)) if book else ('poem',identity(author),identity(title) or identity(text.splitlines()[0] if text else ''))
    return hashlib.sha256(json.dumps(key,ensure_ascii=False).encode()).hexdigest()

def revision(root):
    if subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=root,text=True).strip():
        raise ValueError('source tree differs from its pinned revision')
    return subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()

def safe_files(root,glob):
    root=Path(root).resolve()
    for f in sorted(root.rglob(glob)):
        if '.git' in f.relative_to(root).parts or f.is_symlink() or not f.is_file():continue
        if not f.resolve().is_relative_to(root):raise ValueError('source path escaped root')
        yield f

def poetry_records(root):
    root=Path(root).resolve()
    def walk(obj,path,idx='',author='',book=''):
        if isinstance(obj,list):
            for i,item in enumerate(obj):yield from walk(item,path,f'{idx}/{i}',author,book)
            return
        if not isinstance(obj,dict):raise ValueError(f'unrecognized poetry object {path}:{idx}')
        author=obj.get('author',author);author=author if isinstance(author,str) else ''
        raw=None
        for key in ('paragraphs','para','content'):
            value=obj.get(key)
            if isinstance(value,str):raw=value;break
            if isinstance(value,list) and all(isinstance(x,str) for x in value):raw='\n'.join(value);break
        if raw is None:
            for field in ('content','paragraphs','para'):
                if isinstance(obj.get(field),list) and any(isinstance(x,dict) for x in obj[field]):
                    for i,item in enumerate(obj[field]):
                        yield from walk(item,path,f'{idx}/{field}/{i}',author,book or obj.get('title',''))
                    return
            raw=json.dumps(obj,ensure_ascii=False,sort_keys=True)
            yield dict(record_id=f'{path}#{idx}',work_id=work_id(book,author,str(obj.get('title','')),raw),original_text=raw,prepared_text=raw,flags=['unrecognized_schema'],metadata={'path':path,'item_index':idx,'book':book,'author':author,'reason':'unrecognized original-text fields retained for review'})
            return
        title=obj.get('title') or obj.get('chapter') or ''
        if not isinstance(title,str):title=''
        # A tune name alone does not identify an individual ci poem.
        title=title or (raw.splitlines()[0] if raw else '')
        yield dict(record_id=f'{path}#{idx}',work_id=work_id(book,author,title,raw),original_text=raw,prepared_text=raw,metadata={'path':path,'item_index':idx,'title':title,'author':author,'book':book})
    for f in safe_files(root,'*.json'):
        rel=f.relative_to(root);parts=rel.parts
        if len(parts)<2 or parts[0] not in POETRY_DIRS:continue
        if any(x in ('error','rank','strains') for x in parts) or f.name.startswith(('author','intro')) or 'preface' in f.name or f.name in ('表面结构字.json','sanzijing-new.json'):continue
        book=BOOK_ALIASES.get(f.stem,f.stem) if parts[0] in BOOK_DIRS else ''
        obj=json.loads(f.read_text(encoding='utf-8'))
        blob=hashlib.sha256(f.read_bytes()).hexdigest()
        for r in walk(obj,str(rel),book=book):r['metadata']['source_blob_sha256']=blob;yield r

def niutrans_records(root):
    root=Path(root).resolve()
    for f in safe_files(root/'古文原文','text.txt'):
        rel=f.relative_to(root);book=rel.parts[1];raw=f.read_text(encoding='utf-8')
        yield dict(record_id=str(rel),work_id=work_id(book=book),original_text=raw,prepared_text=raw,metadata={'path':str(rel),'book':book,'chapter':'/'.join(rel.parts[2:-1])})

def kanripo_records(root, *, page_aware=False):
    root=Path(root).resolve()
    for f in safe_files(root,'*.txt'):
        if not re.fullmatch(r'KR\d[a-z]\d{4}_\d+\.txt',f.name):continue
        raw=f.read_bytes().decode('utf-8') if page_aware else f.read_text(encoding='utf-8')
        title=re.search(r'^#\+TITLE:\s*(.+)',raw,re.M)
        if not title:raise ValueError(f'missing Kanripo title {f}')
        book=title.group(1).strip()
        body=prepare_kanripo_text(raw, KANRIPO_PAGE_AWARE if page_aware else KANRIPO_LEGACY)
        metadata={'path':f.name,'book':book,'source_preprocessing':'mandoku header/page/line markers removed; body and original retained'}
        if page_aware:
            metadata.update(source_preparation_version=KANRIPO_PAGE_AWARE,
                source_preprocessing='mandoku headers/markers removed; standalone page lines removed with their own newline; physical body lines and original retained')
        flags=[]
        if re.search(r'&KR\w+;',body):flags.append('unresolved_gaiji')
        if re.search(r'/{8,}',body):flags.append('unresolved_layout')
        yield dict(record_id=f.name,work_id=work_id(book=book),original_text=raw,prepared_text=body,flags=flags,metadata=metadata)

def catalogue_entries(root):
    root=Path(root).resolve();seen=set()
    for f in safe_files(root/'KR','*.txt'):
        for match in re.finditer(r'^\*{2,3}\s+(KR\d[a-z]\d{4})\s+(.+)$',f.read_text(encoding='utf-8'),re.M):
            code,title=match.groups()
            if code in seen:continue
            seen.add(code)
            yield {'id':code,'title':title,'category':code[:4],'url':'https://github.com/kanripo/'+code,'catalogue_path':str(f.relative_to(root))}

def _paragraphs(body, version):
    pattern = (r'\S[\s\S]*?(?=\r?\n[ \t]*\r?\n|\Z)' if version == KANRIPO_PAGE_AWARE
               else r'\S[\s\S]*?(?=\n[ \t]*\n|\Z)')
    return re.finditer(pattern, body)


def kanripo_heading_index(raw, body, pipeline, metadata):
    """Recover *positions* of explicit, standalone Org headings in prepared text.

    Make a second copy in which every visible title character changes, with
    length and whitespace preserved. Both copies go through exactly the same
    header, page and paragraph rules. Only a paragraph with all visible
    characters changed is a title. A literal repetition in prose stays prose.
    Neither the source nor the stored prepared text contains the markers.
    """
    if 'kanripo_heading_policy' not in metadata:
        return None
    if metadata['kanripo_heading_policy'] != HEADING_POLICY:
        raise ValueError('unsupported Kanripo heading policy')
    version = kanripo_paragraph_preparation_version(pipeline)

    def mark(match):
        label = ''.join(c if c.isspace() else 'y' if c == 'x' else 'x'
                        for c in match[2])
        return match[1] + label

    # A star with no separating blank, an inline page marker, or a table
    # needs separate review. Never infer a heading just from a short length.
    marked = re.sub(r'^(\*+[ \t]+)([^\r\n<¶|｜]+)(?=¶?\r?$)', mark, raw, flags=re.M)
    probe = prepare_kanripo_text(marked, version)
    if len(probe) != len(body):
        raise ValueError('Kanripo heading offset mismatch')
    result = {}
    for span in _paragraphs(body, version):
        result[span.span()] = all(c.isspace() or probe[i] != c
                                  for i, c in enumerate(span.group(), span.start()))
    return result


def check_kanripo_heading(index, parent_record, record_id, metadata, flags, start, end):
    """Validate both admission status and identity, including repeated strings."""
    flagged = HEADING_FLAG in flags
    if index is None:
        if 'kanripo_heading_policy' in metadata or flagged:
            raise ValueError('unexpected Kanripo heading policy')
        return
    expected = f"{parent_record.removesuffix('#original')}#paragraph:{start}:{end}"
    if (metadata.get('kanripo_heading_policy') != HEADING_POLICY
            or not parent_record.endswith('#original') or expected != record_id
            or index.get((start, end)) is not flagged):
        raise ValueError('Kanripo heading provenance or quarantine mismatch')


def _ingest_paragraphs(store, sid, record, *, quarantine_headings=False):
    """Retain the source file, then quarantine individual prepared paragraphs.

    Segment offsets refer to the prepared body; the full original is retained
    by parent_doc_id. Work identity remains book-level for split isolation.
    """
    raw = record['original_text']
    body = record['prepared_text']
    version = record['metadata'].get('source_preparation_version', KANRIPO_LEGACY)
    if version not in (KANRIPO_LEGACY, KANRIPO_PAGE_AWARE):
        raise ValueError('unsupported Kanripo preparation version: '+str(version))
    page_aware = version == KANRIPO_PAGE_AWARE
    pipeline = clean_text('')['version'] + ('+kanripo-paragraph-page-aware-v2' if page_aware else '+kanripo-paragraph-v1')
    if type(quarantine_headings) is not bool:
        raise ValueError('Kanripo heading quarantine must be a boolean')
    if quarantine_headings and body != prepare_kanripo_text(raw, version):
        raise ValueError('Kanripo heading source does not match prepared text')
    policy = {'kanripo_heading_policy': HEADING_POLICY} if quarantine_headings else {}
    index = kanripo_heading_index(raw, body, pipeline, policy)
    parent = store.ingest(source_id=sid, record_id=record['record_id']+'#original',
        work_id=record['work_id'], original_text=raw, clean_text=None,
        pipeline_version=pipeline, flags=['provenance_only'],
        metadata={**record['metadata'], **policy, 'prepared_sha256':hashlib.sha256(body.encode()).hexdigest()})
    count = 1
    for match in _paragraphs(body, version):
        text = match.group()
        cleaned = clean_text(text)
        flags = set(cleaned['flags'])
        if index is not None and index[match.span()]:
            flags.add(HEADING_FLAG)
        if re.search(r'&KR\w+;',text):flags.add('unresolved_gaiji')
        if re.search(r'/{8,}',text):flags.add('unresolved_layout')
        store.ingest(source_id=sid,
            record_id=f"{record['record_id']}#paragraph:{match.start()}:{match.end()}",
            work_id=record['work_id'], original_text=text, clean_text=cleaned['text'],
            pipeline_version=pipeline, flags=sorted(flags),
            metadata={**policy, 'parent_doc_id':parent, 'original_scope':'prepared-paragraph',
                'prepared_offsets':[match.start(),match.end()], 'operations':cleaned['operations']})
        count += 1
    return count

def ingest_tree(store,kind,root,status='review',paragraphs=False,kanripo_page_aware=False,
                *,kanripo_quarantine_headings=False):
    if type(kanripo_quarantine_headings) is not bool:
        raise ValueError('Kanripo heading quarantine must be a boolean')
    if kanripo_quarantine_headings and (kind != 'kanripo' or not paragraphs):
        raise ValueError('heading quarantine requires Kanripo paragraph ingestion')
    if kanripo_page_aware and (kind!='kanripo' or not paragraphs):
        raise ValueError('page-aware mode requires Kanripo paragraph ingestion')
    if paragraphs and kind!='kanripo':raise ValueError('paragraph mode currently supports Kanripo only')
    root=Path(root).resolve();rev=revision(root)
    if kind=='poetry':repo='chinese-poetry/chinese-poetry';license_name='MIT';reader=poetry_records
    elif kind=='niutrans':repo='NiuTrans/Classical-Modern';license_name='MIT';reader=niutrans_records
    elif kind=='kanripo':repo='kanripo/'+root.name;license_name='CC-BY-SA-4.0';reader=kanripo_records
    else:raise ValueError(kind)
    sid=repo+'@'+rev
    existing={x['source_id']:x for x in store.list_sources()}
    if sid not in existing:store.add_source(sid,url='https://github.com/'+repo,revision=rev,license_name=license_name,status=status,metadata={'kind':kind,'license_evidence':'https://github.com/kanripo' if kind=='kanripo' else 'LICENSE at pinned repository revision'})
    elif existing[sid]['status']!=status:raise ValueError('source approval change requires explicit set_source_status')
    tracked = set(subprocess.check_output(
        ['git','ls-tree','-r','--name-only','-z','HEAD'],cwd=root
    ).decode('utf-8').rstrip('\0').split('\0'))
    count=0
    records = reader(root, page_aware=True) if kanripo_page_aware else reader(root)
    for r in records:
        if r['metadata']['path'] not in tracked:
            raise ValueError('source file is not tracked at the pinned revision: '+r['metadata']['path'])
        if paragraphs:
            count += _ingest_paragraphs(store,sid,r,quarantine_headings=kanripo_quarantine_headings)
            continue
        c=clean_text(r.pop('prepared_text'));r['metadata']['operations']=c['operations']
        flags=sorted(set(c['flags']+r.pop('flags',[])))
        store.ingest(source_id=sid,clean_text=c['text'],pipeline_version=c['version'],flags=flags,**r)
        count+=1
        if count%10000==0:print('INGESTED',sid,count,flush=True)
    return {'source_id':sid,'records':count,'revision':rev,'status':status}
