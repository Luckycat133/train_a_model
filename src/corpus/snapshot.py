"""古文训练快照导出：封存可复现的语料训练快照。

只负责将已入库、已批准、未隔离的语料导出为不可修改的训练快照
(train/validation/test.jsonl + manifest.json)。不改写 clean_text；不依赖
Torch；仅通过 store 对象的公开 API（iter_documents(admitted_only=True)）
读取数据，避免全部正文驻留内存。

去重与切分策略：
- exact 指纹：sha256(canonical(clean_text))，canonical = OpenCC t2s + NFC +
  去标点/空白；仅用于去重指纹，不改写 clean_text；全局优先（跨所有来源）。
- near 指纹：datasketch MinHash(seed=1729, num_perm=64) + LSH threshold 0.85；
  char3gram(20<=len<80) / char5gram(len>=80)；短文本 len<20 仅 exact；
  候选须精确 Jaccard>=0.85 才连边；相同 canonical exact 副本不重复插 LSH。
- 两个 union-find 分开：UF_dedup（仅 exact+near）用于去重，每组选
  rep=lexicographic 最小 doc_id；UF_conn（work_id+exact+near）用于 split
  component，同一书多章保留且同 split；绝不按 book 连通分量只留一章。
- 近重复成簇后再 split，再输出唯一副本；split 按 split component 最小
  doc_id 的 seeded SHA(seed) mod 10000：train<9800, validation 9800..9899,
  test>=9900；默认三 split 必须非空，否则明确失败。
- 冻结目录：拒绝已存在 out；temp sibling + 原子 rename。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Set

try:
    from datasketch import MinHash, MinHashLSH  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    MinHash = None  # type: ignore[assignment]
    MinHashLSH = None  # type: ignore[assignment]

try:
    from opencc import OpenCC  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    OpenCC = None  # type: ignore[assignment]
try:
    import xxhash as _xxhash  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    _xxhash = None


def _xxh32_intdigest(data: bytes) -> int:
    if _xxhash is not None:
        return int(_xxhash.xxh32_intdigest(data))
    digest = hashlib.blake2b(data, digest_size=4).digest()
    return int.from_bytes(digest, "little") & 0xFFFFFFFF
from functools import lru_cache
import tempfile

__all__ = ["export_snapshot"]

SEED_DEFAULT = 1729
NEAR_THRESHOLD = 0.85
NUM_PERM = 64
SHORT_LEN = 20          # <20 仅 exact，不做 near
LONG_LEN = 80           # >=80 用 5gram，[20,80) 用 3gram
MOD = 10000
TRAIN_LIMIT = 9800
VAL_LIMIT = 9900

_SPLIT_TRAIN = "train"
_SPLIT_VALIDATION = "validation"
_SPLIT_TEST = "test"

_REQUIRED_DOC_KEYS = (
    "doc_id", "source_id", "record_id", "work_id", "original_text", "clean_text",
    "pipeline_version", "flags", "metadata", "clean_sha256",
)

_SNAPSHOT_VERSION = "classical-training-snapshot-v1"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_punct_or_space(ch: str) -> bool:
    cat = unicodedata.category(ch)
    if cat.startswith("P"):
        return True
    if cat in ("Zs", "Zl", "Zp"):
        return True
    if ch in "\t\n\r\f\v":
        return True
    return False


class _OpenCC:
    def __init__(self):
        self.converter = OpenCC('t2s') if OpenCC is not None else None

    def convert(self, text):
        if self.converter is None:
            return text
        return self.converter.convert(text)


def _canonical_for_exact(text: str, cc: _OpenCC) -> str:
    """仅用于去重指纹：t2s -> NFC -> 去标点/空白。不改写 clean_text。"""
    s = cc.convert(text)
    s = unicodedata.normalize("NFC", s)
    return "".join(ch for ch in s if not _is_punct_or_space(ch))


def _shingles(text: str, n: int) -> Set[str]:
    if len(text) < n:
        return {text}
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def _gram_n(text: str) -> int:
    l = len(text)
    if l < SHORT_LEN:
        return 0  # 短文本仅 exact，不做 near
    if l < LONG_LEN:
        return 3
    return 5


def _minhash(shingles, seed):
    m = MinHash(num_perm=NUM_PERM, seed=seed, hashfunc=_xxh32_intdigest)
    batch=[]
    for sh in sorted(shingles):
        batch.append(sh.encode('utf-8'))
        if len(batch)==512:
            m.update_batch(batch);batch=[]
    if batch:m.update_batch(batch)
    return m


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def _seeded_split(min_doc_id: str, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{min_doc_id}".encode("utf-8")).hexdigest()
    bucket = int(digest, 16) % MOD
    if bucket < TRAIN_LIMIT:
        return _SPLIT_TRAIN
    if bucket < VAL_LIMIT:
        return _SPLIT_VALIDATION
    return _SPLIT_TEST


class _UnionFind:
    def __init__(self, items: Iterable[str]) -> None:
        self._parent: Dict[str, str] = {}
        for it in items:
            self._parent[it] = it

    def find(self, x: str) -> str:
        parent = self._parent
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self._parent[rb] = ra
            else:
                self._parent[ra] = rb

    def components(self) -> Dict[str, List[str]]:
        comps: Dict[str, List[str]] = {}
        for x in self._parent:
            comps.setdefault(self.find(x), []).append(x)
        return comps


def _validate_doc(d: Any) -> None:
    if not isinstance(d, dict):
        raise ValueError(f"snapshot 文档必须为 dict，得到 {type(d).__name__}")
    missing = [k for k in _REQUIRED_DOC_KEYS if k not in d]
    if missing:
        raise ValueError(f"snapshot 文档缺少必需键: {missing}")


def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True))
            f.write("\n")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _dependency_versions() -> Dict[str, str]:
    import importlib.metadata as _md
    import sys

    versions = {"python": sys.version.split()[0]}
    for name in ("datasketch", "opencc-python-reimplemented", "xxhash", "pytest"):
        try:
            versions[name] = _md.version(name)
        except Exception:
            versions[name] = "not_installed"
    return versions


def export_snapshot(store, out, seed=SEED_DEFAULT, near_dedup=True):
    out=Path(out)
    if out.exists():raise FileExistsError(f'refusing to overwrite snapshot: {out}')
    cc=_OpenCC();meta={};exact={};edges=[];pairs=0;pipeline_version=None;source_pipelines={}
    indexes={n:MinHashLSH(threshold=NEAR_THRESHOLD,num_perm=NUM_PERM,params=(16,4)) for n in (3,5)}
    @lru_cache(maxsize=256)
    def candidate_shingles(doc_id,n):
        d=store.get_document(doc_id)
        if d is None:raise ValueError(f'missing near-duplicate candidate: {doc_id}')
        return _shingles(_canonical_for_exact(d['clean_text'],cc),n)
    for d in store.iter_documents(admitted_only=True):
        _validate_doc(d)
        if d['flags'] or not d['clean_text']:raise ValueError('store admitted quarantined/empty document')
        family=d["pipeline_version"].split("+",1)[0]
        if pipeline_version is None:pipeline_version=family
        elif family!=pipeline_version:raise ValueError("mixed cleaning pipeline versions; use a database with one admitted cleaning version")
        previous=source_pipelines.setdefault(d["source_id"],d["pipeline_version"])
        if previous!=d["pipeline_version"]:raise ValueError("mixed cleaning strategies within one source")
        did=d['doc_id'];canonical=_canonical_for_exact(d['clean_text'],cc)
        if not canonical:raise ValueError(f'empty canonical document: {did}')
        fp=_sha256(canonical)
        meta[did]={k:d[k] for k in ('work_id','source_id','record_id','pipeline_version','clean_sha256')}
        if fp in exact:
            exact[fp].append(did);continue
        exact[fp]=[did]
        n=_gram_n(canonical)
        if near_dedup and n:
            sh=_shingles(canonical,n);mh=_minhash(sh,seed)
            candidates=sorted(indexes[n].query(mh))
            if len(candidates)>10000:raise ValueError('excessive LSH bucket; snapshot not sealed')
            for other in candidates:
                pairs+=1
                if _jaccard(sh,candidate_shingles(other,n))>=NEAR_THRESHOLD:edges.append((did,other))
            indexes[n].insert(did,mh)
        if len(meta)%10000==0:print('SNAPSHOT_SCANNED',len(meta),'near_pairs',pairs,flush=True)
    dedup=_UnionFind(meta);split_uf=_UnionFind(meta)
    for members in exact.values():
        for x in members[1:]:dedup.union(members[0],x);split_uf.union(members[0],x)
    for x,y in edges:dedup.union(x,y);split_uf.union(x,y)
    works={}
    for did,m in meta.items():
        if m['work_id']:
            if m['work_id'] in works:split_uf.union(did,works[m['work_id']])
            else:works[m['work_id']]=did
    comps=dedup.components();reps=sorted(min(xs) for xs in comps.values())
    groups=split_uf.components();assignment={r:_seeded_split(min(xs),seed) for r,xs in groups.items()}
    counts={name:0 for name in ('train','validation','test')}
    for did in reps:counts[assignment[split_uf.find(did)]]+=1
    if any(n==0 for n in counts.values()):raise ValueError('snapshot split is empty')
    out.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(tempfile.mkdtemp(prefix='.'+out.name+'.tmp.',dir=out.parent))
    handles={};written={};sources={};pipelines={}
    try:
        for name in counts:handles[name]=(temp/(name+'.jsonl')).open('w',encoding='utf-8');written[name]={'path':name+'.jsonl','count':0,'chars':0}
        for did in reps:
            d=store.get_document(did)
            if d is None or d['flags']:raise ValueError('snapshot source changed during export')
            group=split_uf.find(did);split=assignment[group]
            row={'text':d['clean_text'],'doc_id':did,**meta[did],'split':split,'split_group':group,'duplicate_group':dedup.find(did)}
            handles[split].write(json.dumps(row,ensure_ascii=False,sort_keys=True)+'\n')
            written[split]['count']+=1;written[split]['chars']+=len(d['clean_text'])
            sources.setdefault(d['source_id'],{'documents':0})['documents']+=1
            pipelines[d['pipeline_version']]=pipelines.get(d['pipeline_version'],0)+1
        for h in handles.values():h.close()
        for name in counts:written[name]['sha256']=_file_sha256(temp/(name+'.jsonl'))
        source_identities=[]
        if hasattr(store,'list_sources'):
            source_identities=[x for x in store.list_sources() if x['source_id'] in sources]
            if any(x['status']!='approved' for x in source_identities):raise ValueError('source approval changed during export')
        manifest={'snapshot':_SNAPSHOT_VERSION,'seed':seed,'near_dedup':near_dedup,
          'training_gate_ready':False,'gate_note':'Data snapshot sealed. Full-training authorization requires independent corpus audit and CPU/GPU resume receipts; loss decrease alone is insufficient.',
          'strategy':{'exact_fingerprint':'OpenCC t2s + NFC + punctuation/whitespace removal; clean_text unchanged','near_algorithm':f'char3gram(20<=len<80) / char5gram(len>=80), MinHash{NUM_PERM}, xxhash32, separate LSH indexes','near_threshold':NEAR_THRESHOLD,'lsh_bands':16,'lsh_rows':4,'rep_selection':'lexicographic min doc_id','split':'work/exact/verified-near union components; SHA(seed:min_doc_id) 98/1/1','union_find':'separate dedup and split components'},
          'counts':{'admitted_input_documents':len(meta),'dedup_groups':len(comps),'output_rows':len(reps),**counts,'near_candidate_pairs':pairs,'verified_near_edges':len(edges),'split_components':len(groups)},
          'files':written,'source_identity_summary':sources,'source_registry':source_identities,'pipeline_identity_summary':pipelines,'dependency_versions':_dependency_versions(),
          'near_dedup_note':'LSH candidate retrieval is probabilistic, is not exhaustive and may have false negatives; candidates are confirmed with exact shingle Jaccard >=0.85. Canonicalization is used for exact and near fingerprints only.'}
        manifest_tmp = temp / '.manifest.json.tmp'
        manifest_payload = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + '\n'
        with manifest_tmp.open('w', encoding='utf-8') as mf:
            mf.write(manifest_payload)
            mf.flush()
            os.fsync(mf.fileno())
        os.replace(manifest_tmp, temp / 'manifest.json')
        if out.exists():raise FileExistsError(out)
        os.rename(temp,out)
        return manifest
    except BaseException:
        for h in handles.values():h.close()
        shutil.rmtree(temp)
        raise
