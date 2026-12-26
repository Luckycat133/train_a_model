"""古文语料不可变溯源存储层。

基于 Python 标准库 sqlite3，为古典语料提供来源登记、不可变摄入与
受限导出能力。本模块不涉及训练、清洗策略或切分逻辑（由主代理层
负责），仅保证来源/文本/流水线版本的溯源不可篡改与受控可见。

API 约定：
- CorpusStore(path)：上下文管理器，进入时建表并开启外键，退出时回滚
  未提交事务并关闭连接。
- add_source(source_id, *, url, revision, license_name, status='review',
  metadata=None)：登记来源。status 仅 review/approved/rejected；同 source_id
  的 url/revision/license_name 首次写入后不可再通过 add_source 改写。
- set_source_status(source_id, status)：单独更新来源审批状态。
- ingest(*, source_id, record_id, work_id, original_text, clean_text,
  pipeline_version, flags=(), metadata=None) -> str：source_id+record_id+
  pipeline_version 唯一；完全相同重复写入幂等返回原 doc_id；内容或溯源
  不一致拒绝覆盖；保留原文/清洗 SHA-256、清洗版本、flags、metadata。
  flags 非空默认隔离（quarantine）。
- iter_documents(admitted_only=False)：按需返回约束键的文档字典迭代器；
  admitted_only 时仅返回 approved 来源、flags 为空且 clean_text 非空的文档；
  数据库存在质量覆盖层时还须通过完整性验证，并排除其 candidate_excluded 记录。
- stats() -> dict：来源/文档统计。
- search(query, limit=10)：中文 literal 子串检索，参数化 SQL，%/_/单引号均
  按字面处理，不当通配符；返回匹配文档列表。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from contextlib import contextmanager
from typing import Iterator, Optional

_VALID_STATUSES = ("review", "approved", "rejected")

_REQUIRED_DOC_KEYS = (
    "doc_id", "source_id", "record_id", "work_id", "original_text", "clean_text",
    "original_sha256", "pipeline_version", "flags", "metadata", "clean_sha256",
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    source_id TEXT PRIMARY KEY,
    url TEXT NOT NULL,
    revision TEXT NOT NULL,
    license_name TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('review', 'approved', 'rejected')),
    metadata TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES sources(source_id) ON DELETE CASCADE,
    record_id TEXT NOT NULL,
    work_id TEXT,
    original_text TEXT NOT NULL,
    clean_text TEXT,
    original_sha256 TEXT NOT NULL,
    clean_sha256 TEXT,
    pipeline_version TEXT NOT NULL,
    flags TEXT NOT NULL DEFAULT '[]',
    metadata TEXT NOT NULL DEFAULT '{}',
    is_quarantined INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (source_id, record_id, pipeline_version)
);

CREATE INDEX IF NOT EXISTS idx_documents_source_id ON documents(source_id);
CREATE INDEX IF NOT EXISTS idx_documents_pipeline ON documents(pipeline_version);
CREATE INDEX IF NOT EXISTS idx_documents_quarantine ON documents(is_quarantined);
"""


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _dump_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _doc_row_to_dict(row: sqlite3.Row) -> dict:
    return {
        "doc_id": row["doc_id"],
        "source_id": row["source_id"],
        "record_id": row["record_id"],
        "work_id": row["work_id"],
        "original_text": row["original_text"],
        "clean_text": row["clean_text"],
        "original_sha256": row["original_sha256"],
        "pipeline_version": row["pipeline_version"],
        "flags": json.loads(row["flags"]),
        "metadata": json.loads(row["metadata"]),
        "clean_sha256": row["clean_sha256"],
    }


class CorpusStore:
    """古文语料不可变溯源存储，上下文管理器。"""

    def __init__(self, path):
        self._path = str(path)
        self._conn: Optional[sqlite3.Connection] = None

    @property
    def closed(self) -> bool:
        return self._conn is None

    def __enter__(self) -> "CorpusStore":
        self._conn = sqlite3.connect(self._path)
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()
        self._conn.row_factory = sqlite3.Row
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        conn = self._conn
        self._conn = None
        if conn is not None:
            try:
                if exc_type is not None:
                    conn.rollback()
                else:
                    conn.commit()
            finally:
                conn.close()
        return False

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # ------------------------------------------------------------------ sources

    def _invalidate_derived(self, *, documents_changed=False):
        """Invalidate only derived tables, inside the caller's transaction."""
        tables = {row[0] for row in self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name IN "
            "('exact_fingerprints','exact_index_metadata','quality_audit_metadata')")}
        if 'exact_fingerprints' in tables:
            self._conn.execute('DELETE FROM exact_fingerprints')
        if 'exact_index_metadata' in tables:
            self._conn.execute("INSERT OR REPLACE INTO exact_index_metadata VALUES ('state','stale')")
        if documents_changed and 'quality_audit_metadata' in tables:
            self._conn.execute("INSERT OR REPLACE INTO quality_audit_metadata VALUES ('state','stale')")

    def add_source(self, source_id, *, url, revision, license_name,
                   status="review", metadata=None):
        if status not in _VALID_STATUSES:
            raise ValueError(f"invalid source status: {status!r}")
        if self._conn.execute(
            "SELECT 1 FROM sources WHERE source_id = ?", (source_id,)
        ).fetchone() is not None:
            raise ValueError(
                f"source already exists and cannot be overwritten: {source_id!r}"
            )
        self._conn.execute(
            "INSERT INTO sources (source_id, url, revision, license_name, status, metadata) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (source_id, url, revision, license_name, status,
             "{}" if metadata is None else _dump_json(metadata)),
        )
        self._invalidate_derived()
        return source_id

    def set_source_status(self, source_id, status):
        if status not in _VALID_STATUSES:
            raise ValueError(f"invalid source status: {status!r}")
        previous = self._conn.execute('SELECT status FROM sources WHERE source_id=?',
                                      (source_id,)).fetchone()
        cur = self._conn.execute(
            "UPDATE sources SET status = ? WHERE source_id = ?", (status, source_id)
        )
        if cur.rowcount == 0:
            raise ValueError(f"unknown source: {source_id!r}")
        if previous[0] != status:
            self._invalidate_derived()
        return status

    def list_sources(self) -> list[dict]:
        cur = self._conn.execute(
            "SELECT source_id, url, revision, license_name, status, metadata "
            "FROM sources ORDER BY created_at"
        )
        return [
            {
                "source_id": row["source_id"],
                "url": row["url"],
                "revision": row["revision"],
                "license_name": row["license_name"],
                "status": row["status"],
                "metadata": json.loads(row["metadata"]),
            }
            for row in cur
        ]

    # ------------------------------------------------------------------ ingest

    def ingest(self, *, source_id, record_id, work_id, original_text, clean_text,
               pipeline_version, flags=(), metadata=None):
        if self._conn.execute(
            "SELECT 1 FROM sources WHERE source_id = ?", (source_id,)
        ).fetchone() is None:
            raise ValueError(f"unknown source: {source_id!r}")

        flags_list = list(flags)
        orig_sha = _sha256(original_text)
        clean_sha = _sha256(clean_text) if clean_text is not None else None
        is_quarantined = 1 if flags_list else 0

        existing = self._conn.execute(
            "SELECT doc_id, original_text, clean_text, work_id, flags, metadata "
            "FROM documents WHERE source_id = ? AND record_id = ? AND pipeline_version = ?",
            (source_id, record_id, pipeline_version),
        ).fetchone()

        if existing is not None:
            same = (
                existing["original_text"] == original_text
                and existing["clean_text"] == clean_text
                and existing["work_id"] == work_id
                and json.loads(existing["flags"]) == flags_list
                and json.loads(existing["metadata"]) == (metadata or {})
            )
            if same:
                return existing["doc_id"]
            raise ValueError(
                "refusing to overwrite immutable provenance: "
                f"source={source_id!r} record={record_id!r} "
                f"pipeline={pipeline_version!r}"
            )

        # 稳定、可复现的 doc_id：基于 [source_id, record_id, pipeline_version]
        # 的规范 JSON 做 SHA-256，重建同一库时相同记录必须得到相同 id，
        # 避免 snapshot 分区漂移。
        canonical = json.dumps(
            [source_id, record_id, pipeline_version],
            ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")
        doc_id = hashlib.sha256(canonical).hexdigest()
        self._conn.execute(
            "INSERT INTO documents "
            "(doc_id, source_id, record_id, work_id, original_text, clean_text, "
            "original_sha256, clean_sha256, pipeline_version, flags, metadata, "
            "is_quarantined) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (doc_id, source_id, record_id, work_id, original_text, clean_text,
             orig_sha, clean_sha, pipeline_version, _dump_json(flags_list),
             _dump_json(metadata if metadata is not None else {}), is_quarantined),
        )
        self._invalidate_derived(documents_changed=True)
        return doc_id

    def get_document(self, doc_id):
        cur = self._conn.execute(
            "SELECT doc_id, source_id, record_id, work_id, original_text, "
            "clean_text, original_sha256, pipeline_version, flags, metadata, "
            "clean_sha256 "
            "FROM documents WHERE doc_id = ?",
            (doc_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return _doc_row_to_dict(row)

    @contextmanager
    def transaction(self) -> Iterator:
        """显式事务块：块内多条 ingest 共享一次提交/fsync，不逐条持久化。

        基于存储点嵌套：块内异常只回滚本块，外层已提交的工作保留；
        块正常结束时释放存储点，真正持久化由顶层 ``with CorpusStore:``
        的成功退出统一完成（失败则整体回滚）。
        """
        if not self._conn.in_transaction:
            self._conn.execute("BEGIN")
        name = f"_tx_{uuid.uuid4().hex}"
        self._conn.execute(f"SAVEPOINT {name}")
        try:
            yield
        except BaseException:
            self._conn.execute(f"ROLLBACK TO {name}")
            self._conn.execute(f"RELEASE {name}")
            raise
        else:
            self._conn.execute(f"RELEASE {name}")

    # ------------------------------------------------------------------ query

    def iter_documents(self, admitted_only=False):
        if admitted_only:
            # Keep overlay existence, validation and text reads in one SQLite
            # snapshot. The enclosing store/transaction owns commit or rollback.
            if not self._conn.in_transaction:
                self._conn.execute('BEGIN')
            # Old sealed databases have no overlay and retain their contract.
            # New catalogues must never bypass a stale/missing quality receipt.
            quality = None
            if self._conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                                  "AND name IN ('quality_annotations','quality_audit_metadata')").fetchone():
                from src.corpus.quality import validate_quality
                quality = validate_quality(self._conn)
            quality_filter = (
                "AND EXISTS (SELECT 1 FROM quality_annotations q "
                "WHERE q.doc_id=d.doc_id AND q.clean_sha256=d.clean_sha256 "
                "AND q.candidate_excluded=0) "
                "AND EXISTS (SELECT 1 FROM quality_audit_metadata "
                "WHERE key='state' AND value='ready') "
                if quality is not None else ""
            )
            sql = (
                "SELECT d.doc_id, d.source_id, d.record_id, d.work_id, "
                "d.original_text, d.clean_text, d.original_sha256, "
                "d.pipeline_version, d.flags, d.metadata, d.clean_sha256 "
                "FROM documents d "
                "JOIN sources s ON s.source_id = d.source_id "
                "WHERE s.status = 'approved' AND d.is_quarantined = 0 "
                "AND d.clean_text IS NOT NULL AND d.clean_text != '' "
                + quality_filter +
                "ORDER BY d.created_at"
            )
        else:
            sql = (
                "SELECT doc_id, source_id, record_id, work_id, original_text, "
                "clean_text, original_sha256, pipeline_version, flags, metadata, "
                "clean_sha256 "
                "FROM documents ORDER BY created_at"
            )
        cur = self._conn.execute(sql)
        for row in cur:
            yield _doc_row_to_dict(row)

    def stats(self) -> dict:
        total_sources = self._conn.execute(
            "SELECT COUNT(*) FROM sources"
        ).fetchone()[0]
        by_status = {}
        for st in _VALID_STATUSES:
            by_status[st] = self._conn.execute(
                "SELECT COUNT(*) FROM sources WHERE status = ?", (st,)
            ).fetchone()[0]
        total_documents = self._conn.execute(
            "SELECT COUNT(*) FROM documents"
        ).fetchone()[0]
        quarantined = self._conn.execute(
            "SELECT COUNT(*) FROM documents WHERE is_quarantined = 1"
        ).fetchone()[0]
        admitted = self._conn.execute(
            "SELECT COUNT(*) FROM documents d "
            "JOIN sources s ON s.source_id = d.source_id "
            "WHERE s.status = 'approved' AND d.is_quarantined = 0 "
            "AND d.clean_text IS NOT NULL AND d.clean_text != ''"
        ).fetchone()[0]
        return {
            "total_sources": total_sources,
            "sources_by_status": by_status,
            "total_documents": total_documents,
            "admitted_documents": admitted,
            "quarantined_documents": quarantined,
        }

    def search(self, query, limit=10):
        # instr() 作字面子串匹配：不把 % / _ / 单引号 当作通配符或注入点，
        # 且全部参数化。
        sql = (
            "SELECT d.doc_id, d.source_id, d.record_id, d.work_id, d.original_text, "
            "d.clean_text, d.original_sha256, d.pipeline_version, d.flags, "
            "d.metadata, d.clean_sha256 "
            "FROM documents d "
            "WHERE instr(d.clean_text, ?) > 0 OR instr(d.original_text, ?) > 0 "
            "ORDER BY d.created_at LIMIT ?"
        )
        cur = self._conn.execute(sql, (query, query, int(limit)))
        return [_doc_row_to_dict(row) for row in cur]
