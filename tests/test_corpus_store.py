"""古文语料不可变溯源存储层的失败优先回归测试。

仅使用 Python 标准库 + unittest，不导入 src 包（避免拉入 Torch）。
直接通过文件路径加载 src/corpus/store.py。
"""

import hashlib
import importlib.util
import json
import os
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
STORE_PATH = os.path.normpath(os.path.join(HERE, "..", "src", "corpus", "store.py"))

_spec = importlib.util.spec_from_file_location("corpus_store", STORE_PATH)
_corpus_store = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_corpus_store)
CorpusStore = _corpus_store.CorpusStore


def _new_store():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    os.unlink(path)  # 让 sqlite 自行新建，避免残留内容
    return CorpusStore(path), path


def _add_source(store, source_id="s1", status="review", revision="r1", url="u",
                license_name="Apache-2.0"):
    store.add_source(source_id, url=url, revision=revision,
                     license_name=license_name, status=status)
    return source_id


class SourceLifecycleTests(unittest.TestCase):
    def test_add_source_defaults_to_review(self):
        store, _ = _new_store()
        with store:
            _add_source(store, "s1", status="review")
            self.assertEqual(store.stats()["sources_by_status"]["review"], 1)
            self.assertEqual(store.stats()["sources_by_status"]["approved"], 0)

    def test_add_source_invalid_status_raises(self):
        store, _ = _new_store()
        with store:
            with self.assertRaises(ValueError):
                store.add_source("s1", url="u", revision="r1",
                                 license_name="Apache-2.0", status="public")

    def test_add_source_same_id_different_revision_raises(self):
        store, _ = _new_store()
        with store:
            _add_source(store, "s1", revision="r1")
            with self.assertRaises(ValueError):
                # 同 source_id，不同 revision：首次来源不可被同 source_id 改写
                store.add_source("s1", url="u", revision="r2",
                                 license_name="Apache-2.0")

    def test_add_source_same_id_same_values_raises(self):
        store, _ = _new_store()
        with store:
            _add_source(store, "s1", revision="r1")
            with self.assertRaises(ValueError):
                store.add_source("s1", url="u", revision="r1",
                                 license_name="Apache-2.0")

    def test_set_source_status_approves(self):
        store, _ = _new_store()
        with store:
            _add_source(store, "s1", status="review")
            store.set_source_status("s1", "approved")
            self.assertEqual(store.stats()["sources_by_status"]["approved"], 1)
            self.assertEqual(store.stats()["sources_by_status"]["review"], 0)

    def test_set_source_status_invalid_raises(self):
        store, _ = _new_store()
        with store:
            _add_source(store, "s1")
            with self.assertRaises(ValueError):
                store.set_source_status("s1", "public")

    def test_set_source_status_unknown_source_raises(self):
        store, _ = _new_store()
        with store:
            with self.assertRaises(ValueError):
                store.set_source_status("nope", "approved")


class IngestTests(unittest.TestCase):
    def _ingest(self, store, source_id="s1", record_id="rec1", pipeline_version="v1",
                original_text="原文内容", clean_text="清洗后内容", work_id="w1",
                flags=(), metadata=None):
        _add_source(store, source_id, status="approved")
        return store.ingest(source_id=source_id, record_id=record_id, work_id=work_id,
                            original_text=original_text, clean_text=clean_text,
                            pipeline_version=pipeline_version, flags=flags,
                            metadata=metadata)

    def test_ingest_returns_string_doc_id(self):
        store, _ = _new_store()
        with store:
            doc_id = self._ingest(store)
            self.assertIsInstance(doc_id, str)
            self.assertNotEqual(doc_id, "")

    def test_ingest_idempotent_returns_same_doc_id(self):
        store, _ = _new_store()
        with store:
            _add_source(store, "s1", status="approved")
            first = store.ingest(source_id="s1", record_id="rec1", work_id="w1",
                                 original_text="原文内容", clean_text="清洗后内容",
                                 pipeline_version="v1", flags=())
            second = store.ingest(source_id="s1", record_id="rec1", work_id="w1",
                                  original_text="原文内容", clean_text="清洗后内容",
                                  pipeline_version="v1", flags=())
            self.assertEqual(first, second)
            self.assertEqual(len(list(store.iter_documents())), 1)

    def test_ingest_conflicting_original_text_raises(self):
        store, _ = _new_store()
        with store:
            self._ingest(store, original_text="原文A", clean_text="clean")
            with self.assertRaises(ValueError):
                # 同 source_id+record_id+pipeline_version，原文不同：必须拒绝覆盖
                self._ingest(store, original_text="原文B", clean_text="clean")

    def test_ingest_conflicting_clean_text_raises(self):
        store, _ = _new_store()
        with store:
            self._ingest(store, clean_text="cleanA")
            with self.assertRaises(ValueError):
                self._ingest(store, clean_text="cleanB")

    def test_ingest_conflicting_work_id_raises(self):
        store, _ = _new_store()
        with store:
            self._ingest(store, work_id="w1")
            with self.assertRaises(ValueError):
                self._ingest(store, work_id="w2")

    def test_ingest_conflicting_flags_raises(self):
        store, _ = _new_store()
        with store:
            self._ingest(store, flags=())
            with self.assertRaises(ValueError):
                self._ingest(store, flags=("review_needed",))

    def test_ingest_unknown_source_raises(self):
        store, _ = _new_store()
        with store:
            with self.assertRaises(ValueError):
                store.ingest(source_id="missing", record_id="rec1",
                             work_id="w1", original_text="原文", clean_text="clean",
                             pipeline_version="v1")

    def test_flags_non_empty_marks_quarantined(self):
        store, _ = _new_store()
        with store:
            _add_source(store, "s1", status="approved")
            store.ingest(source_id="s1", record_id="rec1", work_id="w1",
                         original_text="原文", clean_text="clean",
                         pipeline_version="v1", flags=("review_needed",))
            admitted = list(store.iter_documents(admitted_only=True))
            self.assertEqual(len(admitted), 0)
            all_docs = list(store.iter_documents())
            self.assertEqual(len(all_docs), 1)
            self.assertEqual(all_docs[0]["flags"], ["review_needed"])

    def test_preserves_sha_and_pipeline(self):
        store, _ = _new_store()
        with store:
            _add_source(store, "s1", status="approved")
            import hashlib
            orig_sha = hashlib.sha256("原文内容".encode("utf-8")).hexdigest()
            clean_sha = hashlib.sha256("清洗后内容".encode("utf-8")).hexdigest()
            doc_id = store.ingest(source_id="s1", record_id="rec1", work_id="w1",
                                  original_text="原文内容", clean_text="清洗后内容",
                                  pipeline_version="v1.2.3", flags=(),
                                  metadata={"editor": "alice"})
            docs = {d["doc_id"]: d for d in store.iter_documents()}
            self.assertEqual(docs[doc_id]["clean_sha256"], clean_sha)
            self.assertEqual(docs[doc_id]["metadata"], {"editor": "alice"})
            self.assertEqual(docs[doc_id]["pipeline_version"], "v1.2.3")
            # original_sha256 仅内部保留，不通过 iter_documents 直出，但幂等复现可验证完整性
            again = store.ingest(source_id="s1", record_id="rec1", work_id="w1",
                                 original_text="原文内容", clean_text="清洗后内容",
                                 pipeline_version="v1.2.3", flags=(),
                                 metadata={"editor": "alice"})
            self.assertEqual(again, doc_id)


class IterDocumentsTests(unittest.TestCase):
    def _seed(self, store):
        _add_source(store, "approved_src", status="approved")
        _add_source(store, "review_src", status="review")
        _add_source(store, "rejected_src", status="rejected")
        store.ingest(source_id="approved_src", record_id="r1", work_id="w1",
                     original_text="唐诗原文", clean_text="唐诗清洗",
                     pipeline_version="v1", flags=())
        store.ingest(source_id="review_src", record_id="r2", work_id="w2",
                     original_text="审稿中原文", clean_text="审稿中清洗",
                     pipeline_version="v1", flags=())
        store.ingest(source_id="rejected_src", record_id="r3", work_id="w3",
                     original_text="已驳回原文", clean_text="已驳回清洗",
                     pipeline_version="v1", flags=())
        store.ingest(source_id="approved_src", record_id="r4", work_id="w4",
                     original_text="带标记原文", clean_text="带标记清洗",
                     pipeline_version="v1", flags=("review_needed",))

    def test_iter_documents_returns_required_keys(self):
        store, _ = _new_store()
        with store:
            self._seed(store)
            docs = list(store.iter_documents())
            self.assertGreaterEqual(len(docs), 4)
            required = {"doc_id", "source_id", "record_id", "work_id", "original_text",
                        "clean_text", "pipeline_version", "flags", "metadata",
                        "clean_sha256"}
            for d in docs:
                self.assertTrue(required.issubset(d.keys()), d.keys())

    def test_admitted_only_excludes_non_approved_sources(self):
        store, _ = _new_store()
        with store:
            self._seed(store)
            admitted = list(store.iter_documents(admitted_only=True))
            sources = {d["source_id"] for d in admitted}
            self.assertEqual(sources, {"approved_src"})

    def test_admitted_only_excludes_quarantined(self):
        store, _ = _new_store()
        with store:
            self._seed(store)
            admitted = list(store.iter_documents(admitted_only=True))
            clean_texts = {d["clean_text"] for d in admitted}
            self.assertIn("唐诗清洗", clean_texts)
            self.assertNotIn("带标记清洗", clean_texts)

    def test_admitted_only_excludes_empty_clean_text(self):
        store, _ = _new_store()
        with store:
            _add_source(store, "s1", status="approved")
            store.ingest(source_id="s1", record_id="r1", work_id="w1",
                         original_text="原文", clean_text="",
                         pipeline_version="v1", flags=())
            self.assertEqual(len(list(store.iter_documents(admitted_only=True))), 0)
            self.assertEqual(len(list(store.iter_documents())), 1)


class SearchTests(unittest.TestCase):
    def _seed_chinese(self, store):
        _add_source(store, "s1", status="approved")
        store.ingest(source_id="s1", record_id="r1", work_id="w1",
                     original_text="床前明月光，疑是地上霜。",
                     clean_text="床前明月光，疑是地上霜。",
                     pipeline_version="v1", flags=())
        store.ingest(source_id="s1", record_id="r2", work_id="w1",
                     original_text="举头望明月，低头思故乡。",
                     clean_text="举头望明月，低头思故乡。",
                     pipeline_version="v1", flags=())

    def test_chinese_literal_substring_search(self):
        store, _ = _new_store()
        with store:
            self._seed_chinese(store)
            results = store.search("明月", limit=10)
            self.assertEqual(len(results), 2)
            for r in results:
                self.assertIn("明月", r["clean_text"])

    def test_search_returns_matched_documents_with_keys(self):
        store, _ = _new_store()
        with store:
            self._seed_chinese(store)
            results = store.search("故乡", limit=10)
            self.assertEqual(len(results), 1)
            required = {"doc_id", "source_id", "record_id", "work_id", "original_text",
                        "clean_text", "pipeline_version", "flags", "metadata",
                        "clean_sha256"}
            self.assertTrue(required.issubset(results[0].keys()))

    def test_search_limit(self):
        store, _ = _new_store()
        with store:
            self._seed_chinese(store)
            results = store.search("明月", limit=1)
            self.assertEqual(len(results), 1)

    def test_search_special_characters_are_literal_not_wildcards(self):
        store, _ = _new_store()
        with store:
            _add_source(store, "s1", status="approved")
            store.ingest(source_id="s1", record_id="r1", work_id="w1",
                         original_text="价格 100% 可用", clean_text="价格 100% 可用",
                         pipeline_version="v1", flags=())
            # "%" 和 "_" 应按字面匹配，不当通配符；单引号不应注入
            results = store.search("100%", limit=10)
            self.assertEqual(len(results), 1)
            results = store.search("it's", limit=10)
            self.assertEqual(len(results), 0)


class PersistenceTests(unittest.TestCase):
    def test_data_survives_connection_reopen(self):
        store, path = _new_store()
        with store:
            _add_source(store, "s1", status="approved")
            doc_id = store.ingest(source_id="s1", record_id="r1", work_id="w1",
                                  original_text="持久化原文", clean_text="持久化清洗",
                                  pipeline_version="v1", flags=())
        # 重新打开同一 db 文件，数据应完整保留
        store2 = CorpusStore(path)
        try:
            with store2:
                docs = list(store2.iter_documents(admitted_only=True))
            self.assertEqual(len(docs), 1)
            self.assertEqual(docs[0]["doc_id"], doc_id)
            self.assertEqual(docs[0]["clean_text"], "持久化清洗")
        finally:
            store2.close()

    def test_close_marks_closed(self):
        store, _ = _new_store()
        self.assertTrue(store.closed)
        with store:
            self.assertFalse(store.closed)
        self.assertTrue(store.closed)

    def test_exception_rolls_back_write(self):
        store, _ = _new_store()
        with store:
            _add_source(store, "s1", status="review")
        # 第二次写入在提交前抛异常，应回滚；已提交的 s1 保留
        try:
            with store:
                _add_source(store, "s2", status="review")
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        with store:
            self.assertEqual(store.stats()["total_sources"], 1)


class StatsTests(unittest.TestCase):
    def test_stats_shape(self):
        store, _ = _new_store()
        with store:
            self.assertEqual(store.stats(), {
                "total_sources": 0,
                "sources_by_status": {"review": 0, "approved": 0, "rejected": 0},
                "total_documents": 0,
                "admitted_documents": 0,
                "quarantined_documents": 0,
            })
            _add_source(store, "s1", status="approved")
            _add_source(store, "s2", status="review")
            store.ingest(source_id="s1", record_id="r1", work_id="w1",
                         original_text="原文", clean_text="clean",
                         pipeline_version="v1", flags=())
            store.ingest(source_id="s1", record_id="r2", work_id="w1",
                         original_text="原文2", clean_text="",
                         pipeline_version="v1", flags=("x",))
            s = store.stats()
            self.assertEqual(s["total_sources"], 2)
            self.assertEqual(s["sources_by_status"]["approved"], 1)
            self.assertEqual(s["sources_by_status"]["review"], 1)
            self.assertEqual(s["total_documents"], 2)
            self.assertEqual(s["admitted_documents"], 1)
            self.assertEqual(s["quarantined_documents"], 1)


class GetDocumentTests(unittest.TestCase):
    def _one(self, store):
        _add_source(store, "s1", status="approved")
        return store.ingest(source_id="s1", record_id="rec1", work_id="w1",
                            original_text="床前明月光", clean_text="床前明月光",
                            pipeline_version="v1", flags=())

    def test_get_document_returns_same_schema_as_iter(self):
        store, _ = _new_store()
        with store:
            doc_id = self._one(store)
            got = store.get_document(doc_id)
            self.assertIsNotNone(got)
            required = {"doc_id", "source_id", "record_id", "work_id", "original_text",
                        "clean_text", "pipeline_version", "flags", "metadata",
                        "clean_sha256"}
            self.assertTrue(required.issubset(got.keys()), got.keys())
            self.assertEqual(got["doc_id"], doc_id)
            self.assertEqual(got["clean_text"], "床前明月光")
            self.assertEqual(got["source_id"], "s1")
            self.assertEqual(got["record_id"], "rec1")

    def test_get_document_unknown_returns_none(self):
        store, _ = _new_store()
        with store:
            self.assertIsNone(store.get_document("nonexistent"))


class TransactionTests(unittest.TestCase):
    def test_transaction_batch_visible_after_commit(self):
        store, _ = _new_store()
        with store:
            _add_source(store, "s1", status="approved")
            with store.transaction():
                for i in range(50):
                    store.ingest(source_id="s1", record_id=f"r{i}", work_id="w",
                                 original_text=f"原文{i}", clean_text=f"clean{i}",
                                 pipeline_version="v1", flags=())
            self.assertEqual(len(list(store.iter_documents())), 50)

    def test_transaction_rolls_back_block_only(self):
        store, _ = _new_store()
        with store:
            _add_source(store, "s1", status="approved")
            store.ingest(source_id="s1", record_id="keep", work_id="w",
                         original_text="保留", clean_text="保留",
                         pipeline_version="v1", flags=())
            try:
                with store.transaction():
                    store.ingest(source_id="s1", record_id="drop", work_id="w",
                                 original_text="回滚", clean_text="回滚",
                                 pipeline_version="v1", flags=())
                    raise RuntimeError("boom")
            except RuntimeError:
                pass
            docs = {d["record_id"]: d for d in store.iter_documents()}
            self.assertIn("keep", docs)
            self.assertNotIn("drop", docs)


class ListSourcesTests(unittest.TestCase):
    def test_list_sources_empty(self):
        store, _ = _new_store()
        with store:
            self.assertEqual(store.list_sources(), [])

    def test_list_sources_returned_fields(self):
        store, _ = _new_store()
        with store:
            store.add_source("s1", url="u", revision="r1", license_name="Apache-2.0",
                             status="approved", metadata={"k": "v"})
            rows = store.list_sources()
            self.assertEqual(len(rows), 1)
            required = {"source_id", "url", "revision", "license_name", "status", "metadata"}
            self.assertTrue(required.issubset(rows[0].keys()), rows[0].keys())
            self.assertEqual(rows[0]["source_id"], "s1")
            self.assertEqual(rows[0]["url"], "u")
            self.assertEqual(rows[0]["revision"], "r1")
            self.assertEqual(rows[0]["license_name"], "Apache-2.0")
            self.assertEqual(rows[0]["status"], "approved")
            self.assertEqual(rows[0]["metadata"], {"k": "v"})


def _expected_doc_id(source_id, record_id, pipeline_version):
    canonical = json.dumps(
        [source_id, record_id, pipeline_version],
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


class StableIdTests(unittest.TestCase):
    def _make_store_and_doc(self):
        fd, path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        os.unlink(path)
        store = CorpusStore(path)
        with store:
            _add_source(store, "s1", status="approved")
            doc_id = store.ingest(
                source_id="s1", record_id="rec1", work_id="w1",
                original_text="床前明月光", clean_text="床前明月光",
                pipeline_version="v1", flags=(),
            )
        store.close()
        return path, doc_id

    def test_rebuilt_db_yields_stable_doc_id(self):
        path1, id1 = self._make_store_and_doc()
        path2, id2 = self._make_store_and_doc()
        try:
            self.assertEqual(id1, id2)
            self.assertEqual(id1, _expected_doc_id("s1", "rec1", "v1"))
        finally:
            for p in (path1, path2):
                try:
                    os.unlink(p)
                except FileNotFoundError:
                    pass

    def test_returned_dict_includes_original_sha256(self):
        store, _ = _new_store()
        with store:
            _add_source(store, "s1", status="approved")
            doc_id = store.ingest(
                source_id="s1", record_id="rec1", work_id="w1",
                original_text="床前明月光", clean_text="床前明月光",
                pipeline_version="v1", flags=(),
            )
        with store:
            doc = store.get_document(doc_id)
        self.assertIsNotNone(doc)
        self.assertEqual(
            doc["original_sha256"],
            hashlib.sha256("床前明月光".encode("utf-8")).hexdigest(),
        )
        self.assertEqual(doc["doc_id"], _expected_doc_id("s1", "rec1", "v1"))


class _FailingConn:
    """连接代用：commit 抛异常，close 记录是否被调用。"""

    def __init__(self):
        self.closed = False

    def commit(self):
        raise RuntimeError("commit failed")

    def rollback(self):
        pass

    def close(self):
        self.closed = True


class CommitFailureTests(unittest.TestCase):
    def test_commit_failure_propagates_and_closes_connection(self):
        store, path = _new_store()
        with store:
            _add_source(store, "s1", status="approved")
            store.ingest(
                source_id="s1", record_id="rec1", work_id="w1",
                original_text="床前明月光", clean_text="床前明月光",
                pipeline_version="v1", flags=(),
            )
        fake = _FailingConn()
        store._conn = fake
        try:
            store.__exit__(None, None, None)
            self.fail("expected commit failure to propagate")
        except RuntimeError as exc:
            self.assertIn("commit failed", str(exc))
        # commit 失败向外传播，finally 仍关闭连接并释放引用
        self.assertTrue(fake.closed)
        self.assertTrue(store.closed)
        self.assertIsNone(store._conn)
        store.close()
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    unittest.main()


def test_outer_failure_rolls_back_first_savepoint(tmp_path):
    import pytest
    from src.corpus.store import CorpusStore
    path=tmp_path/'outer.sqlite3'
    with pytest.raises(RuntimeError):
        with CorpusStore(path) as store:
            with store.transaction():
                store.add_source('rollback',url='https://example.org',revision='abc',license_name='MIT')
            raise RuntimeError('outer failure')
    with CorpusStore(path) as store:
        assert store.list_sources()==[]
