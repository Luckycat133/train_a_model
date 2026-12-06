"""回归测试：src/corpus/snapshot.export_snapshot（可封存快照导出）。

仅使用 Python 标准库 + unittest，不导入 src 包（避免拉入 Torch）。
通过 importlib 从文件路径加载 src/corpus/snapshot.py。snapshot 对 store 的唯一
依赖是 iter_documents(admitted_only=True)，故测试中使用固定 doc_id 的测试性
假 store，保证导出可复现、可断言字节一致。

覆盖回归点：
- 同书多章保留且同 split
- 跨来源 exact 与近重复合簇后隔离（唯一副本）
- 译文/未批准 source 不进入 snapshot（仅隔离接口，由 store admitted_only 控制）
- 重复导出字节一致；已存在输出拒绝；空 split 明确失败
- 清洗正文繁体未被 OpenCC 改写（text 与 clean_text 严格一致）
- 候选计数与 near-dup 非穷尽声明写入 manifest

注意：snapshot 要求默认三 split 皆非空，否则明确失败。因此每个用例均
选取落入 train/validation/test 的 doc_id，并给不同 split 的文档分配不同
work_id（避免被同一 split component 并入同一 split）。
"""

import hashlib
import importlib.util
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_CORPUS = os.path.normpath(os.path.join(HERE, "..", "src", "corpus"))
SNAPSHOT_PATH = os.path.join(SRC_CORPUS, "snapshot.py")

SEED = 1729


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_snapshot = _load_module("corpus_snapshot_under_test", SNAPSHOT_PATH)
export_snapshot = _snapshot.export_snapshot


def _expected_split(doc_id, seed=SEED):
    """与 snapshot 内 seeded SHA 保持一致的独立复现，用于断言分桶。"""
    bucket = int(
        hashlib.sha256(f"{seed}:{doc_id}".encode("utf-8")).hexdigest(), 16
    ) % 10000
    if bucket < 9800:
        return "train"
    if bucket < 9900:
        return "validation"
    return "test"


def _pick_doc_ids(count_per_split=3):
    """选出分别落入 train/validation/test 的固定 doc_id。"""
    chosen = {"train": [], "validation": [], "test": []}
    for i in range(200000):
        did = f"det_doc_{i:06d}"
        sp = _expected_split(did)
        if len(chosen[sp]) < count_per_split:
            chosen[sp].append(did)
        if all(len(v) >= count_per_split for v in chosen.values()):
            break
    for sp, ids in chosen.items():
        assert len(ids) >= count_per_split, f"未能选出足够 {sp} 的 doc_id"
    return chosen


def _fillers(chosen, exclude_ids=()):
    """为三 split 各补充一条独立分量的填充文档，保证三 split 皆非空。"""
    docs = []
    for sp in ("train", "validation", "test"):
        for did in chosen[sp]:
            if did in exclude_ids:
                continue
            docs.append(_make_doc(did, f"{sp} 填充正文 {did}。",
                                  work_id=f"w_fill_{sp}_{did}"))
            break
    return docs


def _make_doc(doc_id, clean_text, work_id, source_id="s1", record_id="r",
              pipeline_version="pv1", flags=()):
    clean = clean_text
    return {
        "doc_id": doc_id,
        "source_id": source_id,
        "record_id": record_id,
        "work_id": work_id,
        "original_text": clean,
        "clean_text": clean,
        "pipeline_version": pipeline_version,
        "flags": list(flags),
        "metadata": {},
        "clean_sha256": hashlib.sha256(clean.encode("utf-8")).hexdigest(),
    }


class _FakeStore:
    def __init__(self, docs):
        self._docs = list(docs)
        self.last_admitted_only = None

    def get_document(self, doc_id):
        return next((d for d in self._docs if d["doc_id"]==doc_id), None)

    def iter_documents(self, admitted_only=True):
        self.last_admitted_only = admitted_only
        for d in self._docs:
            yield d


class _Env:
    def __init__(self):
        self.tmp = tempfile.mkdtemp(prefix="snapshot_test_")

    def out(self, name):
        return os.path.join(self.tmp, name)

    def cleanup(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class _ReadBack:
    def __init__(self, env, out_dir):
        self.env = env
        self.out_dir = out_dir
        self.rows = {}
        self.manifest = None
        for split in ("train", "validation", "test"):
            p = Path(out_dir) / f"{split}.jsonl"
            rows = []
            if p.exists():
                with p.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            rows.append(json.loads(line))
            self.rows[split] = rows
        mp = Path(out_dir) / "manifest.json"
        if mp.exists():
            with mp.open("r", encoding="utf-8") as f:
                self.manifest = json.load(f)

    def all_rows(self):
        rows = []
        for split in ("train", "validation", "test"):
            rows.extend(self.rows[split])
        return rows

    def row_by_doc(self, doc_id):
        for row in self.all_rows():
            if row["doc_id"] == doc_id:
                return row
        return None


_REQUIRED_ROW_KEYS = {
    "split", "pipeline_version",
    "text", "doc_id", "work_id", "split_group",
    "duplicate_group", "source_id", "record_id", "clean_sha256",
}


class BasicExportTests(unittest.TestCase):
    def setUp(self):
        self.env = _Env()

    def tearDown(self):
        self.env.cleanup()

    def test_export_produces_three_non_empty_splits_with_required_keys(self):
        chosen = _pick_doc_ids()
        # 不同 split 分配不同 work_id，避免被同一 split component 并入同一 split。
        docs = [
            _make_doc(chosen["train"][0], "唐诗第一章内容……此处是训练分片正文。",
                      work_id="w_train"),
            _make_doc(chosen["validation"][0], "宋词第二章内容……此处是验证分片正文。",
                      work_id="w_validation"),
            _make_doc(chosen["test"][0], "元曲第三章内容……此处是测试分片正文。",
                      work_id="w_test"),
        ]
        store = _FakeStore(docs)
        out_dir = self.env.out("snapshot_out")
        manifest = export_snapshot(store, out_dir, seed=SEED, near_dedup=True)

        self.assertTrue(store.last_admitted_only is True)
        for split in ("train", "validation", "test"):
            self.assertTrue(Path(out_dir, f"{split}.jsonl").exists(),
                            f"{split}.jsonl 应存在")
        self.assertTrue(Path(out_dir, "manifest.json").exists())

        rb = _ReadBack(self.env, out_dir)
        for split in ("train", "validation", "test"):
            self.assertGreaterEqual(len(rb.rows[split]), 1, f"{split} 应非空")
            for row in rb.rows[split]:
                self.assertEqual(set(row.keys()), _REQUIRED_ROW_KEYS, row.keys())
                self.assertEqual(row["split"], split)
                self.assertTrue(row["split_group"].startswith("det_doc_"))

        # 输出总数等于输入（无重复），且 text 与 clean_text 严格一致（未 OpenCC 改写）
        self.assertEqual(len(rb.all_rows()), 3)
        for row in rb.all_rows():
            src = next(d for d in docs if d["doc_id"] == row["doc_id"])
            self.assertEqual(row["text"], src["clean_text"])
            self.assertEqual(row["duplicate_group"], row["doc_id"])

    def test_manifest_contains_required_summary(self):
        chosen = _pick_doc_ids()
        docs = [
            _make_doc(chosen["train"][0], "训练文档内容用于断言 manifest 摘要字段。",
                      work_id="w_train"),
            _make_doc(chosen["validation"][0], "验证文档内容用于断言 manifest 摘要字段。",
                      work_id="w_validation"),
            _make_doc(chosen["test"][0], "测试文档内容用于断言 manifest 摘要字段。",
                      work_id="w_test"),
        ]
        store = _FakeStore(docs)
        out_dir = self.env.out("snapshot_manifest")
        manifest = export_snapshot(store, out_dir, seed=SEED, near_dedup=True)

        self.assertIn("files", manifest)
        self.assertIn("counts", manifest)
        self.assertIn("strategy", manifest)
        self.assertIn("dependency_versions", manifest)
        self.assertIn("near_dedup_note", manifest)
        self.assertEqual(manifest["counts"]["train"], 1)
        self.assertEqual(manifest["counts"]["validation"], 1)
        self.assertEqual(manifest["counts"]["test"], 1)
        for split in ("train", "validation", "test"):
            info = manifest["files"][split]
            self.assertIn("sha256", info)
            self.assertIn("count", info)
            self.assertIn("chars", info)
            p = Path(out_dir, f"{split}.jsonl")
            actual = hashlib.sha256(p.read_bytes()).hexdigest()
            self.assertEqual(info["sha256"], actual)
        self.assertIn("not exhaustive", manifest["near_dedup_note"])
        self.assertIn("false negative", manifest["near_dedup_note"].lower())
        self.assertIn("python", manifest["dependency_versions"])
        self.assertIn("datasketch", manifest["dependency_versions"])


class SameBookMultiChapterTests(unittest.TestCase):
    def setUp(self):
        self.env = _Env()

    def tearDown(self):
        self.env.cleanup()

    def test_same_work_multiple_chapters_retained_and_same_split(self):
        chosen = _pick_doc_ids()
        # 同一书（同 work_id）的三章：同一 split component，应全部保留且同 split。
        chapter_texts = [
            "红楼梦第一回：故事开端，贾宝玉与林黛玉初次相遇，情愫暗生。",
            "红楼梦第二回：贾母寿辰，大观园筵席，众姊妹吟诗作对。",
            "红楼梦第三回：王熙凤掌家，贾政讲学，正邪势力初现端倪。",
        ]
        chapter_docs = [
            _make_doc(f"book_ch_{i}", t, work_id="book_honglou",
                      source_id="s_book", record_id=f"ch{i+1}")
            for i, t in enumerate(chapter_texts)
        ]
        chapters_splits = {_expected_split(d["doc_id"]) for d in chapter_docs}
        self.assertEqual(len(chapters_splits), 1, "同一书章节落入同一 split component")

        # 补充另外两个 split 的文档（不同 work_id，独立分量），使三 split 皆非空。
        filler_docs = []
        for sp in ("train", "validation", "test"):
            if sp in chapters_splits:
                continue
            did = chosen[sp][1]
            filler_docs.append(
                _make_doc(did, f"{sp} 填充正文用于保证该 split 非空。", work_id=f"w_{sp}")
            )
        docs = chapter_docs + filler_docs

        store = _FakeStore(docs)
        out_dir = self.env.out("book_snapshot")
        export_snapshot(store, out_dir, seed=SEED, near_dedup=True)

        rb = _ReadBack(self.env, out_dir)
        chapter_rows = [r for r in rb.all_rows()
                        if r["doc_id"].startswith("book_ch_")]
        self.assertEqual(len(chapter_rows), 3, "同书多章应全部保留为唯一副本")
        chapter_splits = {r["split_group"] for r in chapter_rows}
        self.assertEqual(len(chapter_splits), 1, "同书多章应同 split_group")
        for row in chapter_rows:
            self.assertEqual(row["work_id"], "book_honglou")
            self.assertEqual(row["duplicate_group"], row["doc_id"],
                             "无重复时组即自身")


class DedupTests(unittest.TestCase):
    def setUp(self):
        self.env = _Env()

    def tearDown(self):
        self.env.cleanup()

    def test_exact_duplicate_across_sources_isolated_to_one_rep(self):
        chosen = _pick_doc_ids()
        shared = ("曹操曰：老子治国，有方略矣。此段文字在两个来源完全一致。")
        dup_ids = (chosen["train"][0], chosen["validation"][0])
        docs = [
            _make_doc(dup_ids[0], shared, work_id="w_exact_a",
                      source_id="src_a", record_id="r1"),
            _make_doc(dup_ids[1], shared, work_id="w_exact_b",
                      source_id="src_b", record_id="r2"),
        ]
        docs += _fillers(chosen, exclude_ids=set(dup_ids))
        store = _FakeStore(docs)
        out_dir = self.env.out("exact_snapshot")
        export_snapshot(store, out_dir, seed=SEED, near_dedup=True)

        rb = _ReadBack(self.env, out_dir)
        # exact 副本在 UF_conn 中相连（同一 split），且 UF_dedup 同组，故仅输出一条 rep。
        dup_rows = [r for r in rb.all_rows() if r["doc_id"] in dup_ids]
        self.assertEqual(len(dup_rows), 1, "跨来源 exact 副本应隔离为唯一副本")
        row = dup_rows[0]
        self.assertEqual(row["duplicate_group"], row["doc_id"])

    def test_near_duplicate_across_sources_isolated_to_one_rep(self):
        chosen = _pick_doc_ids()
        base = ("诸葛亮出师表：臣亮言：先帝创业未半而中道崩殂，今天下三分，"
                "益州疲弊，此诚危急存亡之秋也。")
        # 追加纯汉字，使 exact 指纹不同，但 3gram Jaccard 仍 >= 0.85。
        near = base + "臣诚惶诚恐"
        dup_ids = (chosen["train"][0], chosen["validation"][0])
        docs = [
            _make_doc(dup_ids[0], base, work_id="w_near_a",
                      source_id="src_a", record_id="r1"),
            _make_doc(dup_ids[1], near, work_id="w_near_b",
                      source_id="src_b", record_id="r2"),
        ]
        docs += _fillers(chosen, exclude_ids=set(dup_ids))
        store = _FakeStore(docs)
        out_dir = self.env.out("near_snapshot")
        export_snapshot(store, out_dir, seed=SEED, near_dedup=True)

        rb = _ReadBack(self.env, out_dir)
        dup_rows = [r for r in rb.all_rows() if r["doc_id"] in dup_ids]
        self.assertEqual(len(dup_rows), 1, "跨来源近重复应隔离为唯一副本")

    def test_near_dedup_disabled_keeps_both(self):
        chosen = _pick_doc_ids()
        base = ("张良曰：运筹帷幄之中，决胜千里之外。内容用于近重复开关测试。")
        # 追加非标点汉字，使 exact 指纹不同；near_dedup=False 时不做近重复去重。
        near = base + "，臣诚惶诚恐，顿首顿首。"
        dup_ids = (chosen["train"][0], chosen["validation"][0])
        docs = [
            _make_doc(dup_ids[0], base, work_id="w_nd_a",
                      source_id="s1", record_id="r1"),
            _make_doc(dup_ids[1], near, work_id="w_nd_b",
                      source_id="s2", record_id="r2"),
        ]
        docs += _fillers(chosen, exclude_ids=set(dup_ids))
        store = _FakeStore(docs)
        out_dir = self.env.out("nd_off_snapshot")
        export_snapshot(store, out_dir, seed=SEED, near_dedup=False)

        rb = _ReadBack(self.env, out_dir)
        # near_dedup=False：两条相似文档不去重，各自作为 rep 保留。
        dup_rows = [r for r in rb.all_rows() if r["doc_id"] in dup_ids]
        self.assertEqual(len(dup_rows), 2, "near_dedup=False 时保留两条")

    def test_short_text_only_exact_no_near(self):
        # 短文本（<20 字）不做 near dedup，相似但不等价的短文本均保留。
        # 追加非标点汉字，使 exact 指纹不同（尾标点会被指纹去标点抹除）。
        chosen = _pick_doc_ids()
        short1 = "春风得意马蹄疾"
        short2 = "春风得意马蹄疾意"
        dup_ids = (chosen["train"][0], chosen["validation"][0])
        docs = [
            _make_doc(dup_ids[0], short1, work_id="w_short_a",
                      source_id="s1", record_id="r1"),
            _make_doc(dup_ids[1], short2, work_id="w_short_b",
                      source_id="s2", record_id="r2"),
        ]
        docs += _fillers(chosen, exclude_ids=set(dup_ids))
        store = _FakeStore(docs)
        out_dir = self.env.out("short_snapshot")
        export_snapshot(store, out_dir, seed=SEED, near_dedup=True)

        rb = _ReadBack(self.env, out_dir)
        dup_rows = [r for r in rb.all_rows() if r["doc_id"] in dup_ids]
        self.assertEqual(len(dup_rows), 2, "短文本仅 exact，相似短文本均保留")


class IsolationTests(unittest.TestCase):
    def setUp(self):
        self.env = _Env()

    def tearDown(self):
        self.env.cleanup()

    def test_snapshot_requests_admitted_only_isolation_interface(self):
        chosen = _pick_doc_ids()
        target = chosen["train"][0]
        docs = [_make_doc(target, "正常内容，用于断言 admitted_only 被请求。",
                          work_id="w_iso")]
        docs += _fillers(chosen, exclude_ids={target})
        store = _FakeStore(docs)
        out_dir = self.env.out("iso_snapshot")
        export_snapshot(store, out_dir, seed=SEED, near_dedup=True)
        self.assertTrue(store.last_admitted_only is True)

    def test_text_preserves_traditional_chinese_not_opencc_rewritten(self):
        chosen = _pick_doc_ids()
        target = chosen["train"][0]
        trad = "龍門客棧，舊事重提。這裡的繁體字必須原樣保留，不被 opencc 改寫。"
        docs = [_make_doc(target, trad, work_id="w_trad",
                          source_id="s1", record_id="r1")]
        docs += _fillers(chosen, exclude_ids={target})
        store = _FakeStore(docs)
        out_dir = self.env.out("trad_snapshot")
        export_snapshot(store, out_dir, seed=SEED, near_dedup=True)

        rb = _ReadBack(self.env, out_dir)
        row = rb.row_by_doc(target)
        self.assertIsNotNone(row)
        self.assertEqual(row["text"], trad)
        self.assertIn("龍", row["text"])
        self.assertIn("舊", row["text"])


class DeterminismAndEdgeTests(unittest.TestCase):
    def setUp(self):
        self.env = _Env()

    def tearDown(self):
        self.env.cleanup()

    def test_repeat_export_byte_identical(self):
        chosen = _pick_doc_ids(count_per_split=4)
        docs = []
        for sp in ("train", "validation", "test"):
            for did in chosen[sp]:
                docs.append(_make_doc(did, f"{sp} 正文内容 {did}。",
                                      work_id=f"w_repeat_{sp}_{did}"))

        def run(name):
            out_dir = self.env.out(name)
            store = _FakeStore(list(docs))
            export_snapshot(store, out_dir, seed=SEED, near_dedup=True)
            return out_dir

        d1 = run("repeat_a")
        d2 = self.env.out("repeat_b")
        store2 = _FakeStore(list(docs))
        export_snapshot(store2, d2, seed=SEED, near_dedup=True)

        for split in ("train", "validation", "test"):
            b1 = Path(d1, f"{split}.jsonl").read_bytes()
            b2 = Path(d2, f"{split}.jsonl").read_bytes()
            self.assertEqual(b1, b2, f"{split} 重复导出应字节一致")
        m1 = json.loads(Path(d1, "manifest.json").read_text(encoding="utf-8"))
        m2 = json.loads(Path(d2, "manifest.json").read_text(encoding="utf-8"))
        m1.pop("out", None)
        m2.pop("out", None)
        self.assertEqual(m1, m2, "manifest 重复导出应字节一致（out 字段随目录名不同除外）")

    def test_existing_output_refused(self):
        chosen = _pick_doc_ids()
        target = chosen["train"][0]
        docs = [_make_doc(target, "已存在输出拒绝测试正文。", work_id="w_exist")]
        docs += _fillers(chosen, exclude_ids={target})
        store = _FakeStore(docs)
        out_dir = self.env.out("exist_snapshot")
        export_snapshot(store, out_dir, seed=SEED, near_dedup=True)
        self.assertTrue(Path(out_dir).exists())
        with self.assertRaises(FileExistsError):
            export_snapshot(store, out_dir, seed=SEED, near_dedup=True)

    def test_empty_split_raises(self):
        # 只构造落入同一 split 的单条文档，其余 split 为空，应明确失败且不留产出。
        target_did = None
        for i in range(500):
            did = f"one_split_doc_{i:04d}"
            if _expected_split(did) == "train":
                target_did = did
                break
        self.assertIsNotNone(target_did)
        docs = [_make_doc(target_did, "唯一文档，仅落入 train，导致 val/test 为空。",
                          work_id="w_one")]
        store = _FakeStore(docs)
        out_dir = self.env.out("empty_split_snapshot")
        with self.assertRaises(ValueError):
            export_snapshot(store, out_dir, seed=SEED, near_dedup=True)
        self.assertFalse(Path(out_dir).exists(), "空 split 时不应留下部分产出")


if __name__ == "__main__":
    unittest.main()


def test_mixed_pipeline_versions_are_refused(tmp_path):
    import pytest
    docs=[_make_doc('a','天地玄黃宇宙洪荒','w1',pipeline_version='v1'),_make_doc('b','日月盈昃辰宿列張','w2',pipeline_version='v2')]
    with pytest.raises(ValueError,match='mixed cleaning'):
        export_snapshot(_FakeStore(docs),tmp_path/'mixed')
