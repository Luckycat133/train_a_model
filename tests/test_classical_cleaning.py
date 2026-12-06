"""回归测试：src/corpus/cleaning.clean_text（纯函数）。

覆盖两个已发现案例后缀：
    '太保，俨然…【译文】穆宗刚开始执政时…'
    '有兩頭蛇。（出《廣古今五行記》）【译文】唐高宗…'
以及保留：'𠀀'、变体选择符、换行、正常括号、防误删经典引文、校注去除、HTML script/实体；
以及隔离：控制字符、PUA、空正文、无汉字、不平衡/密集括号。
反例：纯 HTML 标签移除、NFC/空白归一、明确校注清除属于安全operations，不应进 flags；
现代标记覆盖简繁及全/半角且 HTML 去标签后再次扫；
扩展 G/H 汉字 U+20000..U+323AF 视为汉字，PUA 不当汉字；
校注删除位置重叠/嵌套须合并外层；script 畸形标签不吞后面正文。
"""

import hashlib
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.corpus.cleaning import clean_text, VERSION  # noqa: E402


class ClassicalCleaningTests(unittest.TestCase):
    def assert_keys(self, res):
        self.assertEqual(res["version"], "classical-clean-v2")
        self.assertEqual(VERSION, "classical-clean-v2")
        self.assertEqual(set(res.keys()), {"text", "flags", "operations", "version"})
        self.assertIsInstance(res["flags"], list)
        self.assertTrue(all(isinstance(f, str) for f in res["flags"]))
        self.assertIsInstance(res["operations"], list)
        for op in res["operations"]:
            self.assertIsInstance(op, dict)
            self.assertIn("op", op)
            self.assertIsInstance(op["op"], str)

    def test_api_shape_and_version(self):
        res = clean_text("床前明月光")
        self.assert_keys(res)
        self.assertEqual(res["text"], "床前明月光")
        # 纯古文：NFC/CRLF/空白归一只记 operation，不进 quarantine flags
        self.assertEqual(res["flags"], [])
        self.assertTrue(any(op["op"] == "nfc" for op in res["operations"]))
        self.assertTrue(any(op["op"] == "whitespace_normalize" for op in res["operations"]))

    def test_modern_translation_suffix_1_not_truncated(self):
        text = "太保，俨然…【译文】穆宗刚开始执政时…"
        res = clean_text(text)
        self.assert_keys(res)
        self.assertIn("modern_translation", res["flags"])
        # 整条隔离，不只截前文：标记与后文都必须保留
        self.assertIn("【译文】", res["text"])
        self.assertIn("穆宗刚开始执政时", res["text"])
        self.assertEqual(res["text"], text)

    def test_modern_translation_suffix_2_citation_preserved(self):
        text = "有兩頭蛇。（出《廣古今五行記》）【译文】唐高宗…"
        res = clean_text(text)
        self.assert_keys(res)
        self.assertIn("modern_translation", res["flags"])
        # 出处引注不是校勘，必须完整保留
        self.assertIn("（出《廣古今五行記》）", res["text"])
        self.assertIn("唐高宗", res["text"])
        self.assertEqual(res["text"], text)

    def test_modern_markers_simplified_traditional_full_half(self):
        cases = [
            ("前文【譯文】后文", "【譯文】"),
            ("前文譯文：后文", "譯文："),
            ("前文譯文:后文", "譯文:"),
            ("前文译文:后文", "译文:"),
            ("前文白話譯文后文", "白話譯文"),
            ("前文【白话译文】后文", "【白话译文】"),
            ("前文现代汉语翻译后文", "现代汉语翻译"),
            ("前文译文：后文", "译文："),
        ]
        for text, marker in cases:
            res = clean_text(text)
            self.assertIn("modern_translation", res["flags"], text)
            self.assertIn(marker, res["text"], text)
            self.assertIn("后文", res["text"], text)

    def test_modern_translation_detected_after_html_strip(self):
        # <b>译文</b>： 去标签后应再次扫到现代译文标记，整条隔离
        text = "<b>译文</b>：后文"
        res = clean_text(text)
        self.assertIn("modern_translation", res["flags"])
        self.assertEqual(res["text"], "译文：后文")

    def test_other_modern_markers(self):
        res = clean_text("前文【白话译文】后文")
        self.assertIn("modern_translation", res["flags"])
        self.assertIn("后文", res["text"])

    def test_extended_han_preserved(self):
        text = "\U00020000文"
        res = clean_text(text)
        self.assertIn("\U00020000", res["text"])
        self.assertNotIn("no_cjk", res["flags"])

    def test_extension_g_han_is_cjk_not_pua(self):
        # U+30000 扩展 G，属统一表意文字 U+20000..U+323AF，视为汉字
        text = "\U00030000文"
        res = clean_text(text)
        self.assertIn("\U00030000", res["text"])
        self.assertNotIn("no_cjk", res["flags"])
        self.assertNotIn("pua_missing_char", res["flags"])

    def test_pua_with_real_han_is_not_no_cjk(self):
        # PUA 字符本身不算汉字，但文中还有真汉字则不应 no_cjk
        text = "文"  # U+E000 PUA + 汉字“文”
        res = clean_text(text)
        self.assertIn("", res["text"])
        self.assertIn("pua_missing_char", res["flags"])
        self.assertNotIn("no_cjk", res["flags"])

    def test_pua_only_is_no_cjk_and_isolated(self):
        text = ""  # 纯 PUA，无汉字
        res = clean_text(text)
        self.assertIn("pua_missing_char", res["flags"])
        self.assertIn("no_cjk", res["flags"])

    def test_variation_selector_preserved(self):
        text = "示️例"
        res = clean_text(text)
        self.assertEqual(res["text"], text)

    def test_poem_line_breaks_preserved(self):
        text = "床前明月光\n疑是地上霜"
        res = clean_text(text)
        self.assertEqual(res["text"], text)
        self.assertEqual(res["flags"], [])

    def test_normal_brackets_preserved(self):
        text = "（正常批注）句读。"
        res = clean_text(text)
        self.assertEqual(res["text"], text)
        self.assertEqual(res["flags"], [])

    def test_inline_html_stripped_is_safe_operation_not_flag(self):
        # 纯 <strong> 标签移除：古文保留，flags 为空，只记 operation
        text = "<strong>古文</strong>句读"
        res = clean_text(text)
        self.assertEqual(res["text"], "古文句读")
        self.assertEqual(res["flags"], [])
        self.assertTrue(any(op["op"] == "html_stripped" for op in res["operations"]))

    def test_classic_quote_not_mistaken_for_collation(self):
        text = "《易》曰：乾，元亨利贞。"
        res = clean_text(text)
        self.assertEqual(res["text"], text)
        self.assertEqual(res["flags"], [])

    def test_html_tags_stripped_entities_unescaped(self):
        text = "<p>《易》曰</p><i>语</i>&amp;"
        res = clean_text(text)
        self.assertEqual(res["text"], "《易》曰\n语&")
        self.assertEqual(res["flags"], [])  # 纯标签移除不进 flag
        self.assertTrue(any(op["op"] == "html_stripped" for op in res["operations"]))

    def test_script_content_removed_and_recorded(self):
        text = "<script>alert(1)</script>正文"
        res = clean_text(text)
        self.assertEqual(res["text"], "正文")
        self.assertIn("script_removed", res["flags"])
        self.assertTrue(any(op["op"] == "script_removed" for op in res["operations"]))

    def test_style_content_removed_and_recorded(self):
        text = "<style>body{}</style>正文"
        res = clean_text(text)
        self.assertEqual(res["text"], "正文")
        self.assertIn("style_removed", res["flags"])

    def test_script_internal_markup_does_not_swallow_tail(self):
        # script 内部含类标签文本（如 "</div>"）不应提前结束剥离；
        # 只有匹配的 </script> 才退出，后面正文保留。
        text = '<script>var x = "</div>";</script>正文后面'
        res = clean_text(text)
        self.assertEqual(res["text"], "正文后面")
        self.assertIn("script_removed", res["flags"])

    def test_collation_segments_removed_with_records(self):
        text = "正文（一作“异本”）续文（原作“旧本”）更尾"
        res = clean_text(text)
        self.assertEqual(res["text"], "正文续文更尾")
        self.assertEqual(res["flags"], [])  # 明确校注清除是安全 operation，不进 flags
        removed_ops = [op for op in res["operations"] if op["op"] == "collation_removed"]
        self.assertEqual(len(removed_ops), 2)

        seg = "（一作“异本”）"
        expected = {
            "op": "collation_removed",
            "removed_text": seg,
            "sha256": hashlib.sha256(seg.encode("utf-8")).hexdigest(),
            "position": [2, 10],
            "reason": "一作",
        }
        self.assertIn(expected, removed_ops)

    def test_nested_collation_merged_outer_no_repeat(self):
        # 嵌套校注：合并外层，只删除一次，不能重复拼接
        text = "前（一作（校作X））后"
        res = clean_text(text)
        self.assertEqual(res["text"], "前后")
        removed_ops = [op for op in res["operations"] if op["op"] == "collation_removed"]
        self.assertEqual(len(removed_ops), 1)
        self.assertEqual(removed_ops[0]["removed_text"], "（一作（校作X））")
        # 外层段为索引1..9，position 为 [start, end+1) = [1, 10]
        self.assertEqual(removed_ops[0]["position"], [1, 10])
        self.assertEqual(hashlib.sha256("（一作（校作X））".encode("utf-8")).hexdigest(), removed_ops[0]["sha256"])

    def test_disjoint_collation_removed_separately(self):
        # 相邻但不重叠的两段：各自删除，不合并、不重复拼接
        text = "A（一作B）（校作C）D"
        res = clean_text(text)
        self.assertEqual(res["text"], "AD")
        removed_ops = [op for op in res["operations"] if op["op"] == "collation_removed"]
        self.assertEqual(len(removed_ops), 2)
        self.assertEqual(removed_ops[0]["removed_text"], "（一作B）")
        self.assertEqual(removed_ops[1]["removed_text"], "（校作C）")

    def test_all_collation_keywords_removed(self):
        for keyword, segment in (
            ("一作", "（一作“异本”）"),
            ("原作", "（原作“旧本”）"),
            ("校作", "（校作“三本”）"),
            ("明抄", "（明抄本）"),
            ("底本", "（底本“甲”）"),
            ("据…改", "（据宋本改）"),
            ("据…改", "（據宋本改）"),
        ):
            res = clean_text("前" + segment + "后")
            self.assertNotIn(segment, res["text"], keyword)
            self.assertEqual(res["text"], "前后")
            ops = [op for op in res["operations"] if op["op"] == "collation_removed"]
            self.assertTrue(ops, keyword)
            self.assertTrue(any("…改" in op["reason"] if "…改" in keyword else keyword in op["reason"] for op in ops), keyword)
            for op in ops:
                self.assertEqual(hashlib.sha256(op["removed_text"].encode("utf-8")).hexdigest(), op["sha256"])

    def test_source_citation_not_removed(self):
        text = "有兩頭蛇。（出《廣古今五行記》）"
        res = clean_text(text)
        self.assertEqual(res["text"], text)
        collation_ops = [op for op in res["operations"] if op["op"] == "collation_removed"]
        self.assertEqual(collation_ops, [])

    def test_control_char_flagged_and_removed(self):
        text = "文\u0001字\u007f"
        res = clean_text(text)
        self.assertEqual(res["text"], "文字")
        self.assertIn("control_char", res["flags"])
        ops = [op for op in res["operations"] if op["op"] == "control_char_removed"]
        self.assertEqual(len(ops), 1)
        self.assertEqual(ops[0]["count"], 2)

    def test_empty_text_isolated(self):
        res = clean_text("")
        self.assertEqual(res["text"], "")
        self.assertIn("empty_text", res["flags"])

    def test_no_cjk_isolated(self):
        res = clean_text("ABC 123 !@#")
        self.assertIn("no_cjk", res["flags"])

    def test_imbalanced_brackets_conservative_isolate(self):
        text = "文（字（句"
        res = clean_text(text)
        self.assertEqual(res["text"], text)
        self.assertIn("conservative_isolate", res["flags"])
        self.assertTrue(any("brackets" in op["op"] for op in res["operations"]))

    def test_dense_collation_conservative_isolate(self):
        text = "（一作甲）（一作乙）（一作丙）（一作丁）（一作戊）"
        res = clean_text(text)
        self.assertEqual(res["text"], text)
        self.assertIn("conservative_isolate", res["flags"])

    def test_web_ad_flagged_not_silently_removed(self):
        text = "正文：点击此处查看更多内容"
        res = clean_text(text)
        self.assertIn("web_ad", res["flags"])
        self.assertIn("点击此处", res["text"])


if __name__ == "__main__":
    unittest.main()


def test_html_comments_are_quarantined_and_audited():
    res=clean_text("\u5e8f<!-- hidden -->\u6587")
    assert res['text']=="\u5e8f\u6587"
    assert 'html_comment_removed' in res['flags']
    op=next(x for x in res['operations'] if x['op']=='html_comments_removed')
    assert op['comments'][0]['text']==' hidden '
    assert op['comments'][0]['line_column']==[1,1]
    assert len(op['comments'][0]['sha256'])==64
    assert any(x['op']=='html_parse_transform' for x in res['operations'])
