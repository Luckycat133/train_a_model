"""古文语料纯文本清洗（纯函数）。

入口：
    clean_text(text: str) -> dict
        {'text': str, 'flags': list[str], 'operations': list[dict], 'version': str}

设计原则：
- 只做可追溯的变换，每项变换都记录在 operations 里；
- quarantine（flags 非空，DB 将整条隔离）仅用于：script/style 剥离、控制字符、PUA 缺字、
  现代译文标记、不平衡/过密/深度嵌套括号、空正文、无汉字、网页广告；
- 纯 HTML 标签移除、NFC、CRLF/空白归一、明确校注清除属于安全 operations，**不进 flags**，
  避免把带 <strong> 的古文整批误隔离；
- 繁简/异体字、扩展汉字（含 U+20000..U+323AF 扩展 G/H）、变体选择符、诗行换行、
  普通括号、经典引文全部保留；
- 只清除“完整括号中”且含明确校勘关键字的片段，重叠/嵌套合并外层，逐段记录 SHA256、
  位置、理由；从不静默抹掉可能正文。

版本：classical-clean-v2
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from html.parser import HTMLParser
from typing import Any, Dict, List, Tuple

VERSION = "classical-clean-v2"

# 现代译文标记：覆盖简繁及全/半角冒号。命中任一，整条视为现代翻译、隔离，不截断。
MODERN_TRANSLATION_MARKERS = (
    "【译文】",
    "【譯文】",
    "【白话译文】",
    "白話譯文",
    "现代汉语翻译",
    "譯文：",
    "譯文:",
    "译文：",
    "译文:",
)

# 校勘关键词：括号内仅命中这些，才视为校勘片段。
COLLATION_KEYWORDS = ("一作", "原作", "校作", "明抄", "底本")
COLLATION_JUAN_CHARS = ("據", "据")

# 扫描的成对括号。
BRACKET_PAIRS = (("(", ")"), ("（", "）"))
OPEN_TO_CLOSE = {op: cl for op, cl in BRACKET_PAIRS}
CLOSE_TO_OPEN = {cl: op for op, cl in BRACKET_PAIRS}

# 控制字符（保留 \n 用于诗行换行；其余移除并记录）。
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# 私有使用区（PUA 缺字编码）：保留字符，但必须标记隔离，不能静默抹掉，也不当汉字。
def _is_pua(ch: str) -> bool:
    cp = ord(ch)
    return (0xE000 <= cp <= 0xF8FF) or (0xF0000 <= cp <= 0xFFFFD) or (0x100000 <= cp <= 0x10FFFD)


def _has_cjk(text: str) -> bool:
    """统一表意文字范围 U+20000..U+323AF（含扩展 G/H）保守接受，PUA 不算汉字。"""
    for ch in text:
        cp = ord(ch)
        if (
            0x4E00 <= cp <= 0x9FFF
            or 0x3400 <= cp <= 0x4DBF
            or 0x20000 <= cp <= 0x323AF
        ):
            return True
    return False


# HTML 块级标签：出入各换一个行，保留诗行/段落结构。
_BLOCK_TAGS = frozenset(
    {
        "address",
        "article",
        "aside",
        "blockquote",
        "br",
        "canvas",
        "dd",
        "div",
        "dl",
        "dt",
        "fieldset",
        "figcaption",
        "figure",
        "footer",
        "form",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "nav",
        "noscript",
        "ol",
        "output",
        "p",
        "pre",
        "section",
        "table",
        "tbody",
        "td",
        "tfoot",
        "th",
        "thead",
        "tr",
        "ul",
        "video",
    }
)


class _HTMLCleaner(HTMLParser):
    """把 HTML 还原为纯文本：块级标签换行，script/style 内容剥离并记录。

    纯 inline/未知标签只移除标签、保留文字，记为安全 operation，不进 quarantine flags。
    script/style 用 _skip_tag 明确退出，避免畸形标签吞掉后面正文。
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: List[str] = []
        self.removed_tags: List[str] = []
        self.script_removed = False
        self.style_removed = False
        self.tags_dropped = 0
        self.comments = []
        self._skip_tag: str | None = None

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, str | None]]) -> None:
        if self._skip_tag is not None:
            return  # 仍在剥离 script/style 内部
        if tag in ("script", "style"):
            self._skip_tag = tag
            self.removed_tags.append(tag)
            if tag == "script":
                self.script_removed = True
            else:
                self.style_removed = True
            return
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")
            return
        self.tags_dropped += 1  # 行内/未知标签去掉，文字内容保留（安全 operation）

    def handle_endtag(self, tag: str) -> None:
        if self._skip_tag is not None:
            if tag == self._skip_tag:
                self._skip_tag = None  # 明确退出，不受畸形标签影响
            return
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")
            return
        self.tags_dropped += 1

    def handle_data(self, data: str) -> None:
        if self._skip_tag is not None:
            return  # script/style 内容：剥离
        self.parts.append(data)

    def handle_comment(self, data: str) -> None:
        self.comments.append({"text": data, "line_column": list(self.getpos()), "sha256": hashlib.sha256(data.encode()).hexdigest()})

    def cleaned(self) -> str:
        return "".join(self.parts)


def _strip_html(text: str, flags: set, operations: List[Dict[str, Any]]) -> str:
    parser = _HTMLCleaner()
    parser.feed(text)
    parser.close()
    if parser.tags_dropped or parser.removed_tags:
        # 纯标签移除属于安全 operation，不进 quarantine flags。
        operations.append(
            {
                "op": "html_stripped",
                "tags": parser.removed_tags,
                "dropped_inline_tags": parser.tags_dropped,
            }
        )
    if parser.script_removed:
        flags.add("script_removed")
        operations.append({"op": "script_removed", "detail": "script element content removed"})
    if parser.style_removed:
        flags.add("style_removed")
        operations.append({"op": "style_removed", "detail": "style element content removed"})
    result = parser.cleaned()
    if parser.comments:
        flags.add("html_comment_removed")
        operations.append({"op": "html_comments_removed", "comments": parser.comments})
    if result != text:
        operations.append({"op": "html_parse_transform", "input_sha256": hashlib.sha256(text.encode()).hexdigest(), "output_sha256": hashlib.sha256(result.encode()).hexdigest(), "input_chars": len(text), "output_chars": len(result)})
    return result


def _scan_brackets(text: str) -> Tuple[List[Tuple[int, int]], bool, int]:
    """返回：完整片段 (start, end_closed) 列表、是否不平衡、最大嵌套深度。"""
    stack: List[Tuple[str, int]] = []
    segments: List[Tuple[int, int]] = []
    max_depth = 0
    balanced = True
    for idx, ch in enumerate(text):
        if ch in OPEN_TO_CLOSE:
            stack.append((ch, idx))
            max_depth = max(max_depth, len(stack))
        elif ch in CLOSE_TO_OPEN:
            if stack and stack[-1][0] == CLOSE_TO_OPEN[ch]:
                _open, start = stack.pop()
                segments.append((start, idx))
            else:
                balanced = False  # 无匹配的右括号
    if stack:
        balanced = False  # 未闭合的左括号
    return segments, balanced, max_depth


def _collation_reason(inner: str) -> str | None:
    for kw in COLLATION_KEYWORDS:
        if kw in inner:
            return kw
    if any(jc in inner for jc in COLLATION_JUAN_CHARS) and "改" in inner:
        return "據…改"
    return None


def _remove_collation(
    text: str, flags: set, operations: List[Dict[str, Any]]
) -> str:
    segments, balanced, max_depth = _scan_brackets(text)

    # 校注密集或不平衡：保守隔离，不动任何一对括号（这类才进 quarantine flags）。
    if not balanced or len(segments) > 4 or max_depth > 3:
        flags.add("conservative_isolate")
        if not balanced:
            flags.add("brackets_imbalanced")
            operations.append({"op": "brackets_imbalanced", "detail": "unbalanced brackets detected"})
        if len(segments) > 4:
            flags.add("collation_dense")
        if max_depth > 3:
            flags.add("brackets_deeply_nested")
        return text

    removals: List[Tuple[int, int, str]] = []
    for start, end in segments:
        inner = text[start + 1 : end]
        reason = _collation_reason(inner)
        if reason is not None:
            removals.append((start, end, reason))

    if not removals:
        return text

    # 合并重叠/嵌套区间，取外层，避免重复拼接。
    removals.sort(key=lambda r: (r[0], r[1]))
    merged: List[Tuple[int, int, str]] = []
    for start, end, reason in removals:
        if merged and start <= merged[-1][1]:
            prev_start, prev_end, prev_reason = merged[-1]
            merged_reason = prev_reason if prev_reason == reason else f"{prev_reason};{reason}"
            merged[-1] = (prev_start, max(prev_end, end), merged_reason)
        else:
            merged.append((start, end, reason))

    out: List[str] = []
    prev_end = 0
    for start, end, reason in merged:
        out.append(text[prev_end:start])
        removed_text = text[start : end + 1]
        operations.append(
            {
                "op": "collation_removed",
                "removed_text": removed_text,
                "sha256": hashlib.sha256(removed_text.encode("utf-8")).hexdigest(),
                "position": [start, end + 1],
                "reason": reason,
            }
        )
        prev_end = end + 1
    out.append(text[prev_end:])
    return "".join(out)


_AD_PATTERNS = (
    r"点击(?:此处|这里|下方)",
    r"本文(?:转载|来源)",
    r"版权所有",
    r"扫(?:码|描)",
    r"广告(?:位|联系)",
    r"本站(?:原创|专注)",
)


def clean_text(text: str) -> dict:
    """清洗古文文本，返回 {'text', 'flags', 'operations', 'version'}。"""

    flags: set = set()
    operations: List[Dict[str, Any]] = []

    # 1. NFC 统一（安全 operation，繁简/异体字/扩展汉字/变体选择符均原样保留）。
    current = unicodedata.normalize("NFC", text)
    operations.append({"op": "nfc", "detail": "unicode normalization NFC"})

    # 2. HTML 去标签与实体反转；block 标签换行；script/style 内容剥离并记录（quarantine）。
    #    纯 inline 标签移除只记 operation，不进 flags。
    current = _strip_html(current, flags, operations)

    # 3. CRLF / 孤立 CR 统一为 \n（安全 operation）。
    current = current.replace("\r\n", "\n").replace("\r", "\n")
    operations.append({"op": "crlf_normalize", "detail": "CRLF/CR unified to LF"})

    # 4. 控制字符移除并记录位置（quarantine，\n 保留用于诗行换行）。
    control_positions: List[List[int]] = []
    kept: List[str] = []
    for i, ch in enumerate(current):
        if _CONTROL_RE.match(ch):
            control_positions.append([i, i + 1])
        else:
            kept.append(ch)
    current = "".join(kept)
    if control_positions:
        flags.add("control_char")
        operations.append(
            {
                "op": "control_char_removed",
                "count": len(control_positions),
                "positions": control_positions,
            }
        )

    # 5. PUA 缺字编码：保留字符，标记隔离（quarantine），绝不静默抹掉，也不当汉字。
    if any(_is_pua(ch) for ch in current):
        flags.add("pua_missing_char")
        operations.append(
            {"op": "pua_missing_char", "detail": "private use area code points kept, item isolated"}
        )

    # 6. 行内多余空白归一（每行内 collapse，两端修剪；诗行换行 \n 不动）（安全 operation）。
    lines = current.split("\n")
    lines = [re.sub(r"[ \t\x0b\x0c\xa0]+", " ", line).strip() for line in lines]
    current = "\n".join(lines).strip()
    operations.append({"op": "whitespace_normalize", "detail": "intra-line whitespace collapsed"})

    # 7. 现代译文标记：HTML 去标签后再次扫，避免 <b>译文</b>：绕过；
    #    命中则整条现代翻译、隔离，不截断前文（quarantine）。
    for marker in MODERN_TRANSLATION_MARKERS:
        if marker in current:
            flags.add("modern_translation")
            operations.append(
                {
                    "op": "modern_translation_detected",
                    "marker": marker,
                    "isolated": True,
                }
            )
            break

    # 8. 只清除完整括号中含明确校勘关键字的片段；重叠/嵌套合并外层；
    #    逐段记录 SHA256/位置/理由（安全 operation，不进 flags）。
    current = _remove_collation(current, flags, operations)

    # 9. 空正文 / 无汉字：隔离（quarantine）。_has_cjk 已排除 PUA、含扩展 G/H。
    if not current:
        flags.add("empty_text")
    elif not _has_cjk(current):
        flags.add("no_cjk")

    # 10. 网页广告：标记隔离，不静默删除（quarantine）。
    if any(re.search(pat, current) for pat in _AD_PATTERNS):
        flags.add("web_ad")
        operations.append({"op": "web_ad_detected", "detail": "web advertisement pattern matched, item isolated"})

    return {
        "text": current,
        "flags": sorted(flags),
        "operations": operations,
        "version": VERSION,
    }
