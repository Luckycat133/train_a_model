"""Lingmao Moyun 数据清洗模块。

提供文本清洗（保留 URL 后相邻非 URL/中文正文与标点）、哈希/编辑距离去重、多维质量过滤及组合清洗流水线。
"""

from __future__ import annotations

from collections import Counter
import hashlib
import re
from typing import Any, Dict, List, Optional, Set, Union
from pathlib import Path

from src.data.records import EMAIL_REGEX, WEB_URL_REGEX, ensure_distinct_paths, iter_jsonl, write_jsonl
from src.logger import get_logger

logger = get_logger("LingmaoMoyun.Cleaner")

_EMOJI_RANGES = (
    (0x1F600, 0x1F64F), (0x1F300, 0x1F5FF), (0x1F680, 0x1F6FF), (0x1F1E0, 0x1F1FF), (0x02702, 0x027B0),
    (0x024C2, 0x024FF), (0x1F900, 0x1F9FF), (0x1FA00, 0x1FA6F), (0x1FA70, 0x1FAFF), (0x02600, 0x026FF)
)

_CJK_RANGES = (
    (0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0x20000, 0x2A6DF), (0x2A700, 0x2B73F), (0x2B740, 0x2B81F),
    (0x2B820, 0x2CEAF), (0x2F800, 0x2FA1F)
)
_CJK_REGEX = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\U00020000-\U0002a6df\U0002a700-\U0002b73f\U0002b740-\U0002b81f\U0002b820-\U0002ceaf\U0002f800-\U0002fa1f]")

_SIMP_TO_TRAD_PAIRS: Dict[str, str] = {
    "与": "與", "为": "為", "当": "當", "发": "發", "开": "開", "无": "無",
    "见": "見", "长": "長", "东": "東", "丝": "絲", "丢": "丟", "两": "兩",
    "严": "嚴", "丧": "喪", "个": "個", "临": "臨", "丽": "麗", "举": "舉",
    "乌": "烏", "乐": "樂", "亩": "畝", "亲": "親", "亿": "億", "从": "從",
    "仑": "侖", "仓": "倉", "伙": "夥", "体": "體", "侠": "俠", "侣": "侶",
    "侦": "偵", "侧": "側", "侨": "僑", "货": "貨", "风": "風", "云": "雲",
    "书": "書", "诗": "詩", "词": "詞", "辞": "辭", "国": "國", "学": "學", "门": "門",
    "鸟": "鳥", "鱼": "魚", "马": "馬", "龙": "龍", "梦": "夢", "乡": "鄉",
}

_PUNCTUATION_TABLE = str.maketrans({
    "“": '"',
    "”": '"',
    "‘": "'",
    "’": "'",
})


class TextCleaner:
    """单条与批量文本清洗器。"""

    def __init__(
        self, remove_special_chars: bool = True, remove_emoji: bool = True, remove_urls: bool = True,
        remove_emails: bool = True, remove_html: bool = True, normalize_whitespace: bool = True,
        normalize_punctuation: bool = True, convert_to_simple: bool = False,
        convert_to_traditional: bool = False, custom_replacements: Optional[Dict[str, str]] = None
    ):
        self.remove_special_chars = remove_special_chars
        self.remove_emoji = remove_emoji
        self.remove_urls = remove_urls
        self.remove_emails = remove_emails
        self.remove_html = remove_html
        self.normalize_whitespace = normalize_whitespace
        self.normalize_punctuation = normalize_punctuation
        self.convert_to_simple = convert_to_simple
        self.convert_to_traditional = convert_to_traditional
        self.custom_replacements = custom_replacements or {}
        self._init_patterns()

    def _init_patterns(self) -> None:
        emoji_chars = "".join(f"{chr(start)}-{chr(end)}" for start, end in _EMOJI_RANGES)
        self.emoji_pattern = re.compile(f"[{emoji_chars}]+", flags=re.UNICODE)
        self.url_pattern = re.compile(WEB_URL_REGEX, flags=re.IGNORECASE)
        self.email_pattern = re.compile(EMAIL_REGEX)
        # Match actual HTML/XML tags only so bare '<'/'>' before text (e.g. 'https://example.com<NOTE')
        # does not merge adjacent text into the preceding URL before URL removal runs.
        self.html_pattern = re.compile(r"</?[A-Za-z!][^>]*>")
        self.whitespace_pattern = re.compile(r"\s+")
        self.control_chars_pattern = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x9F]")
        self.simp_to_trad_map = self._load_simp_trad_map()
        self.trad_to_simp_map = {trad: simp for simp, trad in self.simp_to_trad_map.items()}
        self._simp_table = str.maketrans(self.trad_to_simp_map)
        self._trad_table = str.maketrans(self.simp_to_trad_map)

    @staticmethod
    def _load_simp_trad_map() -> Dict[str, str]:
        return dict(_SIMP_TO_TRAD_PAIRS)

    def clean_text(self, text: str) -> str:
        result = text if isinstance(text, str) else str(text)
        if self.remove_html:
            result = self._remove_html(result)
        if self.remove_urls:
            result = self._remove_urls(result)
        if self.remove_emails:
            result = self._remove_emails(result)
        if self.remove_emoji:
            result = self._remove_emoji(result)
        if self.remove_special_chars:
            result = self._remove_special_chars(result)
        result = self._remove_control_chars(result)
        if self.normalize_whitespace:
            result = self._normalize_whitespace(result)
        if self.normalize_punctuation:
            result = self._normalize_punctuation(result)
        if self.convert_to_simple:
            result = self._convert_to_simple(result)
        elif self.convert_to_traditional:
            result = self._convert_to_traditional(result)
        for old, new in self.custom_replacements.items():
            result = result.replace(old, new)
        return result.strip()

    def clean_batch(self, texts: List[str]) -> List[str]:
        return [self.clean_text(text) for text in texts]

    def _remove_html(self, text: str) -> str:
        return self.html_pattern.sub("", text)

    def _remove_urls(self, text: str) -> str:
        return self.url_pattern.sub("", text)

    def _remove_emails(self, text: str) -> str:
        return self.email_pattern.sub("", text)

    def _remove_emoji(self, text: str) -> str:
        return self.emoji_pattern.sub("", text)

    def _remove_special_chars(self, text: str) -> str:
        return "".join(
            ch for ch in text if ch.isalnum() or ch.isspace() or ord(ch) < 128 or self._is_chinese_char(ch)
            or self._is_chinese_punctuation(ch)
        )

    @staticmethod
    def _is_chinese_char(char: str) -> bool:
        cp = ord(char)
        return any(start <= cp <= end for start, end in _CJK_RANGES)

    @staticmethod
    def _is_chinese_punctuation(char: str) -> bool:
        cp = ord(char)
        return 0x3000 <= cp <= 0x303F or 0xFF00 <= cp <= 0xFFEF

    def _remove_control_chars(self, text: str) -> str:
        return self.control_chars_pattern.sub("", text)

    def _normalize_whitespace(self, text: str) -> str:
        return self.whitespace_pattern.sub(" ", text).strip()

    @staticmethod
    def _normalize_punctuation(text: str) -> str:
        return text.translate(_PUNCTUATION_TABLE)

    def _convert_to_simple(self, text: str) -> str:
        return text.translate(self._simp_table)

    def _convert_to_traditional(self, text: str) -> str:
        return text.translate(self._trad_table)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "remove_special_chars": self.remove_special_chars,
            "remove_emoji": self.remove_emoji,
            "remove_urls": self.remove_urls,
            "normalize_whitespace": self.normalize_whitespace,
            "convert_to_simple": self.convert_to_simple,
            "convert_to_traditional": self.convert_to_traditional,
        }


class DataCleaner:
    """支持哈希去重与编辑距离相似度去重的数据去重器。"""

    _HASHERS = {
        "md5": hashlib.md5,
        "sha1": hashlib.sha1,
        "sha256": hashlib.sha256,
    }

    def __init__(
        self, hash_algorithm: str = "md5", similarity_threshold: float = 0.85, enable_similarity: bool = False
    ):
        self.hash_algorithm = hash_algorithm
        self.similarity_threshold = similarity_threshold
        self.enable_similarity = enable_similarity
        self._stats = {
            "total_input": 0,
            "total_output": 0,
            "duplicates_hash": 0,
            "duplicates_similarity": 0,
        }

    def deduplicate(
        self, data: List[Dict[str, Any]], key: str = "text", strategy: str = "hash",
        output_path: Optional[str] = None, *, source_path: Optional[Union[str, Path]] = None
    ) -> List[Dict[str, Any]]:
        if output_path and source_path is not None:
            ensure_distinct_paths(source_path, output_path)
        self._stats = {
            "total_input": len(data),
            "total_output": 0,
            "duplicates_hash": 0,
            "duplicates_similarity": 0,
        }

        if strategy in ("hash", "both"):
            data = self._deduplicate_by_hash(data, key)
        if strategy in ("similarity", "both") and self.enable_similarity:
            data = self._deduplicate_by_similarity(data, key)

        self._stats["total_output"] = len(data)
        if output_path:
            self._save_results(data, output_path, source_path=source_path)

        logger.info(
            f"去重完成：输入 {self._stats['total_input']} 条，" f"输出 {self._stats['total_output']} 条，"
            f"去除重复 {self._stats['total_input'] - self._stats['total_output']} 条"
        )
        return data

    def _deduplicate_by_hash(self, data: List[Dict[str, Any]], key: str) -> List[Dict[str, Any]]:
        seen_hashes: Set[str] = set()
        result = []
        for item in data:
            raw = item.get(key, "")
            text_hash = self._compute_hash(raw if isinstance(raw, str) else str(raw))
            if text_hash not in seen_hashes:
                seen_hashes.add(text_hash)
                result.append(item)
            else:
                self._stats["duplicates_hash"] += 1
        return result

    def _deduplicate_by_similarity(self, data: List[Dict[str, Any]], key: str) -> List[Dict[str, Any]]:
        if len(data) <= 1:
            return data
        result = [data[0]]
        for item in data[1:]:
            raw = item.get(key, "")
            text = raw if isinstance(raw, str) else str(raw)
            is_duplicate = False
            for existing in result:
                existing_raw = existing.get(key, "")
                existing_text = existing_raw if isinstance(existing_raw, str) else str(existing_raw)
                if self._compute_similarity(text, existing_text) >= self.similarity_threshold:
                    is_duplicate = True
                    self._stats["duplicates_similarity"] += 1
                    break
            if not is_duplicate:
                result.append(item)
        return result

    def _compute_hash(self, text: str) -> str:
        normalized = self._normalize_for_hash(text)
        hasher = self._HASHERS.get(self.hash_algorithm, hashlib.md5)
        return hasher(normalized.encode("utf-8")).hexdigest()

    @staticmethod
    def _normalize_for_hash(text: str) -> str:
        text = re.sub(r"\s+", "", text.lower())
        return re.sub(r"[^\w\u4e00-\u9fff]", "", text)

    @staticmethod
    def _compute_similarity(text1: str, text2: str) -> float:
        len1, len2 = len(text1), len(text2)
        if len1 == 0 and len2 == 0:
            return 1.0
        if len1 == 0 or len2 == 0:
            return 0.0

        prev = list(range(len2 + 1))
        for i in range(1, len1 + 1):
            curr = [i] + [0] * len2
            ch1 = text1[i - 1]
            for j in range(1, len2 + 1):
                cost = 0 if ch1 == text2[j - 1] else 1
                curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            prev = curr
        return 1.0 - (prev[len2] / max(len1, len2))

    @staticmethod
    def _save_results(
        data: List[Dict[str, Any]], output_path: str, *, source_path: Optional[Union[str, Path]] = None
    ) -> None:
        write_jsonl(output_path, data, source_path=source_path)
        logger.info(f"去重结果已保存到: {output_path}")

    def get_stats(self) -> Dict[str, int]:
        stats = self._stats.copy()
        stats["removed_total"] = stats["total_input"] - stats["total_output"]
        return stats


class QualityFilter:
    """多维数据质量过滤器（长度、中文比例、广告噪声与字符重复率）。"""

    _INCOMPLETE_TAILS = ("...", "……", "，")

    def __init__(
        self, min_length: int = 5, max_length: int = 10000, min_chinese_ratio: float = 0.0,
        max_repeat_ratio: float = 0.5, remove_noise: bool = True, remove_incomplete: bool = True
    ):
        self.min_length = min_length
        self.max_length = max_length
        self.min_chinese_ratio = min_chinese_ratio
        self.max_repeat_ratio = max_repeat_ratio
        self.remove_noise = remove_noise
        self.remove_incomplete = remove_incomplete
        self._reset_stats()
        self._init_noise_patterns()

    def _init_noise_patterns(self) -> None:
        self.noise_patterns = [
            re.compile(r"点击.+?查看"),
            re.compile(r"登录.+?注册"),
            re.compile(r"广告"),
            re.compile(r"分享到.+?"),
            re.compile(r"http[s]?://"),
            re.compile(r"www\."),
            re.compile(r"\d{3,}[-.]?\d{3,}[-.]?\d{4,}"),
            re.compile(r"^\d+$"),
            re.compile(r"^[\W_]+$"),
        ]
        self.greeting_patterns = [
            re.compile(r"^你好[啊呀吗么?]?\s*$"),
            re.compile(r"^hello[!,.]?\s*$", re.IGNORECASE),
            re.compile(r"^hi[!,.]?\s*$", re.IGNORECASE),
        ]

    def filter(self, data: List[Dict[str, Any]], text_key: str = "text") -> List[Dict[str, Any]]:
        self._reset_stats()
        self._stats["total_input"] = len(data)
        result = []

        for item in data:
            raw = item.get(text_key, "")
            text = raw if isinstance(raw, str) else str(raw)
            if not self._check_length(text):
                self._stats["removed_length"] += 1
            elif not self._check_language(text):
                self._stats["removed_language"] += 1
            elif self.remove_noise and self._is_noise(text):
                self._stats["removed_noise"] += 1
            elif self._check_repeat_ratio(text):
                self._stats["removed_repeat"] += 1
            else:
                result.append(item)

        self._stats["total_output"] = len(result)
        logger.info(
            f"质量过滤完成：输入 {self._stats['total_input']} 条，" f"输出 {self._stats['total_output']} 条，"
            f"过滤 {self._stats['total_input'] - self._stats['total_output']} 条"
        )
        return result

    def _reset_stats(self) -> None:
        self._stats = {
            "total_input": 0,
            "total_output": 0,
            "removed_length": 0,
            "removed_language": 0,
            "removed_noise": 0,
            "removed_repeat": 0,
        }

    def _check_length(self, text: str) -> bool:
        return self.min_length <= len(text) <= self.max_length

    def _check_language(self, text: str) -> bool:
        if self.min_chinese_ratio <= 0:
            return True
        ratio = len(re.findall(r"[\u4e00-\u9fff]", text)) / len(text) if text else 0
        return ratio >= self.min_chinese_ratio

    def _is_noise(self, text: str) -> bool:
        text_lower = text.lower().strip()
        if any(pattern.search(text) for pattern in self.noise_patterns):
            return True
        if any(pattern.match(text_lower) for pattern in self.greeting_patterns):
            return True
        if self.remove_incomplete and len(text) < 20 and text and text[-1] in self._INCOMPLETE_TAILS:
            return True
        return False

    def _check_repeat_ratio(self, text: str) -> bool:
        if len(text) < 10:
            return False
        most_common_count = Counter(text).most_common(1)[0][1]
        return (most_common_count / len(text)) > self.max_repeat_ratio

    def get_stats(self) -> Dict[str, int]:
        stats = self._stats.copy()
        stats["removed_total"] = stats["total_input"] - stats["total_output"]
        return stats


class CleaningPipeline:
    """组合文本清洗、哈希去重与质量过滤的数据清洗流水线。"""

    def __init__(
        self, cleaner: Optional[TextCleaner] = None, deduper: Optional[DataCleaner] = None,
        filter: Optional[QualityFilter] = None, text_key: str = "text"
    ):
        self.cleaner = cleaner or TextCleaner()
        self.deduper = deduper or DataCleaner()
        self.quality_filter = filter or QualityFilter()
        self.text_key = text_key
        self._stats: Dict[str, Any] = {}

    def process(
        self, data: List[Dict[str, Any]], output_path: Optional[str] = None, *,
        source_path: Optional[Union[str, Path]] = None
    ) -> List[Dict[str, Any]]:
        if output_path and source_path is not None:
            ensure_distinct_paths(source_path, output_path)
        logger.info(f"开始清洗流程，输入数据 {len(data)} 条")
        cleaned = [
            {**item, self.text_key: self.cleaner.clean_text(item[self.text_key])}
            if self.text_key in item
            else dict(item)
            for item in data
        ]
        strategy = "both" if self.deduper.enable_similarity else "hash"
        deduped = self.deduper.deduplicate(cleaned, key=self.text_key, strategy=strategy)
        filtered = self.quality_filter.filter(deduped, text_key=self.text_key)

        deduper_stats = self.deduper.get_stats()
        filter_stats = self.quality_filter.get_stats()
        self._stats = {
            "input": deduper_stats["total_input"],
            "output": filter_stats["total_output"],
            "cleaner": self.cleaner.get_stats(),
            "deduper": deduper_stats,
            "filter": filter_stats,
        }

        if output_path:
            self._save_results(filtered, output_path, source_path=source_path)

        retention = (
            self._stats["output"] / self._stats["input"] * 100 if self._stats["input"] > 0 else 0.0
        )
        logger.info(
            f"清洗流程完成：输入 {self._stats['input']} 条，" f"输出 {self._stats['output']} 条，保留率 {retention:.2f}%"
        )
        return filtered

    @staticmethod
    def _save_results(
        data: List[Dict[str, Any]], output_path: str, *, source_path: Optional[Union[str, Path]] = None
    ) -> None:
        write_jsonl(output_path, data, source_path=source_path)
        logger.info(f"清洗结果已保存到: {output_path}")

    def get_stats(self) -> Dict[str, Any]:
        return self._stats.copy()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Lingmao Moyun 数据清洗工具")
    parser.add_argument("--input", type=str, required=True, help="输入JSONL文件")
    parser.add_argument("--output", type=str, required=True, help="输出JSONL文件")
    parser.add_argument("--min-length", type=int, default=5, help="最小文本长度")
    parser.add_argument("--max-length", type=int, default=10000, help="最大文本长度")
    parser.add_argument("--remove-duplicates", action="store_true", help="去除重复")
    parser.add_argument("--enable-similarity", action="store_true", help="启用相似度去重")
    args = parser.parse_args()

    ensure_distinct_paths(args.input, args.output)
    raw_data = list(iter_jsonl(args.input))
    pipeline = CleaningPipeline(
        cleaner=TextCleaner(), deduper=DataCleaner(enable_similarity=args.enable_similarity),
        filter=QualityFilter(min_length=args.min_length, max_length=args.max_length)
    )
    result = pipeline.process(raw_data, output_path=args.output, source_path=args.input)
    print(f"清洗完成：{len(result)} / {len(raw_data)} 条数据")
