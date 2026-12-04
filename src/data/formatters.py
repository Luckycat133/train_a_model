"""Lingmao Moyun 数据格式化模块。

提供 JSON/CSV/纯文本转 JSONL、中英文分句及多轮对话格式（ShareGPT / OpenAI / 训练格式）转换，
并对所有文件写入入口执行输入同源别名保护（含同路径、软链与硬链接）。
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Union

from src.data.records import iter_jsonl, iter_text, read_json
from src.logger import get_logger

logger = get_logger("LingmaoMoyun.Formatter")


@dataclass
class FormatStats:
    """格式化统计信息。"""

    input_count: int = 0
    output_count: int = 0
    skipped_count: int = 0
    error_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "input": self.input_count,
            "output": self.output_count,
            "skipped": self.skipped_count,
            "errors": self.error_count,
            "conversion_rate": (
                f"{self.output_count / self.input_count * 100:.2f}%"
                if self.input_count > 0
                else "0%"
            ),
        }


class BaseFormatter:
    """格式化器基类，统一输出同源校验与记录流读取。"""

    def __init__(self, encoding: str = "utf-8", skip_invalid: bool = True):
        self.encoding = encoding
        self.skip_invalid = skip_invalid
        self.stats = FormatStats()

    def reset_stats(self) -> None:
        self.stats = FormatStats()

    def _open_output(self, input_path: Path, output_path: Path):
        """Reject input aliases before opening output for writing (preserves unrelated symlinks/modes)."""
        input_stat = Path(input_path).stat()
        try:
            output_stat = Path(output_path).stat()
        except FileNotFoundError:
            output_stat = None
        if output_stat is not None and os.path.samestat(input_stat, output_stat):
            raise ValueError("Input and output refer to the same file")
        return open(output_path, "w", encoding=self.encoding)

    def _write_validated_jsonl(
        self,
        input_path: Path,
        output_path: Path,
        records: Iterable[Dict[str, Any]],
        *,
        validate: Optional[Callable[[Dict[str, Any]], bool]] = None,
        transform: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> FormatStats:
        """Stream validated records to ``output_path`` after alias preflight."""
        with self._open_output(input_path, output_path) as out_f:
            for item in records:
                self.stats.input_count += 1
                if transform is not None:
                    try:
                        item = transform(item)
                    except Exception as exc:
                        logger.warning(f"转换失败: {exc}")
                        self.stats.error_count += 1
                        continue
                if validate is None or validate(item):
                    out_f.write(json.dumps(item, ensure_ascii=False) + "\n")
                    self.stats.output_count += 1
                else:
                    self.stats.skipped_count += 1
        return self.stats

    @staticmethod
    def _read_jsonl(file_path: Path, encoding: str = "utf-8") -> Iterator[Dict[str, Any]]:
        yield from iter_jsonl(
            file_path,
            encoding=encoding,
            on_invalid_line=lambda _num, line: logger.warning(f"无法解析JSON行: {line[:50]}..."),
        )

    @staticmethod
    def _read_json(file_path: Path, encoding: str = "utf-8") -> List[Dict[str, Any]]:
        return read_json(file_path, encoding=encoding)

    @staticmethod
    def _read_text(
        file_path: Path,
        encoding: str = "utf-8",
        include_line_id: bool = True,
    ) -> Iterator[Dict[str, Any]]:
        yield from iter_text(file_path, encoding=encoding, include_line_id=include_line_id)


class JSONLFormatter(BaseFormatter):
    """支持 JSON 数组/对象、JSONL、CSV 与纯文本统一转换为 JSONL。"""

    def __init__(
        self,
        encoding: str = "utf-8",
        skip_invalid: bool = True,
        text_field: str = "text",
    ):
        super().__init__(encoding=encoding, skip_invalid=skip_invalid)
        self.text_field = text_field

    def convert(
        self,
        input_path: Union[str, Path],
        output_path: Union[str, Path],
        input_format: Optional[str] = None,
    ) -> FormatStats:
        self.reset_stats()
        in_path = Path(input_path)
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        fmt = input_format or self._detect_format(in_path)
        logger.info(f"开始转换：{in_path} -> {out_path} (格式: {fmt})")

        handlers = {
            "json": self.convert_json_to_jsonl,
            "jsonl": self.convert_jsonl_to_jsonl,
            "csv": self.convert_csv_to_jsonl,
            "text": self.convert_text_to_jsonl,
        }
        if fmt not in handlers:
            logger.error(f"不支持的格式: {fmt}")
            raise ValueError(f"不支持的格式: {fmt}")

        handlers[fmt](in_path, out_path)
        logger.info(f"转换完成：{self.stats.to_dict()}")
        return self.stats

    def _detect_format(self, file_path: Path) -> str:
        suffix = file_path.suffix.lower()
        if suffix == ".json":
            with open(file_path, "r", encoding=self.encoding) as handle:
                first_line = next((line for line in handle if line.strip()), "")
                first_char = first_line.lstrip()[:1]
                if first_char == "[":
                    return "json"
                if first_char == "{":
                    try:
                        json.loads(first_line)
                    except json.JSONDecodeError:
                        return "json"
                    return "jsonl" if any(line.strip() for line in handle) else "json"
                return "unknown"
        if suffix == ".jsonl":
            return "jsonl"
        if suffix == ".csv":
            return "csv"
        if suffix in (".txt", ".text"):
            return "text"
        return "unknown"

    def convert_json_to_jsonl(self, input_path: Path, output_path: Path) -> FormatStats:
        data = self._read_json(input_path, encoding=self.encoding)
        return self._write_validated_jsonl(
            input_path, output_path, data, validate=self._validate_item
        )

    def convert_jsonl_to_jsonl(
        self,
        input_path: Path,
        output_path: Path,
        transform: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
    ) -> FormatStats:
        return self._write_validated_jsonl(
            input_path,
            output_path,
            self._read_jsonl(input_path, encoding=self.encoding),
            validate=self._validate_item,
            transform=transform,
        )

    def convert_csv_to_jsonl(
        self,
        input_path: Path,
        output_path: Path,
        text_columns: Optional[List[str]] = None,
        delimiter: str = ",",
    ) -> FormatStats:
        def _enrich_row(row: Dict[str, Any]) -> Dict[str, Any]:
            if text_columns:
                row["text"] = " ".join(row.get(col, "") for col in text_columns if col in row)
            return row

        with open(input_path, "r", encoding=self.encoding, newline="") as handle:
            reader = csv.DictReader(handle, delimiter=delimiter)
            return self._write_validated_jsonl(
                input_path,
                output_path,
                (_enrich_row(row) for row in reader),
                validate=self._validate_item,
            )

    def convert_text_to_jsonl(
        self,
        input_path: Path,
        output_path: Path,
        add_line_numbers: bool = False,
    ) -> FormatStats:
        records = self._read_text(input_path, encoding=self.encoding, include_line_id=True)
        if not add_line_numbers:
            # Preserve historical _read_text row shape ({"text": ..., "line_id": idx})
            pass
        return self._write_validated_jsonl(
            input_path, output_path, records, validate=self._validate_item
        )

    def _validate_item(self, item: Dict[str, Any]) -> bool:
        if not isinstance(item, dict):
            return False
        if self.text_field not in item:
            return True
        text = item.get(self.text_field, "")
        return isinstance(text, str) and len(text.strip()) > 0


class SentenceFormatter(BaseFormatter):
    """中英文句子级切分与元数据注入格式化器。"""

    CHINESE_PUNCTUATION = "。！？；"
    ENGLISH_PUNCTUATION = ".!?;"

    def __init__(
        self,
        encoding: str = "utf-8",
        skip_invalid: bool = True,
        keep_punctuation: bool = True,
        add_metadata: bool = False,
    ):
        super().__init__(encoding=encoding, skip_invalid=skip_invalid)
        self.keep_punctuation = keep_punctuation
        self.add_metadata = add_metadata
        self.chinese_pattern = re.compile(r"[^\n。！？；]+[。！？；]?", flags=re.UNICODE)
        self.english_pattern = re.compile(r"[^\n.!?;]+[.!?;]?", flags=re.UNICODE)

    def format(self, text: str) -> List[str]:
        if not text or not isinstance(text, str):
            return []

        sentences: List[str] = []
        for part, lang in self._split_by_language(text):
            splitter = self._split_chinese if lang == "chinese" else self._split_english
            sentences.extend(splitter(part))

        sentences = [s.strip() for s in sentences if s.strip()]
        if self.keep_punctuation:
            sentences = [self._ensure_punctuation(s) for s in sentences]
        return sentences

    @staticmethod
    def _split_by_language(text: str) -> List[tuple[str, str]]:
        chinese_ratio = len(re.findall(r"[\u4e00-\u9fff]", text)) / len(text) if text else 0
        if chinese_ratio > 0.3:
            return [(text, "chinese")]
        if chinese_ratio < 0.1:
            return [(text, "english")]
        return [(text, "mixed")]

    def _split_chinese(self, text: str) -> List[str]:
        sentences: List[str] = []
        current = ""
        for char in text:
            current += char
            if char in self.CHINESE_PUNCTUATION:
                sentences.append(current)
                current = ""
        if current.strip():
            sentences.append(current)
        return sentences

    def _split_english(self, text: str) -> List[str]:
        return [s.strip() for s in self.english_pattern.findall(text) if s.strip()]

    def _ensure_punctuation(self, sentence: str) -> str:
        sentence = sentence.strip()
        if not sentence:
            return sentence
        if sentence[-1] not in self.CHINESE_PUNCTUATION and sentence[-1] not in ".!?":
            return sentence + "。"
        return sentence

    def format_file(
        self,
        input_path: Union[str, Path],
        output_path: Union[str, Path],
        text_key: str = "text",
        output_key: str = "sentences",
    ) -> FormatStats:
        self.reset_stats()
        in_path = Path(input_path)
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"开始句子级别格式化：{in_path} -> {out_path}")

        with self._open_output(in_path, out_path) as out_f:
            for item in self._read_jsonl(in_path, encoding=self.encoding):
                self.stats.input_count += 1
                sentences = self.format(item.get(text_key, ""))
                if not sentences:
                    self.stats.skipped_count += 1
                    continue
                if self.add_metadata:
                    item[output_key] = sentences
                    item["sentence_count"] = len(sentences)
                    out_f.write(json.dumps(item, ensure_ascii=False) + "\n")
                    self.stats.output_count += 1
                else:
                    source_id = item.get("id", "")
                    for sent in sentences:
                        out_f.write(
                            json.dumps({"text": sent, "source_id": source_id}, ensure_ascii=False) + "\n"
                        )
                        self.stats.output_count += 1
        return self.stats

    def format_batch(self, texts: List[str], add_indices: bool = False) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for idx, text in enumerate(texts):
            sentences = self.format(text)
            if add_indices:
                results.append({"index": idx, "sentences": sentences, "count": len(sentences)})
            else:
                results.extend({"text": sent, "source_index": idx} for sent in sentences)
        return results


class DialogueFormatter(BaseFormatter):
    """多轮对话格式转换器（ShareGPT / OpenAI / 训练格式）。"""

    _TO_SHAREGPT_ROLE = {
        "system": "system",
        "user": "human",
        "assistant": "gpt",
        "human": "human",
        "bot": "gpt",
    }
    _TO_OPENAI_ROLE = {
        "human": "user",
        "gpt": "assistant",
        "assistant": "assistant",
        "user": "user",
        "system": "system",
    }
    _ROLE_PREFIX = {
        "system": "系统：",
        "user": "用户：",
        "assistant": "助手：",
    }
    _SPEAKER_LABEL = {
        "human": "用户",
        "gpt": "助手",
        "user": "用户",
        "assistant": "助手",
    }

    def __init__(
        self,
        encoding: str = "utf-8",
        skip_invalid: bool = True,
        default_role: str = "user",
    ):
        super().__init__(encoding=encoding, skip_invalid=skip_invalid)
        self.default_role = default_role

    def convert(
        self,
        input_path: Union[str, Path],
        output_path: Union[str, Path],
        input_format: str,
        output_format: str = "jsonl",
    ) -> FormatStats:
        self.reset_stats()
        in_path = Path(input_path)
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"开始对话格式转换：{in_path} ({input_format}) -> {out_path} ({output_format})")

        converters: Dict[str, Callable[[List[Dict[str, Any]]], List[Dict[str, Any]]]] = {
            "sharegpt": self.to_sharegpt,
            "openai": self.to_openai,
            "training": self.to_training_format,
        }
        converter = converters.get(output_format, lambda rows: rows)
        data = self._load_dialogue_data(in_path, input_format)

        with self._open_output(in_path, out_path) as out_f:
            for item in data:
                self.stats.input_count += 1
                converted = converter([item])
                if not converted:
                    self.stats.skipped_count += 1
                    continue
                for conv_item in converted:
                    out_f.write(json.dumps(conv_item, ensure_ascii=False) + "\n")
                    self.stats.output_count += 1
        return self.stats

    def _load_dialogue_data(self, file_path: Path, format_type: str) -> Iterable[Dict[str, Any]]:
        if format_type == "sharegpt":
            return self._read_json(file_path, encoding=self.encoding)
        if format_type in ("openai", "qa"):
            return self._read_jsonl(file_path, encoding=self.encoding)
        return list(self._read_jsonl(file_path, encoding=self.encoding))

    def to_sharegpt(
        self,
        data: List[Dict[str, Any]],
        system_prompt: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for item in data:
            if "conversations" in item:
                results.append(item)
                continue
            conversations: List[Dict[str, str]] = []
            if system_prompt:
                conversations.append({"from": "system", "value": system_prompt})
            if "messages" in item:
                for msg in item["messages"]:
                    role = msg.get("role", self.default_role)
                    conversations.append(
                        {
                            "from": self._TO_SHAREGPT_ROLE.get(role, role),
                            "value": msg.get("content", ""),
                        }
                    )
            elif "dialogue" in item:
                for turn in item["dialogue"]:
                    conversations.append(
                        {
                            "from": turn.get("speaker", self.default_role),
                            "value": turn.get("text", ""),
                        }
                    )
            if conversations:
                result: Dict[str, Any] = {"conversations": conversations}
                if "id" in item:
                    result["id"] = item["id"]
                results.append(result)
        return results

    def to_openai(
        self,
        data: List[Dict[str, Any]],
        system_prompt: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for item in data:
            if "messages" in item:
                results.append(item)
                continue
            messages: List[Dict[str, str]] = []
            sys_content = item.get("system") or system_prompt
            if sys_content:
                messages.append({"role": "system", "content": sys_content})

            if "conversations" in item:
                for conv in item["conversations"]:
                    from_val = conv.get("from", "")
                    messages.append(
                        {
                            "role": self._TO_OPENAI_ROLE.get(from_val, self.default_role),
                            "content": conv.get("value", ""),
                        }
                    )
            elif "dialogue" in item:
                for turn in item["dialogue"]:
                    messages.append(
                        {
                            "role": turn.get("speaker", self.default_role),
                            "content": turn.get("text", ""),
                        }
                    )
            if messages:
                result: Dict[str, Any] = {"messages": messages}
                if "id" in item:
                    result["id"] = item["id"]
                results.append(result)
        return results

    def to_training_format(
        self,
        data: List[Dict[str, Any]],
        system_prompt: Optional[str] = None,
        format_type: str = "plain",
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for item in self.to_openai(data, system_prompt):
            messages = item.get("messages", [])
            if format_type == "plain":
                results.append({"text": self._messages_to_plain_text(messages)})
            elif format_type == "prompt_response":
                for idx in range(1, len(messages)):
                    if messages[idx]["role"] == "assistant":
                        results.append(
                            {
                                "prompt": self._messages_to_plain_text(messages[:idx]),
                                "response": messages[idx]["content"],
                            }
                        )
            elif format_type == "full":
                results.append({"text": self._messages_to_plain_text(messages), "messages": messages})
        return results

    def _messages_to_plain_text(self, messages: List[Dict[str, str]]) -> str:
        parts = []
        for msg in messages:
            role = msg.get("role", "")
            prefix = self._ROLE_PREFIX.get(role, f"{role}：")
            parts.append(f"{prefix}{msg.get('content', '')}")
        return "\n\n".join(parts)

    def merge_conversations(
        self,
        conversations: List[Dict[str, Any]],
        delimiter: str = "\n\n",
    ) -> str:
        parts = []
        for conv in conversations:
            from_val = conv.get("from", "")
            speaker = self._SPEAKER_LABEL.get(from_val, from_val)
            parts.append(f"{speaker}：{conv.get('value', '')}")
        return delimiter.join(parts)


def create_formatter(formatter_type: str, **kwargs) -> BaseFormatter:
    """工厂函数：按类型（jsonl / sentence / dialogue）创建格式化器实例。"""
    registry = {
        "jsonl": JSONLFormatter,
        "sentence": SentenceFormatter,
        "dialogue": DialogueFormatter,
    }
    key = formatter_type.lower()
    if key not in registry:
        raise ValueError(f"不支持的格式化器类型: {formatter_type}")
    return registry[key](**kwargs)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Lingmao Moyun 数据格式化工具")
    parser.add_argument(
        "--type",
        type=str,
        default="jsonl",
        choices=["jsonl", "sentence", "dialogue"],
        help="格式化器类型",
    )
    parser.add_argument("--input", type=str, required=True, help="输入文件")
    parser.add_argument("--output", type=str, required=True, help="输出文件")
    parser.add_argument("--input-format", type=str, help="输入格式")
    parser.add_argument("--output-format", type=str, default="jsonl", help="输出格式")
    args = parser.parse_args()

    formatter = create_formatter(args.type)
    if args.type == "jsonl":
        formatter.convert(args.input, args.output, input_format=args.input_format)
    elif args.type == "dialogue":
        formatter.convert(
            args.input,
            args.output,
            input_format=args.input_format or "sharegpt",
            output_format=args.output_format,
        )
    else:
        formatter.format_file(args.input, args.output)

    print(f"格式化完成：{json.dumps(formatter.stats.to_dict(), indent=2, ensure_ascii=False)}")
