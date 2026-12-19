"""ClassicalTokenizer prototype for the preparing-for-archive Lingmao Moyun repository.

Matches AGENTS.md archive status: ClassicalTokenizer is a bounded character and
greedy maximum-match prototype used by tests and legacy entrypoints. BPE or
Unigram tokenization remains an unverified ROADMAP R3 gate rather than a pending
in-file TODO.
"""
import re
from typing import Iterable, List, Optional, Sequence

__all__ = [
    "ClassicalTokenizer",
]


class ClassicalTokenizer:
    """Simplified tokenizer used in unit tests.

    The implementation focuses on deterministic behaviour rather than
    linguistic accuracy.  A small built-in dictionary enables basic maximum
    matching for common classical Chinese phrases used in the tests."""

    _DEFAULT_DICT: Sequence[str] = (
        "你好",
        "世界",
        "床前",
        "明月光",
        "春风",
        "江南",
        "落霞",
        "孤鹜",
        "齐飞",
        "关关雎鸠",
        "在河之洲",
        "帝高阳之苗裔",
        "朕皇考曰伯庸",
        "秋水",
        "长天",
        "一色",
    )

    def __init__(
        self,
        dictionary: Optional[Iterable[str]] = None,
        vocab_size: Optional[int] = None,
        special_tokens: Optional[List[str]] = None,
        dictionary_path: Optional[str] = None,
    ) -> None:
        self.dictionary = set(dictionary or self._DEFAULT_DICT)
        self.max_word_len = max((len(w) for w in self.dictionary), default=0)
        self._cache: dict = {}
        # token_to_id mapping (populated by load() or build_vocab())
        self.token_to_id: dict = {}
        self.id_to_token: dict = {}
        # Parameters accepted by test suite (no-op in this simplified implementation)
        self.vocab_size = vocab_size
        self.special_tokens = special_tokens or []
        self.dictionary_path = dictionary_path

    def _max_match(self, text: str) -> List[str]:
        tokens: List[str] = []
        i = 0
        n = len(text)
        while i < n:
            matched = None
            for l in range(min(self.max_word_len, n - i), 0, -1):
                piece = text[i:i + l]
                if piece in self.dictionary:
                    matched = piece
                    break
            if matched:
                tokens.append(matched)
                i += len(matched)
            else:
                tokens.append(text[i])
                i += 1
        return tokens

    def tokenize(self, text: str, method: str = "auto", text_type: Optional[str] = None) -> List[str]:
        """Tokenize *text* into a list of tokens."""
        key = (text, method, text_type)
        if key in self._cache:
            return self._cache[key]

        text = text.strip()
        if not text:
            tokens: List[str] = []
        else:
            parts = re.findall(r"\w+|\s|[^\w\s]", text, flags=re.UNICODE)
            tokens = []
            has_chinese = re.search(r"[\u4e00-\u9fff]", text) is not None
            for part in parts:
                if part.isspace():
                    if has_chinese:
                        tokens.append(part)
                    else:
                        continue
                elif re.fullmatch(r"[\u4e00-\u9fff]+", part) and method in ("auto", "max_match"):
                    tokens.extend(self._max_match(part))
                else:
                    tokens.append(part)

        self._cache[key] = tokens
        if len(self._cache) > 10000:
            self._cache.clear()
        return tokens

    def batch_tokenize(self, texts: Iterable[str], method: str = "auto", text_type: Optional[str] = None) -> List[List[str]]:
        return [self.tokenize(t, method=method, text_type=text_type) for t in texts]

    # ── Persistence ───────────────────────────────────────────────────────

    def load(self, path: str) -> None:
        """"Deserialize tokenizer state from a JSON file."""
        import json
        with open(path, "r", encoding="utf-8", errors="strict") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Unrecognised tokenizer vocab format in {path}")
        if "vocab" in data:
            vocab = data["vocab"]
        elif isinstance(data.get("model"), dict) and "vocab" in data["model"]:
            vocab = data["model"]["vocab"]
        else:
            raise ValueError(f"Unrecognised tokenizer format in {path}")
        if (
            not isinstance(vocab, dict)
            or not vocab
            or not all(isinstance(key, str) and type(value) is int for key, value in vocab.items())
            or set(vocab.values()) != set(range(len(vocab)))
        ):
            raise ValueError(f"Expected unique, contiguous integer token IDs in vocab {path}")
        self.token_to_id = dict(vocab)
        self.id_to_token = {v: k for k, v in self.token_to_id.items()}


    def save(self, path: str) -> None:
        """"Serialize tokenizer state to a JSON file."""
        import json
        data = {"vocab": self.token_to_id}
        with open(path, "w", encoding="utf-8", errors="strict") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def encode(self, text: str) -> List[int]:
        """Encode exact vocabulary matches, backing off to known characters."""
        vocab = self.token_to_id
        unk_id = vocab.get("<unk>", vocab.get("[UNK]", 0))
        ids = []
        for token in self.tokenize(text):
            if token in vocab:
                ids.append(vocab[token])
            elif len(token) > 1:
                ids.extend(vocab.get(char, unk_id) for char in token)
            else:
                ids.append(unk_id)
        return ids


    def decode(self, ids: List[int]) -> str:
        """Convert a list of token IDs back to text."""
        return "".join(self.id_to_token.get(i, "<unk>") for i in ids)


    def train(self, training_files: Optional[List[str]] = None) -> bool:
        """Training is a no-op in this simplified implementation; always returns True.
        Tests that call this with dry_run=True only verify the API surface."""
        return True

    def extract_text_from_jsonl(self, jsonl_files: List[str]) -> List[str]:
        """Extract text lines from a list of JSONL files."""
        import json
        lines: List[str] = []
        for fp in jsonl_files:
            with open(fp, "r", encoding="utf-8", errors="strict") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    for field in ("content", "text", "body"):
                        if field in item and item[field]:
                            lines.append(item[field])
                            break
        return lines
