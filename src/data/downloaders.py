"""Lingmao Moyun 数据下载器模块。

提供统一的多源语料拉取接口（MediaWiki、古典诗词与自定义分页源），
共享 HTTP 重试、校验和核验、输出路径防穿越守卫、断点续传下载与安全归档解包原语。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
import json
import os
from pathlib import Path
import tarfile
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union
from urllib.error import HTTPError, URLError
import urllib.parse
from urllib.request import Request, urlopen
import zipfile

from src.data.records import sha256_file
from src.logger import get_logger

logger = get_logger("LingmaoMoyun.Downloader")

_DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; LingmaoMoyunBot/1.0)",
    "Accept": "application/json, text/plain, */*",
}


DEFAULT_MAX_ARCHIVE_MEMBER_BYTES = 512 * 1024 * 1024
DEFAULT_MAX_ARCHIVE_TOTAL_BYTES = 2 * 1024 * 1024 * 1024
DEFAULT_MAX_ARCHIVE_MEMBERS = 4096
DEFAULT_MAX_RESPONSE_BYTES = 64 * 1024 * 1024


def safe_target_path(base_dir: Union[str, Path], relative_name: Union[str, Path]) -> Path:
    """Resolve ``relative_name`` inside ``base_dir``, rejecting traversal, absolute paths, and symlink escapes."""
    raw = str(relative_name)
    if not raw or "\x00" in raw:
        raise ValueError("Target filename must be a non-empty relative path")
    rel = Path(raw)
    if rel.is_absolute() or ".." in rel.parts or any(sep in part for part in rel.parts for sep in ("/", "\\")):
        raise ValueError(f"Target path escapes output directory: {relative_name}")
    root = Path(base_dir).resolve()
    candidate = root / rel
    current = root
    for part in rel.parts:
        if part in ("", "."):
            continue
        current = current / part
        if current.is_symlink():
            raise ValueError(f"Target path escapes output directory: {relative_name}")
    resolved = candidate.resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError(f"Target path escapes output directory: {relative_name}")
    return candidate


def verify_checksum(file_path: Union[str, Path], expected_hash: str, algorithm: str = "sha256") -> bool:
    """Verify ``file_path`` matches ``expected_hash`` using streaming ``hashlib.file_digest``."""
    target = Path(file_path)
    if not target.is_file():
        return False
    return sha256_file(target, algorithm=algorithm).lower() == expected_hash.strip().lower()


def _remove_extracted_artifacts(dest_root: Path, extracted: List[Path]) -> None:
    """Best-effort rollback of files written during a failed archive extraction."""
    for item in reversed(extracted):
        try:
            if item.is_symlink() or item.is_file():
                item.unlink(missing_ok=True)
        except OSError:
            pass
    resolved_root = dest_root.resolve()
    dirs = {
        p
        for item in extracted
        for p in item.parents
        if p != dest_root and (dest_root in p.parents or p == dest_root)
    }
    for directory in sorted(dirs, key=lambda p: len(p.parts), reverse=True):
        try:
            if directory.is_symlink() or directory.resolve() == resolved_root:
                continue
            directory.rmdir()
        except OSError:
            pass


def _open_nofollow_write(target: Path):
    """Open a regular file inside the destination tree without following symlinks."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(target, flags, 0o644)
    return os.fdopen(fd, "wb")


def extract_archive(
    archive_path: Union[str, Path],
    extract_dir: Union[str, Path],
    *,
    max_member_bytes: int = DEFAULT_MAX_ARCHIVE_MEMBER_BYTES,
    max_total_bytes: int = DEFAULT_MAX_ARCHIVE_TOTAL_BYTES,
    max_members: int = DEFAULT_MAX_ARCHIVE_MEMBERS,
) -> List[Path]:
    """Unpack ``.zip`` or ``.tar*`` archives into ``extract_dir`` while blocking ZipSlip/TarSlip traversal."""
    src = Path(archive_path)
    dest_root = Path(extract_dir)
    dest_root.mkdir(parents=True, exist_ok=True)
    resolved_root = dest_root.resolve()
    extracted: List[Path] = []
    total_bytes = 0

    if zipfile.is_zipfile(src):
        with zipfile.ZipFile(src, "r") as zf:
            infos = zf.infolist()
            if len(infos) > max_members:
                raise ValueError(f"Archive member count ({len(infos)}) exceeds limit ({max_members})")
            targets: List[Tuple[zipfile.ZipInfo, Path]] = []
            for info in infos:
                mode = (info.external_attr >> 16) & 0o170000
                if mode == 0o120000:
                    raise ValueError(f"Archive symlink entry rejected: {info.filename}")
                if info.file_size > max_member_bytes:
                    raise ValueError(f"Archive member exceeds size limit: {info.filename}")
                target = safe_target_path(resolved_root, info.filename)
                targets.append((info, target))
            try:
                for info, target in targets:
                    if info.is_dir():
                        target.mkdir(parents=True, exist_ok=True)
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        member_bytes = 0
                        with zf.open(info, "r") as src_f, _open_nofollow_write(target) as dst_f:
                            while chunk := src_f.read(65536):
                                member_bytes += len(chunk)
                                total_bytes += len(chunk)
                                if member_bytes > max_member_bytes or total_bytes > max_total_bytes:
                                    raise ValueError(f"Archive extraction exceeded size limit on: {info.filename}")
                                dst_f.write(chunk)
                        extracted.append(target)
            except Exception:
                _remove_extracted_artifacts(dest_root, extracted)
                raise
        return extracted

    if tarfile.is_tarfile(src):
        with tarfile.open(src, "r:*") as tf:
            members = tf.getmembers()
            if len(members) > max_members:
                raise ValueError(f"Archive member count ({len(members)}) exceeds limit ({max_members})")
            tar_targets: List[Tuple[tarfile.TarInfo, Path]] = []
            for member in members:
                if member.issym() or member.islnk() or member.ischr() or member.isblk() or member.isfifo():
                    raise ValueError(f"Unsafe tar member rejected: {member.name}")
                if member.isfile() and member.size > max_member_bytes:
                    raise ValueError(f"Archive member exceeds size limit: {member.name}")
                target = safe_target_path(resolved_root, member.name)
                tar_targets.append((member, target))
            try:
                for member, target in tar_targets:
                    if member.isdir():
                        target.mkdir(parents=True, exist_ok=True)
                    elif member.isfile():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        reader = tf.extractfile(member)
                        if reader is not None:
                            member_bytes = 0
                            with reader, _open_nofollow_write(target) as dst_f:
                                while chunk := reader.read(65536):
                                    member_bytes += len(chunk)
                                    total_bytes += len(chunk)
                                    if member_bytes > max_member_bytes or total_bytes > max_total_bytes:
                                        raise ValueError(f"Archive extraction exceeded size limit on: {member.name}")
                                    dst_f.write(chunk)
                            extracted.append(target)
            except Exception:
                _remove_extracted_artifacts(dest_root, extracted)
                raise
        return extracted

    raise ValueError(f"Unsupported archive format: {src}")


class BaseDownloader(ABC):
    """数据下载器抽象基类，统一流式落盘、重试请求、断点续传与校验和核验。"""

    def __init__(
        self, output_dir: str = "./collection", batch_size: int = 100, max_retries: int = 3, timeout: int = 30,
        backoff_base: float = 1.0
    ):
        self.output_dir = Path(output_dir)
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.timeout = timeout
        self.backoff_base = backoff_base
        self._stats = {
            "total_downloaded": 0,
            "total_failed": 0,
            "total_size_bytes": 0,
        }

    @abstractmethod
    def fetch_data(self, **kwargs) -> Iterator[Dict[str, Any]]:
        """获取数据源的原始记录迭代器。"""

    @abstractmethod
    def parse_item(self, raw_item: Any) -> Optional[Dict[str, Any]]:
        """将单条原始记录解析为标准字典，无效记录返回 ``None``。"""

    def download(
        self, output_dir: Optional[str] = None, filename: str = "data.jsonl",
        progress_callback: Optional[Callable[[int, int], None]] = None, **fetch_options: Any
    ) -> Dict[str, int]:
        output_path = Path(output_dir or self.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        file_path = safe_target_path(output_path, filename)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        total = 0
        downloaded = 0
        logger.info(f"开始下载数据到: {file_path}")

        with open(file_path, "w", encoding="utf-8") as handle:
            for item in self.fetch_data(**fetch_options):
                total += 1
                parsed = self.parse_item(item)
                if parsed is not None:
                    line = json.dumps(parsed, ensure_ascii=False) + "\n"
                    handle.write(line)
                    downloaded += 1
                    self._stats["total_downloaded"] += 1
                    self._stats["total_size_bytes"] += len(line.encode("utf-8"))
                    if progress_callback and total % 100 == 0:
                        progress_callback(downloaded, total)
                else:
                    self._stats["total_failed"] += 1
                if total % 1000 == 0:
                    logger.info(f"已处理 {total} 条数据，成功 {downloaded} 条")

        logger.info(f"下载完成：共处理 {total} 条，成功 {downloaded} 条，失败 {total - downloaded} 条")
        return self._stats

    def download_file(
        self, url: str, filename: str, *, output_dir: Optional[str] = None, expected_hash: Optional[str] = None,
        hash_algorithm: str = "sha256", resume: bool = True, unpack: bool = False,
        headers: Optional[Dict[str, str]] = None
    ) -> Path:
        """Download a binary/archive resource with optional HTTP Range resume, checksum guard, and safe unpack."""
        out_root = Path(output_dir or self.output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        target = safe_target_path(out_root, filename)
        target.parent.mkdir(parents=True, exist_ok=True)

        if target.is_file():
            if expected_hash is None or verify_checksum(target, expected_hash, hash_algorithm):
                if unpack:
                    extract_archive(target, target.parent)
                return target
            target.unlink()

        part_path = target.with_name(f"{target.name}.part")
        if part_path.is_symlink():
            raise ValueError(f"Refusing to use symlink part path: {part_path}")
        if not resume and part_path.exists():
            part_path.unlink()

        completed = False
        for attempt in range(self.max_retries):
            offset = part_path.stat().st_size if (resume and part_path.is_file() and not part_path.is_symlink()) else 0
            req_headers = {**_DEFAULT_HEADERS, **(headers or {})}
            if offset > 0:
                req_headers["Range"] = f"bytes={offset}-"
            try:
                with urlopen(Request(url, headers=req_headers), timeout=self.timeout) as resp:
                    status = getattr(resp, "status", None) or resp.getcode() or 200
                    resp_headers = getattr(resp, "headers", None)
                    content_range = resp_headers.get("Content-Range", "") if resp_headers is not None else ""
                    resumed = False
                    if offset > 0 and status == 206:
                        expected_prefix = f"bytes {offset}-"
                        if not content_range or content_range.startswith(expected_prefix):
                            resumed = True
                        else:
                            logger.warning(
                                f"Invalid Content-Range '{content_range}' for offset {offset}; restarting download: {url}"
                            )
                            part_path.unlink(missing_ok=True)
                    elif offset > 0 and status != 206:
                        logger.warning(
                            f"Server ignored Range request (status={status}); discarding stale .part file: {url}"
                        )
                        part_path.unlink(missing_ok=True)
                    if part_path.is_symlink():
                        raise ValueError(f"Refusing to write to symlink part path: {part_path}")
                    flags = os.O_WRONLY | os.O_CREAT | (os.O_APPEND if resumed else os.O_TRUNC)
                    if hasattr(os, "O_NOFOLLOW"):
                        flags |= os.O_NOFOLLOW
                    fd = os.open(part_path, flags, 0o644)
                    try:
                        with os.fdopen(fd, "ab" if resumed else "wb") as out_f:
                            while chunk := resp.read(65536):
                                out_f.write(chunk)
                            out_f.flush()
                            if attempt == self.max_retries - 1:
                                os.fsync(out_f.fileno())
                    except Exception:
                        logger.warning(f"写入分片失败，保留已有 .part 进度以便续传: {part_path}")
                        raise
                    completed = True
                    break
            except (URLError, HTTPError) as exc:
                logger.warning(f"文件下载失败（第{attempt + 1}次尝试）: {url}, 错误: {exc}")
                if attempt < self.max_retries - 1 and self.backoff_base > 0:
                    time.sleep(self.backoff_base * (attempt + 1))

        if not completed:
            self._stats["total_failed"] += 1
            raise RuntimeError(f"Failed to download {url} after {self.max_retries} attempts")

        if expected_hash is not None and not verify_checksum(part_path, expected_hash, hash_algorithm):
            part_path.unlink(missing_ok=True)
            self._stats["total_failed"] += 1
            raise ValueError(f"Checksum verification failed for {filename}")

        if target.is_symlink():
            raise ValueError(f"Refusing to replace symlink target: {target}")
        os.replace(part_path, target)
        size = target.stat().st_size
        self._stats["total_downloaded"] += 1
        self._stats["total_size_bytes"] += size
        if unpack:
            extract_archive(target, target.parent)
        return target

    def get_stats(self) -> Dict[str, int]:
        return self._stats.copy()

    def _make_request(
        self, url: str, headers: Optional[Dict[str, str]] = None, params: Optional[Dict[str, Any]] = None,
        max_bytes: int = DEFAULT_MAX_RESPONSE_BYTES,
    ) -> Optional[bytes]:
        if params:
            url = f"{url}?{urllib.parse.urlencode(params)}"
        merged_headers = {**_DEFAULT_HEADERS, **(headers or {})}

        for attempt in range(self.max_retries):
            try:
                with urlopen(Request(url, headers=merged_headers), timeout=self.timeout) as response:
                    chunks: List[bytes] = []
                    total = 0
                    while True:
                        chunk = response.read(65536)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > max_bytes:
                            raise ValueError(f"Response exceeds max size ({max_bytes} bytes): {url}")
                        chunks.append(chunk)
                    return b"".join(chunks)
            except (URLError, HTTPError) as exc:
                logger.warning(f"请求失败（第{attempt + 1}次尝试）: {url}, 错误: {exc}")
                if attempt < self.max_retries - 1 and self.backoff_base > 0:
                    time.sleep(self.backoff_base * (attempt + 1))

        self._stats["total_failed"] += 1
        return None

    def _request_json(
        self, url: str, *, headers: Optional[Dict[str, str]] = None, params: Optional[Dict[str, Any]] = None
    ) -> Optional[Any]:
        payload = self._make_request(url, headers=headers, params=params)
        if payload is None:
            return None
        try:
            return json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            logger.error(f"JSON 响应解析失败 ({url}): {exc}")
            return None


class WikiDownloader(BaseDownloader):
    """MediaWiki 维基百科/维基文库下载器（支持类别、搜索与随机分页抓取）。"""

    API_BASE = {
        "zh": "https://zh.wikipedia.org/w/api.php",
        "en": "https://en.wikipedia.org/w/api.php",
        "wikisource": "https://zh.wikisource.org/w/api.php",
    }

    def __init__(self, language: str = "zh", output_dir: str = "./collection/wiki", **kwargs):
        super().__init__(output_dir=output_dir, **kwargs)
        self.language = language
        self.api_base = self.API_BASE.get(language, self.API_BASE["zh"])

    def fetch_data(self, **kwargs) -> Iterator[Dict[str, Any]]:
        mode = kwargs.get("mode", "random")
        max_pages = kwargs.get("max_pages", 100)
        if mode == "category":
            yield from self._fetch_by_category(kwargs.get("category", ""), max_pages)
        elif mode == "search":
            yield from self._fetch_by_search(kwargs.get("query", ""), max_pages)
        else:
            yield from self._fetch_random(max_pages)

    def _iter_wiki_titles(
        self, list_key: str, extra_params: Dict[str, str], max_pages: int, *, paginate: bool = True
    ) -> Iterator[Dict[str, Any]]:
        base_params = {"action": "query", "list": list_key, "format": "json", **extra_params}
        continue_token: Dict[str, Any] = {}
        fetched = 0

        while fetched < max_pages:
            data = self._request_json(self.api_base, params={**base_params, **continue_token})
            if not isinstance(data, dict):
                break
            entries = data.get("query", {}).get(list_key, [])
            if not entries:
                break
            for entry in entries:
                if fetched >= max_pages:
                    break
                title = entry.get("title")
                if title:
                    yield from self._fetch_page_content(title)
                    fetched += 1
            if not paginate:
                continue
            continue_token = data.get("continue", {})
            if not continue_token:
                break

    def _fetch_by_category(self, category: str, max_pages: int) -> Iterator[Dict[str, Any]]:
        yield from self._iter_wiki_titles(
            "categorymembers", {"cmtitle": f"Category:{category}", "cmlimit": "50", "cmtype": "page"}, max_pages
        )

    def _fetch_by_search(self, query: str, max_pages: int) -> Iterator[Dict[str, Any]]:
        yield from self._iter_wiki_titles("search", {"srsearch": query, "srlimit": "50"}, max_pages)

    def _fetch_random(self, max_pages: int) -> Iterator[Dict[str, Any]]:
        yield from self._iter_wiki_titles(
            "random", {"rnnamespace": "0", "rnlimit": "50"}, max_pages, paginate=False
        )

    def _fetch_page_content(self, title: str) -> Iterator[Dict[str, Any]]:
        data = self._request_json(
            self.api_base, params={ "action": "query", "titles": title, "prop": "extracts|info", "explaintext": "1",
            "exlimit": "1", "format": "json", }
        )
        if not isinstance(data, dict):
            return
        for page_id, page_data in data.get("query", {}).get("pages", {}).items():
            if page_id != "-1" and isinstance(page_data, dict):
                yield {
                    "page_id": page_id,
                    "title": page_data.get("title", ""),
                    "content": page_data.get("extract", ""),
                    "timestamp": page_data.get("touched", ""),
                    "language": self.language,
                }

    def parse_item(self, raw_item: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(raw_item, dict):
            return None
        content = raw_item.get("content", "")
        if len(content) < 100:
            return None
        return {
            "text": content,
            "title": raw_item.get("title", ""),
            "source": f"wikipedia_{self.language}",
            "page_id": raw_item.get("page_id", ""),
            "language": self.language,
        }

    def download_by_category(
        self, category: str, output_dir: Optional[str] = None, max_pages: int = 1000
    ) -> Dict[str, int]:
        if not category or "/" in category or "\\" in category or ".." in category:
            raise ValueError(f"Invalid wiki category name: {category!r}")
        return self.download(
            output_dir=output_dir, filename=f"wiki_{self.language}_{category}.jsonl", mode="category",
            category=category, max_pages=max_pages
        )

    def download_random(self, output_dir: Optional[str] = None, max_pages: int = 1000) -> Dict[str, int]:
        return self.download(
            output_dir=output_dir, filename=f"wiki_{self.language}_random.jsonl", mode="random", max_pages=max_pages
        )


class PoetryDownloader(BaseDownloader):
    """中国古典诗词下载器（复用统一 HTTP 重试，支持按朝代与条数上限截断）。"""

    GITHUB_API = "https://api.github.com"
    REPO_OWNER = "chinese-poetry"
    REPO_NAME = "chinese-poetry"

    POETRY_FILES = {
        "tang": [f"poet.tang.{i}.json" for i in range(6)],
        "song": [f"poet.song.{i}.json" for i in range(5)],
        "chuci": ["chuci.json"],
        "shijing": ["shijing.json"],
        "yuanqu": ["yuanqu.0.json"],
    }
    _DYNASTY_BY_KEY = (("tang", "唐"), ("song", "宋"), ("chuci", "战国"), ("shijing", "周"), ("yuanqu", "元"))

    def __init__(self, output_dir: str = "./collection/poetry", include_annotations: bool = True, **kwargs):
        super().__init__(output_dir=output_dir, **kwargs)
        self.include_annotations = include_annotations

    def fetch_data(self, **kwargs) -> Iterator[Dict[str, Any]]:
        dynasty = kwargs.get("dynasty")
        max_poems = kwargs.get("max_poems")
        files_to_fetch = (
            list(self.POETRY_FILES.get(dynasty, [])) if dynasty
            else [name for files in self.POETRY_FILES.values() for name in files]
        )

        fetched_count = 0
        for filename in files_to_fetch:
            if max_poems is not None and fetched_count >= max_poems:
                break
            content = self._fetch_github_file(filename)
            if not content:
                continue
            try:
                poems = json.loads(content)
            except json.JSONDecodeError as exc:
                logger.error(f"解析诗词文件失败 {filename}: {exc}")
                continue
            for poem in poems:
                if max_poems is not None and fetched_count >= max_poems:
                    break
                if isinstance(poem, dict):
                    yield {**poem, "_source_file": filename}
                    fetched_count += 1

    def _fetch_github_file(self, path: str) -> Optional[str]:
        url = f"{self.GITHUB_API}/repos/{self.REPO_OWNER}/{self.REPO_NAME}/contents/{path}"
        data = self._request_json(url, headers={"Accept": "application/vnd.github.v3+json"})
        if isinstance(data, dict) and "content" in data:
            try:
                return base64.b64decode(data["content"]).decode("utf-8")
            except (ValueError, UnicodeDecodeError) as exc:
                logger.error(f"解码 GitHub 文件内容失败 {path}: {exc}")
        return None

    def parse_item(self, raw_item: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(raw_item, dict):
            return None
        paragraphs = raw_item.get("paragraphs")
        if not paragraphs:
            return None
        text = "\n".join(paragraphs)
        if len(text) < 10:
            return None

        source_file = raw_item.get("_source_file", "unknown")
        result: Dict[str, Any] = {
            "text": text,
            "author": raw_item.get("author", "未知"),
            "dynasty": self._infer_dynasty(source_file),
            "source": source_file,
        }
        if "title" in raw_item:
            result["title"] = raw_item["title"]
        if self.include_annotations and "notes" in raw_item:
            result["notes"] = raw_item["notes"]
        return result

    @classmethod
    def _infer_dynasty(cls, source_file: str) -> str:
        lowered = source_file.lower()
        for token, label in cls._DYNASTY_BY_KEY:
            if token in lowered:
                return label
        return "未知"

    def download_all(self, output_dir: Optional[str] = None, max_poems: Optional[int] = None) -> Dict[str, int]:
        return self.download(output_dir=output_dir, filename="poetry_all.jsonl", max_poems=max_poems)

    def download_tang(self, output_dir: Optional[str] = None, max_poems: Optional[int] = None) -> Dict[str, int]:
        return self.download(output_dir=output_dir, filename="poetry_tang.jsonl", dynasty="tang", max_poems=max_poems)

    def download_song(self, output_dir: Optional[str] = None, max_poems: Optional[int] = None) -> Dict[str, int]:
        return self.download(output_dir=output_dir, filename="poetry_song.jsonl", dynasty="song", max_poems=max_poems)


class CustomDownloader(BaseDownloader):
    """自定义分页 API / JSON 数据源下载器。"""

    def __init__(
        self, base_url: str, output_dir: str = "./collection/custom",
        parser: Optional[Callable[[Any], Optional[Dict[str, Any]]]] = None, page_size: int = 100, **kwargs
    ):
        super().__init__(output_dir=output_dir, **kwargs)
        self.base_url = base_url
        self.parser = parser or self._default_parser
        self.page_size = page_size

    @staticmethod
    def _default_parser(item: Any) -> Optional[Dict[str, Any]]:
        if isinstance(item, dict):
            if "text" in item:
                return item
            for key in ("content", "body"):
                if key in item:
                    return {"text": item[key]}
        if isinstance(item, str):
            return {"text": item}
        return None

    def fetch_data(self, **kwargs) -> Iterator[Dict[str, Any]]:
        page = kwargs.get("page", 1)
        max_pages = kwargs.get("max_pages", 100)
        if max_pages <= 0:
            return
        extra_params = kwargs.get("params", {})

        while page <= max_pages:
            data = self._request_json(
                self.base_url, params={"page": page, "size": self.page_size, **extra_params}
            )
            if data is None:
                break
            items = data if isinstance(data, list) else (data.get("data", []) if isinstance(data, dict) else [])
            if not items:
                break
            yield from items
            page += 1

    def parse_item(self, raw_item: Any) -> Optional[Dict[str, Any]]:
        return self.parser(raw_item)


def create_downloader(source: str, output_dir: str = "./collection", **kwargs) -> BaseDownloader:
    """工厂函数：按数据源标识创建下载器实例。"""
    source_lower = source.lower()
    if source_lower in ("wiki", "wiki_zh", "wiki:zh"):
        return WikiDownloader(language="zh", output_dir=output_dir, **kwargs)
    if source_lower in ("wiki_en", "wiki:en"):
        return WikiDownloader(language="en", output_dir=output_dir, **kwargs)
    if source_lower in ("wikisource", "wiki_source", "wiki:wikisource"):
        return WikiDownloader(language="wikisource", output_dir=output_dir, **kwargs)
    if source_lower == "poetry":
        return PoetryDownloader(output_dir=output_dir, **kwargs)
    if source_lower == "custom":
        if "base_url" not in kwargs:
            raise ValueError("Custom downloader requires 'base_url' parameter")
        return CustomDownloader(output_dir=output_dir, **kwargs)
    raise ValueError(f"Unsupported source type: {source}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Lingmao Moyun 数据下载工具")
    parser.add_argument("--source", type=str, default="poetry", choices=["wiki_zh", "wiki_en", "poetry", "custom"])
    parser.add_argument("--output", type=str, default="./collection", help="输出目录")
    parser.add_argument("--max-pages", type=int, default=1000, help="最大下载页面数")
    parser.add_argument("--category", type=str, help="维基百科类别（仅wiki源）")
    args = parser.parse_args()

    downloader = create_downloader(args.source, output_dir=args.output)
    if args.source.startswith("wiki"):
        if args.category:
            downloader.download_by_category(args.category, max_pages=args.max_pages)
        else:
            downloader.download_random(max_pages=args.max_pages)
    else:
        downloader.download(max_pages=args.max_pages)
    print(f"下载完成: {json.dumps(downloader.get_stats(), indent=2, ensure_ascii=False)}")
