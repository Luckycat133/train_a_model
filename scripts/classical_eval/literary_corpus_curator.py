"""Pure-stdlib Stage R6 Classical Chinese literary corpus curator and SFT seed builder.

Zero third-party dependencies (Python 3.9+ stdlib only).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

SCHEMA_VERSION_CURATION = "classical-literary-curation-v1"
SCHEMA_VERSION_SFT = "classical-sft-seed-v1"

# Conservative rejection rules (checked before allowlist).
_REJECT_PREFIX_RULES: Sequence[Tuple[str, Tuple[str, ...]]] = (
    (
        "chronicle_or_gazetteer",
        (
            "史藏",
            "史部",
            "正史",
            "编年",
            "編年",
            "纪事本末",
            "紀事本末",
            "杂史",
            "雜史",
            "实录",
            "實錄",
            "通志",
            "府志",
            "县志",
            "縣志",
            "方志",
            "年谱",
            "年譜",
            "碑记",
            "碑記",
            "政书",
            "政書",
            "职官",
            "職官",
        ),
    ),
    (
        "non_literary_collection",
        (
            "医藏",
            "醫藏",
            "算法",
            "现代作品",
            "現代作品",
        ),
    ),
)

# Conservative allowlist for pure Classical Chinese literary/poetic collections.
_ACCEPT_CATEGORY_RULES: Sequence[Tuple[str, Tuple[str, ...]]] = (
    ("ci_qu", ("词集", "詞集", "剧曲", "劇曲")),
    ("poetics_criticism", ("诗话", "詩話", "词话", "詞話", "集藏/文评", "集藏/文評")),
    ("literary_anthology", ("集藏/四库别集", "集藏/四庫別集", "集藏/文总集", "集藏/文總集")),
    ("arts_aesthetics", ("艺藏", "藝藏")),
    ("classical_notes", ("子藏/笔记", "子藏/筆記", "子藏/诸子", "子藏/諸子")),
    ("poetry", ("诗藏", "詩藏", "诗集", "詩集", "楚辞", "楚辭", "汉赋", "漢賦", "对联", "對聯", "chinese-poetry")),
)

_PUA_AND_PLACEHOLDER_RE = re.compile(r"[\ue000-\uf8ff\ufffd□■◇◻█〓〼]")
_HAN_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]")
_MARKUP_NOISE_RE = re.compile(r"(https?://|www\.|```|<[^>]+>|\[\[[^\]]+\]\]|\{\{[^\}]+\}\})")
_ASCII_DIGIT_RE = re.compile(r"[A-Za-z0-9]{4,}")
_FRONTMATTER_RE = re.compile(r"\A---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|\Z)", re.DOTALL)

_MODERN_EDITORIAL_MARKERS: Sequence[str] = (
    "出版社",
    "影印本",
    "点校本",
    "點校本",
    "整理说明",
    "整理說明",
    "校注说明",
    "校注說明",
    "维基文库",
    "維基文庫",
    "版权所有",
    "版權所有",
    "ISBN",
    "CIP",
    "责任编辑",
    "責任編輯",
)


_CHRONICLE_TITLE_MARKERS: Tuple[str, ...] = (
    "实录",
    "實錄",
    "通志",
    "府志",
    "县志",
    "縣志",
    "方志",
    "年谱",
    "年譜",
)


def _normalize_rel_path(rel_path: str) -> str:
    return rel_path.replace("\\", "/").strip().strip("/").lower()


def classify_source_path(rel_path: str, title: str = "") -> Dict[str, Any]:
    """Classify a source path/title using a conservative literary allowlist."""
    norm_path = _normalize_rel_path(rel_path)
    path_segments = [seg for seg in norm_path.split("/") if seg]
    norm_title = title.strip().lower()
    haystack = f"{norm_path}/{norm_title}" if norm_title else norm_path

    for reason, markers in _REJECT_PREFIX_RULES:
        for marker in markers:
            m = marker.lower()
            if any(m in seg for seg in path_segments):
                return {
                    "accepted": False,
                    "category": None,
                    "reason": reason,
                    "matched_marker": marker,
                }
            if reason == "chronicle_or_gazetteer" and marker in _CHRONICLE_TITLE_MARKERS and m in norm_title:
                return {
                    "accepted": False,
                    "category": None,
                    "reason": reason,
                    "matched_marker": marker,
                }

    for category, markers in _ACCEPT_CATEGORY_RULES:
        for marker in markers:
            m = marker.lower()
            if m in haystack:
                return {
                    "accepted": True,
                    "category": category,
                    "reason": "matched_literary_allowlist",
                    "matched_marker": marker,
                }

    return {
        "accepted": False,
        "category": None,
        "reason": "unclassified_collection",
        "matched_marker": None,
    }


def _parse_frontmatter_and_title(raw_text: str, fallback_title: str) -> Tuple[str, str, bool]:
    title = fallback_title
    body = raw_text
    has_redirect_stub = False
    match = _FRONTMATTER_RE.match(raw_text)
    if match:
        fm_block = match.group(1)
        body = raw_text[match.end() :]
        for line in fm_block.splitlines():
            if ":" not in line:
                continue
            key, val = line.split(":", 1)
            norm_key = key.strip().lower()
            cleaned_val = val.strip().strip("\"'")
            if norm_key == "redirect_to" and cleaned_val:
                has_redirect_stub = True
            elif norm_key in ("title", "name") and title == fallback_title and cleaned_val:
                title = cleaned_val
    if title == fallback_title:
        for line in body.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                heading = stripped.lstrip("#").strip()
                if heading:
                    title = heading
                    break
    return title, body, has_redirect_stub

def _has_unbalanced_brackets(text: str) -> bool:
    pairs = (("【", "】"), ("（", "）"))
    for left, right in pairs:
        depth = 0
        for ch in text:
            if ch == left:
                depth += 1
            elif ch == right:
                depth -= 1
                if depth < 0:
                    return True
        if depth != 0:
            return True
    return False

def _has_triple_loop(text: str) -> bool:
    compact = re.sub(r"\s+", "", text)
    if len(compact) < 6:
        return False
    for unit_len in range(1, min(16, len(compact) // 3 + 1)):
        for i in range(0, len(compact) - unit_len * 3 + 1):
            unit = compact[i : i + unit_len]
            if compact[i + unit_len : i + unit_len * 2] == unit and compact[i + unit_len * 2 : i + unit_len * 3] == unit:
                return True
    return False

def _clean_line(line: str) -> Tuple[Optional[str], Optional[str]]:
    text = line.strip()
    if not text:
        return None, "empty_line"
    if _PUA_AND_PLACEHOLDER_RE.search(text):
        return None, "pua_or_placeholder_glyph"
    for marker in _MODERN_EDITORIAL_MARKERS:
        if marker.lower() in text.lower():
            return None, "modern_editorial_note"
    if _MARKUP_NOISE_RE.search(text):
        return None, "markup_noise"
    if _ASCII_DIGIT_RE.search(text):
        return None, "latin_or_digit_noise"
    if len(text) > 3000:
        return None, "line_too_long"
    if _has_unbalanced_brackets(text):
        return None, "unbalanced_brackets"
    if _has_triple_loop(text):
        return None, "triple_repetition_loop"
    return text, None

def _reject_symlink(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"Symlink input is not allowed: {path.name}")

def _load_pinned_vocab(tokenizer_path: Path) -> Set[str]:
    _reject_symlink(tokenizer_path)
    raw = tokenizer_path.read_text(encoding="utf-8")
    data = json.loads(raw, parse_constant=_reject_non_finite_json)
    if not isinstance(data, dict) or not isinstance(data.get("vocab"), dict):
        raise ValueError("tokenizer.json must contain a 'vocab' dict")
    return {str(k) for k in data["vocab"].keys()}

def _reject_non_finite_json(token: str) -> None:
    raise ValueError(f"Non-finite JSON constant not allowed: {token}")

def _atomic_write_bytes(target: Path, content: bytes) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target

def _iter_markdown_files(input_dir: Path) -> List[Path]:
    _reject_symlink(input_dir)
    files: List[Path] = []
    for root, dirnames, filenames in os.walk(input_dir, followlinks=False):
        dirnames.sort()
        root_path = Path(root)
        for name in sorted(filenames):
            if not name.endswith((".md", ".markdown")):
                continue
            candidate = root_path / name
            _reject_symlink(candidate)
            files.append(candidate)
    return files

def _validate_oov_threshold(oov_threshold: Any) -> float:
    if isinstance(oov_threshold, bool) or not isinstance(oov_threshold, (int, float)):
        raise ValueError("oov_threshold must be a finite number in [0.0, 1.0]")
    val = float(oov_threshold)
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError("oov_threshold must be a finite number in [0.0, 1.0]")
    return val


def curate_markdown_sources(
    input_dir: Path,
    out_dir: Path,
    *,
    tokenizer_path: Optional[Path] = None,
    min_han_poetry: int = 16,
    min_han_prose: int = 32,
    oov_threshold: float = 0.01,
) -> Dict[str, Any]:
    """Curate Markdown classical literary sources and audit exact character OOV."""
    validated_threshold = _validate_oov_threshold(oov_threshold)
    input_path = Path(input_dir)
    out_path = Path(out_dir)
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_path.name}")

    vocab: Optional[Set[str]] = None
    if tokenizer_path is not None:
        vocab = _load_pinned_vocab(Path(tokenizer_path))

    md_files = _iter_markdown_files(input_path)
    category_counts: Dict[str, int] = {}
    rejected_reasons: Dict[str, int] = {}
    records: List[Dict[str, Any]] = []

    total_chars = 0
    oov_chars = 0

    for file_path in md_files:
        rel_path = file_path.relative_to(input_path).as_posix()
        fallback_title = file_path.stem
        raw_text = file_path.read_text(encoding="utf-8")
        title, body, has_redirect_stub = _parse_frontmatter_and_title(raw_text, fallback_title)

        classification = classify_source_path(rel_path, title=title)
        if not classification["accepted"]:
            reason = str(classification["reason"])
            rejected_reasons[reason] = rejected_reasons.get(reason, 0) + 1
            continue

        category = str(classification["category"])
        min_han = min_han_poetry if category in ("poetry", "ci_qu") else min_han_prose

        kept_lines: List[str] = []
        for raw_line in body.splitlines():
            cleaned, reject_reason = _clean_line(raw_line)
            if cleaned is None:
                if reject_reason and reject_reason != "empty_line":
                    rejected_reasons[reject_reason] = rejected_reasons.get(reject_reason, 0) + 1
                continue
            han_count = len(_HAN_CHAR_RE.findall(cleaned))
            if han_count < min_han:
                rejected_reasons["below_min_han"] = rejected_reasons.get("below_min_han", 0) + 1
                continue
            kept_lines.append(cleaned)

        if not kept_lines:
            reason = "redirect_stub" if (has_redirect_stub and not body.strip()) else "empty_after_cleaning"
            rejected_reasons[reason] = rejected_reasons.get(reason, 0) + 1
            continue

        doc_text = "\n".join(kept_lines)
        for ch in doc_text:
            if ch.isspace():
                continue
            total_chars += 1
            if vocab is not None and ch not in vocab:
                oov_chars += 1

        category_counts[category] = category_counts.get(category, 0) + 1
        records.append(
            {
                "source_rel_path": rel_path,
                "title": title,
                "category": category,
                "text": doc_text,
                "char_count": len(doc_text),
            }
        )

    jsonl_lines = [json.dumps(rec, ensure_ascii=False, sort_keys=True, allow_nan=False) for rec in records]
    jsonl_bytes = ("\n".join(jsonl_lines) + ("\n" if jsonl_lines else "")).encode("utf-8")
    jsonl_path = out_path / "curated_literary.jsonl"
    _atomic_write_bytes(jsonl_path, jsonl_bytes)
    output_sha256 = hashlib.sha256(jsonl_bytes).hexdigest()

    oov_rate = (oov_chars / total_chars) if total_chars > 0 else 0.0
    if not math.isfinite(oov_rate):
        oov_rate = 1.0
    oov_gate_passed = bool(vocab is not None and oov_rate < validated_threshold)

    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION_CURATION,
        "quality_passed": False,
        "input_basename": input_path.name,
        "tokenizer_basename": Path(tokenizer_path).name if tokenizer_path is not None else None,
        "output_basename": jsonl_path.name,
        "orthography_preserved": True,
        "scanned_files": len(md_files),
        "accepted_documents": len(records),
        "category_counts": dict(sorted(category_counts.items())),
        "rejected_reasons": dict(sorted(rejected_reasons.items())),
        "total_chars": total_chars,
        "oov_chars": oov_chars,
        "oov_rate": round(oov_rate, 8),
        "oov_threshold": validated_threshold,
        "oov_gate_passed": oov_gate_passed,
        "output_sha256": output_sha256,
    }
    manifest_bytes = (
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    _atomic_write_bytes(out_path / "curation-manifest.json", manifest_bytes)
    return manifest

def _degrade_single_line(line: str) -> Tuple[str, str]:
    if len(line) < 2:
        return line, "氣韻清暢，句意自足。"
    idx = len(line) // 2
    orig_ch = line[idx]
    flat_ch = "了" if orig_ch != "了" else "的"
    draft = line[:idx] + flat_ch + line[idx + 1 :]
    critique = f"以原句「{orig_ch}」易草稿「{flat_ch}」，氣韻復振。"
    return draft, critique

def _iter_json_records(input_path: Path) -> List[Dict[str, Any]]:
    _reject_symlink(input_path)
    raw = input_path.read_text(encoding="utf-8")
    if input_path.suffix == ".jsonl":
        rows: List[Dict[str, Any]] = []
        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped, parse_constant=_reject_non_finite_json)
            if isinstance(obj, dict):
                rows.append(obj)
        return rows
    data = json.loads(raw, parse_constant=_reject_non_finite_json)
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        return [data]
    return []

def build_sft_seeds(
    input_path: Path,
    out_dir: Path,
    *,
    max_target_chars: int = 2000,
) -> Dict[str, Any]:
    """Build deterministic Classical Chinese SFT seeds from poetry and aligned pairs."""
    src_path = Path(input_path)
    out_path = Path(out_dir)
    rows = _iter_json_records(src_path)

    seen_hashes: Set[str] = set()
    seeds: List[Dict[str, Any]] = []
    task_counts: Dict[str, int] = {
        "compose_poem": 0,
        "revise_poem": 0,
        "chat": 0,
        "classical_writing": 0,
    }
    skipped = 0

    for row in rows:
        if "paragraphs" in row:
            title = str(row.get("title") or "無題").strip()
            author = str(row.get("author") or "").strip()
            paragraphs = row.get("paragraphs")
            if not isinstance(paragraphs, list):
                skipped += 1
                continue
            lines = [str(p).strip() for p in paragraphs if str(p).strip()]
            poem_text = "\n".join(lines)
            if not poem_text or len(poem_text) > max_target_chars:
                skipped += 1
                continue

            prompt_compose = f"请以《{title}》为题作一首古诗。" if not author else f"请仿{author}笔意，以《{title}》为题作一首古诗。"
            rec_compose = {
                "task": "compose_poem",
                "messages": [
                    {"role": "user", "content": prompt_compose},
                    {"role": "assistant", "content": poem_text},
                ],
            }
            h_compose = hashlib.sha256(json.dumps(rec_compose, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
            if h_compose not in seen_hashes:
                seen_hashes.add(h_compose)
                seeds.append(rec_compose)
                task_counts["compose_poem"] += 1

            first_line = lines[0]
            draft_line, critique = _degrade_single_line(first_line)
            draft_lines = [draft_line] + lines[1:]
            draft_text = "\n".join(draft_lines)
            revised_target = f"{poem_text}\n\n按：{critique}"
            if len(revised_target) <= max_target_chars:
                rec_revise = {
                    "task": "revise_poem",
                    "synthetic_draft": True,
                    "messages": [
                        {"role": "user", "content": f"请润色以下古诗首句并简评：\n{draft_text}"},
                        {"role": "assistant", "content": revised_target},
                    ],
                }
                h_revise = hashlib.sha256(
                    json.dumps(rec_revise, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")
                ).hexdigest()
                if h_revise not in seen_hashes:
                    seen_hashes.add(h_revise)
                    seeds.append(rec_revise)
                    task_counts["revise_poem"] += 1

        elif "modern" in row and "classical" in row:
            modern = str(row.get("modern") or "").strip()
            classical = str(row.get("classical") or "").strip()
            if not modern or not classical or len(classical) > max_target_chars:
                skipped += 1
                continue

            for task_name, user_prompt in (
                ("chat", f"请用文言文回答：{modern}"),
                ("classical_writing", f"请将以下现代表达改写为文言文：{modern}"),
            ):
                rec = {
                    "task": task_name,
                    "messages": [
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": classical},
                    ],
                }
                h = hashlib.sha256(json.dumps(rec, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
                if h not in seen_hashes:
                    seen_hashes.add(h)
                    seeds.append(rec)
                    task_counts[task_name] += 1
        else:
            skipped += 1

    jsonl_lines = [json.dumps(s, ensure_ascii=False, sort_keys=True, allow_nan=False) for s in seeds]
    jsonl_bytes = ("\n".join(jsonl_lines) + ("\n" if jsonl_lines else "")).encode("utf-8")
    out_jsonl = out_path / "sft_seeds.jsonl"
    _atomic_write_bytes(out_jsonl, jsonl_bytes)
    output_sha256 = hashlib.sha256(jsonl_bytes).hexdigest()

    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION_SFT,
        "quality_passed": False,
        "input_basename": src_path.name,
        "output_basename": out_jsonl.name,
        "seed_count": len(seeds),
        "skipped_records": skipped,
        "task_counts": dict(sorted(task_counts.items())),
        "output_sha256": output_sha256,
    }
    manifest_bytes = (
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    _atomic_write_bytes(out_path / "sft-seed-manifest.json", manifest_bytes)
    return manifest

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lingmao curate",
        description="Stage R6 Classical Chinese literary corpus curator and SFT seed builder.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_cls = sub.add_parser("classify", help="Classify a source path/title.")
    p_cls.add_argument("rel_path", help="Relative source path.")
    p_cls.add_argument("--title", default="", help="Optional source title.")

    p_cur = sub.add_parser("curate", help="Curate Markdown literary sources and audit OOV.")
    p_cur.add_argument("--input-dir", type=Path, required=True, help="Input Markdown directory.")
    p_cur.add_argument("--out-dir", type=Path, required=True, help="Output directory.")
    p_cur.add_argument("--tokenizer", type=Path, default=None, help="Pinned tokenizer.json path.")
    p_cur.add_argument("--min-han-poetry", type=int, default=16)
    p_cur.add_argument("--min-han-prose", type=int, default=32)
    p_cur.add_argument("--oov-threshold", type=float, default=0.01)

    p_sft = sub.add_parser("build-sft", help="Build deterministic Classical Chinese SFT seeds.")
    p_sft.add_argument("--input", type=Path, required=True, help="Input JSON/JSONL records.")
    p_sft.add_argument("--out-dir", type=Path, required=True, help="Output directory.")
    p_sft.add_argument("--max-target-chars", type=int, default=2000)

    return parser

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.subcommand == "classify":
        res = classify_source_path(args.rel_path, title=args.title)
        sys.stdout.write(json.dumps(res, ensure_ascii=False, sort_keys=True) + "\n")
        return 0

    if args.subcommand == "curate":
        try:
            manifest = curate_markdown_sources(
                args.input_dir,
                args.out_dir,
                tokenizer_path=args.tokenizer,
                min_han_poetry=args.min_han_poetry,
                min_han_prose=args.min_han_prose,
                oov_threshold=args.oov_threshold,
            )
        except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
            sys.stderr.write(f"error: {exc}\n")
            return 2
        sys.stdout.write(json.dumps(manifest, ensure_ascii=False, sort_keys=True) + "\n")
        return 0

    if args.subcommand == "build-sft":
        try:
            manifest = build_sft_seeds(
                args.input,
                args.out_dir,
                max_target_chars=args.max_target_chars,
            )
        except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
            sys.stderr.write(f"error: {exc}\n")
            return 2
        sys.stdout.write(json.dumps(manifest, ensure_ascii=False, sort_keys=True) + "\n")
        return 0

    return 2

if __name__ == "__main__":
    raise SystemExit(main())
