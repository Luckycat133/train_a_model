#!/usr/bin/env python3
"""
数据合并脚本 - 灵猫墨韵项目
合并多个数据源，支持数据混合比例配置，按比例采样
"""

import sys
import json
import argparse
import logging
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime
from collections import defaultdict

try:
    import yaml
    import tqdm  # noqa: F401
except ImportError:
    print("请安装依赖: pip install pyyaml tqdm")
    sys.exit(1)

logger = logging.getLogger(__name__)


def _resolve_log_path(filename: str) -> str:
    log_path = Path(filename)
    if not log_path.is_absolute():
        log_path = Path(__file__).resolve().parent.parent / log_path
    log_path.parent.mkdir(parents=True, exist_ok=True)
    return str(log_path)


def _configure_logging(log_filename: str = "merge_data.log") -> None:
    root_logger = logging.getLogger()
    log_path = Path(_resolve_log_path(log_filename))
    if not root_logger.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[logging.StreamHandler(sys.stdout)],
        )
    resolved_log_path = log_path.resolve()
    has_file_handler = any(
        isinstance(h, logging.FileHandler)
        and Path(getattr(h, 'baseFilename', '')).resolve() == resolved_log_path
        for h in root_logger.handlers
    )
    if not has_file_handler:
        file_handler = logging.FileHandler(resolved_log_path, encoding='utf-8')
        file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        root_logger.addHandler(file_handler)


def _unique_json_object(pairs: List[Tuple[str, object]]) -> Dict[str, object]:
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"重复的 JSON 字段: {key!r}")
        obj[key] = value
    return obj


def _reject_nonfinite_constant(token: str) -> float:
    raise ValueError(f"非有限 JSON 数值: {token}")


def _parse_finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        return _reject_nonfinite_constant(token)
    return value


class DataMerger:
    """数据合并器"""

    def __init__(self, input_dir: str = "dataset/processed", output_dir: str = "dataset/merged"):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.data_cache: Dict[str, List[Dict]] = {}
        self.category_stats: Dict[str, Dict] = {}

    def load_jsonl(self, file_path: Path) -> List[Dict]:
        """加载JSONL文件"""
        items = []
        with file_path.open('rb') as f:
            for line_number, raw_line in enumerate(f, start=1):
                try:
                    line = raw_line.decode('utf-8').strip()
                    if not line:
                        continue
                    item = json.loads(
                        line,
                        object_pairs_hook=_unique_json_object,
                        parse_constant=_reject_nonfinite_constant,
                        parse_float=_parse_finite_float,
                    )
                    # Strict UTF-8 decoding cannot catch isolated surrogates hidden in
                    # JSON escapes. Validate the decoded record before opening outputs.
                    if "\\ud" in line or "\\uD" in line:
                        json.dumps(item, ensure_ascii=False).encode("utf-8")
                except ValueError as exc:
                    raise ValueError(f"{file_path}:{line_number}: {exc}") from exc
                if not isinstance(item, dict):
                    raise ValueError(f"{file_path}:{line_number}: 预期 JSON 对象")
                items.append(item)
        return items

    def save_jsonl(self, file_path: Path, items: List[Dict]):
        """保存JSONL文件"""
        with open(file_path, 'w', encoding='utf-8') as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')

    def get_data_by_category(self, files: List[Path]) -> Dict[str, List[Dict]]:
        """按类别分组数据"""
        category_data = defaultdict(list)

        for file_path in files:
            items = self.load_jsonl(file_path)

            for item in items:
                category = item.get('category', 'unknown')
                category_data[category].append(item)

        return dict(category_data)

    def sample_by_ratio(self, data: List[Dict], ratio: float) -> List[Dict]:
        """按比例采样"""
        sample_size = int(len(data) * ratio)
        if sample_size >= len(data):
            return data.copy()

        return random.sample(data, sample_size)

    def merge_with_ratios(
        self,
        category_data: Dict[str, List[Dict]],
        ratios: Dict[str, float],
        total_target: Optional[int] = None
    ) -> List[Dict]:
        """按比例合并数据"""
        merged = []
        total_ratio = sum(ratios.values())

        if total_ratio <= 0:
            return merged

        if total_ratio > 1.0:
            logger.warning(f"比例总和 {total_ratio} 超过 1.0，将进行归一化")
            ratios = {k: v / total_ratio for k, v in ratios.items()}
            total_ratio = 1.0

        if total_target is not None:
            if total_target < 0:
                raise ValueError("total_target 不能为负数")
            if total_target == 0:
                for category, ratio in ratios.items():
                    if category in category_data:
                        self.category_stats[category] = {
                            'original': len(category_data[category]),
                            'sampled': 0,
                            'ratio': ratio,
                        }
                return merged

        for category, ratio in ratios.items():
            if category not in category_data:
                logger.warning(f"类别 {category} 没有可用数据")
                continue

            category_items = category_data[category]
            effective_ratio = ratio if total_ratio == 1.0 else ratio / total_ratio
            if total_target is not None:
                sample_size = min(len(category_items), int(total_target * effective_ratio))
                sampled_items = (
                    category_items.copy()
                    if sample_size >= len(category_items)
                    else random.sample(category_items, sample_size)
                )
            else:
                sampled_items = self.sample_by_ratio(category_items, effective_ratio)

            merged.extend(sampled_items)
            self.category_stats[category] = {
                'original': len(category_items),
                'sampled': len(sampled_items),
                'ratio': ratio
            }

        return merged

    def create_balanced_dataset(
        self,
        category_data: Dict[str, List[Dict]],
        samples_per_category: Optional[Dict[str, int]] = None
    ) -> List[Dict]:
        """创建均衡数据集"""
        merged = []

        if not category_data:
            return merged

        if samples_per_category is None:
            min_size = min(len(items) for items in category_data.values())
            samples_per_category = {cat: min_size for cat in category_data}

        for category, items in category_data.items():
            sample_count = samples_per_category.get(category, len(items))
            # Targets are integer row counts; a float round-trip can turn 1/49 back into 0.
            sampled = items.copy() if sample_count >= len(items) else random.sample(items, sample_count)

            merged.extend(sampled)
            self.category_stats[category] = {
                'original': len(items),
                'sampled': len(sampled),
                'target': sample_count
            }

        return merged


def parse_ratio_overrides(tokens: List[str]) -> Dict[str, float]:
    """Parse every manual weight; never run a merge on a partial selection."""
    ratios = {}
    for token in tokens:
        name, sep, raw_weight = token.partition(':')
        name = name.strip()
        if not sep or not name or name in ratios:
            raise ValueError(f"无效或重复的类别比例: {token!r} (需要 category:ratio)")
        try:
            weight = float(raw_weight)
        except ValueError as exc:
            raise ValueError(f"无效比例: {token!r}") from exc
        ratios[name] = weight
    return validate_ratio_weights(ratios)


def validate_ratio_weights(ratios: Dict[str, float]) -> Dict[str, float]:
    """Use the same weight contract for YAML and manual ratio selections."""
    if not isinstance(ratios, dict):
        raise ValueError("default_ratios 必须是类别到权重的映射")
    for name, weight in ratios.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"无效的类别名称: {name!r}")
        # YAML booleans are ints in Python; 'yes' must not select a corpus.
        if type(weight) not in (int, float) or not 0 <= weight < math.inf:
            raise ValueError(f"{name}: 比例必须是有限非负数")
    total = sum(ratios.values())
    if not 0 < total < math.inf:
        raise ValueError("比例之和必须是有限正数")
    return ratios


def load_merge_config(config_path: str = "config/merge_config.yaml", *, allow_missing: bool = True) -> Dict:
    """加载合并配置"""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        if not allow_missing:
            raise
        logger.warning(f"配置文件不存在: {config_path}，使用默认配置")
        return {
            'default_ratios': {
                'classical': 0.4,
                'modern': 0.3,
                'baike': 0.2,
                'dialogue': 0.1
            }
        }


def main():
    parser = argparse.ArgumentParser(description='灵猫墨韵 - 数据合并工具')
    parser.add_argument('--input', default='dataset/processed', help='处理后数据目录')
    parser.add_argument('--output', default='dataset/merged', help='合并输出目录')
    parser.add_argument('--config', help='合并配置文件（默认：config/merge_config.yaml）')
    parser.add_argument('--mode', choices=['ratio', 'balanced', 'all'],
                        default='ratio', help='合并模式')
    parser.add_argument('--total-target', type=int, help='目标总数据量')
    parser.add_argument('--ratios', nargs='+', help='手动指定比例，格式: category:ratio')

    args = parser.parse_args()
    _configure_logging('merge_data.log')

    logger.info("=" * 60)
    logger.info("灵猫墨韵 - 数据合并工具")
    logger.info("=" * 60)

    merger = DataMerger(input_dir=args.input, output_dir=args.output)

    output_file = merger.output_dir / 'merged.jsonl'
    same_directory = merger.input_dir.resolve() == merger.output_dir.resolve()
    jsonl_files = []
    for shard in merger.input_dir.glob('*.jsonl'):
        # A prior in-place result is not an input. A file with that name in a
        # separate input directory, however, can be a perfectly valid shard.
        if same_directory and shard.name == output_file.name:
            continue
        if output_file.exists() and shard.exists() and output_file.samefile(shard):
            parser.error(f"输出文件与输入分片指向同一文件: {shard}")
        if shard.stem not in {'train', 'val', 'test'}:
            jsonl_files.append(shard)

    if not jsonl_files:
        logger.warning(f"在 {args.input} 中没有找到数据文件")
        return

    logger.info(f"找到 {len(jsonl_files)} 个数据文件")

    try:
        category_data = merger.get_data_by_category(jsonl_files)
    except (OSError, ValueError) as exc:
        logger.error("合并中止，未写入输出: %s", exc)
        raise SystemExit(1) from exc

    logger.info("\n各类别数据统计:")
    for category, items in category_data.items():
        logger.info(f"  {category}: {len(items)} 条")

    if args.mode == 'ratio':
        if args.ratios:
            try:
                ratios = parse_ratio_overrides(args.ratios)
            except ValueError as exc:
                parser.error(f"--ratios: {exc}")
        else:
            config_path = args.config if args.config is not None else 'config/merge_config.yaml'
            try:
                config = load_merge_config(config_path, allow_missing=args.config is None)
                if not isinstance(config, dict):
                    raise ValueError("合并配置必须是映射")
                ratios = validate_ratio_weights(config.get('default_ratios'))
            except (OSError, ValueError, OverflowError, yaml.YAMLError) as exc:
                parser.error(f"--config {config_path}: {exc}")
        if not any(ratios.get(category, 0) > 0 for category in category_data):
            option = "--ratios" if args.ratios else f"--config {config_path}"
            parser.error(f"{option}: 所有正权重类别均未在输入数据中找到")

        logger.info(f"\n使用比例合并模式: {ratios}")

        merged_data = merger.merge_with_ratios(
            category_data,
            ratios,
            total_target=args.total_target
        )

    elif args.mode == 'balanced':
        logger.info("\n使用均衡合并模式")
        merged_data = merger.create_balanced_dataset(category_data)

    else:
        logger.info("\n合并所有数据")
        merged_data = []
        for items in category_data.values():
            merged_data.extend(items)

    random.shuffle(merged_data)

    merger.save_jsonl(output_file, merged_data)

    logger.info("\n" + "=" * 60)
    logger.info("合并完成!")
    logger.info(f"输出文件: {output_file}")
    logger.info(f"总数据量: {len(merged_data)}")

    logger.info("\n各类别统计:")
    for category, stats in merger.category_stats.items():
        logger.info(f"  {category}:")
        logger.info(f"    - 原始: {stats['original']}")
        logger.info(f"    - 采样后: {stats['sampled']}")

    summary = {
        'total': len(merged_data),
        'categories': merger.category_stats,
        'timestamp': datetime.now().isoformat(),
        'mode': args.mode
    }

    summary_file = merger.output_dir / 'merge_summary.json'
    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info("=" * 60)


if __name__ == '__main__':
    main()
