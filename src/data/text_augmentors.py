"""Lingmao Moyun 数据增强模块。

提供文本数据增强功能，用于扩充训练数据集。
支持同义词替换、随机插入、随机删除等增强策略。

示例：
    >>> from src.data.augmentors import TextAugmentor
    >>>
    >>> # 初始化增强器
    >>> augmentor = TextAugmentor()
    >>> augmented = augmentor.augment("床前明月光")
    >>> print(augmented)
"""

import random
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union
import copy

from src.logger import get_logger
from src.data.augmentors import RandomDeleter, RandomInserter, SynonymReplacer, SwapAugmentor

logger = get_logger("LingmaoMoyun.Augmentor")

class TextAugmentor:
    """文本数据增强器。

    综合多种增强策略的文本增强器：
    - 同义词替换
    - 随机插入
    - 随机删除
    - 字符交换

    示例：
        >>> augmentor = TextAugmentor(
        ...     enable_synonym=True,
        ...     enable_insert=True,
        ...     enable_delete=True
        ... )
        >>>
        >>> # 增强单条数据
        >>> augmented = augmentor.augment("床前明月光")
        >>>
        >>> # 批量增强
        >>> results = augmentor.augment_batch(data_list)
    """

    def __init__(
        self,
        enable_synonym: bool = True,
        enable_insert: bool = False,
        enable_delete: bool = False,
        enable_swap: bool = False,
        synonym_file: Optional[Union[str, Path]] = None,
        augmentation_ratio: float = 1.0,
        random_seed: Optional[int] = None,
    ):
        self.enable_synonym = enable_synonym
        self.enable_insert = enable_insert
        self.enable_delete = enable_delete
        self.enable_swap = enable_swap
        self.augmentation_ratio = augmentation_ratio

        if random_seed is not None:
            random.seed(random_seed)

        self.synonym_replacer = None
        if enable_synonym:
            self.synonym_replacer = SynonymReplacer(synonym_file=synonym_file)

        self.inserter = RandomInserter() if enable_insert else None
        self.deleter = RandomDeleter() if enable_delete else None
        self.swapper = SwapAugmentor() if enable_swap else None

        self.reset_stats()

    def augment(
        self,
        text: str,
        n: int = 1,
        keep_original: bool = False,
    ) -> List[str]:
        """增强单条文本。

        Args:
            text: 输入文本。
            n: 生成增强样本的数量。
            keep_original: 是否保留原文。

        Returns:
            增强后的文本列表。
        """
        self._stats["total_input"] += 1

        results = []
        if keep_original:
            results.append(text)

        for _ in range(n):
            augmented = self._apply_augmentation(text)
            if augmented and augmented != text:
                results.append(augmented)
            elif keep_original and not results:
                results.append(text)

        self._stats["total_output"] += len(results)
        return results

    def _apply_augmentation(self, text: str) -> str:
        """应用增强策略。"""
        augmented = text

        if self.enable_swap and self.swapper and random.random() > 0.5:
            augmented = self.swapper.swap(augmented, n=1)
            self._stats["swapped"] += 1

        if self.enable_delete and self.deleter and random.random() > 0.5:
            augmented = self.deleter.delete(augmented, prob=0.1, count=1)
            self._stats["deleted"] += 1

        if self.enable_insert and self.inserter and random.random() > 0.3:
            augmented = self.inserter.insert(augmented, count=1)
            self._stats["inserted"] += 1

        if self.enable_synonym and self.synonym_replacer and random.random() > 0.3:
            replacements = self.synonym_replacer.replace(
                augmented,
                max_replacements=2,
                keep_original=False
            )
            if replacements:
                augmented = random.choice(replacements)
                self._stats["synonym_replaced"] += 1

        return augmented

    def augment_batch(
        self,
        data: List[Dict[str, Any]],
        text_key: str = "text",
        n_per_sample: int = 1,
        keep_original: bool = True,
    ) -> List[Dict[str, Any]]:
        """批量增强数据。

        Args:
            data: 输入数据列表。
            text_key: 文本字段名。
            n_per_sample: 每条数据生成的增强样本数。
            keep_original: 是否保留原文。

        Returns:
            增强后的数据列表。
        """
        results = []

        for item in data:
            text = item.get(text_key, "")
            if not isinstance(text, str):
                continue

            augmented_texts = self.augment(text, n=n_per_sample, keep_original=keep_original)

            for aug_text in augmented_texts:
                new_item = copy.deepcopy(item)
                new_item[text_key] = aug_text
                if aug_text != text:
                    new_item["augmented"] = True
                else:
                    new_item["augmented"] = False
                results.append(new_item)

        logger.info(f"批量增强完成：输入 {len(data)} 条，输出 {len(results)} 条")
        return results

    def augment_file(
        self,
        input_path: Union[str, Path],
        output_path: Union[str, Path],
        text_key: str = "text",
        n_per_sample: int = 1,
        keep_original: bool = True,
    ) -> Dict[str, int]:
        """增强文件中的数据。

        Args:
            input_path: 输入文件路径。
            output_path: 输出文件路径。
            text_key: 文本字段名。
            n_per_sample: 每条数据生成的增强样本数。
            keep_original: 是否保留原文。

        Returns:
            增强统计信息。
        """
        input_path = Path(input_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        data = []
        with open(input_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        data.append(json.loads(line))
                    except json.JSONDecodeError:
                        data.append({text_key: line})

        results = self.augment_batch(data, text_key, n_per_sample, keep_original)

        with open(output_path, "w", encoding="utf-8") as f:
            for item in results:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        logger.info(f"文件增强完成：输出到 {output_path}")
        return self.get_stats()

    def get_stats(self) -> Dict[str, int]:
        """获取增强统计信息。"""
        stats = self._stats.copy()
        if stats["total_input"] > 0:
            stats["avg_output_per_input"] = stats["total_output"] / stats["total_input"]
        else:
            stats["avg_output_per_input"] = 0
        return stats

    def reset_stats(self):
        """重置统计信息。"""
        self._stats = {
            "total_input": 0,
            "total_output": 0,
            "synonym_replaced": 0,
            "inserted": 0,
            "deleted": 0,
            "swapped": 0,
        }

    def add_custom_augmentation(
        self,
        name: str,
        func: Callable[[str], str],
        prob: float = 0.5,
    ):
        """添加自定义增强函数。

        Args:
            name: 增强方法名称。
            func: 增强函数，接受文本返回文本。
            prob: 应用概率。
        """
        if not hasattr(self, "_custom_augmentations"):
            self._custom_augmentations = []

        self._custom_augmentations.append({
            "name": name,
            "func": func,
            "prob": prob,
        })

        original_apply = self._apply_augmentation

        def new_apply_augmentation(text: str) -> str:
            result = original_apply(text)
            for aug in self._custom_augmentations:
                if random.random() < aug["prob"]:
                    result = aug["func"](result)
            return result

        self._apply_augmentation = new_apply_augmentation


class BackTranslationAugmentor:
    """回译增强器（可选，需要翻译API）。

    通过翻译成其他语言再翻译回来进行数据增强。

    示例：
        >>> # 需要配置翻译API
        >>> augmentor = BackTranslationAugmentor(
        ...     translator=your_translator,
        ...     languages=["en", "ja"]
        ... )
        >>> result = augmentor.augment("床前明月光")
    """

    def __init__(
        self,
        translator: Optional[Any] = None,
        languages: Optional[List[str]] = None,
    ):
        self.translator = translator
        self.languages = languages or ["en"]

        if translator is None:
            logger.warning("未配置翻译器，回译增强不可用")

    def augment(self, text: str) -> List[str]:
        """回译增强。

        Args:
            text: 输入文本。

        Returns:
            增强后的文本列表。
        """
        if self.translator is None:
            return [text]

        results = []

        for lang in self.languages:
            try:
                translated = self.translator.translate(text, target_lang=lang)
                back_translated = self.translator.translate(translated, target_lang="zh")

                if back_translated and back_translated != text:
                    results.append(back_translated)

            except Exception as e:
                logger.warning(f"回译失败: {e}")
                continue

        return results if results else [text]
