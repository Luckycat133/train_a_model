"""多样性评估模块 - 灵猫墨韵评估框架。

提供词元级、N-gram 级与序列级多样性指标，以及单遍共享采集、对比与流式多样性评估器。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

try:
    import numpy as np  # noqa: F401
    import torch
except Exception:  # pragma: no cover
    torch = None
    np = None

from src.evaluation._shared import DatasetMetric, can_share_collection
from src.evaluation.base_evaluator import BaseEvaluator, EvaluationResult, EvaluatorType

_TokenMetric = DatasetMetric


@dataclass
class DiversityMetrics:
    """多样性指标容器类。"""

    token_entropy: float = 0.0
    sequence_diversity: float = 0.0
    vocabulary_richness: float = 0.0
    ngram_diversity: Dict[int, float] = field(default_factory=dict)
    semantic_spread: float = 0.0


def _simpson_concentration_from_counts(counts: Counter, total: int) -> float:
    return sum((freq / total) ** 2 for freq in counts.values()) if total > 0 else 0.0


def _shannon_entropy_from_counts(counts: Counter, total: int, base: float = 2.0) -> float:
    if total <= 0:
        return 0.0
    return -sum((freq / total) * math.log(freq / total, base) for freq in counts.values() if freq > 0)


def _hapax_ratio_from_counts(counts: Counter, total: int) -> float:
    return (sum(1 for freq in counts.values() if freq == 1) / total) if total > 0 else 0.0


def _extract_ngrams(items: Sequence[Any], n: int) -> List[Tuple[Any, ...]]:
    if len(items) < n or n <= 0:
        return []
    return [tuple(items[i : i + n]) for i in range(len(items) - n + 1)]


def _token_batches(model: Any, dataset: Any) -> Iterator[List[int]]:
    if torch is None:
        return
    model.eval()
    with torch.no_grad():
        for batch in dataset:
            input_ids = batch.get("input_ids") if isinstance(batch, dict) else batch
            if isinstance(input_ids, torch.Tensor):
                yield input_ids.flatten().tolist()


class DIVERSITYMETRICS:
    """多样性指标静态计算工具集。"""

    @staticmethod
    def type_token_ratio(tokens: List[int]) -> float:
        return len(set(tokens)) / len(tokens) if tokens else 0.0

    @staticmethod
    def hapax_legomena_ratio(tokens: List[int]) -> float:
        return _hapax_ratio_from_counts(Counter(tokens), len(tokens)) if tokens else 0.0

    @staticmethod
    def yule_k_statistic(tokens: List[int]) -> float:
        if not tokens:
            return 0.0
        freq_counts = Counter(Counter(tokens).values())
        m1 = len(tokens)
        m2 = sum(freq * freq * count for freq, count in freq_counts.items())
        return 10000 * (m2 - m1) / (m1 * m1)

    @staticmethod
    def shannon_entropy(tokens: Sequence[Any], base: float = 2) -> float:
        return _shannon_entropy_from_counts(Counter(tokens), len(tokens), base) if tokens else 0.0

    @staticmethod
    def renyi_entropy(tokens: List[int], alpha: float = 2) -> float:
        if not tokens:
            return 0.0
        if alpha == 1:
            return DIVERSITYMETRICS.shannon_entropy(tokens)
        total = len(tokens)
        renyi_sum = sum((freq / total) ** alpha for freq in Counter(tokens).values() if freq > 0)
        return (1 / (1 - alpha)) * math.log(renyi_sum)

    @staticmethod
    def simpson_diversity_index(tokens: List[int]) -> float:
        return 1 - _simpson_concentration_from_counts(Counter(tokens), len(tokens)) if tokens else 0.0

    @staticmethod
    def inverse_simpson_index(tokens: List[int]) -> float:
        return 1 / _simpson_concentration_from_counts(Counter(tokens), len(tokens)) if tokens else 0.0

    @staticmethod
    def ngram_diversity(tokens: List[int], n: int = 2) -> Dict[str, float]:
        ngrams = _extract_ngrams(tokens, n) if tokens else []
        if not ngrams:
            return {"unique_ratio": 0.0, "ttr": 0.0, "entropy": 0.0}
        unique_ngrams = set(ngrams)
        ratio = len(unique_ngrams) / len(ngrams)
        return {
            "unique_ratio": ratio,
            "ttr": ratio,
            "entropy": DIVERSITYMETRICS.shannon_entropy(ngrams),
            "total_ngrams": len(ngrams),
            "unique_count": len(unique_ngrams),
        }

    @staticmethod
    def sequence_level_diversity(sequences: List[List[int]]) -> Dict[str, float]:
        if not sequences or len(sequences) < 2:
            return {"pairwise_similarity": 0.0, "unique_sequences": 0.0, "sequence_entropy": 0.0}
        seq_tuples = [tuple(seq) for seq in sequences]
        sets = [set(seq) for seq in sequences]
        total_sim, pairs = 0.0, 0
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                union = len(sets[i] | sets[j])
                total_sim += (len(sets[i] & sets[j]) / union) if union > 0 else 0.0
                pairs += 1
        return {
            "pairwise_similarity": 1 - (total_sim / pairs if pairs > 0 else 0.0),
            "unique_sequences": len(set(seq_tuples)) / len(sequences),
            "sequence_entropy": DIVERSITYMETRICS.shannon_entropy(seq_tuples),
        }

    @staticmethod
    def positional_diversity(tokens: List[int], num_positions: int = 10) -> float:
        if not tokens or len(tokens) < num_positions:
            return 0.0
        seg_len = len(tokens) // num_positions
        segments = [
            set(tokens[i * seg_len : (i + 1) * seg_len if i < num_positions - 1 else len(tokens)])
            for i in range(num_positions)
        ]
        overlaps = sum(
            len(segments[i] & segments[j])
            for i in range(len(segments))
            for j in range(i + 1, len(segments))
        )
        max_overlap = num_positions * (num_positions - 1) // 2
        return 1.0 - (overlaps / max_overlap if max_overlap > 0 else 0.0)

    @staticmethod
    def repetition_free_ratio(text: Any, n: int = 3) -> float:
        if not text:
            return 0.0
        words = text.split() if isinstance(text, str) else text
        if len(words) < n:
            return 1.0 if len(words) > 0 else 0.0
        ngrams = _extract_ngrams(words, n)
        return len(set(ngrams)) / len(ngrams) if ngrams else 0.0


class DiversityEvaluator(BaseEvaluator):
    """单遍共享采集多样性评估器（兼容自定义指标对一次性迭代器的顺序消费）。"""

    def __init__(
        self,
        name: str = "diversity_evaluator",
        compute_ttr: bool = True,
        compute_entropy: bool = True,
        compute_ngram: bool = True,
        compute_simpson: bool = True,
        ngram_range: Tuple[int, int] = (2, 4),
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name=name, evaluator_type=EvaluatorType.DIVERSITY, config=config)
        self.compute_ttr = compute_ttr
        self.compute_entropy = compute_entropy
        self.compute_ngram = compute_ngram
        self.compute_simpson = compute_simpson
        self.ngram_range = ngram_range
        self._register_diversity_metrics()

    def _register_diversity_metrics(self) -> None:
        for metric_name, score in (
            ("type_token_ratio", DIVERSITYMETRICS.type_token_ratio),
            ("shannon_entropy", DIVERSITYMETRICS.shannon_entropy),
            ("simpson_diversity", DIVERSITYMETRICS.simpson_diversity_index),
            ("hapax_ratio", DIVERSITYMETRICS.hapax_legomena_ratio),
            ("yule_k", DIVERSITYMETRICS.yule_k_statistic),
        ):
            self.register_metric(metric_name, DatasetMetric(score, self._collect_tokens))

    def _collect_tokens(self, model: Any, dataset: Any) -> List[int]:
        tokens: List[int] = []
        for batch in _token_batches(model, dataset):
            tokens.extend(batch)
        return tokens

    def _evaluate(self, model: Any, dataset: Any, **kwargs) -> List[EvaluationResult]:
        results: List[EvaluationResult] = []
        enabled = [
            name
            for name, flag in (
                ("type_token_ratio", self.compute_ttr),
                ("shannon_entropy", self.compute_entropy),
                ("simpson_diversity", self.compute_simpson),
                ("hapax_ratio", True),
                ("yule_k", True),
            )
            if flag
        ]
        tokens = self._collect_tokens(model, dataset) if can_share_collection(self, enabled) else None
        for name in enabled:
            value = self.compute_metric(name, model, dataset) if tokens is None else self.metrics[name].score(tokens)
            if name in ("hapax_ratio", "yule_k"):
                value = value or 0.0
            elif value is None:
                continue
            direction = "lower_is_better" if name == "yule_k" else "higher_is_better"
            results.append(EvaluationResult(metric_name=name, value=value, metadata={direction: True}))

        if self.compute_ngram:
            if tokens is None:
                tokens = self._collect_tokens(model, dataset)
            for n in range(self.ngram_range[0], self.ngram_range[1] + 1):
                ng = DIVERSITYMETRICS.ngram_diversity(tokens, n)
                results.append(
                    EvaluationResult(
                        metric_name=f"ngram_{n}_diversity",
                        value=ng.get("unique_ratio", 0.0),
                        metadata={
                            "higher_is_better": True,
                            "n": n,
                            "total_ngrams": ng.get("total_ngrams", 0),
                            "unique_count": ng.get("unique_count", 0),
                        },
                    )
                )
        return results


class ComparativeDiversityEvaluator(DiversityEvaluator):
    """不同模型或配置间的多样性对比与排序评估器。"""

    def __init__(self, name: str = "comparative_diversity_evaluator", **kwargs):
        super().__init__(name=name, **kwargs)
        self._baseline_results: Optional[List[EvaluationResult]] = None

    def set_baseline(self, baseline_results: List[EvaluationResult]) -> None:
        self._baseline_results = baseline_results

    def compare_with_baseline(self, current_results: List[EvaluationResult]) -> Dict[str, Dict[str, float]]:
        if self._baseline_results is None:
            return {}
        cur_map = {r.metric_name: r.value for r in current_results}
        base_map = {r.metric_name: r.value for r in self._baseline_results}
        return {
            name: {
                "current": cur_val,
                "baseline": base_map[name],
                "absolute_change": cur_val - base_map[name],
                "relative_change": (cur_val - base_map[name]) / base_map[name] if base_map[name] != 0 else cur_val,
            }
            for name, cur_val in cur_map.items()
            if name in base_map
        }

    @staticmethod
    def rank_by_diversity(model_results: Dict[str, List[EvaluationResult]]) -> List[Tuple[str, float]]:
        rankings = [
            (name, sum(r.value for r in res) / len(res))
            for name, res in model_results.items()
            if res
        ]
        rankings.sort(key=lambda pair: pair[1], reverse=True)
        return rankings


class StreamingDiversityEvaluator(DiversityEvaluator):
    """面向大规模数据流的增量多样性评估器，复用统一频次统计公式。"""

    def __init__(self, name: str = "streaming_diversity_evaluator", **kwargs):
        super().__init__(name=name, **kwargs)
        self.reset_stats()

    def reset_stats(self) -> None:
        self._streaming_stats: Dict[str, Any] = {
            "total_tokens": 0,
            "unique_tokens": set(),
            "token_frequencies": Counter(),
            "ngram_frequencies": defaultdict(Counter),
        }

    def update_stats(self, tokens: List[int]) -> None:
        stats = self._streaming_stats
        stats["total_tokens"] += len(tokens)
        stats["unique_tokens"].update(tokens)
        stats["token_frequencies"].update(tokens)
        for n in range(self.ngram_range[0], min(self.ngram_range[1] + 1, 5)):
            stats["ngram_frequencies"][n].update(_extract_ngrams(tokens, n))

    def get_metrics(self) -> Dict[str, float]:
        stats = self._streaming_stats
        total = stats["total_tokens"]
        if total == 0:
            return {"type_token_ratio": 0.0, "shannon_entropy": 0.0, "simpson_diversity": 0.0, "hapax_ratio": 0.0}
        counts = stats["token_frequencies"]
        return {
            "type_token_ratio": len(stats["unique_tokens"]) / total,
            "shannon_entropy": _shannon_entropy_from_counts(counts, total, base=2.0),
            "simpson_diversity": 1.0 - _simpson_concentration_from_counts(counts, total),
            "hapax_ratio": _hapax_ratio_from_counts(counts, total),
        }

    def _evaluate(self, model: Any, dataset: Any, **kwargs) -> List[EvaluationResult]:
        self.reset_stats()
        if torch is None:
            return []
        for tokens in _token_batches(model, dataset):
            self.update_stats(tokens)

        results = [
            EvaluationResult(metric_name=k, value=v, metadata={"streaming": True})
            for k, v in self.get_metrics().items()
        ]
        for n in range(self.ngram_range[0], self.ngram_range[1] + 1):
            ngram_freq = self._streaming_stats["ngram_frequencies"].get(n, Counter())
            total_ngrams = sum(ngram_freq.values())
            unique_ngrams = len(ngram_freq)
            results.append(
                EvaluationResult(
                    metric_name=f"ngram_{n}_diversity",
                    value=(unique_ngrams / total_ngrams) if total_ngrams > 0 else 0.0,
                    metadata={"streaming": True, "n": n, "unique_count": unique_ngrams, "total_count": total_ngrams},
                )
            )
        return results
