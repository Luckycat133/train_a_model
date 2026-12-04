"""Shared single-pass dataset collection helpers across evaluation modules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

from src.evaluation.base_evaluator import BaseEvaluator


@dataclass
class DatasetMetric:
    """Registered metric callable that also supports shared single-pass collection."""

    score: Callable[[Any], float]
    collect: Callable[[Any, Any], Any]

    def __call__(self, model: Any, dataset: Any, **kwargs) -> float:
        return self.score(self.collect(model, dataset))


def can_share_collection(evaluator: BaseEvaluator, metric_names: Iterable[str]) -> bool:
    """Return True when ``evaluator`` uses default dispatch and all requested metrics share collection."""
    return type(evaluator).compute_metric is BaseEvaluator.compute_metric and all(
        isinstance(evaluator.metrics.get(name), DatasetMetric) for name in metric_names
    )
