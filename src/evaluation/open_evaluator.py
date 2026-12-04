"""Open-ended generation evaluation for the Lingmao Moyun framework.

Provides reference-free generation metrics, single-pass sample collection across
registered metrics, and emergent-capability transition detection.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
import math
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    import torch
    import torch.nn.functional as F  # noqa: F401
except Exception:  # pragma: no cover
    torch = None

from src.evaluation._shared import DatasetMetric, can_share_collection
from src.evaluation.base_evaluator import BaseEvaluator, EvaluationResult, EvaluatorType


class EmergenceMetric(Enum):
    """Metrics for detecting emergent capabilities."""

    SUDDEN_IMPROVEMENT = "sudden_improvement"
    PHASE_TRANSITION = "phase_transition"
    CAPABILITY_THRESHOLD = "capability_threshold"
    NOVEL_BEHAVIOR = "novel_behavior"


@dataclass
class EmergenceDetectionResult:
    """Result of emergent capability detection."""

    capability_name: str
    emergence_scale: Optional[float] = None
    confidence: float = 0.0
    evidence: List[str] = field(default_factory=list)
    transition_type: str = "unknown"


@dataclass
class GenerationMetrics:
    """Metrics for open-ended generation evaluation."""

    coherence: float = 0.0
    diversity: float = 0.0
    fluency: float = 0.0
    relevance: float = 0.0
    creativity: float = 0.0


def _word_ngrams(tokens: List[str], n: int) -> List[Tuple[str, ...]]:
    if len(tokens) < n or n <= 0:
        return []
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def _split_sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]


def _mean_over_generations(generations: List[str], scorer: Callable[[str], float]) -> float:
    return sum(scorer(text) for text in generations) / len(generations) if generations else 0.0


class OPENENDEDMETRICS:
    """Static collection of reference-free open-ended generation metrics."""

    @staticmethod
    def n_gram_diversity(generations: List[str], n: int = 2) -> float:
        if not generations:
            return 0.0
        total_ngrams = 0
        unique_ngrams = set()
        for text in generations:
            ngrams = _word_ngrams(text.split(), n)
            unique_ngrams.update(ngrams)
            total_ngrams += len(ngrams)
        return len(unique_ngrams) / total_ngrams if total_ngrams > 0 else 0.0

    @staticmethod
    def unique_ratio(generations: List[str]) -> float:
        return len(set(generations)) / len(generations) if generations else 0.0

    @staticmethod
    def repetition_rate(text: str, n: int = 4) -> float:
        if not text or len(text) < n:
            return 0.0
        ngrams = _word_ngrams(text.split(), n)
        return (1.0 - len(set(ngrams)) / len(ngrams)) if ngrams else 0.0

    @staticmethod
    def text_length_stats(generations: List[str]) -> Dict[str, float]:
        if not generations:
            return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0}
        lengths = [len(text.split()) for text in generations]
        mean_len = sum(lengths) / len(lengths)
        variance = sum((length - mean_len) ** 2 for length in lengths) / len(lengths)
        return {"mean": mean_len, "std": variance**0.5, "min": min(lengths), "max": max(lengths)}

    @staticmethod
    def coherence_score(text: str) -> float:
        if not text or not text.strip():
            return 0.0
        sentences = _split_sentences(text)
        if len(sentences) < 2:
            return 1.0 if len(text.split()) > 3 else 0.0
        words = [w.lower() for w in text.split()]
        coherence = 0.3 + 0.4 * (len(set(words)) / len(words)) if len(words) > 1 else 0.5
        if len(sentences) > 2:
            coherence += 0.1
        return min(1.0, max(0.0, coherence))

    @staticmethod
    def fluency_score(text: str) -> float:
        if not text:
            return 0.0
        words = text.split()
        score = 0.3 + 0.5 * (sum(1 for w in words if w.isalpha()) / len(words)) if words else 0.5
        sentences = _split_sentences(text)
        if sentences:
            avg_len = sum(len(s.split()) for s in sentences) / len(sentences)
            if 5 <= avg_len <= 50:
                score = min(1.0, score + 0.2)
        return min(1.0, max(0.0, score))

    @staticmethod
    def semantic_diversity(embeddings: List[List[float]]) -> float:
        if not embeddings or len(embeddings) < 2:
            return 0.0
        total_dist, count = 0.0, 0
        for i in range(len(embeddings)):
            for j in range(i + 1, len(embeddings)):
                total_dist += sum((a - b) ** 2 for a, b in zip(embeddings[i], embeddings[j])) ** 0.5
                count += 1
        if count == 0:
            return 0.0
        return min(1.0, (total_dist / count) / (math.sqrt(len(embeddings[0])) * 10))


class EmergenceDetector:
    """Detector for capability phase transitions across model or step scales."""

    def __init__(self, threshold: float = 0.2):
        self.threshold = threshold
        self.history: Dict[str, List[Tuple[float, float]]] = {}

    def record_capability(self, capability: str, scale: float, performance: float) -> None:
        self.history.setdefault(capability, []).append((scale, performance))

    def detect_emergence(self, capability: str, window_size: int = 3) -> Optional[EmergenceDetectionResult]:
        history = self.history.get(capability)
        if not history or len(history) < window_size + 1:
            return None
        improvements = [
            (curr_s, (curr_p - prev_p) / prev_s)
            for (prev_s, prev_p), (curr_s, curr_p) in zip(history, history[1:])
            if prev_s > 0
        ]
        if not improvements:
            return None
        avg_imp = sum(imp for _, imp in improvements) / len(improvements)
        if avg_imp <= self.threshold:
            return None
        jumps = sum(1 for (_, p0), (_, p1) in zip(history, history[1:]) if (p1 - p0) > self.threshold * 2)
        return EmergenceDetectionResult(
            capability_name=capability,
            emergence_scale=history[-1][0],
            confidence=min(1.0, avg_imp),
            evidence=[f"Average improvement rate: {avg_imp:.4f}", f"Phase transitions detected: {jumps}"],
            transition_type="sudden" if jumps > 0 else "gradual",
        )

    def detect_all_emergences(self) -> List[EmergenceDetectionResult]:
        return [res for cap in self.history if (res := self.detect_emergence(cap)) is not None]

    def clear_history(self, capability: Optional[str] = None) -> None:
        if capability is None:
            self.history.clear()
        else:
            self.history.pop(capability, None)


class OpenEndedEvaluator(BaseEvaluator):
    """Evaluator for open-ended generation with single-pass shared sample generation."""

    _OPEN_METRIC_SPECS: Tuple[Tuple[str, str, Dict[str, Any]], ...] = (
        ("ngram_diversity", "ngram_diversity", {"higher_is_better": True, "n": 2}),
        ("unique_ratio", "unique_ratio", {"higher_is_better": True}),
        ("repetition_rate", "repetition_rate", {"lower_is_better": True, "n": 4}),
        ("coherence", "coherence", {"higher_is_better": True}),
        ("fluency", "fluency", {"higher_is_better": True}),
    )

    def __init__(
        self,
        name: str = "open_ended_evaluator",
        use_custom_metrics: bool = True,
        emergence_threshold: float = 0.2,
        config: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(name=name, evaluator_type=EvaluatorType.OPEN_ENDED, config=config)
        self.emergence_detector = EmergenceDetector(threshold=emergence_threshold)
        self._use_custom_metrics = use_custom_metrics
        self._register_open_ended_metrics()

    def _register_open_ended_metrics(self) -> None:
        for metric_name, score_fn in (
            ("ngram_diversity", lambda gens: OPENENDEDMETRICS.n_gram_diversity(gens, 2)),
            ("unique_ratio", OPENENDEDMETRICS.unique_ratio),
            ("repetition_rate", lambda gens: _mean_over_generations(gens, lambda t: OPENENDEDMETRICS.repetition_rate(t, 4))),
            ("coherence", lambda gens: _mean_over_generations(gens, OPENENDEDMETRICS.coherence_score)),
            ("fluency", lambda gens: _mean_over_generations(gens, OPENENDEDMETRICS.fluency_score)),
        ):
            self.register_metric(metric_name, DatasetMetric(score_fn, self._generate_samples))

    def _compute_ngram_diversity(self, model: Any, dataset: Any, n: int = 2, **kwargs) -> float:
        return OPENENDEDMETRICS.n_gram_diversity(self._generate_samples(model, dataset), n)

    def _compute_unique_ratio(self, model: Any, dataset: Any, **kwargs) -> float:
        return OPENENDEDMETRICS.unique_ratio(self._generate_samples(model, dataset))

    def _compute_repetition_rate(self, model: Any, dataset: Any, n: int = 4, **kwargs) -> float:
        return _mean_over_generations(self._generate_samples(model, dataset), lambda t: OPENENDEDMETRICS.repetition_rate(t, n))

    def _compute_coherence(self, model: Any, dataset: Any, **kwargs) -> float:
        return _mean_over_generations(self._generate_samples(model, dataset), OPENENDEDMETRICS.coherence_score)

    def _compute_fluency(self, model: Any, dataset: Any, **kwargs) -> float:
        return _mean_over_generations(self._generate_samples(model, dataset), OPENENDEDMETRICS.fluency_score)

    def _generate_samples(self, model: Any, dataset: Any, max_length: int = 100, num_samples: int = 10) -> List[str]:
        if torch is None:
            return []
        generations: List[str] = []
        model.eval()
        with torch.no_grad():
            for idx, batch in enumerate(dataset):
                if idx >= num_samples:
                    break
                prompt = batch.get("input_ids") if isinstance(batch, dict) else (batch if isinstance(batch, torch.Tensor) else None)
                if prompt is None:
                    continue
                generated = (
                    model.generate(prompt, max_length=max_length, num_return_sequences=1)
                    if hasattr(model, "generate")
                    else self._simple_generate(model, prompt, max_length)
                )
                if isinstance(generated, torch.Tensor):
                    generated = generated.cpu().tolist()
                if isinstance(generated, list) and generated and isinstance(generated[0], list):
                    generated = generated[0]
                generations.append(str(generated))
        return generations

    def _simple_generate(self, model: Any, input_ids: torch.Tensor, max_length: int) -> torch.Tensor:
        if torch is None:
            return input_ids
        input_ids = input_ids.to(next(model.parameters()).device)
        for _ in range(max_length):
            outputs = model(input_ids)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs
            input_ids = torch.cat([input_ids, logits[:, -1, :].argmax(dim=-1, keepdim=True)], dim=-1)
        return input_ids

    def _evaluate_specs(
        self,
        model: Any,
        dataset: Any,
        specs: Tuple[Tuple[str, str, Dict[str, Any]], ...],
    ) -> List[EvaluationResult]:
        keys = [reg_key for reg_key, _, _ in specs]
        shared = self._generate_samples(model, dataset) if can_share_collection(self, keys) else None
        results: List[EvaluationResult] = []
        for reg_key, out_name, metadata in specs:
            val = self.compute_metric(reg_key, model, dataset) if shared is None else self.metrics[reg_key].score(shared)
            if val is not None:
                results.append(EvaluationResult(metric_name=out_name, value=val, metadata=dict(metadata)))
        return results

    def _evaluate(self, model: Any, dataset: Any, **kwargs) -> List[EvaluationResult]:
        return self._evaluate_specs(model, dataset, self._OPEN_METRIC_SPECS)

    def evaluate_capability_emergence(
        self,
        model: Any,
        scales: List[float],
        capability_name: str,
        evaluation_fn: Callable[[Any, float], float],
    ) -> Optional[EmergenceDetectionResult]:
        for scale in scales:
            self.emergence_detector.record_capability(capability_name, scale, evaluation_fn(model, scale))
        return self.emergence_detector.detect_emergence(capability_name)

    def add_custom_generation_metric(self, name: str, metric_fn: Callable[[List[str]], float]) -> None:
        self.register_metric(name, DatasetMetric(metric_fn, self._generate_samples))


class ReferenceFreeEvaluator(OpenEndedEvaluator):
    """Reference-free generation evaluator measuring length variation and lexical coverage."""

    _REF_FREE_SPECS: Tuple[Tuple[str, str, Dict[str, Any]], ...] = (
        ("length_stats", "length_variation", {"higher_variation_is_better": True}),
        ("semantic_coverage", "semantic_coverage", {"higher_is_better": True}),
    )

    def __init__(self, name: str = "reference_free_evaluator", config: Optional[Dict[str, Any]] = None):
        super().__init__(name=name, config=config)
        self._register_reference_free_metrics()

    @staticmethod
    def _score_length_stats(generations: List[str]) -> float:
        stats = OPENENDEDMETRICS.text_length_stats(generations)
        return min(1.0, stats["std"] / stats["mean"] if stats["mean"] > 0 else 0.0)

    @staticmethod
    def _score_semantic_coverage(generations: List[str]) -> float:
        if not generations:
            return 0.0
        words = [w for text in generations for w in text.split()]
        return len(Counter(words)) / len(words) if words else 0.0

    def _register_reference_free_metrics(self) -> None:
        self.register_metric("length_stats", DatasetMetric(self._score_length_stats, self._generate_samples))
        self.register_metric("semantic_coverage", DatasetMetric(self._score_semantic_coverage, self._generate_samples))

    def _compute_length_stats(self, model: Any, dataset: Any, **kwargs) -> float:
        return self._score_length_stats(self._generate_samples(model, dataset))

    def _compute_semantic_coverage(self, model: Any, dataset: Any, **kwargs) -> float:
        return self._score_semantic_coverage(self._generate_samples(model, dataset))

    def _evaluate(self, model: Any, dataset: Any, **kwargs) -> List[EvaluationResult]:
        return self._evaluate_specs(model, dataset, self._REF_FREE_SPECS)
