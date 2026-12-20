"""Language model metrics for the Lingmao Moyun evaluation framework.

This module implements standard language model evaluation metrics including
perplexity, bits per character (BPC), cross-entropy, and other standard metrics
for measuring language model performance.
"""

from typing import Any, Dict, List, Optional, Tuple
import math
from dataclasses import dataclass, field
from collections.abc import Sequence

try:
    import numpy as np
except ImportError:
    np = None

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:
    torch = None
    F = None
    nn = None

if torch is None:
    class _TorchFallback:
        Tensor = Any

    torch = _TorchFallback()

from src.evaluation.base_evaluator import (
    BaseEvaluator,
    EvaluationResult,
    EvaluatorType,
)


def _nats_to_bits(nats: float) -> float:
    return nats / math.log(2)


@dataclass
class LMMetricResult:
    """Container for language model metric results.
    
    Attributes:
        perplexity: Perplexity score
        bits_per_character: Bits per character score
        cross_entropy: Cross-entropy loss
        token_accuracy: Token-level accuracy
        sequence_lengths: Distribution of sequence lengths
    """
    perplexity: float = 0.0
    bits_per_character: float = 0.0
    cross_entropy: float = 0.0
    token_accuracy: float = 0.0
    sequence_lengths: List[int] = field(default_factory=list)
    token_counts: Dict[str, int] = field(default_factory=dict)


class LMMETRICS:
    """Collection of language model metric functions.
    
    This class provides static methods for computing various
    language model evaluation metrics.
    """
    
    @staticmethod
    def perplexity(log_likelihoods: List[float]) -> float:
        """Calculate perplexity from log likelihoods.
        
        Perplexity measures how well the model predicts a sample.
        Lower perplexity indicates better performance.
        
        Args:
            log_likelihoods: List of log likelihood values
            
        Returns:
            Perplexity score
        """
        if not log_likelihoods:
            return float("inf")
        
        avg_log_likelihood = sum(log_likelihoods) / len(log_likelihoods)
        perplexity = math.exp(-avg_log_likelihood)
        return perplexity
    
    @staticmethod
    def bits_per_character(log_probs: List[float], vocab_size: int = 256) -> float:
        """Calculate bits per character from one natural-log probability per character.

        The vocabulary size is retained for compatibility, not used to
        normalize the score. For non-character tokens the same conversion
        yields bits per token, not bits per character.
        """
        if not log_probs:
            return float("inf")
        
        avg_log_prob = sum(log_probs) / len(log_probs)
        return _nats_to_bits(-avg_log_prob)
    
    @staticmethod
    def cross_entropy_loss(logits: Any, targets: Any) -> float:
        """Calculate cross-entropy loss.

        Args:
            logits: Model predictions (logits)
            targets: Ground truth targets

        Returns:
            Cross-entropy loss value
        """
        if torch is None:
            return float("inf")

        loss_fn = nn.CrossEntropyLoss()
        loss = loss_fn(logits, targets)
        return loss.item()

    @staticmethod
    def token_accuracy(predictions: Any, targets: Any) -> float:
        """Calculate token-level accuracy.
        
        Args:
            predictions: Predicted token IDs
            targets: Ground truth token IDs
            
        Returns:
            Token accuracy as a float between 0 and 1
        """
        if torch is None:
            return 0.0
        
        correct = (predictions == targets).sum().item()
        total = targets.numel()
        return correct / total if total > 0 else 0.0
    
    @staticmethod
    def sequence_perplexity(
        token_ids: List[int],
        log_probs: List[float],
    ) -> float:
        """Calculate perplexity for a single sequence.
        
        Args:
            token_ids: List of token IDs
            log_probs: List of log probabilities for each token
            
        Returns:
            Per-sequence perplexity
        """
        # Avoid exponentiating the total loss, which can overflow for long sequences.
        return LMMETRICS.perplexity(log_probs)
    
    @staticmethod
    def entropy(probabilities: List[float]) -> float:
        """Calculate entropy of a probability distribution.
        
        Args:
            probabilities: List of probabilities
            
        Returns:
            Entropy value
        """
        entropy = 0.0
        for p in probabilities:
            if p > 0:
                entropy -= p * math.log2(p)
        return entropy
    
    @staticmethod
    def conditional_entropy(
        joint_probs: Dict[Tuple[Any, Any], float],
        marginal_probs: Dict[Any, float],
    ) -> float:
        """Calculate conditional entropy H(Y|X).
        
        Args:
            joint_probs: Joint probability distribution P(X, Y)
            marginal_probs: Marginal probability distribution P(X)
            
        Returns:
            Conditional entropy value
        """
        cond_entropy = 0.0
        for (x, y), joint_prob in joint_probs.items():
            if joint_prob > 0 and marginal_probs.get(x, 0) > 0:
                cond_prob = joint_prob / marginal_probs[x]
                cond_entropy -= joint_prob * math.log2(cond_prob)
        return cond_entropy
    
    @staticmethod
    def mutual_information(
        joint_probs: Dict[Tuple[Any, Any], float],
        marginal_x: Dict[Any, float],
        marginal_y: Dict[Any, float],
    ) -> float:
        """Calculate mutual information I(X;Y).
        
        Args:
            joint_probs: Joint probability distribution P(X, Y)
            marginal_x: Marginal distribution P(X)
            marginal_y: Marginal distribution P(Y)
            
        Returns:
            Mutual information value
        """
        mi = 0.0
        for (x, y), joint_prob in joint_probs.items():
            if joint_prob > 0:
                expected = marginal_x.get(x, 0) * marginal_y.get(y, 0)
                if expected > 0:
                    mi += joint_prob * math.log2(joint_prob / expected)
        return mi


def _next_token_scores(model, input_ids):
    outputs = model(input_ids)
    logits = getattr(outputs, "logits", outputs)
    return logits[..., :-1, :].contiguous(), input_ids[..., 1:].contiguous()


def _binary_sequence_bits(value):
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_binary_sequence_bits(item) for item in value]
    if np is not None and isinstance(value, np.ndarray):
        if value.dtype.kind not in "biufc" or not ((value == 0) | (value == 1)).all():
            raise ValueError("attention_mask must contain only 0 or 1")
        # Preserve array shape and dtype for the existing tensor constructor.
        # Treating a one-element array as a scalar drops a mask dimension.
        return value
    # Compare in the original numeric type. In particular, torch.as_tensor
    # may otherwise round a Python float to 0 or 1 at the default dtype.
    try:
        if value in (0, 1):
            return bool(value)
    except ArithmeticError:
        pass
    raise ValueError("attention_mask must contain only 0 or 1")


def _batch_scores(model, dataset, *, need_loss, need_accuracy):
    """Yield summed loss, correct predictions, and valid shifted label count."""
    if torch is None or not (need_loss or need_accuracy):
        return
    model.eval()
    with torch.no_grad():
        for batch in dataset:
            attention_mask = None
            if isinstance(batch, dict):
                input_ids = batch.get("input_ids")
                if input_ids is None:
                    continue
                attention_mask = batch.get("attention_mask")
            elif isinstance(batch, torch.Tensor):
                input_ids = batch
            else:
                continue

            valid_pairs = None
            if attention_mask is not None:
                if isinstance(attention_mask, Sequence):
                    bits = _binary_sequence_bits(attention_mask)
                    if np is not None:
                        try:
                            mask = torch.as_tensor(np.asarray(bits))
                        except (TypeError, ValueError):
                            mask = torch.as_tensor(bits)
                    else:
                        mask = torch.as_tensor(bits)
                else:
                    mask = torch.as_tensor(attention_mask)
                if mask.shape != input_ids.shape:
                    raise ValueError("attention_mask must have the same shape as input_ids")
                if mask.dtype != torch.bool and not ((mask == 0) | (mask == 1)).all().item():
                    raise ValueError("attention_mask must contain only 0 or 1")
                mask = mask.to(device=input_ids.device, dtype=torch.bool)
                # Both positions must be real tokens. This also excludes the
                # first real token after left padding or a masked gap.
                valid_pairs = mask[..., :-1] & mask[..., 1:]

            logits, labels = _next_token_scores(model, input_ids)
            if valid_pairs is not None:
                logits, labels = logits[valid_pairs], labels[valid_pairs]
            tokens = labels.numel()
            if tokens == 0:
                continue

            loss = 0.0
            if need_loss:
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)), labels.view(-1), reduction="sum",
                ).item()
            correct = (logits.argmax(dim=-1) == labels).sum().item() if need_accuracy else 0
            yield loss, correct, tokens


class LMEvaluator(BaseEvaluator):
    """Evaluator for standard language model metrics.
    
    This evaluator computes comprehensive language model metrics
    including perplexity, bits per character, cross-entropy, and accuracy.
    A binary attention_mask in a dataset dictionary excludes padded token
    pairs from scoring. Python sequence values and nested NumPy rows are
    checked before tensor conversion. The mask is not forwarded to the model.

    Attributes:
        compute_perplexity: Whether to compute perplexity
        compute_bpc: Whether to compute BPC
        compute_accuracy: Whether to compute token accuracy
        vocab_size: Size of the vocabulary recorded in report metadata
    """
    
    def __init__(
        self,
        name: str = "lm_evaluator",
        compute_perplexity: bool = True,
        compute_bpc: bool = True,
        compute_accuracy: bool = True,
        vocab_size: int = 256,
        config: Optional[Dict[str, Any]] = None,
    ):
        """Initialize the LM evaluator.
        
        Args:
            name: Name of the evaluator
            compute_perplexity: Whether to compute perplexity
            compute_bpc: Report bits per scored token under the legacy BPC key.
            compute_accuracy: Whether to compute token accuracy
            vocab_size: Vocabulary size included in the report metadata
            config: Additional configuration
        """
        super().__init__(
            name=name,
            evaluator_type=EvaluatorType.STANDARD,
            config=config,
        )
        
        self.compute_perplexity = compute_perplexity
        self.compute_bpc = compute_bpc
        self.compute_accuracy = compute_accuracy
        self.vocab_size = vocab_size
        
        self._register_default_metrics()
    
    def _register_default_metrics(self) -> None:
        """Register default metric functions."""
        self.register_metric("perplexity", self._compute_perplexity)
        self.register_metric("bpc", self._compute_bpc)
        self.register_metric("accuracy", self._compute_accuracy)
    
    def _measure(self, model, dataset, *, perplexity=False, bpc=False, accuracy=False):
        total_loss = 0.0
        total_correct = total_tokens = 0
        for loss, correct, tokens in _batch_scores(
            model, dataset, need_loss=perplexity or bpc, need_accuracy=accuracy,
        ):
            total_loss += loss
            total_correct += correct
            total_tokens += tokens

        metrics = {}
        if perplexity:
            metrics["perplexity"] = math.exp(total_loss / total_tokens) if total_tokens else float("inf")
        if bpc:
            metrics["bpc"] = _nats_to_bits(total_loss / total_tokens) if total_tokens else float("inf")
        if accuracy:
            metrics["accuracy"] = total_correct / total_tokens if total_tokens else 0.0
        return metrics

    def _compute_perplexity(self, model: Any, dataset: Any, **kwargs) -> float:
        return self._measure(model, dataset, perplexity=True)["perplexity"]

    def _compute_bpc(self, model: Any, dataset: Any, **kwargs) -> float:
        return self._measure(model, dataset, bpc=True)["bpc"]

    def _compute_accuracy(self, model: Any, dataset: Any, **kwargs) -> float:
        return self._measure(model, dataset, accuracy=True)["accuracy"]

    def _evaluate(
        self,
        model: Any,
        dataset: Any,
        **kwargs,
    ) -> List[EvaluationResult]:
        """Perform LM evaluation.
        
        Args:
            model: The language model
            dataset: The evaluation dataset
            **kwargs: Additional arguments
            
        Returns:
            List of evaluation results
        """
        metrics = self._measure(
            model, dataset, perplexity=self.compute_perplexity,
            bpc=self.compute_bpc, accuracy=self.compute_accuracy,
        )
        results = []
        
        if self.compute_perplexity:
            results.append(
                EvaluationResult(
                    metric_name="perplexity",
                    value=metrics["perplexity"],
                    metadata={"lower_is_better": True},
                )
            )
        
        if self.compute_bpc:
            results.append(
                EvaluationResult(
                    metric_name="bits_per_character",
                    value=metrics["bpc"],
                    metadata={"lower_is_better": True, "vocab_size": self.vocab_size, "unit": "bits_per_token"},
                )
            )
        
        if self.compute_accuracy:
            results.append(
                EvaluationResult(
                    metric_name="token_accuracy",
                    value=metrics["accuracy"],
                    metadata={"higher_is_better": True},
                )
            )
        
        return results
    
    def evaluate_single_sequence(
        self,
        model: Any,
        token_ids: List[int],
    ) -> Dict[str, float]:
        """Evaluate a single sequence.
        
        Args:
            model: The language model
            token_ids: List of token IDs
            
        Returns:
            Sequence metrics. The legacy "bpc" key is in bits per scored
            token, equal to bits per character only for character-aligned inputs.
        """
        if torch is None:
            return {"perplexity": float("inf"), "bpc": float("inf"), "accuracy": 0.0}
        
        model.eval()
        
        if not isinstance(token_ids, torch.Tensor):
            input_ids = torch.tensor(token_ids).unsqueeze(0)
        else:
            input_ids = token_ids.unsqueeze(0) if token_ids.dim() == 1 else token_ids
        
        with torch.no_grad():
            shift_logits, shift_labels = _next_token_scores(model, input_ids)
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="mean",
            )
            
            predictions = shift_logits.argmax(dim=-1)
            accuracy = (predictions == shift_labels).float().mean().item()
        
        perplexity = math.exp(loss.item())
        bpc = _nats_to_bits(loss.item())
        
        return {
            "perplexity": perplexity,
            "bpc": bpc,
            "accuracy": accuracy,
            "loss": loss.item(),
        }


class StreamingLMEvaluator(LMEvaluator):
    """Streaming version of LM evaluator for large datasets.
    
    This evaluator processes data in a streaming fashion to handle
    datasets that don't fit in memory.
    
    Attributes:
        batch_size: Number of sequences to process at once
        accumulation_steps: Gradient accumulation steps
    """
    
    def __init__(
        self,
        name: str = "streaming_lm_evaluator",
        batch_size: int = 32,
        accumulation_steps: int = 1,
        **kwargs,
    ):
        """Initialize streaming LM evaluator.
        
        Args:
            name: Name of the evaluator
            batch_size: Batch size for processing
            accumulation_steps: Number of batches to accumulate
            **kwargs: Additional arguments for LMEvaluator
        """
        super().__init__(name=name, **kwargs)
        
        self.batch_size = batch_size
        self.accumulation_steps = accumulation_steps
        self.reset_stats()

    def reset_stats(self) -> None:
        """Reset streaming statistics."""
        self._streaming_stats = {
            "total_tokens": 0,
            "total_correct": 0,
            "total_log_likelihood": 0.0,
        }
    
    def update_stats(
        self,
        tokens: int,
        correct: int,
        log_likelihood: float,
    ) -> None:
        """Update streaming statistics.
        
        Args:
            tokens: Number of tokens in the batch
            correct: Number of correct predictions
            log_likelihood: Log likelihood of the batch
        """
        self._streaming_stats["total_tokens"] += tokens
        self._streaming_stats["total_correct"] += correct
        self._streaming_stats["total_log_likelihood"] += log_likelihood
    
    def get_metrics(self) -> Dict[str, float]:
        """Get computed metrics from streaming statistics.
        
        Returns:
            Dictionary of metrics
        """
        stats = self._streaming_stats
        
        if stats["total_tokens"] == 0:
            return {
                "perplexity": float("inf"),
                "bpc": float("inf"),
                "accuracy": 0.0,
            }
        
        avg_log_likelihood = stats["total_log_likelihood"] / stats["total_tokens"]
        perplexity = math.exp(-avg_log_likelihood)
        
        bpc = _nats_to_bits(-avg_log_likelihood)
        
        accuracy = stats["total_correct"] / stats["total_tokens"]
        
        return {
            "perplexity": perplexity,
            "bpc": bpc,
            "accuracy": accuracy,
        }
    
    def _evaluate(
        self,
        model: Any,
        dataset: Any,
        **kwargs,
    ) -> List[EvaluationResult]:
        """Perform streaming LM evaluation.
        
        Args:
            model: The language model
            dataset: The evaluation dataset
            **kwargs: Additional arguments
            
        Returns:
            List of evaluation results
        """
        self.reset_stats()
        
        if torch is None:
            return [
                EvaluationResult(metric_name="perplexity", value=float("inf")),
                EvaluationResult(
                    metric_name="bits_per_character",
                    value=float("inf"),
                    metadata={"streaming": True, "vocab_size": self.vocab_size, "unit": "bits_per_token"},
                ),
                EvaluationResult(metric_name="token_accuracy", value=0.0),
            ]
        
        for loss, correct, tokens in _batch_scores(
            model, dataset, need_loss=True, need_accuracy=True,
        ):
            self.update_stats(tokens=tokens, correct=correct, log_likelihood=-loss)

        metrics = self.get_metrics()
        
        results = []
        if self.compute_perplexity:
            results.append(
                EvaluationResult(
                    metric_name="perplexity",
                    value=metrics["perplexity"],
                    metadata={"streaming": True},
                )
            )
        
        if self.compute_bpc:
            results.append(
                EvaluationResult(
                    metric_name="bits_per_character",
                    value=metrics["bpc"],
                    metadata={"streaming": True, "vocab_size": self.vocab_size, "unit": "bits_per_token"},
                )
            )
        
        if self.compute_accuracy:
            results.append(
                EvaluationResult(
                    metric_name="token_accuracy",
                    value=metrics["accuracy"],
                    metadata={"streaming": True},
                )
            )
        
        return results
