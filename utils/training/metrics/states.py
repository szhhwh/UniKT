"""Stateful metric execution for epoch-level training metrics.

The training loop presents each batch once to a :class:`MetricCollection`.
Metric states decide whether that batch becomes a small device-side reduction,
an exact CPU buffer for ranking metrics, or a group-fusion buffer for test
evaluation. Metric implementations remain responsible for their public names
and numerical definitions.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from typing import TYPE_CHECKING

import numpy as np
import torch

from .base import Metric, MetricContext
from .grouping import _group_scores

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True)
class MetricBatch:
    """Detached batch outputs shared by all metric states."""

    y_label: torch.Tensor
    y_predict: torch.Tensor | None = None
    y_score: torch.Tensor | None = None
    y_prob: torch.Tensor | None = None
    group_id: torch.Tensor | None = None
    _cpu_cache: dict[str, torch.Tensor] = dataclass_field(
        default_factory=dict, repr=False, compare=False
    )

    @property
    def y_pred(self) -> torch.Tensor | None:
        """Expose the metric source name used by the existing Metric API."""
        return self.y_predict

    def cpu(self, field_name: str) -> torch.Tensor:
        """Materialize one field on CPU and share it across metric states."""
        if field_name not in self._cpu_cache:
            value = getattr(self, field_name)
            if value is None:
                raise ValueError(f"Metric batch does not contain {field_name!r}.")
            self._cpu_cache[field_name] = value.cpu()
        return self._cpu_cache[field_name]

    @classmethod
    def from_outputs(cls, outputs: dict[str, torch.Tensor]) -> MetricBatch:
        """Detach model outputs once while preserving score/probability aliases."""
        y_score_source = outputs.get("y_score")
        y_score = y_score_source.detach() if y_score_source is not None else None
        y_prob_source = outputs.get("y_prob")
        if y_prob_source is y_score_source:
            y_prob = y_score
        else:
            y_prob = y_prob_source.detach() if y_prob_source is not None else None

        group_source = outputs.get("group_id")
        return cls(
            y_label=outputs["y_label"].detach(),
            y_predict=(
                outputs["y_predict"].detach()
                if outputs.get("y_predict") is not None
                else None
            ),
            y_score=y_score,
            y_prob=y_prob,
            group_id=group_source.detach() if group_source is not None else None,
        )


class MetricState(ABC):
    """State and computation for one logical metric group."""

    def __init__(self, metrics: Sequence[Metric], phase: str) -> None:
        """Bind metric definitions to one phase."""
        self.metrics = tuple(metrics)
        self.phase = phase

    @abstractmethod
    def update(self, batch: MetricBatch) -> None:
        """Consume one detached batch."""

    @abstractmethod
    def compute(self) -> dict[str, float]:
        """Finalize the current epoch or evaluation phase."""


class BufferedMetricState(MetricState):
    """Exact state for metrics that need complete epoch arrays."""

    def __init__(self, metrics: Sequence[Metric], phase: str) -> None:
        """Create exact CPU chunk buffers for the required metric fields."""
        super().__init__(metrics, phase)
        fields = {"y_label"}
        fields.update(metric.source for metric in self.metrics)
        self._fields = tuple(sorted(fields))
        self._chunks: dict[str, list[torch.Tensor]] = {
            field: [] for field in self._fields
        }

    def update(self, batch: MetricBatch) -> None:
        """Append only the fields required by this metric group."""
        for field in self._fields:
            value = getattr(batch, field)
            if value is None:
                raise ValueError(
                    f"Metric state requires {field!r}, but the model output did not provide it."
                )
            self._chunks[field].append(batch.cpu(field))

    def compute(self) -> dict[str, float]:
        """Materialize the buffered arrays and evaluate all bound metrics."""
        arrays = self._materialize()
        if arrays is None:
            return {}
        context = MetricContext(
            phase=self.phase,
            y_label=arrays["y_label"],
            y_pred=arrays.get("y_pred"),
            y_score=arrays.get("y_score"),
            y_prob=arrays.get("y_prob"),
        )
        metrics: dict[str, float] = {}
        for metric in self.metrics:
            metrics.update(metric.compute(context))
        return metrics

    def _materialize(self) -> dict[str, np.ndarray] | None:
        if not self._chunks["y_label"]:
            return None

        tensors: dict[str, torch.Tensor] = {}
        for field, chunks in self._chunks.items():
            if not chunks:
                continue
            tensors[field] = torch.cat(chunks)

        arrays = {field: tensor.numpy() for field, tensor in tensors.items()}
        if "y_score" in self._chunks and "y_prob" in self._chunks:
            score_chunks = self._chunks["y_score"]
            prob_chunks = self._chunks["y_prob"]
            if len(score_chunks) == len(prob_chunks) and all(
                score is prob for score, prob in zip(score_chunks, prob_chunks)
            ):
                arrays["y_prob"] = arrays["y_score"]
        return arrays


class RankingMetricState(BufferedMetricState):
    """Shared exact buffer for AUC and AUPRC."""

    def __init__(self, metrics: Sequence[Metric], phase: str) -> None:
        """Create the shared label and score buffers for ranking metrics."""
        super().__init__(metrics, phase)
        self._fields = ("y_label", "y_score")
        self._chunks = {field: [] for field in self._fields}


class GroupMetricState(MetricState):
    """Exact test-state buffer with one shared group-fusion pass."""

    def __init__(self, metrics: Sequence[Metric], phase: str) -> None:
        """Create buffers for test labels, scores, and group identifiers."""
        super().__init__(metrics, phase)
        self._labels: list[torch.Tensor] = []
        self._scores: list[torch.Tensor] = []
        self._groups: list[torch.Tensor] = []

    def update(self, batch: MetricBatch) -> None:
        """Append one grouped test batch."""
        if batch.y_score is None or batch.group_id is None:
            raise ValueError("Test group metrics require y_score and group_id.")
        self._labels.append(batch.cpu("y_label"))
        self._scores.append(batch.cpu("y_score"))
        self._groups.append(batch.cpu("group_id"))

    def compute(self) -> dict[str, float]:
        """Compute shared group fusion values and all group metrics."""
        if not self._labels:
            return {}

        y_label_raw = torch.cat(self._labels).numpy()
        y_score_raw = torch.cat(self._scores).numpy()
        group_id = torch.cat(self._groups).numpy()
        uniq_groups, inverse = np.unique(group_id, return_inverse=True)
        num_groups = uniq_groups.shape[0]

        first_idx = np.full(num_groups, inverse.shape[0], dtype=np.int64)
        np.minimum.at(first_idx, inverse, np.arange(inverse.shape[0]))
        group_label = y_label_raw[first_idx].astype(np.float64)
        if np.any(y_label_raw != group_label[inverse]):
            raise ValueError(
                "Inconsistent labels within the same group_id in test evaluation."
            )

        groups = {
            fusion: (
                group_label,
                _group_scores(y_score_raw, inverse, num_groups, fusion, 0.5),
            )
            for fusion in ("mean", "vote", "all")
        }
        context = MetricContext(phase=self.phase, y_label=group_label, groups=groups)
        metrics: dict[str, float] = {}
        for metric in self.metrics:
            metrics.update(metric.compute(context))
        return metrics


class StreamingMetricState(MetricState):
    """Base class for exact-enough scalar states that avoid per-sample buffers."""

    def _finite_result(self, name: str, value: float) -> dict[str, float]:
        return {name: value} if math.isfinite(value) else {}


class AccuracyState(StreamingMetricState):
    """Streaming binary accuracy state."""

    def __init__(self, metrics: Sequence[Metric], phase: str) -> None:
        """Create a streaming accuracy state."""
        super().__init__(metrics, phase)
        self.metric = self.metrics[0]
        self.correct: torch.Tensor | None = None
        self.total = 0

    def update(self, batch: MetricBatch) -> None:
        """Accumulate correct and total counts on the source device."""
        if batch.y_predict is None:
            raise ValueError("Accuracy requires y_predict.")
        y_true = batch.y_label
        threshold = self.metric.threshold
        if threshold is None:
            raise ValueError("Accuracy requires a threshold.")
        y_pred = (batch.y_predict >= threshold).to(y_true.dtype)
        correct = torch.eq(y_true, y_pred).sum(dtype=torch.int64)
        self.correct = correct if self.correct is None else self.correct + correct
        self.total += y_true.numel()

    def compute(self) -> dict[str, float]:
        """Return the accumulated accuracy."""
        if self.total == 0:
            return {}
        assert self.correct is not None
        value = float(self.correct.item()) / self.total
        return self._finite_result(self.metric.name, value)


class AbsoluteErrorState(StreamingMetricState):
    """Streaming MAE state."""

    def __init__(self, metrics: Sequence[Metric], phase: str) -> None:
        """Create a streaming absolute-error state."""
        super().__init__(metrics, phase)
        self.metric = self.metrics[0]
        self.total = 0
        self.error_sum: torch.Tensor | None = None

    def update(self, batch: MetricBatch) -> None:
        """Accumulate absolute error without copying samples to the CPU."""
        if batch.y_prob is None:
            raise ValueError("MAE requires y_prob.")
        y_true = batch.y_label
        y_prob = batch.y_prob
        error_sum = torch.abs(y_true - y_prob).sum()
        self.error_sum = (
            error_sum if self.error_sum is None else self.error_sum + error_sum
        )
        self.total += y_true.numel()

    def compute(self) -> dict[str, float]:
        """Return the accumulated mean absolute error."""
        if self.total == 0:
            return {}
        assert self.error_sum is not None
        value = float(self.error_sum.item()) / self.total
        return self._finite_result(self.metric.name, value)


class KappaState(StreamingMetricState):
    """Streaming binary Cohen kappa state."""

    def __init__(self, metrics: Sequence[Metric], phase: str) -> None:
        """Create a confusion-count state for binary labels."""
        super().__init__(metrics, phase)
        self.metric = self.metrics[0]
        self.true_positive: torch.Tensor | None = None
        self.true_negative: torch.Tensor | None = None
        self.false_positive: torch.Tensor | None = None
        self.false_negative: torch.Tensor | None = None

    def update(self, batch: MetricBatch) -> None:
        """Accumulate the binary confusion matrix on the source device."""
        if batch.y_predict is None:
            raise ValueError("Kappa requires y_predict.")
        y_true = batch.y_label == 1
        threshold = self.metric.threshold
        if threshold is None:
            raise ValueError("Kappa requires a threshold.")
        y_pred = batch.y_predict >= threshold
        counts = (
            (y_true & y_pred).sum(dtype=torch.int64),
            ((~y_true) & (~y_pred)).sum(dtype=torch.int64),
            ((~y_true) & y_pred).sum(dtype=torch.int64),
            (y_true & (~y_pred)).sum(dtype=torch.int64),
        )
        current = (
            self.true_positive,
            self.true_negative,
            self.false_positive,
            self.false_negative,
        )
        updated = tuple(
            value if previous is None else previous + value
            for previous, value in zip(current, counts)
        )
        (
            self.true_positive,
            self.true_negative,
            self.false_positive,
            self.false_negative,
        ) = updated

    def compute(self) -> dict[str, float]:
        """Return kappa when both label classes occurred."""
        if (
            self.true_positive is None
            or self.true_negative is None
            or self.false_positive is None
            or self.false_negative is None
        ):
            return {}
        tp = float(self.true_positive.item())
        tn = float(self.true_negative.item())
        fp = float(self.false_positive.item())
        fn = float(self.false_negative.item())
        total = tp + tn + fp + fn
        true_positive_labels = tp + fn
        true_negative_labels = tn + fp
        if total == 0 or true_positive_labels == 0 or true_negative_labels == 0:
            return {}
        predicted_positive = tp + fp
        predicted_negative = tn + fn
        observed = (tp + tn) / total
        expected = (
            true_positive_labels * predicted_positive
            + true_negative_labels * predicted_negative
        ) / (total * total)
        denominator = 1.0 - expected
        value = 0.0 if denominator == 0.0 else (observed - expected) / denominator
        return self._finite_result(self.metric.name, value)


class SquaredErrorState(StreamingMetricState):
    """Streaming RMSE state."""

    def __init__(self, metrics: Sequence[Metric], phase: str) -> None:
        """Create a streaming squared-error state."""
        super().__init__(metrics, phase)
        self.metric = self.metrics[0]
        self.total = 0
        self.squared_error_sum: torch.Tensor | None = None

    def update(self, batch: MetricBatch) -> None:
        """Accumulate squared error without copying samples to the CPU."""
        if batch.y_prob is None:
            raise ValueError("RMSE requires y_prob.")
        y_true = batch.y_label
        y_prob = batch.y_prob
        squared_error_sum = torch.square(y_true - y_prob).sum()
        self.squared_error_sum = (
            squared_error_sum
            if self.squared_error_sum is None
            else self.squared_error_sum + squared_error_sum
        )
        self.total += y_true.numel()

    def compute(self) -> dict[str, float]:
        """Return the accumulated root mean squared error."""
        if self.total == 0:
            return {}
        assert self.squared_error_sum is not None
        value = math.sqrt(float(self.squared_error_sum.item()) / self.total)
        return self._finite_result(self.metric.name, value)


class R2State(StreamingMetricState):
    """Streaming squared Pearson correlation state."""

    def __init__(self, metrics: Sequence[Metric], phase: str) -> None:
        """Create a streaming squared-Pearson state."""
        super().__init__(metrics, phase)
        self.metric = self.metrics[0]
        self.count = 0
        self.sum_true: torch.Tensor | None = None
        self.sum_pred: torch.Tensor | None = None
        self.sum_true_sq: torch.Tensor | None = None
        self.sum_pred_sq: torch.Tensor | None = None
        self.sum_product: torch.Tensor | None = None

    def update(self, batch: MetricBatch) -> None:
        """Accumulate the sufficient statistics for squared correlation."""
        if batch.y_prob is None:
            raise ValueError("R2 requires y_prob.")
        y_true = batch.y_label
        y_pred = batch.y_prob
        self.count += y_true.numel()
        batch_sums = (
            y_true.sum(),
            y_pred.sum(),
            torch.square(y_true).sum(),
            torch.square(y_pred).sum(),
            (y_true * y_pred).sum(),
        )
        current = (
            self.sum_true,
            self.sum_pred,
            self.sum_true_sq,
            self.sum_pred_sq,
            self.sum_product,
        )
        updated = tuple(
            value if previous is None else previous + value
            for previous, value in zip(current, batch_sums)
        )
        (
            self.sum_true,
            self.sum_pred,
            self.sum_true_sq,
            self.sum_pred_sq,
            self.sum_product,
        ) = updated

    def compute(self) -> dict[str, float]:
        """Return the squared Pearson correlation from sufficient statistics."""
        if self.count == 0:
            return {}
        assert (
            self.sum_true is not None
            and self.sum_pred is not None
            and self.sum_true_sq is not None
            and self.sum_pred_sq is not None
            and self.sum_product is not None
        )
        sum_true = float(self.sum_true.item())
        sum_pred = float(self.sum_pred.item())
        sum_true_sq = float(self.sum_true_sq.item())
        sum_pred_sq = float(self.sum_pred_sq.item())
        sum_product = float(self.sum_product.item())
        centered_true = sum_true_sq - sum_true**2 / self.count
        centered_pred = sum_pred_sq - sum_pred**2 / self.count
        covariance = sum_product - sum_true * sum_pred / self.count
        denom = math.sqrt(max(centered_true * centered_pred, 0.0))
        value = 0.0 if denom == 0.0 else (covariance / denom) ** 2
        return self._finite_result(self.metric.name, value)


def build_metric_state(metrics: Sequence[Metric], phase: str) -> MetricState:
    """Build the state implementation selected by metric declarations."""
    if phase == "test":
        return GroupMetricState(metrics, phase)

    state_kind = getattr(metrics[0], "state_kind", "buffered")
    if state_kind == "ranking":
        return RankingMetricState(metrics, phase)
    if state_kind == "accuracy":
        return AccuracyState(metrics, phase)
    if state_kind == "mae":
        return AbsoluteErrorState(metrics, phase)
    if state_kind == "kappa":
        return KappaState(metrics, phase)
    if state_kind == "rmse":
        return SquaredErrorState(metrics, phase)
    if state_kind == "r2":
        return R2State(metrics, phase)
    return BufferedMetricState(metrics, phase)
