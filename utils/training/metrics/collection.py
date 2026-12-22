"""Metric collection lifecycle for one training or evaluation phase."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence

import torch

from utils.core import METRICS

from .base import Metric
from .states import MetricBatch, MetricState, build_metric_state


class MetricCollection:
    """Own metric instances and state for one phase."""

    def __init__(self, phase: str, metric_names: Sequence[str] | None = None) -> None:
        """Create metric instances and their phase-local states."""
        self.phase = phase
        names = tuple(metric_names) if metric_names is not None else tuple(METRICS)
        self.metrics = tuple(METRICS.get(name)() for name in names)
        normal_phase = "val" if phase == "test" else phase
        self._states = self._build_states(self.metrics, normal_phase)
        self._group_state = (
            build_metric_state(self.metrics, "test") if phase == "test" else None
        )
        self._using_group_state = False
        self._normal_updates = False
        self._computed: dict[str, float] | None = None

    def update(self, batch: MetricBatch) -> None:
        """Update the phase state with one detached batch."""
        if self.phase == "test" and batch.group_id is not None:
            if self._normal_updates:
                raise ValueError("Cannot mix grouped and ungrouped test batches.")
            self._using_group_state = True
            assert self._group_state is not None
            self._group_state.update(batch)
        elif self._using_group_state:
            raise ValueError(
                "Grouped test evaluation requires group_id on every batch."
            )
        else:
            self._normal_updates = True
            for state in self._states.values():
                state.update(batch)
        self._computed = None

    def compute(self) -> dict[str, float]:
        """Compute and cache all metrics for the current phase."""
        if self._computed is not None:
            return dict(self._computed)

        if self._using_group_state:
            assert self._group_state is not None
            metrics = self._group_state.compute()
        else:
            metrics = {}
            for state in self._states.values():
                metrics.update(state.compute())
        self._computed = metrics
        return dict(metrics)

    @staticmethod
    def _build_states(
        metrics: Sequence[Metric], phase: str
    ) -> OrderedDict[str, MetricState]:
        grouped: OrderedDict[str, list[Metric]] = OrderedDict()
        for metric in metrics:
            state_key = getattr(metric, "state_key", None)
            if state_key is None:
                state_key = (
                    "ranking"
                    if getattr(metric, "state_kind", "buffered") == "ranking"
                    else metric.name
                )
            grouped.setdefault(state_key, []).append(metric)

        states: OrderedDict[str, MetricState] = OrderedDict()
        for key, grouped_metrics in grouped.items():
            states[key] = build_metric_state(grouped_metrics, phase)
        return states


def make_metric_batch(outputs: dict[str, torch.Tensor]) -> MetricBatch:
    """Create the shared detached batch view consumed by all states."""
    return MetricBatch.from_outputs(outputs)
