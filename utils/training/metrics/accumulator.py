"""Public phase-oriented entry point for stateful training metrics."""

from __future__ import annotations

from collections.abc import Sequence

from .collection import MetricCollection, make_metric_batch

# Deterministic output ordering keeps log lines and CSV headers stable. Newly
# registered metrics fall through to alphabetical order after known metrics.
_TRAIN_ORDER = ["acc", "auc", "auprc", "rmse", "r2"]
_GROUP_METRIC_ORDER = ["acc", "rmse", "r2", "auc", "auprc"]
_FUSION_ORDER = {"mean": 0, "vote": 1, "all": 2}


def _order_keys(out: dict[str, float], phase: str) -> dict[str, float]:
    """Return metrics in deterministic display and logging order."""
    if phase == "test" and any(k.startswith(("mean_", "vote_", "all_")) for k in out):
        metric_rank = {metric: i for i, metric in enumerate(_GROUP_METRIC_ORDER)}

        def group_key(key: str) -> tuple[int, int, str]:
            fusion, _, metric = key.partition("_")
            return (
                _FUSION_ORDER.get(fusion, 99),
                metric_rank.get(metric, 99),
                key,
            )

        return {key: out[key] for key in sorted(out, key=group_key)}

    rank = {metric: i for i, metric in enumerate(_TRAIN_ORDER)}
    return {key: out[key] for key in sorted(out, key=lambda k: (rank.get(k, 99), k))}


class MetricsAccumulator:
    """Manage independent stateful metric collections for each phase.

    The public ``reset`` / ``update`` / ``compute`` lifecycle is intentionally
    small. The collection below it decides which values stay as device-side
    reductions and which exact arrays must be buffered for ranking or group
    metrics.
    """

    def __init__(self, metric_names: Sequence[str] | None = None) -> None:
        """Create an accumulator using all registered metrics by default."""
        self._metric_names = tuple(metric_names) if metric_names is not None else None
        self._collections: dict[str, MetricCollection] = {}

    def reset(self, phase: str) -> None:
        """Reset metric state for one phase."""
        self._collections[phase] = MetricCollection(phase, self._metric_names)

    def update(self, phase: str, outputs: dict) -> None:
        """Consume one model-output dictionary without duplicating shared fields."""
        if phase not in self._collections:
            self.reset(phase)
        self._collections[phase].update(make_metric_batch(outputs))

    def compute(self, phase: str) -> dict[str, float]:
        """Finalize the current phase and return deterministic metric values."""
        collection = self._collections.get(phase)
        if collection is None:
            return {}
        return _order_keys(collection.compute(), phase)


__all__ = ["MetricsAccumulator", "_order_keys"]
