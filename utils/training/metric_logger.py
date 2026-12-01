"""Metric logging backend module.

Provides a unified metric logging abstraction (MetricLogger) consistent
with the project's registry + ABC + factory pattern (see DataSource /
DATA_SOURCES / get_data_source).

Backends:
- LocalMetricLogger: Local CSV logging, always enabled.
- SwanLabMetricLogger: SwanLab remote logging.
- WandbMetricLogger: Weights & Biases remote logging.
- MlflowMetricLogger: MLflow tracking server logging, including DagsHub's hosted MLflow server.

Cloud tracking is enabled by ``--general.cloud_tracking`` (default on).
``KT_TRACKING_BACKEND`` selects which cloud backends to write to — a
comma-separated list of ``swanlab`` | ``wandb`` | ``mlflow`` (default
``swanlab``). Multiple backends run side by side through
:class:`MetricLoggerComposite`.
"""

import atexit
import csv
import hashlib
import importlib
import json
import os
import sys
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import IO, Any

from ..core import METRIC_LOGGERS, get_logger, register_metric_logger
from . import provenance
from .redaction import redact_credentials, redact_uri

logger = get_logger(__name__)


@dataclass(frozen=True)
class DatasetRef:
    """A dataset a run consumed, for tracking lineage.

    Built by the trainer (which knows the data source); backends with dataset
    support materialize it against their own API, the others ignore it.

    Attributes:
        path: Local path of the data file.
        name: Human-readable dataset name shown in the tracking UI.
        digest: Pre-computed content fingerprint (e.g. the md5 the ETL wrote
            into ``metadata.json``). ``None`` lets the backend hash the content.
    """

    path: str
    name: str
    digest: str | None = None


@dataclass(frozen=True)
class ModelCheckpoint:
    """A best checkpoint and the validation metrics that selected it."""

    path: str
    stage: str | None
    step: int
    metrics: dict[str, float]


class MetricLogger(ABC):
    """Abstract base class for metric logging backends.

    All methods must be safe to call repeatedly. Backend initialization
    (e.g. swanlab.init) is deferred to ``init_run``; ``log_*`` methods
    should silently skip when not initialized.
    """

    @abstractmethod
    def init_run(
        self,
        *,
        log_dir: str,
        experiment_name: str,
        group: str,
        tags: list[str],
        config: dict[str, Any],
    ) -> None:
        """Initialize the logging backend for a new run.

        Args:
            log_dir: Directory for storing logs.
            experiment_name: Name of this experiment.
            group: Experiment group for grouping runs.
            tags: Tags for categorizing the run.
            config: Experiment configuration dict.
        """

    @abstractmethod
    def log_metrics(
        self,
        *,
        phase: str,
        metrics: dict[str, float],
        step: int,
        epoch: int,
        stage: str | None = None,
    ) -> None:
        """Log epoch-level aggregated metrics.

        Args:
            phase: Phase name (e.g. ``"train"``, ``"val"``).
            metrics: Metric name to value mapping.
            step: Global step number.
            epoch: Current epoch number.
            stage: Stage name for multi-stage training (optional).
        """

    @abstractmethod
    def log_early_stopping(
        self,
        *,
        phase: str,
        best_score: float | None,
        num_bad_epochs: int,
        best_metrics: dict[str, float] | None,
        step: int,
        epoch: int,
        stage: str | None = None,
    ) -> None:
        """Log early stopping trajectory.

        Args:
            phase: Phase name.
            best_score: Best monitored score so far.
            num_bad_epochs: Number of epochs without improvement.
            best_metrics: Best metric values (optional).
            step: Epoch-based step including the stage offset.
            epoch: Current epoch number.
            stage: Stage name (optional).
        """

    @abstractmethod
    def log_batch(
        self,
        *,
        phase: str,
        global_step: int,
        epoch: int,
        batch_idx: int,
        loss: float,
        stage: str | None = None,
    ) -> None:
        """Log per-batch loss.

        Args:
            phase: Phase name.
            global_step: Global step number.
            epoch: Current epoch number.
            batch_idx: Batch index within the epoch.
            loss: Loss value for this batch.
            stage: Stage name (optional).
        """

    @abstractmethod
    def log_final(self, *, metrics: dict[str, float], step: int) -> None:
        """Log final summary metrics.

        Args:
            metrics: Final metric values.
            step: Global step number.
        """

    @abstractmethod
    def log_timing(
        self,
        *,
        step: int,
        epoch: int,
        timings: dict[str, float],
        stage: str | None = None,
    ) -> None:
        """Log per-epoch timing breakdown (train/val/total) for a stage."""

    def log_dataset_inputs(self, *, datasets: Sequence[DatasetRef]) -> None:
        """Record the datasets this run consumed, for lineage.

        Optional capability, like :meth:`log_artifacts`: backends with a
        dataset-lineage API override it, the others inherit the no-op.

        Args:
            datasets: Datasets the run read.
        """

    def log_artifacts(self, *, paths: list[str]) -> None:
        """Upload run-directory files to the backend's artifact store.

        Optional capability: backends with an artifact store override it, the
        others inherit the no-op.

        Args:
            paths: Absolute paths of the files to upload.
        """

    def flush(self) -> None:
        """Drain queued log calls (no-op for synchronous backends).

        Called before artifact collection so files on disk are complete; see
        :class:`AsyncMetricLoggerProxy`.
        """

    def log_run_status(self, *, status: str) -> None:
        """Report the run's terminal status (``FINISHED``/``FAILED``/``KILLED``).

        Optional capability called just before :meth:`finish`: backends that
        persist a run status override it, the others inherit the no-op.

        Args:
            status: Terminal status of the run.
        """

    def log_model_checkpoints(self, *, checkpoints: Sequence[ModelCheckpoint]) -> None:
        """Record saved best checkpoints from a completed training run."""

    @abstractmethod
    def finish(self) -> None:
        """Clean up and tear down the logging backend."""


@register_metric_logger("local")
class LocalMetricLogger(MetricLogger):
    """Local CSV metric logger.

    Writes CSV files under ``log_dir`` per phase:
      ``metrics_{phase}.csv``           Epoch-level aggregated metrics.
      ``early_stopping[_{stage}].csv``   Early stopping trajectory.
      ``batch_metrics_{phase}.csv``      Per-batch loss (when enabled).
      ``metrics_final.csv``              Final summary metrics.

    Multi-stage runs distinguish series via ``metrics_{stage}_{phase}.csv``.
    Headers are written lazily and extended in-place when new metric
    columns appear.
    """

    def __init__(self, *, log_dir: str, log_batch_metrics: bool = False):
        """Initialize the local CSV metric logger.

        Args:
            log_dir: Directory for output CSV files.
            log_batch_metrics: Whether to log per-batch loss.
        """
        self._log_dir = log_dir
        self._log_batch = log_batch_metrics
        os.makedirs(log_dir, exist_ok=True)
        self._csv_files: dict[str, IO] = {}
        self._csv_headers: dict[str, list[str]] = {}

    @staticmethod
    def _series(phase: str, stage: str | None) -> str:
        """Build a series identifier from phase and optional stage."""
        return f"{stage}_{phase}" if stage else phase

    def init_run(self, **kwargs: Any) -> None:
        """No-op: log_dir was already set at construction time."""
        pass

    def _write_row(
        self, path: str, leading: list[tuple[str, Any]], values: dict[str, Any]
    ) -> None:
        """Write a single CSV row.

        ``leading`` columns are fixed prefix pairs ``(name, value)``,
        ``values`` are dynamic metric columns. The header is determined
        on first write; subsequent rows align to existing columns, with
        missing values left blank. A metric column appearing for the first
        time after the header was written extends the file in-place: all
        existing rows are back-filled with blanks under the new column.

        Args:
            path: CSV file path.
            leading: Ordered list of ``(column_name, value)`` prefix pairs.
            values: Dynamic metric column name to value mapping.
        """
        f = self._csv_files.get(path)
        if f is None:
            header = [c for c, _ in leading] + sorted(values.keys())
            f = open(path, "a", newline="")  # noqa: SIM115
            self._csv_files[path] = f
            self._csv_headers[path] = header
            csv.writer(f).writerow(header)
        metric_cols = self._csv_headers[path][len(leading) :]
        new_cols = sorted(set(values) - set(metric_cols))
        if new_cols:
            metric_cols = self._extend_header(path, leading, metric_cols, new_cols)
            f = self._csv_files[path]
        row = [v for _, v in leading] + [values.get(c, "") for c in metric_cols]
        csv.writer(f).writerow(row)
        f.flush()

    def _extend_header(
        self,
        path: str,
        leading: list[tuple[str, Any]],
        metric_cols: list[str],
        new_cols: list[str],
    ) -> list[str]:
        """Rewrite the file with additional metric columns (blanks back-filled)."""
        self._csv_files[path].close()
        with open(path, newline="") as f:
            existing = list(csv.reader(f))
        extended = metric_cols + new_cols
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([c for c, _ in leading] + extended)
            for row in existing[1:]:
                writer.writerow(row + [""] * len(new_cols))
        self._csv_files[path] = open(path, "a", newline="")  # noqa: SIM115
        self._csv_headers[path] = [c for c, _ in leading] + extended
        return extended

    def log_metrics(
        self,
        *,
        phase: str,
        metrics: dict[str, float],
        step: int,
        epoch: int,
        stage: str | None = None,
    ) -> None:
        """Log epoch-level metrics to a CSV file.

        Args:
            phase: Phase name (e.g. ``"train"``, ``"val"``).
            metrics: Metric name to value mapping.
            step: Global step (unused in CSV logging).
            epoch: Current epoch number.
            stage: Stage name (optional).
        """
        values = {k: v for k, v in metrics.items() if v is not None}
        path = os.path.join(self._log_dir, f"metrics_{self._series(phase, stage)}.csv")
        self._write_row(path, [("epoch", epoch)], values)

    def log_early_stopping(
        self,
        *,
        phase: str,
        best_score: float | None,
        num_bad_epochs: int,
        best_metrics: dict[str, float] | None,
        step: int,
        epoch: int,
        stage: str | None = None,
    ) -> None:
        """Log early stopping trajectory to a CSV file.

        Args:
            phase: Phase name.
            best_score: Best monitored score.
            num_bad_epochs: Consecutive epochs without improvement.
            best_metrics: Best metric values (optional).
            step: Epoch-based step (unused in CSV logging).
            epoch: Current epoch number.
            stage: Stage name (optional).
        """
        values: dict[str, Any] = {
            "best_score": best_score if best_score is not None else "",
            "num_bad_epochs": num_bad_epochs,
        }
        if best_metrics:
            values.update({f"best_{k}": v for k, v in best_metrics.items()})
        filename = f"early_stopping_{stage}.csv" if stage else "early_stopping.csv"
        path = os.path.join(self._log_dir, filename)
        self._write_row(path, [("epoch", epoch)], values)

    def log_batch(
        self,
        *,
        phase: str,
        global_step: int,
        epoch: int,
        batch_idx: int,
        loss: float,
        stage: str | None = None,
    ) -> None:
        """Log per-batch loss to a CSV file.

        Only writes when ``log_batch_metrics`` was enabled at init.

        Args:
            phase: Phase name.
            global_step: Global step number.
            epoch: Current epoch number.
            batch_idx: Batch index within the epoch.
            loss: Loss value for this batch.
            stage: Stage name (optional).
        """
        if not self._log_batch:
            return
        path = os.path.join(
            self._log_dir, f"batch_metrics_{self._series(phase, stage)}.csv"
        )
        self._write_row(
            path,
            [
                ("global_step", global_step),
                ("epoch", epoch),
                ("batch_idx", batch_idx),
                ("loss", loss),
            ],
            {},
        )

    def log_final(self, *, metrics: dict[str, float], step: int) -> None:
        """Log final summary metrics to a CSV file.

        Args:
            metrics: Final metric values.
            step: Global step number.
        """
        if not metrics:
            return
        path = os.path.join(self._log_dir, "metrics_final.csv")
        self._write_row(path, [("step", step)], dict(metrics))

    def log_timing(
        self,
        *,
        step: int,
        epoch: int,
        timings: dict[str, float],
        stage: str | None = None,
    ) -> None:
        """Log per-epoch timing breakdown (train/val/total) for a stage."""
        filename = f"timing_{stage}.csv" if stage else "timing.csv"
        path = os.path.join(self._log_dir, filename)
        self._write_row(path, [("epoch", epoch)], dict(timings))

    def finish(self) -> None:
        """Close all open CSV file handles."""
        for f in self._csv_files.values():
            with suppress(Exception):
                f.close()
        self._csv_files.clear()
        self._csv_headers.clear()


@register_metric_logger("swanlab")
class SwanLabMetricLogger(MetricLogger):
    """SwanLab metric logging backend.

    ``swanlab`` is lazily imported inside each method to keep it an
    optional dependency.
    """

    def __init__(self) -> None:
        """Initialize the SwanLab logger with uninitialized state."""
        self._initialized = False

    def init_run(
        self,
        *,
        log_dir: str,
        experiment_name: str,
        group: str,
        tags: list[str],
        config: dict[str, Any],
    ) -> None:
        """Initialize the SwanLab run.

        Args:
            log_dir: Log directory (passed through to swanlab).
            experiment_name: Name of this experiment.
            group: Experiment group.
            tags: Tags for the run.
            config: Experiment configuration dict.
        """
        import swanlab
        from swanlab.plugin.notification import LarkCallback

        callbacks = []
        webhook = os.getenv("LARK_WEBHOOK_URL")
        secret = os.getenv("LARK_SECRET")
        if webhook:
            callbacks.append(LarkCallback(webhook_url=webhook, secret=secret))

        # reinit finalizes any still-active run (e.g. a prior trial that raised
        # before finishing) before starting this one, instead of erroring out.
        swanlab.init(
            workspace=os.getenv("KT_SWANLAB_WORKSPACE") or None,
            project=os.getenv("KT_SWANLAB_PROJECT") or "UniKT",
            name=f"Run_{experiment_name}",
            config=config,
            callbacks=callbacks,
            group=group,
            tags=tags,
            settings=swanlab.Settings(),
            reinit=True,
        )
        self._initialized = True

    @staticmethod
    def _prefix(phase: str, stage: str | None) -> str:
        """Build a SwanLab metric prefix from phase and optional stage."""
        return (
            f"{stage.upper()}/{phase.capitalize()}/"
            if stage
            else f"{phase.capitalize()}/"
        )

    def log_metrics(
        self,
        *,
        phase: str,
        metrics: dict[str, float],
        step: int,
        epoch: int,
        stage: str | None = None,
    ) -> None:
        """Log epoch-level metrics to SwanLab.

        Args:
            phase: Phase name.
            metrics: Metric name to value mapping.
            step: Global step number.
            epoch: Current epoch number (unused in SwanLab).
            stage: Stage name (optional).
        """
        if not self._initialized:
            return
        import swanlab

        prefix = self._prefix(phase, stage)
        payload = {
            f"{prefix}{name.upper()}-epoch": v
            for name, v in metrics.items()
            if v is not None
        }
        if payload:
            swanlab.log(payload, step=step)

    def log_early_stopping(
        self,
        *,
        phase: str,
        best_score: float | None,
        num_bad_epochs: int,
        best_metrics: dict[str, float] | None,
        step: int,
        epoch: int,
        stage: str | None = None,
    ) -> None:
        """Log early stopping trajectory to SwanLab.

        Args:
            phase: Phase name.
            best_score: Best monitored score.
            num_bad_epochs: Consecutive epochs without improvement.
            best_metrics: Best metric values (optional).
            step: Epoch-based step including the stage offset.
            epoch: Current epoch number (unused in SwanLab).
            stage: Stage name (optional).
        """
        if not self._initialized:
            return
        import swanlab

        sp = f"{stage.upper()}/" if stage else ""
        data = {
            f"{sp}ES/Best": best_score,
            f"{sp}ES/Num_Bad_Epochs": num_bad_epochs,
        }
        if best_metrics:
            data.update(
                {f"{sp}ES/Best_{k.upper()}": v for k, v in best_metrics.items()}
            )
        swanlab.log(data, step=step)

    def log_batch(self, **kwargs: Any) -> None:
        """No-op: SwanLab does not log per-batch metrics to avoid noise."""

    def log_final(self, *, metrics: dict[str, float], step: int) -> None:
        """Log final summary metrics to SwanLab.

        Args:
            metrics: Final metric values.
            step: Global step number.
        """
        if not self._initialized or not metrics:
            return
        import swanlab

        swanlab.log(metrics, step=step)

    def log_timing(
        self,
        *,
        step: int,
        epoch: int,
        timings: dict[str, float],
        stage: str | None = None,
    ) -> None:
        """Log per-epoch timing breakdown to SwanLab for a stage."""
        if not self._initialized:
            return
        import swanlab

        sp = f"{stage.upper()}/" if stage else ""
        data = {
            f"{sp}Time/{k.replace('_time', '').title()}": v
            for k, v in timings.items()
            if v is not None
        }
        if data:
            swanlab.log(data, step=step)

    def finish(self) -> None:
        """Finish the SwanLab run and clean up."""
        if not self._initialized:
            return
        import swanlab

        swanlab.finish()
        self._initialized = False


@register_metric_logger("wandb")
class WandbMetricLogger(MetricLogger):
    """Weights & Biases metric logging backend.

    ``wandb`` is lazily imported inside each method to keep it an
    optional dependency at import time.

    Each epoch can emit several payloads. Each W&B commit gets its own
    sequential step.
    """

    def __init__(self) -> None:
        """Initialize the W&B logger with uninitialized state."""
        self._initialized = False
        self._step = 0

    def init_run(
        self,
        *,
        log_dir: str,
        experiment_name: str,
        group: str,
        tags: list[str],
        config: dict[str, Any],
    ) -> None:
        """Initialize the W&B run.

        Authentication is handled by the wandb SDK itself (``WANDB_API_KEY``
        env var or previously configured credentials), so unlike SwanLab no
        per-run relogin is needed.

        Args:
            log_dir: Log directory (wandb local files land here).
            experiment_name: Name of this run.
            group: Experiment group (model class name).
            tags: Tags for the run.
            config: Experiment configuration dict.
        """
        import wandb

        wandb.init(
            project=os.getenv("KT_WANDB_PROJECT") or "UniKT",
            entity=os.getenv("KT_WANDB_ENTITY") or None,
            name=experiment_name,
            dir=log_dir,
            config=config,
            group=group,
            tags=tags,
            reinit="finish_previous",
        )
        self._initialized = True

    def _commit(self, payload: dict[str, Any]) -> None:
        """Log a payload on the next self-managed monotonic step."""
        import wandb

        wandb.log(payload, step=self._step)
        self._step += 1

    @staticmethod
    def _prefix(phase: str, stage: str | None) -> str:
        """Build a W&B metric prefix from phase and optional stage."""
        return f"{stage}/{phase}/" if stage else f"{phase}/"

    def log_metrics(
        self,
        *,
        phase: str,
        metrics: dict[str, float],
        step: int,
        epoch: int,
        stage: str | None = None,
    ) -> None:
        """Log epoch-level metrics to W&B.

        Metric names are grouped as ``{stage/}{phase}/{name}`` (e.g.
        ``train/acc``, ``km/val/auc``) so wandb auto-groups panels by slash.

        Args:
            phase: Phase name (e.g. ``"train"``, ``"val"``).
            metrics: Metric name to value mapping.
            step: Ignored — see class docstring.
            epoch: Current epoch number (unused in W&B).
            stage: Stage name (optional).
        """
        if not self._initialized:
            return
        prefix = self._prefix(phase, stage)
        payload = {f"{prefix}{name}": v for name, v in metrics.items() if v is not None}
        if payload:
            self._commit(payload)

    def log_early_stopping(
        self,
        *,
        phase: str,
        best_score: float | None,
        num_bad_epochs: int,
        best_metrics: dict[str, float] | None,
        step: int,
        epoch: int,
        stage: str | None = None,
    ) -> None:
        """Log early stopping trajectory to W&B.

        Args:
            phase: Phase name.
            best_score: Best monitored score.
            num_bad_epochs: Consecutive epochs without improvement.
            best_metrics: Best metric values (optional).
            step: Ignored — see class docstring.
            epoch: Current epoch number (unused in W&B).
            stage: Stage name (optional).
        """
        if not self._initialized:
            return
        sp = f"{stage}/" if stage else ""
        data = {
            f"{sp}early_stopping/best_score": best_score,
            f"{sp}early_stopping/num_bad_epochs": num_bad_epochs,
        }
        if best_metrics:
            data.update(
                {f"{sp}early_stopping/best_{k}": v for k, v in best_metrics.items()}
            )
        self._commit(data)

    def log_batch(self, **kwargs: Any) -> None:
        """No-op: W&B does not log per-batch metrics to avoid noise."""

    def log_final(self, *, metrics: dict[str, float], step: int) -> None:
        """Log final summary metrics to W&B.

        Args:
            metrics: Final metric values (keys already carry a ``Final/``
                prefix from the caller).
            step: Ignored — see class docstring.
        """
        if not self._initialized or not metrics:
            return
        self._commit(metrics)

    def log_timing(
        self,
        *,
        step: int,
        epoch: int,
        timings: dict[str, float],
        stage: str | None = None,
    ) -> None:
        """Log per-epoch timing breakdown to W&B for a stage."""
        if not self._initialized:
            return
        sp = f"{stage}/" if stage else ""
        data = {
            f"{sp}time/{k.replace('_time', '')}": v
            for k, v in timings.items()
            if v is not None
        }
        if data:
            self._commit(data)

    def finish(self) -> None:
        """Finish the W&B run and clean up."""
        if not self._initialized:
            return
        import wandb

        wandb.finish()
        self._initialized = False


def _file_md5(path: str) -> str:
    """Streaming md5 of a file, for datasets whose ETL recorded no digest."""
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _flatten_config(config: dict[str, Any], prefix: str = "") -> dict[str, str]:
    """Flatten a RunConfig dict into dotted ``key -> str`` MLflow params.

    MLflow params are flat strings, so nested nodes (``data.fold``,
    ``model.learning_rate``) are joined with dots. ``None`` is skipped: it
    carries no information and MLflow has no null param.

    Args:
        config: Nested config dict (from ``config_to_dict``).
        prefix: Key prefix for the current recursion level.

    Returns:
        Flat mapping of dotted key to string value.
    """
    flat: dict[str, str] = {}
    for key, value in config.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten_config(value, f"{name}."))
        elif value is not None:
            flat[name] = str(value)
    return flat


class _MlflowRunInitError(RuntimeError):
    """MLflow could not establish a tracking run."""


@register_metric_logger("mlflow")
class MlflowMetricLogger(MetricLogger):
    """MLflow tracking backend; also serves DagsHub's hosted MLflow server.

    Reads the standard MLflow environment variables, so the same class targets
    DagsHub and any self-hosted server. The ``dagshub`` SDK is not used because
    ``dagshub.init()`` also rewrites ``.dvc/config`` and the git remote.

    Tracking calls pass explicit run IDs because ``log_*`` runs on the
    background worker. External model creation also receives the source run
    and experiment IDs explicitly.
    """

    def __init__(self) -> None:
        """Initialize the MLflow logger with uninitialized state.

        Validate ``MLFLOW_TRACKING_URI`` before setting up the backend.
        """
        self._tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
        if not self._tracking_uri:
            raise RuntimeError(
                "MLFLOW_TRACKING_URI is not set. Point it at the MLflow server "
                "(for DagsHub: https://dagshub.com/<owner>/<repo>.mlflow) and set "
                "MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD."
            )
        self._client: Any = None
        self._run_id: str | None = None
        self._initialized = False
        self._run_name: str | None = None
        self._experiment_id: str | None = None
        self._provenance: dict[str, str] = {}
        self._code_hash: str | None = None
        self._status = "FINISHED"

    def init_run(
        self,
        *,
        log_dir: str,
        experiment_name: str,
        group: str,
        tags: list[str],
        config: dict[str, Any],
    ) -> None:
        """Create the MLflow run and log its hyperparameters.

        Args:
            log_dir: Run output directory (unused by MLflow).
            experiment_name: MLflow run name (the run-directory basename).
            group: Model class name, used when the config carries no model name.
            tags: Extra run tags (hardware, fold, ...).
            config: RunConfig dict, flattened into MLflow params.
        """
        import mlflow
        from mlflow.entities import Param

        tracking_uri = self._tracking_uri
        assert tracking_uri is not None, "validated in __init__"
        experiment = self._experiment_name(config, group)

        # Code provenance: MLflow only auto-tags git state on the fluent
        # start_run() path; the client API used here (thread-safe, required by
        # the async proxy) leaves those system tags empty, so write them here.
        root = provenance.repo_root()
        model_name = (config.get("experiment") or {}).get("model_name") or group
        self._provenance = provenance.git_provenance(root)
        self._code_hash = provenance.model_code_hash(str(model_name), root)

        run_tags = self._run_tags(config, tags)
        run_tags.update(self._provenance)
        run_tags["mlflow.source.type"] = "LOCAL"
        entrypoint = os.path.basename(sys.argv[0]) if sys.argv else ""
        if entrypoint.endswith(".py"):
            run_tags["mlflow.source.name"] = entrypoint
        if self._code_hash:
            run_tags["unikt.code_hash"] = self._code_hash

        try:
            client: Any = mlflow.MlflowClient(tracking_uri=tracking_uri)
            experiment_id = self._ensure_experiment(client, experiment)
            run = client.create_run(
                experiment_id,
                run_name=experiment_name,
                tags=run_tags,
            )
        except Exception as error:
            # An SDK traceback can include credentials from the request.
            raise _MlflowRunInitError(
                f"Failed to create an MLflow run ({type(error).__name__}). "
                "Check MLFLOW_TRACKING_URI, credentials and write permissions."
            ) from None

        # Mark the run as live before writing params: a rejected params request
        # must not leave a created-but-untracked run stuck in RUNNING while every
        # later metric, artifact and finish() call is skipped.
        self._client = client
        self._run_id = run.info.run_id
        self._initialized = True
        self._run_name = experiment_name
        self._experiment_id = experiment_id

        params = [Param(k, v) for k, v in _flatten_config(config).items()]
        if params:
            try:
                client.log_batch(run_id=self._run_id, params=params, synchronous=True)
            except Exception as e:
                logger.warning(
                    "MLflow param logging failed (run kept): "
                    f"{redact_credentials(str(e))}"
                )

        logger.info(
            f"MLflow tracking run: {redact_uri(tracking_uri)}/#/experiments/"
            f"{experiment_id}/runs/{self._run_id}"
        )

    def log_dataset_inputs(self, *, datasets: Sequence[DatasetRef]) -> None:
        """Record consumed datasets on the run (MLflow dataset lineage).

        The Parquet footer supplies the schema and row count. Reuse the ETL's
        digest when available, with a streaming file hash as a fallback.
        """
        if not datasets or not self._initialized:
            return
        import polars as pl
        from mlflow.data import from_polars, sources  # type: ignore[attr-defined]
        from mlflow.data.meta_dataset import MetaDataset
        from mlflow.entities import Dataset, DatasetInput
        from pyarrow.parquet import read_metadata

        inputs: list[DatasetInput] = []
        for ref in datasets:
            try:
                metadata = read_metadata(ref.path)
                frame = pl.DataFrame(
                    schema=pl.Schema(metadata.schema.to_arrow_schema())
                )
                source = sources.LocalArtifactDatasetSource(ref.path)  # type: ignore[attr-defined]
                digest = ref.digest or _file_md5(ref.path)
                schema = from_polars(frame, source=source, digest=digest).schema
                # MLflow documents direct MetaDataset construction without a profile.
                dataset = MetaDataset(  # type: ignore[abstract]
                    source=source, name=ref.name, digest=digest, schema=schema
                )
                num_rows = metadata.num_rows
                profile = {"num_rows": num_rows, "num_elements": num_rows * frame.width}
                entity = Dataset(**dataset.to_dict(), profile=json.dumps(profile))
                inputs.append(DatasetInput(entity))
            except Exception as e:
                logger.warning(
                    f"MLflow dataset lineage skipped for {ref.path}: "
                    f"{redact_credentials(str(e))}"
                )
        if not inputs:
            return
        try:
            self._client.log_inputs(self._run_id, inputs)
        except Exception as e:
            logger.warning(f"MLflow log_inputs failed: {redact_credentials(str(e))}")

    def log_model_checkpoints(self, *, checkpoints: Sequence[ModelCheckpoint]) -> None:
        """Log external models for the run's best checkpoints."""
        if not self._initialized:
            return
        from mlflow.entities import LoggedModelOutput
        from mlflow.models.model import MLMODEL_FILE_NAME
        from mlflow.models.utils import get_external_mlflow_model_spec
        from mlflow.utils.mlflow_tags import MLFLOW_MODEL_IS_EXTERNAL

        outputs = []
        for checkpoint in checkpoints:
            name = self._run_name
            checkpoint_name = os.path.basename(checkpoint.path)
            tags = {
                **self._provenance,
                MLFLOW_MODEL_IS_EXTERNAL: "true",
                "unikt.checkpoint": checkpoint_name,
                "unikt.checkpoint_path": checkpoint_name,
                "unikt.load": "state_dict + run_config.yaml",
            }
            if checkpoint.stage:
                name = f"{name}_{checkpoint.stage}"
                tags["unikt.stage"] = checkpoint.stage
            if self._code_hash:
                tags["unikt.code_hash"] = self._code_hash
            try:
                model = self._client.create_logged_model(
                    experiment_id=self._experiment_id,
                    name=name,
                    source_run_id=self._run_id,
                    model_type="pytorch",
                    tags=tags,
                )
                with TemporaryDirectory() as directory:
                    spec = get_external_mlflow_model_spec(model)
                    spec.save(str(Path(directory) / MLMODEL_FILE_NAME))
                    self._client.log_model_artifacts(model.model_id, directory)
                self._client.finalize_logged_model(model.model_id, status="READY")
                outputs.append(LoggedModelOutput(model.model_id, checkpoint.step))
                prefix = self._prefix("val", checkpoint.stage)
                self._log_metrics(
                    {
                        f"checkpoint/{prefix}{key}": value
                        for key, value in checkpoint.metrics.items()
                    },
                    checkpoint.step,
                    model_id=model.model_id,
                )
            except Exception as e:
                logger.warning(
                    f"MLflow model logging failed for {checkpoint.path}: "
                    f"{redact_credentials(str(e))}"
                )
        if outputs:
            self._client.log_outputs(self._run_id, outputs)

    @staticmethod
    def _ensure_experiment(client: Any, name: str) -> str:
        """Return the experiment id, creating the experiment if absent.

        Parallel runs (``run_kfold.sh`` launches every fold at once, Optuna uses
        threads) all see "absent" and race on ``create_experiment``; the loser
        gets ``RESOURCE_ALREADY_EXISTS``. Re-query by name so the race resolves
        to the winner's experiment instead of dropping that run's tracking.
        """
        existing = client.get_experiment_by_name(name)
        if existing is not None:
            return str(existing.experiment_id)
        try:
            return str(client.create_experiment(name))
        except Exception:
            existing = client.get_experiment_by_name(name)
            if existing is None:
                raise
            logger.debug(f"Experiment {name!r} created concurrently; reusing it")
            return str(existing.experiment_id)

    @staticmethod
    def _experiment_name(config: dict[str, Any], group: str) -> str:
        """Group runs as ``<dataset>/<model>`` (MLflow UI nests on ``/``)."""
        data = config.get("data") or {}
        experiment = config.get("experiment") or {}
        model = experiment.get("model_name") or group
        dataset = data.get("dataset")
        return f"{dataset}/{model}" if dataset else str(model)

    @staticmethod
    def _run_tags(config: dict[str, Any], tags: list[str]) -> dict[str, str]:
        """Build run tags: model/dataset/fold plus caller tags."""
        data = config.get("data") or {}
        experiment = config.get("experiment") or {}
        run_tags: dict[str, str] = {"unikt.tags": ",".join(tags)}
        for key, value in (
            ("unikt.model", experiment.get("model_name")),
            ("unikt.dataset", data.get("dataset")),
            ("unikt.fold", data.get("fold")),
        ):
            if value is not None:
                run_tags[key] = str(value)
        return run_tags

    @staticmethod
    def _prefix(phase: str, stage: str | None) -> str:
        """Build an MLflow metric prefix from phase and optional stage."""
        return f"{stage}/{phase}/" if stage else f"{phase}/"

    def _log_metrics(
        self, payload: dict[str, float], step: int, *, model_id: str | None = None
    ) -> None:
        """Log a ``{key: value}`` payload at ``step`` in one batched request."""
        if not self._initialized or not payload:
            return
        from mlflow.entities import Metric

        timestamp = int(time.time() * 1000)
        metrics = [
            Metric(name, float(value), timestamp, max(int(step), 0), model_id=model_id)
            for name, value in payload.items()
            if value is not None
        ]
        if metrics:
            # synchronous: the async proxy already owns the background thread;
            # letting the SDK queue too would let finish() outrun the last batch.
            self._client.log_batch(
                run_id=self._run_id, metrics=metrics, synchronous=True
            )

    def log_metrics(
        self,
        *,
        phase: str,
        metrics: dict[str, float],
        step: int,
        epoch: int,
        stage: str | None = None,
    ) -> None:
        """Log epoch-level metrics to MLflow.

        Metric names are ``{stage/}{phase}/{name}`` (e.g. ``val/auc``,
        ``km/val/auc``) so the MLflow UI auto-groups panels by slash.

        Args:
            phase: Phase name (e.g. ``"train"``, ``"val"``).
            metrics: Metric name to value mapping.
            step: Monotonic step for these keys (epoch-based).
            epoch: Current epoch number (unused by MLflow).
            stage: Stage name (optional).
        """
        prefix = self._prefix(phase, stage)
        self._log_metrics({f"{prefix}{name}": v for name, v in metrics.items()}, step)

    def log_early_stopping(
        self,
        *,
        phase: str,
        best_score: float | None,
        num_bad_epochs: int,
        best_metrics: dict[str, float] | None,
        step: int,
        epoch: int,
        stage: str | None = None,
    ) -> None:
        """Log the early-stopping trajectory to MLflow.

        Args:
            phase: Phase name.
            best_score: Best monitored score so far.
            num_bad_epochs: Consecutive epochs without improvement.
            best_metrics: Best metric values (optional).
            step: Epoch-based step including the stage offset.
            epoch: Current epoch number (unused by MLflow).
            stage: Stage name (optional).
        """
        sp = f"{stage}/" if stage else ""
        payload: dict[str, float | None] = {
            f"{sp}early_stopping/best_score": best_score,
            f"{sp}early_stopping/num_bad_epochs": float(num_bad_epochs),
        }
        if best_metrics:
            payload.update(
                {f"{sp}early_stopping/best_{k}": v for k, v in best_metrics.items()}
            )
        self._log_metrics({k: v for k, v in payload.items() if v is not None}, step)

    def log_batch(self, **kwargs: Any) -> None:
        """No-op: per-batch logging would mean one HTTP request per batch."""

    def log_final(self, *, metrics: dict[str, float], step: int) -> None:
        """Log final summary metrics to MLflow (keys carry a ``Final/`` prefix)."""
        self._log_metrics(dict(metrics), step)

    def log_timing(
        self,
        *,
        step: int,
        epoch: int,
        timings: dict[str, float],
        stage: str | None = None,
    ) -> None:
        """Log per-epoch timing breakdown to MLflow for a stage."""
        sp = f"{stage}/" if stage else ""
        self._log_metrics(
            {
                f"{sp}time/{k.replace('_time', '')}": v
                for k, v in timings.items()
                if v is not None
            },
            step,
        )

    def log_artifacts(self, *, paths: list[str]) -> None:
        """Upload run-directory files to the MLflow artifact store.

        Failures are logged as warnings: a rejected artifact must not fail a
        finished training run — the local CSVs stay on disk either way.
        """
        if not self._initialized:
            return
        for path in paths:
            try:
                self._client.log_artifact(self._run_id, path)
            except Exception as e:
                logger.warning(
                    f"MLflow artifact upload failed for {path}: "
                    f"{redact_credentials(str(e))}"
                )

    def log_run_status(self, *, status: str) -> None:
        """Record the run's terminal status.

        Args:
            status: ``FINISHED``, ``FAILED`` or ``KILLED``.
        """
        self._status = status

    def finish(self) -> None:
        """Terminate the MLflow run with the status reported to log_run_status."""
        if not self._initialized:
            return
        try:
            self._client.set_terminated(self._run_id, status=self._status)
        except Exception as e:
            logger.warning(
                f"MLflow set_terminated failed: {redact_credentials(str(e))}"
            )
        self._initialized = False
        self._client = None
        self._run_id = None


class MetricLoggerComposite(MetricLogger):
    """Composite wrapper that fans out to multiple metric logger backends.

    Backend failures are isolated unless they require aborting the run.
    """

    def __init__(self, loggers: list[MetricLogger]):
        """Initialize the composite logger.

        Args:
            loggers: List of MetricLogger instances to fan out to.
        """
        self._loggers = loggers

    def _fanout(self, method: str, **kwargs: Any) -> None:
        """Forward calls and propagate missing dependencies or MLflow setup errors."""
        for lg in self._loggers:
            try:
                getattr(lg, method)(**kwargs)
            except (ImportError, _MlflowRunInitError):
                raise
            except Exception as e:
                logger.warning(
                    f"{type(lg).__name__}.{method} failed: {redact_credentials(str(e))}"
                )

    def init_run(self, **kwargs: Any) -> None:
        """Initialize all backends."""
        self._fanout("init_run", **kwargs)

    def log_metrics(self, **kwargs: Any) -> None:
        """Log metrics to all backends."""
        self._fanout("log_metrics", **kwargs)

    def log_early_stopping(self, **kwargs: Any) -> None:
        """Log early stopping to all backends."""
        self._fanout("log_early_stopping", **kwargs)

    def log_batch(self, **kwargs: Any) -> None:
        """Log batch metrics to all backends."""
        self._fanout("log_batch", **kwargs)

    def log_final(self, **kwargs: Any) -> None:
        """Log final metrics to all backends."""
        self._fanout("log_final", **kwargs)

    def log_timing(self, **kwargs: Any) -> None:
        """Log per-epoch timing breakdown to all backends."""
        self._fanout("log_timing", **kwargs)

    def log_dataset_inputs(self, **kwargs: Any) -> None:
        """Record dataset lineage on all backends that support it."""
        self._fanout("log_dataset_inputs", **kwargs)

    def log_artifacts(self, **kwargs: Any) -> None:
        """Upload run-directory artifacts to all backends that store them."""
        self._fanout("log_artifacts", **kwargs)

    def flush(self) -> None:
        """Drain queued writes on all backends."""
        self._fanout("flush")

    def log_run_status(self, **kwargs: Any) -> None:
        """Report the run status to all backends."""
        self._fanout("log_run_status", **kwargs)

    def log_model_checkpoints(self, **kwargs: Any) -> None:
        """Record checkpoints on backends with model tracking."""
        self._fanout("log_model_checkpoints", **kwargs)

    def finish(self) -> None:
        """Finish logging on all backends."""
        self._fanout("finish")


class AsyncMetricLoggerProxy(MetricLogger):
    """Offload metric logging to a single background thread.

    Wraps any backend and forwards every ``log_*`` call via a one-worker
    ``ThreadPoolExecutor`` so network/disk I/O (SwanLab uploads, per-row CSV
    flushes) never blocks the training thread. Mirrors the lifecycle of
    ``CheckpointManager``: submit-to-queue, ``flush`` drains tracked futures,
    idempotent ``close`` registered with ``atexit``.

    Not registered — wired directly by ``build_default_metric_loggers``, like
    ``MetricLoggerComposite``.
    """

    def __init__(self, inner: MetricLogger):
        """Initialize the proxy around ``inner``.

        Args:
            inner: The wrapped backend. Touched only by the background worker
                (plus the main thread during sync ``init_run`` and the
                post-close fallback), so no locking is needed.
        """
        self._inner = inner
        self._executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="metric-log"
        )
        self._futures: list[Future] = []
        self._closed = False
        self._creator_pid = os.getpid()
        atexit.register(self.close)

    def init_run(self, **kwargs: Any) -> None:
        """Initialize the backend synchronously so the composite handles startup errors."""
        self._inner.init_run(**kwargs)

    def _check_completed(self) -> None:
        """Drop finished futures, surfacing their exceptions as warnings.

        Bounds memory — without this, ``log_batch``-per-batch would retain
        every future until ``finish`` — and restores near-inline error
        visibility (within one submit) instead of deferring to ``flush``.
        """
        if not self._futures:
            return
        pending: list[Future] = []
        for fut in self._futures:
            if fut.done():
                try:
                    fut.result()
                except Exception as e:
                    logger.warning(
                        f"Async metric logging failed: {redact_credentials(str(e))}"
                    )
            else:
                pending.append(fut)
        self._futures = pending

    def _submit(self, method: str, **kwargs: Any) -> None:
        """Forward a backend method to the worker, or run it sync after close."""
        self._check_completed()
        if self._closed:
            getattr(self._inner, method)(**kwargs)
            return
        self._futures.append(
            self._executor.submit(getattr(self._inner, method), **kwargs)
        )

    def log_metrics(self, **kwargs: Any) -> None:
        """Log epoch metrics asynchronously."""
        self._submit("log_metrics", **kwargs)

    def log_early_stopping(self, **kwargs: Any) -> None:
        """Log early stopping trajectory asynchronously."""
        self._submit("log_early_stopping", **kwargs)

    def log_batch(self, **kwargs: Any) -> None:
        """Log per-batch metrics asynchronously."""
        self._submit("log_batch", **kwargs)

    def log_final(self, **kwargs: Any) -> None:
        """Log final metrics asynchronously."""
        self._submit("log_final", **kwargs)

    def log_timing(self, **kwargs: Any) -> None:
        """Log per-epoch timing asynchronously."""
        self._submit("log_timing", **kwargs)

    def log_dataset_inputs(self, **kwargs: Any) -> None:
        """Record dataset lineage asynchronously."""
        self._submit("log_dataset_inputs", **kwargs)

    def log_artifacts(self, **kwargs: Any) -> None:
        """Upload run-directory artifacts asynchronously."""
        self._submit("log_artifacts", **kwargs)

    def log_run_status(self, **kwargs: Any) -> None:
        """Report the run status asynchronously."""
        self._submit("log_run_status", **kwargs)

    def log_model_checkpoints(self, **kwargs: Any) -> None:
        """Record saved checkpoints asynchronously."""
        self._submit("log_model_checkpoints", **kwargs)

    def flush(self) -> None:
        """Wait for all pending log calls to finish, logging any exceptions."""
        # Keep the pending writes available to finish() if this wait is interrupted.
        for fut in self._futures:
            try:
                fut.result()
            except Exception as e:
                logger.warning(
                    f"Async metric logging failed: {redact_credentials(str(e))}"
                )
        self._futures.clear()

    def finish(self) -> None:
        """Drain pending logs, then finish the backend on the main thread.

        ``swanlab.finish`` restores its SIGINT handler via ``signal.signal``
        (main-thread-only) and blocks on upload confirmation that is only
        interruptible via SIGINT — both require the main thread, so finish
        must run here, not on the worker.
        """
        self.flush()
        self._inner.finish()

    def close(self) -> None:
        """Drain the queue and shut down the executor (atexit-only).

        Idempotent and fork-safe: skipped in child processes (the worker
        thread does not survive ``fork``) and never raises.
        """
        if os.getpid() != self._creator_pid or self._closed:
            return
        self._closed = True
        try:
            self.flush()
        finally:
            with suppress(Exception):
                self._executor.shutdown(wait=True)


def get_metric_logger(name: str, **kwargs: Any) -> MetricLogger:
    """Instantiate a registered metric logger backend by name.

    Args:
        name: Backend registration name (e.g. ``"local"``, ``"swanlab"``).
        **kwargs: Arguments forwarded to the backend constructor.

    Returns:
        An instance of the requested MetricLogger subclass.
    """
    cls = METRIC_LOGGERS.get(name)
    return cls(**kwargs)


def _async_enabled() -> bool:
    """Read the ``METRIC_LOGGING_ASYNC`` env var (default enabled).

    Disabled by ``0``/``false``/``no``/``""`` (case-insensitive); any other
    value enables it. Treated as infrastructure (like ``LOG_LEVEL``), not an
    experiment parameter, so no CLI plumbing.
    """
    val = os.getenv("METRIC_LOGGING_ASYNC", "1").strip().lower()
    return val not in ("0", "false", "no", "")


def _select_tracking_backends() -> list[str]:
    """Read the ``KT_TRACKING_BACKEND`` env var (default ``swanlab``).

    Accepts a comma-separated list of registered cloud backends (e.g.
    ``swanlab,mlflow``) so runs can be recorded in several places at once.
    An unrecognized name raises ``ValueError`` instead of rerouting to a
    different backend. Duplicates are dropped, order is preserved. Treated as
    infrastructure (like ``LOG_LEVEL``), so no CLI plumbing.

    Returns:
        Ordered list of backend names to write to.
    """
    raw = os.getenv("KT_TRACKING_BACKEND", "swanlab").strip().lower() or "swanlab"
    # Derived from the registry, so a new backend only needs its decorator.
    valid = tuple(name for name in METRIC_LOGGERS if name != "local")
    backends: list[str] = []
    for name in (part.strip() for part in raw.split(",")):
        if not name:
            continue
        if name not in valid:
            raise ValueError(
                f"Unknown backend {name!r} in KT_TRACKING_BACKEND={raw!r}. "
                f"Valid: {', '.join(valid)} (comma-separated for multiple)."
            )
        if name not in backends:
            backends.append(name)
    if not backends:
        raise ValueError(
            f"KT_TRACKING_BACKEND={raw!r} selects no backend. "
            f"Valid: {', '.join(valid)} (comma-separated for multiple)."
        )
    return backends


def build_default_metric_loggers(
    *,
    log_dir: str,
    log_batch_metrics: bool,
    cloud_tracking: bool,
    async_io: bool | None = None,
) -> MetricLogger:
    """Build the default metric logger composite.

    Local CSV logging is always enabled. When ``cloud_tracking`` is ``True``,
    one remote backend per ``KT_TRACKING_BACKEND`` entry is added (``swanlab``
    | ``wandb`` | ``mlflow``, comma-separated for several at once; default
    ``swanlab``) — an unimportable backend raises ``RuntimeError`` here rather
    than degrading to a warning once training has started. Each backend is
    wrapped in :class:`AsyncMetricLoggerProxy` when async I/O is enabled
    (default), so a slow remote upload cannot serialize the local CSV write.

    Args:
        log_dir: Directory for local CSV logs.
        log_batch_metrics: Whether to log per-batch loss.
        cloud_tracking: If False, skip the remote backends entirely.
        async_io: Override async I/O. ``None`` reads ``METRIC_LOGGING_ASYNC``
            (default enabled).

    Returns:
        A MetricLoggerComposite instance.
    """
    if async_io is None:
        async_io = _async_enabled()

    loggers: list[MetricLogger] = [
        get_metric_logger("local", log_dir=log_dir, log_batch_metrics=log_batch_metrics)
    ]
    if cloud_tracking:
        backends = _select_tracking_backends()
        for backend in backends:
            try:
                importlib.import_module(backend)
            except ImportError as e:
                raise RuntimeError(
                    f"Cloud tracking backend '{backend}' is not importable: {e}. "
                    f"Install it in this environment, or disable cloud tracking "
                    f"with --general.cloud_tracking false."
                ) from e
        for backend in backends:
            loggers.append(get_metric_logger(backend))

    if async_io:
        logger.debug(
            "Async metric logging: ENABLED (METRIC_LOGGING_ASYNC=0 to disable)"
        )
        loggers = [AsyncMetricLoggerProxy(lg) for lg in loggers]
    return MetricLoggerComposite(loggers)


__all__ = [
    "AsyncMetricLoggerProxy",
    "DatasetRef",
    "LocalMetricLogger",
    "MetricLogger",
    "MetricLoggerComposite",
    "MlflowMetricLogger",
    "ModelCheckpoint",
    "SwanLabMetricLogger",
    "WandbMetricLogger",
    "build_default_metric_loggers",
    "get_metric_logger",
]
