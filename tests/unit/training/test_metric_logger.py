"""Tests for ``utils.training.metric_logger``: local CSV, composite, async, factory.

The ``inject_fake_cloud_logger`` fixture captures cloud tracking calls locally.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, cast

import pytest

import utils.training.artifacts as artifacts_module
import utils.training.metric_logger as metric_logger_module
import utils.training.provenance as provenance_module
from tests.unit.training.conftest import FakeCloudBackend
from utils.training.artifacts import collect_run_artifacts
from utils.training.metric_logger import (
    AsyncMetricLoggerProxy,
    DatasetRef,
    LocalMetricLogger,
    MetricLogger,
    MetricLoggerComposite,
    MlflowMetricLogger,
    ModelCheckpoint,
    SwanLabMetricLogger,
    WandbMetricLogger,
    _async_enabled,
    _select_tracking_backends,
    build_default_metric_loggers,
    get_metric_logger,
)
from utils.training.provenance import git_provenance, model_code_hash
from utils.training.redaction import redact_credentials, redact_uri


def _rows(path: Path) -> list[list[str]]:
    with open(path, newline="") as f:
        return list(csv.reader(f))


class _RecordingLogger:
    """Duck-typed backend recording (method, kwargs) for every call."""

    def __init__(
        self, fail: Iterable[str] = (), fail_exc: type[Exception] = RuntimeError
    ) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._fail = set(fail)
        self._fail_exc = fail_exc

    def _rec(self, method: str, kwargs: dict[str, Any]) -> None:
        self.calls.append((method, kwargs))
        if method in self._fail:
            raise self._fail_exc(f"{method} failed")

    def init_run(self, **kwargs: Any) -> None:
        self._rec("init_run", kwargs)

    def log_metrics(self, **kwargs: Any) -> None:
        self._rec("log_metrics", kwargs)

    def log_early_stopping(self, **kwargs: Any) -> None:
        self._rec("log_early_stopping", kwargs)

    def log_batch(self, **kwargs: Any) -> None:
        self._rec("log_batch", kwargs)

    def log_final(self, **kwargs: Any) -> None:
        self._rec("log_final", kwargs)

    def log_timing(self, **kwargs: Any) -> None:
        self._rec("log_timing", kwargs)

    def log_dataset_inputs(self, **kwargs: Any) -> None:
        self._rec("log_dataset_inputs", kwargs)

    def log_artifacts(self, **kwargs: Any) -> None:
        self._rec("log_artifacts", kwargs)

    def flush(self) -> None:
        self._rec("flush", {})

    def log_run_status(self, **kwargs: Any) -> None:
        self._rec("log_run_status", kwargs)

    def finish(self) -> None:
        self._rec("finish", {})


class _ThreadRecordingLogger:
    """Records the thread each method ran on."""

    def __init__(self) -> None:
        self.events: list[tuple[str, int]] = []

    def init_run(self, **kwargs: Any) -> None:
        self.events.append(("init_run", threading.get_ident()))

    def log_metrics(self, **kwargs: Any) -> None:
        self.events.append(("log_metrics", threading.get_ident()))

    def log_final(self, **kwargs: Any) -> None:
        self.events.append(("log_final", threading.get_ident()))

    def finish(self) -> None:
        self.events.append(("finish", threading.get_ident()))


def _unwrap(logger: object) -> object:
    return logger._inner if isinstance(logger, AsyncMetricLoggerProxy) else logger


def _backends(logger: object) -> list[Any]:
    return logger._loggers if isinstance(logger, MetricLoggerComposite) else [logger]


def _as_metric_logger(logger: object) -> MetricLogger:
    """The recording doubles duck-type the MetricLogger interface."""
    return cast(MetricLogger, logger)


# ---------------------------------------------------------------------------
# LocalMetricLogger
# ---------------------------------------------------------------------------


class TestLocalMetricLogger:
    def test_first_write_creates_sorted_header(self, tmp_path: Path) -> None:
        logger = LocalMetricLogger(log_dir=str(tmp_path))
        logger.log_metrics(
            phase="train",
            metrics={"rmse": 0.3, "acc": 0.9, "auc": 0.8},
            step=0,
            epoch=0,
        )
        logger.finish()

        rows = _rows(tmp_path / "metrics_train.csv")
        assert rows[0] == ["epoch", "acc", "auc", "rmse"]  # metric columns sorted
        assert rows[1] == ["0", "0.9", "0.8", "0.3"]

    def test_missing_keys_written_blank(self, tmp_path: Path) -> None:
        logger = LocalMetricLogger(log_dir=str(tmp_path))
        logger.log_metrics(
            phase="train", metrics={"acc": 0.9, "auc": 0.8}, step=0, epoch=0
        )
        logger.log_metrics(phase="train", metrics={"acc": 0.5}, step=1, epoch=1)
        logger.finish()

        rows = _rows(tmp_path / "metrics_train.csv")
        assert rows[2] == ["1", "0.5", ""]  # auc absent -> empty cell

    def test_new_columns_extend_header_in_place(self, tmp_path: Path) -> None:
        # A metric column appearing after the header was written must extend
        # the file: existing rows are back-filled with blanks under it.
        logger = LocalMetricLogger(log_dir=str(tmp_path))
        logger.log_metrics(phase="train", metrics={"acc": 0.9}, step=0, epoch=0)
        logger.log_metrics(
            phase="train", metrics={"acc": 0.5, "new_col": 1.0}, step=1, epoch=1
        )
        logger.finish()

        rows = _rows(tmp_path / "metrics_train.csv")
        assert rows[0] == ["epoch", "acc", "new_col"]
        assert rows[1] == ["0", "0.9", ""]  # earlier row back-filled blank
        assert rows[2] == ["1", "0.5", "1.0"]

    def test_none_metric_values_filtered_from_row(self, tmp_path: Path) -> None:
        logger = LocalMetricLogger(log_dir=str(tmp_path))
        logger.log_metrics(
            phase="val",
            metrics=cast("dict[str, float]", {"auc": None, "acc": 1.0}),
            step=0,
            epoch=0,
        )
        logger.finish()

        rows = _rows(tmp_path / "metrics_val.csv")
        assert rows[0] == ["epoch", "acc"]  # None metric never gains a column

    def test_stage_prefixed_filenames(self, tmp_path: Path) -> None:
        logger = LocalMetricLogger(log_dir=str(tmp_path))
        logger.log_metrics(
            phase="val", metrics={"auc": 0.7}, step=0, epoch=0, stage="km"
        )
        logger.log_metrics(phase="val", metrics={"auc": 0.7}, step=0, epoch=0)
        logger.log_early_stopping(
            phase="val",
            best_score=0.7,
            num_bad_epochs=0,
            best_metrics=None,
            step=0,
            epoch=0,
            stage="km",
        )
        logger.log_early_stopping(
            phase="val",
            best_score=0.7,
            num_bad_epochs=0,
            best_metrics=None,
            step=0,
            epoch=0,
        )
        logger.log_timing(step=0, epoch=0, timings={"train_time": 1.0}, stage="km")
        logger.log_timing(step=0, epoch=0, timings={"train_time": 1.0})
        logger.finish()

        assert (tmp_path / "metrics_km_val.csv").exists()
        assert (tmp_path / "metrics_val.csv").exists()
        assert (tmp_path / "early_stopping_km.csv").exists()
        assert (tmp_path / "early_stopping.csv").exists()
        assert (tmp_path / "timing_km.csv").exists()
        assert (tmp_path / "timing.csv").exists()

    def test_log_batch_gated_on_ctor_flag(self, tmp_path: Path) -> None:
        logger = LocalMetricLogger(log_dir=str(tmp_path), log_batch_metrics=False)
        logger.log_batch(phase="train", global_step=0, epoch=0, batch_idx=0, loss=0.5)
        logger.finish()
        assert not (tmp_path / "batch_metrics_train.csv").exists()

        enabled = LocalMetricLogger(log_dir=str(tmp_path), log_batch_metrics=True)
        enabled.log_batch(phase="train", global_step=3, epoch=1, batch_idx=2, loss=0.25)
        enabled.finish()
        rows = _rows(tmp_path / "batch_metrics_train.csv")
        assert rows[0] == ["global_step", "epoch", "batch_idx", "loss"]
        assert rows[1] == ["3", "1", "2", "0.25"]

    def test_log_final_leads_with_step_and_skips_empty(self, tmp_path: Path) -> None:
        logger = LocalMetricLogger(log_dir=str(tmp_path))
        logger.log_final(metrics={}, step=5)
        logger.log_final(metrics={"km_best": 0.8}, step=5)
        logger.finish()

        assert _rows(tmp_path / "metrics_final.csv")[0] == ["step", "km_best"]
        assert (
            len(_rows(tmp_path / "metrics_final.csv")) == 2
        )  # empty call wrote nothing

    def test_finish_idempotent(self, tmp_path: Path) -> None:
        logger = LocalMetricLogger(log_dir=str(tmp_path))
        logger.log_metrics(phase="train", metrics={"acc": 1.0}, step=0, epoch=0)
        logger.finish()
        logger.finish()  # second close of already-cleared handles is a no-op
        assert logger._csv_files == {}


# ---------------------------------------------------------------------------
# MetricLoggerComposite
# ---------------------------------------------------------------------------


class TestComposite:
    def test_fan_out_to_all_backends(self) -> None:
        first, second = _RecordingLogger(), _RecordingLogger()
        composite = MetricLoggerComposite(
            [_as_metric_logger(first), _as_metric_logger(second)]
        )

        composite.log_metrics(phase="train", metrics={"acc": 1.0}, step=0, epoch=0)
        composite.log_final(metrics={"x": 1.0}, step=1)
        composite.finish()

        for backend in (first, second):
            assert [c[0] for c in backend.calls] == [
                "log_metrics",
                "log_final",
                "finish",
            ]
            assert backend.calls[0][1] == {
                "phase": "train",
                "metrics": {"acc": 1.0},
                "step": 0,
                "epoch": 0,
            }

    def test_failing_backend_does_not_abort_others(self) -> None:
        failing, healthy = _RecordingLogger(fail={"log_metrics"}), _RecordingLogger()
        composite = MetricLoggerComposite(
            [_as_metric_logger(failing), _as_metric_logger(healthy)]
        )

        composite.log_metrics(phase="train", metrics={}, step=0, epoch=0)

        assert (
            "log_metrics",
            {"phase": "train", "metrics": {}, "step": 0, "epoch": 0},
        ) in healthy.calls

    def test_init_run_failure_isolated(self) -> None:
        failing, healthy = _RecordingLogger(fail={"init_run"}), _RecordingLogger()
        composite = MetricLoggerComposite(
            [_as_metric_logger(failing), _as_metric_logger(healthy)]
        )

        composite.init_run(
            log_dir="x", experiment_name="e", group="g", tags=[], config={}
        )

        assert any(method == "init_run" for method, _ in healthy.calls)

    def test_import_error_propagates_instead_of_isolating(self) -> None:
        # A missing dependency fails every future call from that backend;
        # isolating it would silently drop the backend's records behind a
        # single warning.
        failing = _RecordingLogger(fail={"log_metrics"}, fail_exc=ImportError)
        composite = MetricLoggerComposite(
            [_as_metric_logger(failing), _as_metric_logger(_RecordingLogger())]
        )

        with pytest.raises(ImportError):
            composite.log_metrics(phase="train", metrics={}, step=0, epoch=0)

    def test_log_artifacts_reaches_backends_with_an_artifact_store(self) -> None:
        first, second = _RecordingLogger(), _RecordingLogger()
        composite = MetricLoggerComposite(
            [_as_metric_logger(first), _as_metric_logger(second)]
        )

        composite.log_artifacts(paths=["a.csv"])

        for backend in (first, second):
            assert backend.calls == [("log_artifacts", {"paths": ["a.csv"]})]


# ---------------------------------------------------------------------------
# AsyncMetricLoggerProxy
# ---------------------------------------------------------------------------


class TestAsyncProxy:
    def test_init_run_runs_synchronously_on_main_thread(self) -> None:
        inner = _ThreadRecordingLogger()
        proxy = AsyncMetricLoggerProxy(_as_metric_logger(inner))

        proxy.init_run(experiment_name="e")

        assert inner.events[0][0] == "init_run"
        assert inner.events[0][1] == threading.get_ident()  # main thread

    def test_finish_flushes_pending_then_finishes_inner(self) -> None:
        inner = _ThreadRecordingLogger()
        proxy = AsyncMetricLoggerProxy(_as_metric_logger(inner))

        proxy.log_metrics(phase="train", metrics={"acc": 1.0}, step=0, epoch=0)
        proxy.finish()

        assert [e[0] for e in inner.events] == ["log_metrics", "finish"]

    def test_log_runs_on_worker_thread(self) -> None:
        inner = _ThreadRecordingLogger()
        proxy = AsyncMetricLoggerProxy(_as_metric_logger(inner))

        proxy.log_metrics(phase="train", metrics={}, step=0, epoch=0)
        proxy.flush()

        assert inner.events[0][1] != threading.get_ident()

    def test_submit_after_close_falls_back_to_sync(self) -> None:
        inner = _ThreadRecordingLogger()
        proxy = AsyncMetricLoggerProxy(_as_metric_logger(inner))
        proxy.close()

        proxy.log_metrics(phase="train", metrics={}, step=0, epoch=0)

        assert [e[0] for e in inner.events] == ["log_metrics"]  # ran inline
        assert proxy._futures == []

    def test_close_idempotent_and_does_not_finish_inner(self) -> None:
        inner = _ThreadRecordingLogger()
        proxy = AsyncMetricLoggerProxy(_as_metric_logger(inner))

        proxy.close()
        proxy.close()

        assert inner.events == []  # close drains only; finish stays with finish()

    def test_check_completed_prunes_finished_futures(self) -> None:
        inner = _ThreadRecordingLogger()
        proxy = AsyncMetricLoggerProxy(_as_metric_logger(inner))
        for i in range(3):
            proxy.log_final(metrics={"i": i}, step=i)

        time.sleep(0.2)  # let the worker drain the queue
        proxy.log_final(metrics={"i": 3}, step=3)

        assert len(proxy._futures) == 1  # only the last submit still tracked
        proxy.close()


# ---------------------------------------------------------------------------
# MlflowMetricLogger
# ---------------------------------------------------------------------------

_MLFLOW_CONFIG: dict[str, Any] = {
    "general": {"device": "cuda:0", "seed": 42},
    "experiment": {"model_name": "GIKT"},
    "data": {"dataset": "assistments09", "fold": 0, "max_seq_len": None},
}


def _mlflow_calls(backend: FakeCloudBackend, method: str) -> list[Any]:
    return [call[1] for call in backend.calls if call[0] == method]


def _logged_metrics(backend: FakeCloudBackend) -> dict[str, tuple[float, int]]:
    logged: dict[str, tuple[float, int]] = {}
    for payload in _mlflow_calls(backend, "log_batch"):
        for metric in payload["metrics"]:
            logged[metric.key] = (metric.value, metric.step)
    return logged


class TestMlflowMetricLogger:
    def _init(
        self,
        monkeypatch: pytest.MonkeyPatch,
        inject: Callable[[str], FakeCloudBackend],
    ) -> tuple[MlflowMetricLogger, FakeCloudBackend]:
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://dagshub.com/o/r.mlflow")
        backend = inject("mlflow")
        logger = MlflowMetricLogger()
        logger.init_run(
            log_dir="unused",
            experiment_name="GIKT_assistments09_fold0",
            group="GIKT",
            tags=["fold0", "cuda"],
            config=_MLFLOW_CONFIG,
        )
        return logger, backend

    def test_init_run_uses_standard_env_and_groups_by_dataset_model(
        self,
        monkeypatch: pytest.MonkeyPatch,
        inject_fake_cloud_logger: Callable[[str], FakeCloudBackend],
    ) -> None:
        _, backend = self._init(monkeypatch, inject_fake_cloud_logger)

        assert _mlflow_calls(backend, "MlflowClient") == [
            {"tracking_uri": "https://dagshub.com/o/r.mlflow"}
        ]
        assert not _mlflow_calls(backend, "set_tracking_uri")
        assert _mlflow_calls(backend, "create_experiment") == ["assistments09/GIKT"]
        run_kwargs = _mlflow_calls(backend, "create_run")[0]
        assert run_kwargs["experiment_id"] == "exp-1"
        assert run_kwargs["run_name"] == "GIKT_assistments09_fold0"
        assert run_kwargs["tags"]["unikt.dataset"] == "assistments09"
        assert run_kwargs["tags"]["unikt.fold"] == "0"
        assert run_kwargs["tags"]["unikt.tags"] == "fold0,cuda"
        assert run_kwargs["tags"]["mlflow.source.type"] == "LOCAL"

    def test_init_run_flattens_params_and_skips_none(
        self,
        monkeypatch: pytest.MonkeyPatch,
        inject_fake_cloud_logger: Callable[[str], FakeCloudBackend],
    ) -> None:
        _, backend = self._init(monkeypatch, inject_fake_cloud_logger)

        params = {
            p.key: p.value for p in _mlflow_calls(backend, "log_batch")[0]["params"]
        }
        assert params["general.device"] == "cuda:0"
        assert params["general.seed"] == "42"  # every param is a string
        assert params["data.fold"] == "0"
        assert "data.max_seq_len" not in params

    def test_construction_requires_tracking_uri(
        self,
        monkeypatch: pytest.MonkeyPatch,
        inject_fake_cloud_logger: Callable[[str], FakeCloudBackend],
    ) -> None:
        # Validated in __init__ so the factory fails the run at startup rather
        # than letting _fanout degrade it into a warning.
        monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
        inject_fake_cloud_logger("mlflow")

        with pytest.raises(RuntimeError, match="MLFLOW_TRACKING_URI is not set"):
            MlflowMetricLogger()

    def test_log_metrics_prefixes_by_stage_and_phase(
        self,
        monkeypatch: pytest.MonkeyPatch,
        inject_fake_cloud_logger: Callable[[str], FakeCloudBackend],
    ) -> None:
        logger, backend = self._init(monkeypatch, inject_fake_cloud_logger)

        metrics: dict[str, Any] = {"auc": 0.81, "loss": None}  # None is dropped
        logger.log_metrics(phase="val", metrics=metrics, step=3, epoch=3, stage="km")

        assert _logged_metrics(backend) == {"km/val/auc": (0.81, 3)}

    def test_log_early_stopping_and_timing_share_the_client(
        self,
        monkeypatch: pytest.MonkeyPatch,
        inject_fake_cloud_logger: Callable[[str], FakeCloudBackend],
    ) -> None:
        logger, backend = self._init(monkeypatch, inject_fake_cloud_logger)

        logger.log_early_stopping(
            phase="val",
            best_score=0.8,
            num_bad_epochs=2,
            best_metrics={"auc": 0.8},
            step=40,
            epoch=4,
        )
        logger.log_timing(step=40, epoch=4, timings={"train_time": 1.5})

        logged = _logged_metrics(backend)
        assert logged["early_stopping/best_score"] == (0.8, 40)
        assert logged["early_stopping/num_bad_epochs"] == (2.0, 40)
        assert logged["early_stopping/best_auc"] == (0.8, 40)
        assert logged["time/train"] == (1.5, 40)

    def test_log_batch_and_uninitialized_calls_are_noops(
        self,
        monkeypatch: pytest.MonkeyPatch,
        inject_fake_cloud_logger: Callable[[str], FakeCloudBackend],
    ) -> None:
        logger, backend = self._init(monkeypatch, inject_fake_cloud_logger)
        logger.log_batch(phase="train", global_step=1, epoch=0, batch_idx=0, loss=1.0)
        assert len(_mlflow_calls(backend, "log_batch")) == 1  # params only

        bare = MlflowMetricLogger()  # constructed but never init_run
        bare.log_metrics(phase="val", metrics={"auc": 1.0}, step=0, epoch=0)
        bare.log_artifacts(paths=["x.csv"])
        bare.finish()

    def test_log_artifacts_uploads_each_path(
        self,
        monkeypatch: pytest.MonkeyPatch,
        inject_fake_cloud_logger: Callable[[str], FakeCloudBackend],
        tmp_path: Path,
    ) -> None:
        logger, backend = self._init(monkeypatch, inject_fake_cloud_logger)
        (tmp_path / "metrics_val.csv").write_text("epoch,auc\n0,1\n")
        (tmp_path / "run_config.yaml").write_text("general: {}\n")

        logger.log_artifacts(
            paths=[str(tmp_path / "metrics_val.csv"), str(tmp_path / "run_config.yaml")]
        )

        uploaded = [
            payload["path"] for payload in _mlflow_calls(backend, "log_artifact")
        ]
        assert [Path(p).name for p in uploaded] == [
            "metrics_val.csv",
            "run_config.yaml",
        ]

    def test_experiment_create_race_reuses_the_winner(
        self,
        monkeypatch: pytest.MonkeyPatch,
        inject_fake_cloud_logger: Callable[[str], FakeCloudBackend],
    ) -> None:
        # Two parallel runs (run_kfold.sh, Optuna threads) both see "absent" and
        # race on create_experiment; the loser must reuse the winner's id
        # instead of dropping its own tracking.
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://dagshub.com/o/r.mlflow")
        backend = inject_fake_cloud_logger("mlflow")
        backend.create_experiment_conflicts = True

        logger = MlflowMetricLogger()
        logger.init_run(
            log_dir="unused",
            experiment_name="run0",
            group="GIKT",
            tags=[],
            config=_MLFLOW_CONFIG,
        )

        assert _mlflow_calls(backend, "create_run")[0]["experiment_id"] == "exp-race"
        logger.log_metrics(phase="val", metrics={"auc": 0.5}, step=0, epoch=0)
        assert _logged_metrics(backend) == {"val/auc": (0.5, 0)}

    def test_param_failure_keeps_the_run_tracked(
        self,
        monkeypatch: pytest.MonkeyPatch,
        inject_fake_cloud_logger: Callable[[str], FakeCloudBackend],
    ) -> None:
        # A rejected params request must not leave a created-but-untracked run
        # stuck in RUNNING while every later call is skipped.
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://dagshub.com/o/r.mlflow")
        backend = inject_fake_cloud_logger("mlflow")
        backend.fail_log_batch_once = True

        logger = MlflowMetricLogger()
        logger.init_run(
            log_dir="unused",
            experiment_name="run0",
            group="GIKT",
            tags=[],
            config=_MLFLOW_CONFIG,
        )

        logger.log_metrics(phase="val", metrics={"auc": 0.4}, step=0, epoch=0)
        assert _logged_metrics(backend) == {"val/auc": (0.4, 0)}

    def test_batches_are_written_synchronously(
        self,
        monkeypatch: pytest.MonkeyPatch,
        inject_fake_cloud_logger: Callable[[str], FakeCloudBackend],
    ) -> None:
        # The async proxy already owns the worker thread; letting the SDK queue
        # as well would let finish() outrun the last batch.
        logger, backend = self._init(monkeypatch, inject_fake_cloud_logger)
        logger.log_metrics(phase="val", metrics={"auc": 0.5}, step=1, epoch=1)

        assert [c["synchronous"] for c in _mlflow_calls(backend, "log_batch")] == [
            True,
            True,
        ]

    def test_finish_reports_the_run_outcome(
        self,
        monkeypatch: pytest.MonkeyPatch,
        inject_fake_cloud_logger: Callable[[str], FakeCloudBackend],
    ) -> None:
        logger, backend = self._init(monkeypatch, inject_fake_cloud_logger)

        logger.log_run_status(status="FAILED")
        logger.finish()

        assert _mlflow_calls(backend, "set_terminated") == [
            {"run_id": "run-1", "status": "FAILED"}
        ]

    def test_logged_uri_has_credentials_stripped(
        self,
        monkeypatch: pytest.MonkeyPatch,
        inject_fake_cloud_logger: Callable[[str], FakeCloudBackend],
    ) -> None:
        logged: list[str] = []
        monkeypatch.setattr(
            metric_logger_module.logger, "info", lambda msg: logged.append(str(msg))
        )
        monkeypatch.setenv(
            "MLFLOW_TRACKING_URI", "https://user:pw@mlflow.internal:5000?x=1"
        )
        inject_fake_cloud_logger("mlflow")

        MlflowMetricLogger().init_run(
            log_dir="unused",
            experiment_name="run0",
            group="GIKT",
            tags=[],
            config=_MLFLOW_CONFIG,
        )

        assert logged and "TOKEN" not in logged[0]
        assert "mlflow.internal:5000" in logged[0]

    def test_finish_terminates_run_once(
        self,
        monkeypatch: pytest.MonkeyPatch,
        inject_fake_cloud_logger: Callable[[str], FakeCloudBackend],
    ) -> None:
        logger, backend = self._init(monkeypatch, inject_fake_cloud_logger)

        logger.log_run_status(status="FINISHED")
        logger.finish()
        logger.finish()

        assert _mlflow_calls(backend, "set_terminated") == [
            {"run_id": "run-1", "status": "FINISHED"}
        ]
        assert logger._run_id is None


def _git(repo: Path, *args: str) -> None:
    import os
    import subprocess

    env = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.com",
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(repo),  # keep git away from the developer's global config
    }
    subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, env=env
    )


class TestGitProvenance:
    def _repo(self, tmp_path: Path) -> Path:
        repo = tmp_path / "repo"
        (repo / "model" / "FOO").mkdir(parents=True)
        (repo / "model" / "FOO" / "FOO_model.py").write_text("x = 1\n")
        _git(repo, "init", "-b", "main")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-m", "init")
        return repo

    def test_clean_repo_reports_commit_branch_and_dirty_false(
        self, tmp_path: Path
    ) -> None:
        tags = git_provenance(str(self._repo(tmp_path)))

        assert len(tags["mlflow.source.git.commit"]) == 40
        assert tags["mlflow.source.git.branch"] == "main"
        assert tags["mlflow.source.git.dirty"] == "false"

    def test_uncommitted_change_marks_the_run_dirty(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        (repo / "model" / "FOO" / "FOO_model.py").write_text("x = 2\n")

        assert git_provenance(str(repo))["mlflow.source.git.dirty"] == "true"

    def test_non_repo_directory_yields_no_tags(self, tmp_path: Path) -> None:
        assert git_provenance(str(tmp_path)) == {}

    def test_repo_url_credentials_are_stripped(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        _git(repo, "remote", "add", "origin", "https://user:pw@example.com/o/r.git")

        url = git_provenance(str(repo))["mlflow.source.git.repoURL"]

        assert url == "https://example.com/o/r.git"


class TestModelCodeHash:
    def _repo(self, tmp_path: Path) -> Path:
        repo = tmp_path / "repo"
        (repo / "model" / "FOO").mkdir(parents=True)
        (repo / "model" / "layers").mkdir(parents=True)
        (repo / "model" / "FOO" / "FOO_model.py").write_text("class FOO: pass\n")
        (repo / "model" / "layers" / "components.py").write_text("SHARED = 1\n")
        return repo

    def test_hash_is_short_hex_and_stable(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)

        first = model_code_hash("FOO", str(repo))

        assert first is not None and len(first) == 12
        assert model_code_hash("FOO", str(repo)) == first

    def test_editing_model_code_changes_the_hash(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        before = model_code_hash("FOO", str(repo))
        (repo / "model" / "FOO" / "FOO_model.py").write_text("class FOO: pass  # v2\n")

        assert model_code_hash("FOO", str(repo)) != before

    def test_editing_a_shared_layer_changes_the_hash(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        before = model_code_hash("FOO", str(repo))
        (repo / "model" / "layers" / "components.py").write_text("SHARED = 2\n")

        assert model_code_hash("FOO", str(repo)) != before

    def test_variant_resolves_through_its_base_directory(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        # A registered variant without its own files hashes its base model.
        assert model_code_hash("FOOS", str(repo)) == model_code_hash("FOO", str(repo))

    def test_unknown_model_yields_no_hash(self, tmp_path: Path) -> None:
        assert model_code_hash("NOPE", str(self._repo(tmp_path))) is None


class TestLineageReadCost:
    @pytest.mark.parametrize("relative_path", [True, False])
    def test_lineage_reads_parquet_metadata_and_falls_back_to_a_file_digest(
        self,
        monkeypatch: pytest.MonkeyPatch,
        inject_fake_cloud_logger: Callable[[str], FakeCloudBackend],
        tmp_path: Path,
        recwarn: pytest.WarningsRecorder,
        relative_path: bool,
    ) -> None:
        import polars as pl
        from mlflow.data import get_source  # type: ignore[attr-defined]

        monkeypatch.chdir(tmp_path)
        parquet = tmp_path / "d_split_question_sequence.parquet"
        pl.DataFrame(
            {
                "label": [0, 1, 1],
                "context": [
                    {"user": 1, "skills": [1, 3]},
                    {"user": 2, "skills": [2]},
                    {"user": 3, "skills": [2, 3]},
                ],
            }
        ).write_parquet(parquet)
        path = f"./{parquet.name}" if relative_path else str(parquet)
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://dagshub.com/o/r.mlflow")
        backend = inject_fake_cloud_logger("mlflow")
        logger = MlflowMetricLogger()
        logger.init_run(
            log_dir=str(tmp_path),
            experiment_name="run0",
            group="DKT",
            tags=[],
            config=_MLFLOW_CONFIG,
        )

        logger.log_dataset_inputs(datasets=(DatasetRef(path=path, name="d"),))

        dataset_input = _mlflow_calls(backend, "log_inputs")[0]["datasets"][0]
        dataset = dataset_input.dataset
        assert json.loads(dataset.profile) == {"num_rows": 3, "num_elements": 6}
        columns = json.loads(dataset.schema)["mlflow_colspec"]
        assert [column["name"] for column in columns] == ["label", "context"]
        assert dataset.digest == hashlib.md5(parquet.read_bytes()).hexdigest()
        assert get_source(dataset_input).to_dict() == {"uri": path}
        assert not any(
            "interpreted in multiple ways" in str(w.message) for w in recwarn
        )


class TestMlflowDatasetAndModel:
    def _init(
        self,
        monkeypatch: pytest.MonkeyPatch,
        inject: Callable[[str], FakeCloudBackend],
        *,
        log_dir: Path,
        dataset_inputs: tuple[DatasetRef, ...] = (),
        tracking_uri: str = "https://dagshub.com/o/r.mlflow",
    ) -> tuple[MlflowMetricLogger, FakeCloudBackend]:
        monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
        backend = inject("mlflow")
        logger = MlflowMetricLogger()
        logger.init_run(
            log_dir=str(log_dir),
            experiment_name="run0",
            group="DKT",
            tags=[],
            config=_MLFLOW_CONFIG,
        )
        if dataset_inputs:
            logger.log_dataset_inputs(datasets=dataset_inputs)
        return logger, backend

    def test_dataset_inputs_are_logged_with_the_caller_digest(
        self,
        monkeypatch: pytest.MonkeyPatch,
        inject_fake_cloud_logger: Callable[[str], FakeCloudBackend],
        tmp_path: Path,
    ) -> None:
        import polars as pl

        parquet = tmp_path / "assistments09_split_question_sequence.parquet"
        pl.DataFrame({"label": [0, 1], "user": [1, 2]}).write_parquet(parquet)
        ref = DatasetRef(
            path=str(parquet),
            name="assistments09/split_question_sequence",
            digest="323c5bbe9d01547cab2dfbef5b4698f8",
        )

        _, backend = self._init(
            monkeypatch,
            inject_fake_cloud_logger,
            log_dir=tmp_path,
            dataset_inputs=(ref,),
        )

        payload = _mlflow_calls(backend, "log_inputs")[0]
        assert payload["run_id"] == "run-1"
        logged = payload["datasets"][0].dataset
        assert logged.name == ref.name
        assert logged.digest == ref.digest

    def test_unreadable_dataset_degrades_to_no_lineage(
        self,
        monkeypatch: pytest.MonkeyPatch,
        inject_fake_cloud_logger: Callable[[str], FakeCloudBackend],
        tmp_path: Path,
    ) -> None:
        ref = DatasetRef(path=str(tmp_path / "missing.parquet"), name="d/missing")

        _, backend = self._init(
            monkeypatch,
            inject_fake_cloud_logger,
            log_dir=tmp_path,
            dataset_inputs=(ref,),
        )

        assert _mlflow_calls(backend, "log_inputs") == []

    def test_log_inputs_rejection_does_not_break_the_run(
        self,
        monkeypatch: pytest.MonkeyPatch,
        inject_fake_cloud_logger: Callable[[str], FakeCloudBackend],
        tmp_path: Path,
    ) -> None:
        import polars as pl

        parquet = tmp_path / "d.parquet"
        pl.DataFrame({"label": [0]}).write_parquet(parquet)
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://dagshub.com/o/r.mlflow")
        backend = inject_fake_cloud_logger("mlflow")
        backend.fail_log_inputs = True

        logger = MlflowMetricLogger()
        logger.init_run(
            log_dir=str(tmp_path),
            experiment_name="run0",
            group="DKT",
            tags=[],
            config=_MLFLOW_CONFIG,
        )
        logger.log_dataset_inputs(datasets=(DatasetRef(path=str(parquet), name="d"),))

        logger.log_metrics(phase="val", metrics={"auc": 0.5}, step=0, epoch=0)
        assert _logged_metrics(backend) == {"val/auc": (0.5, 0)}

    def test_run_and_model_record_carry_code_provenance(
        self,
        monkeypatch: pytest.MonkeyPatch,
        inject_fake_cloud_logger: Callable[[str], FakeCloudBackend],
        tmp_path: Path,
    ) -> None:
        monkeypatch.setattr(
            provenance_module,
            "git_provenance",
            lambda root: {
                "mlflow.source.git.commit": "a" * 40,
                "mlflow.source.git.branch": "main",
                "mlflow.source.git.dirty": "true",
            },
        )
        monkeypatch.setattr(
            provenance_module, "model_code_hash", lambda name, root: "c0ffee123456"
        )
        logger, backend = self._init(
            monkeypatch, inject_fake_cloud_logger, log_dir=tmp_path
        )
        logger.log_model_checkpoints(
            checkpoints=[ModelCheckpoint(str(tmp_path / "best_model.pth"), None, 0, {})]
        )
        logger.log_run_status(status="FINISHED")
        logger.finish()

        run_tags = _mlflow_calls(backend, "create_run")[0]["tags"]
        assert run_tags["mlflow.source.git.commit"] == "a" * 40
        assert run_tags["mlflow.source.git.dirty"] == "true"
        assert run_tags["unikt.code_hash"] == "c0ffee123456"

        model_tags = _mlflow_calls(backend, "create_logged_model")[0]["tags"]
        assert model_tags["mlflow.source.git.commit"] == "a" * 40
        assert model_tags["unikt.code_hash"] == "c0ffee123456"
        assert model_tags["unikt.checkpoint"] == "best_model.pth"

    def test_stage_checkpoint_creates_an_external_model_with_linked_metrics(
        self,
        monkeypatch: pytest.MonkeyPatch,
        inject_fake_cloud_logger: Callable[[str], FakeCloudBackend],
        tmp_path: Path,
    ) -> None:
        checkpoint = tmp_path / "best_km_model.pth"
        logger, backend = self._init(
            monkeypatch, inject_fake_cloud_logger, log_dir=tmp_path
        )

        logger.log_model_checkpoints(
            checkpoints=[ModelCheckpoint(str(checkpoint), "km", 2, {"auc": 0.8})]
        )
        logger.log_run_status(status="FINISHED")
        logger.finish()

        record = _mlflow_calls(backend, "create_logged_model")[0]
        assert record["experiment_id"] == "exp-1"
        assert record["source_run_id"] == "run-1"
        assert record["name"] == "run0_km"
        assert record["model_type"] == "pytorch"
        assert record["tags"]["unikt.checkpoint_path"] == checkpoint.name
        assert record["tags"]["unikt.stage"] == "km"
        assert record["tags"]["mlflow.model.isExternal"] == "true"
        assert _mlflow_calls(backend, "log_model_artifacts") == [
            {"model_id": "model-1", "files": ["MLmodel"]}
        ]
        assert _mlflow_calls(backend, "finalize_logged_model") == [
            {"model_id": "model-1", "status": "READY"}
        ]
        metric = _mlflow_calls(backend, "log_batch")[-1]["metrics"][0]
        assert (metric.key, metric.value, metric.step, metric.model_id) == (
            "checkpoint/km/val/auc",
            0.8,
            2,
            "model-1",
        )
        output = _mlflow_calls(backend, "log_outputs")[0]["models"][0]
        assert (output.model_id, output.step) == ("model-1", 2)

    def test_checkpoint_uses_its_original_tracking_client(
        self,
        monkeypatch: pytest.MonkeyPatch,
        inject_fake_cloud_logger: Callable[[str], FakeCloudBackend],
        tmp_path: Path,
    ) -> None:
        logger, first = self._init(
            monkeypatch, inject_fake_cloud_logger, log_dir=tmp_path / "first"
        )
        other_logger, second = self._init(
            monkeypatch,
            inject_fake_cloud_logger,
            log_dir=tmp_path / "second",
            tracking_uri="https://dagshub.com/o/other.mlflow",
        )

        logger.log_model_checkpoints(
            checkpoints=[ModelCheckpoint(str(tmp_path / "best_model.pth"), None, 0, {})]
        )
        logger.finish()
        other_logger.finish()

        for method in (
            "create_logged_model",
            "log_model_artifacts",
            "finalize_logged_model",
            "log_outputs",
        ):
            assert len(_mlflow_calls(first, method)) == 1
            assert not _mlflow_calls(second, method)


class TestRedactCredentials:
    def test_strips_userinfo_from_embedded_urls(self) -> None:
        message = "API request to https://user:pw@mlflow.internal:5000/api failed"

        assert (
            redact_credentials(message)
            == "API request to https://mlflow.internal:5000/api failed"
        )

    def test_leaves_messages_without_credentials_untouched(self) -> None:
        for message in (
            "Connection refused",
            "https://dagshub.com/o/r.mlflow/api/2.0/mlflow/runs/create",
            "READY",
        ):
            assert redact_credentials(message) == message


class TestCollectRunArtifacts:
    def test_picks_run_files_and_skips_checkpoints(self, tmp_path: Path) -> None:
        for name in (
            "run_config.yaml",
            "run_metadata.yaml",
            "run.log",
            "metrics_val.csv",
            "batch_metrics_train.csv",
            "early_stopping_km.csv",
            "timing.csv",
            "best_model.pth",
            "last_checkpoint.pth",
        ):
            (tmp_path / name).write_text("x")

        picked = {Path(p).name for p in collect_run_artifacts(str(tmp_path))}

        assert "best_model.pth" not in picked
        assert "last_checkpoint.pth" not in picked
        assert picked == {
            "run_config.yaml",
            "run_metadata.yaml",
            "run.log",
            "metrics_val.csv",
            "batch_metrics_train.csv",
            "early_stopping_km.csv",
            "timing.csv",
        }

    def test_missing_dir_returns_empty(self, tmp_path: Path) -> None:
        assert collect_run_artifacts(None) == []
        assert collect_run_artifacts(str(tmp_path / "absent")) == []

    def test_returned_paths_are_absolute(self, tmp_path: Path) -> None:
        import os

        (tmp_path / "metrics_val.csv").write_text("x")
        (tmp_path / "run.log").write_text("x")
        cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            picked = collect_run_artifacts(".")  # relative run dir, as trainers pass
        finally:
            os.chdir(cwd)

        assert picked and all(os.path.isabs(p) for p in picked)

    def test_dir_name_with_glob_metacharacters(self, tmp_path: Path) -> None:
        # A glob char in the directory name used to swallow every artifact.
        run_dir = tmp_path / "ablation[1]"
        run_dir.mkdir()
        (run_dir / "metrics_val.csv").write_text("x")

        picked = collect_run_artifacts(str(run_dir))

        assert [Path(p).name for p in picked] == ["metrics_val.csv"]

    def test_oversized_file_is_skipped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(artifacts_module, "MAX_ARTIFACT_BYTES", 4)
        (tmp_path / "metrics_val.csv").write_text("0123456789")

        assert collect_run_artifacts(str(tmp_path)) == []

    # ---------------------------------------------------------------------------
    # factory: get_metric_logger / env selection / build_default_metric_loggers
    # ---------------------------------------------------------------------------

    def test_file_vanishing_between_stat_calls_is_skipped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import os

        (tmp_path / "metrics_val.csv").write_text("x")
        real_getsize = os.path.getsize

        def flaky(path: str) -> int:
            raise FileNotFoundError(path)

        monkeypatch.setattr(metric_logger_module.os.path, "getsize", flaky)
        assert collect_run_artifacts(str(tmp_path)) == []
        monkeypatch.setattr(metric_logger_module.os.path, "getsize", real_getsize)


class TestRedactUri:
    def test_strips_userinfo_query_and_fragment(self) -> None:
        assert (
            redact_uri("https://user:pw@mlflow.internal:5000/#/x?a=1")
            == "https://mlflow.internal:5000/"
        )

    def test_leaves_plain_uris_untouched(self) -> None:
        for uri in (
            "https://dagshub.com/o/r.mlflow",
            "sqlite:////tmp/x.db",
            "file:///tmp/mlruns",
        ):
            assert redact_uri(uri) == uri


class TestFactory:
    def test_get_metric_logger_unknown_name_raises(self) -> None:
        with pytest.raises(KeyError):
            get_metric_logger("no-such-backend")

    def test_get_metric_logger_local(self, tmp_path: Path) -> None:
        logger = get_metric_logger("local", log_dir=str(tmp_path))
        assert isinstance(logger, LocalMetricLogger)

    def test_select_tracking_backends_default_and_values(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("KT_TRACKING_BACKEND", raising=False)
        assert _select_tracking_backends() == ["swanlab"]
        monkeypatch.setenv("KT_TRACKING_BACKEND", "wandb")
        assert _select_tracking_backends() == ["wandb"]
        monkeypatch.setenv("KT_TRACKING_BACKEND", "  WANDB ")  # case + strip
        assert _select_tracking_backends() == ["wandb"]
        monkeypatch.setenv("KT_TRACKING_BACKEND", "")
        assert _select_tracking_backends() == ["swanlab"]  # empty falls back

    def test_select_tracking_backends_comma_separated(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("KT_TRACKING_BACKEND", " swanlab , mlflow ")
        assert _select_tracking_backends() == ["swanlab", "mlflow"]
        monkeypatch.setenv("KT_TRACKING_BACKEND", "mlflow,swanlab,mlflow")
        assert _select_tracking_backends() == ["mlflow", "swanlab"]  # dedupe

    def test_select_tracking_backends_unknown_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("KT_TRACKING_BACKEND", "tensorboard")
        with pytest.raises(ValueError, match="Unknown backend"):
            _select_tracking_backends()
        monkeypatch.setenv("KT_TRACKING_BACKEND", "swanlab,tensorboard")
        with pytest.raises(ValueError, match="Unknown backend"):
            _select_tracking_backends()
        monkeypatch.setenv("KT_TRACKING_BACKEND", ",")  # no name survives
        with pytest.raises(ValueError, match="selects no backend"):
            _select_tracking_backends()

    def test_async_enabled_default_on(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("METRIC_LOGGING_ASYNC", raising=False)
        assert _async_enabled() is True

    @pytest.mark.parametrize("value", ["0", "false", "no", ""])
    def test_async_enabled_disabled_values(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        monkeypatch.setenv("METRIC_LOGGING_ASYNC", value)
        assert _async_enabled() is False

    def test_build_default_local_only(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("METRIC_LOGGING_ASYNC", raising=False)
        logger = build_default_metric_loggers(
            log_dir=str(tmp_path), log_batch_metrics=False, cloud_tracking=False
        )

        backends = [_unwrap(b) for b in _backends(logger)]
        assert [type(b) for b in backends] == [LocalMetricLogger]

    def test_build_default_missing_cloud_backend_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("KT_TRACKING_BACKEND", raising=False)
        # A None sys.modules entry makes importlib.import_module raise
        # ImportError without uninstalling the real package.
        monkeypatch.setitem(sys.modules, "swanlab", None)

        with pytest.raises(RuntimeError, match="not importable"):
            build_default_metric_loggers(
                log_dir=str(tmp_path), log_batch_metrics=False, cloud_tracking=True
            )

    def test_build_default_async_disabled_leaves_raw_backends(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        explicit = build_default_metric_loggers(
            log_dir=str(tmp_path),
            log_batch_metrics=False,
            cloud_tracking=False,
            async_io=False,
        )
        assert all(
            not isinstance(b, AsyncMetricLoggerProxy) for b in _backends(explicit)
        )

        monkeypatch.setenv("METRIC_LOGGING_ASYNC", "0")
        env_driven = build_default_metric_loggers(
            log_dir=str(tmp_path), log_batch_metrics=False, cloud_tracking=False
        )
        assert all(
            not isinstance(b, AsyncMetricLoggerProxy) for b in _backends(env_driven)
        )

    def test_build_default_with_fake_swanlab(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        inject_fake_cloud_logger: Callable[[str], FakeCloudBackend],
    ) -> None:
        monkeypatch.delenv("KT_TRACKING_BACKEND", raising=False)
        monkeypatch.delenv("LARK_WEBHOOK_URL", raising=False)
        backend = inject_fake_cloud_logger("swanlab")

        logger = build_default_metric_loggers(
            log_dir=str(tmp_path),
            log_batch_metrics=False,
            cloud_tracking=True,
            async_io=False,
        )
        kinds = {type(b) for b in _backends(logger)}
        assert kinds == {LocalMetricLogger, SwanLabMetricLogger}

        logger.init_run(
            log_dir=str(tmp_path),
            experiment_name="exp1",
            group="g",
            tags=["cpu"],
            config={},
        )
        init_calls = [c for c in backend.calls if c[0] == "init"]
        assert len(init_calls) == 1
        assert init_calls[0][1]["name"] == "Run_exp1"

        logger.log_metrics(phase="train", metrics={"acc": 1.0}, step=0, epoch=0)
        logger.finish()
        assert any(c[0] == "log" for c in backend.calls)
        assert any(c[0] == "finish" for c in backend.calls)

    def test_build_default_with_multiple_backends(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        inject_fake_cloud_logger: Callable[[str], FakeCloudBackend],
    ) -> None:
        monkeypatch.setenv("KT_TRACKING_BACKEND", "swanlab,mlflow")
        monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://dagshub.com/o/r.mlflow")
        monkeypatch.delenv("LARK_WEBHOOK_URL", raising=False)
        inject_fake_cloud_logger("swanlab")
        inject_fake_cloud_logger("mlflow")

        logger = build_default_metric_loggers(
            log_dir=str(tmp_path),
            log_batch_metrics=False,
            cloud_tracking=True,
            async_io=False,
        )

        kinds = {type(b) for b in _backends(logger)}
        assert kinds == {LocalMetricLogger, SwanLabMetricLogger, MlflowMetricLogger}

    def test_build_default_with_fake_wandb(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        inject_fake_cloud_logger: Callable[[str], FakeCloudBackend],
    ) -> None:
        monkeypatch.setenv("KT_TRACKING_BACKEND", "wandb")
        monkeypatch.delenv("KT_WANDB_PROJECT", raising=False)
        backend = inject_fake_cloud_logger("wandb")

        logger = build_default_metric_loggers(
            log_dir=str(tmp_path),
            log_batch_metrics=False,
            cloud_tracking=True,
            async_io=False,
        )
        kinds = {type(b) for b in _backends(logger)}
        assert kinds == {LocalMetricLogger, WandbMetricLogger}

        logger.init_run(
            log_dir=str(tmp_path),
            experiment_name="exp2",
            group="g",
            tags=["cpu"],
            config={},
        )
        init_calls = [c for c in backend.calls if c[0] == "init"]
        assert init_calls[0][1]["project"] == "UniKT"
        assert init_calls[0][1]["name"] == "exp2"

        logger.finish()
        assert any(c[0] == "finish" for c in backend.calls)
