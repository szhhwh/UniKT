"""Shared fixtures for data_process tests: minimal frames and a bypass DataSource.

Column names and dtypes mirror what the ETL pipeline produces
(``utils/data_process/assist09.py``): sequence frames carry
``user/question/label/timestamp`` (Int32/Int32/Int8/Int64) and relation tables
carry exactly two columns. ``make_data_source`` builds a DataSource WITHOUT
running any ETL: the ``__new__`` bypass plus explicitly assigned attributes, so
tests exercise only the logic under test.
"""

import os
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import polars as pl
import pytest

from utils.data_process.data_source import DataSource


class _MinimalDataSource(DataSource):
    """Concrete DataSource stub: the three abstract ETL steps are inert."""

    def load_src_data(self) -> None: ...

    def transform_data(self) -> None: ...

    def clean_raw_data(self) -> None: ...


@pytest.fixture
def make_sequence_frame() -> Callable[..., pl.DataFrame]:
    """Factory: minimal sequence frame with the exact schema ETL emits."""

    def _make(
        users: Sequence[int],
        questions: Sequence[int],
        labels: Sequence[int] | None = None,
        timestamps: Sequence[int] | None = None,
    ) -> pl.DataFrame:
        n = len(users)
        return pl.DataFrame(
            {
                "user": pl.Series(users, dtype=pl.Int32),
                "question": pl.Series(questions, dtype=pl.Int32),
                "label": pl.Series(
                    labels if labels is not None else [0] * n, dtype=pl.Int8
                ),
                "timestamp": pl.Series(
                    timestamps if timestamps is not None else list(range(n)),
                    dtype=pl.Int64,
                ),
            }
        ).with_columns(pl.int_range(pl.len(), dtype=pl.Int64).alias("interaction_id"))

    return _make


@pytest.fixture
def make_question_skill_frame() -> Callable[..., pl.DataFrame]:
    """Factory: 2-column question->skill relation table."""

    def _make(pairs: Sequence[tuple[int, int]]) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "question": pl.Series([q for q, _ in pairs], dtype=pl.Int32),
                "skill": pl.Series([s for _, s in pairs], dtype=pl.Int32),
            }
        )

    return _make


@pytest.fixture
def make_data_source(tmp_path: Path) -> Callable[..., _MinimalDataSource]:
    """Factory: DataSource via __new__ bypass with every attribute set
    explicitly -- no downloads, no metadata plumbing, no directory creation."""

    def _make(
        sequence_data: pl.DataFrame | None = None,
        relation_data: dict[str, pl.DataFrame] | None = None,
        max_seq_len: int = 100,
        min_seq_len: int = 1,
        truncation_stage: str = "post_expansion",
        sequence_mode: str = "split",
        truncate_side: str = "tail",
        dataset: str = "stub",
        metadata: dict[str, Any] | None = None,
        data_folder: Path | str | None = None,
        seed: int = 42,
    ) -> _MinimalDataSource:
        ds = _MinimalDataSource.__new__(_MinimalDataSource)
        ds.dataset = dataset
        ds.data_base_path = str(tmp_path)
        ds.data_folder = str(tmp_path) if data_folder is None else str(data_folder)
        ds.metadata_path = os.path.join(ds.data_folder, "metadata.json")
        ds.args = SimpleNamespace(
            max_seq_len=max_seq_len,
            min_seq_len=min_seq_len,
            truncation_stage=truncation_stage,
            sequence_mode=sequence_mode,
            truncate_side=truncate_side,
            windowlate_users_per_batch=1,
        )
        # DataSource declares a non-optional field; callers that don't need
        # sequence data pass None and never read the attribute.
        if sequence_data is not None:
            if "interaction_id" not in sequence_data.columns:
                sequence_data = sequence_data.with_row_index(
                    "interaction_id"
                ).with_columns(pl.col("interaction_id").cast(pl.Int64))
            if "skills" not in sequence_data.columns:
                annotations = (
                    {
                        question: group["skill"].sort().to_list()
                        for (question,), group in relation_data[
                            "question_skill"
                        ].group_by("question")
                    }
                    if relation_data and "question_skill" in relation_data
                    else {}
                )
                sequence_data = sequence_data.with_columns(
                    pl.Series(
                        "skills",
                        [annotations.get(q, [q]) for q in sequence_data["question"]],
                        dtype=pl.List(pl.Int32),
                    )
                )
        ds.sequence_data = cast(pl.DataFrame, sequence_data)
        ds.relation_data = {} if relation_data is None else dict(relation_data)
        ds.metadata = {} if metadata is None else metadata
        ds._split_sequence_kind = None
        ds.seed = seed
        ds.raw_data = None
        ds.cleaned_raw_data = None
        ds.data_url = None
        ds._id_mappings = {}
        ds._data_cache = {}
        ds._split_schema_cache = {}
        ds._data_config = {
            "sequence": {"lazy": False},
            "split_question_sequence": {"lazy": False},
            "split_skill_sequence": {"lazy": False},
            "windowlate": {"lazy": True},
        }
        return ds

    return _make
