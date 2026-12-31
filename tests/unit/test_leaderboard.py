"""Regression cases for UniKT's two public leaderboards. No network or training."""

import hashlib
import json
import statistics
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from scripts import check_leaderboard as board

ROOT = Path(__file__).resolve().parents[2]
UI = (ROOT / board.UI).read_bytes()
PAPER = (ROOT / board.PAPER).read_bytes()
LIVE = (ROOT / board.LIVE).read_bytes()
COMMIT = "a" * 40


def test_current_boards() -> None:
    assert board.validate(LIVE, LIVE, PAPER, UI, set(), COMMIT) == 0
    assert len(board.index(PAPER)) == 560
    assert b"../_static/arena.js" in (ROOT / board.PAGE).read_bytes()


def test_freeze_and_version_switch() -> None:
    with pytest.raises(ValueError, match="paper"):
        board.validate(LIVE, LIVE, PAPER + b"\n", UI, {board.PAPER}, COMMIT)
    for wrong in (
        UI.replace(b"leaderboard-live.json", b"leaderboard.json"),
        UI.replace(b"VERSIONS[0]", b"VERSIONS[1]"),
        UI.replace(b"})[0];", b"})[1];"),
        UI.replace(b"versionCache[initial.key]", b"versionCache['paper']"),
        UI.replace(b"f45f9a7", b"1234567"),
        UI.replace(b'key: "latest"', b'key: "paper"'),
    ):
        with pytest.raises(ValueError, match="version"):
            board.validate(LIVE, LIVE, PAPER, wrong, {board.UI}, COMMIT)


@pytest.mark.parametrize("bad", [b'[{"auc":1,"auc":2}]', b'[{"auc":NaN}]'])
def test_invalid_json(bad: bytes) -> None:
    with pytest.raises(ValueError):
        board.index(bad)


def test_no_duplicate_delete_or_change() -> None:
    rows = json.loads(LIVE)
    first = rows[0]
    for new in (
        rows[1:],
        [*rows, dict(first, model=first["model"].swapcase())],
        [*rows, dict(first, model=first["model"] + "-")],
        [dict(first, acc=0.0), *rows[1:]],
        [dict(first, notes="edit"), *rows[1:]],
    ):
        with pytest.raises(ValueError, match=r"duplicate|existing"):
            board.validate(
                LIVE, json.dumps(new).encode(), PAPER, UI, {board.LIVE}, COMMIT
            )


def example(model: str = "UKT") -> tuple[dict[str, Any], list[dict[str, Any]]]:
    # Synthetic scores only, chosen so population and sample standard deviations differ.
    values = [0.6, 0.7, 0.71, 0.75, 0.8]
    row: dict[str, Any] = {
        "dataset": "EdNet-KT1",
        "model": model,
        "protocol": "unified",
        "notes": next(
            r["notes"] for r in json.loads(LIVE) if r["dataset"] == "EdNet-KT1"
        ),
        "reproduction": {"seed": 42, "commit": COMMIT[:7], "legacy_split": True},
    }
    for name in ("auc", "acc"):
        row[name] = round(statistics.mean(values), 5)
        row[name + "_std"] = round(statistics.stdev(values), 6)
    records = []
    prefix = "test/mean_" if model == "UKT" else "test/"
    for i, value in enumerate(values):
        records.append(
            {
                "info": {
                    "run_id": f"{i:032x}",
                    "experiment_id": "5",
                    "status": "FINISHED",
                    "lifecycle_stage": "active",
                },
                "data": {
                    "params": {
                        "general.seed": "42",
                        "data.fold": str(i),
                        "data.kfold": "5",
                        "data.test_ratio": "0.2",
                        "data.dataset": "ednet_kt1",
                        "experiment.model_name": model,
                    },
                    "tags": {
                        "unikt.dataset": "ednet_kt1",
                        "unikt.model": model,
                        "unikt.fold": str(i),
                        "mlflow.source.git.commit": COMMIT,
                        "unikt.code_hash": "b" * 12,
                        "unikt.window_sha256": "c" * 64,
                        "unikt.checkpoint_sha256": f"{i:064x}",
                        "unikt.split": "legacy 5000 students, fixed split",
                    },
                    "metrics": {prefix + "auc": value, prefix + "acc": value},
                },
            }
        )
    return row, records


def verify(row: dict[str, Any], records: list[dict[str, Any]]) -> None:
    with patch.object(board, "check_revision") as revision:
        board.verify_folds(
            row,
            records,
            board.registry(UI)[row["model"]],
            COMMIT,
            board.cohorts(UI)[row["dataset"]],
        )
        revision.assert_called_once_with(COMMIT, COMMIT, row["model"], "b" * 12)


@pytest.mark.parametrize("model", ["UKT", "BDGKT"])
def test_valid_five_folds(model: str) -> None:
    row, records = example(model)
    verify(row, records[::-1])


@pytest.mark.parametrize(
    ("part", "key", "wrong"),
    [
        ("info", "status", "FAILED"),
        ("info", "lifecycle_stage", "deleted"),
        ("info", "run_id", "0" * 32),
        ("params", "data.fold", "0"),
        ("params", "data.kfold", "4"),
        ("params", "general.seed", "7"),
        ("params", "data.dataset", "assistments17"),
        ("params", "model.dropout", "0.9"),
        ("tags", "unikt.model", "AKT"),
        ("tags", "unikt.fold", "0"),
        ("tags", "unikt.upstream_leak", "true"),
        ("tags", "unikt.audit_status", "upstream_leak_quarantined"),
        ("tags", "mlflow.source.git.dirty", "true"),
        ("tags", "unikt.code_hash", "d" * 12),
        ("tags", "unikt.window_sha256", "d" * 64),
        ("tags", "unikt.split", "different"),
        ("tags", "unikt.checkpoint_sha256", "0" * 64),
        ("tags", "mlflow.source.git.commit", "a" * 39 + "b"),
        ("metrics", "test/mean_auc", True),
        ("metrics", "test/mean_acc", float("nan")),
    ],
)
def test_bad_run(part: str, key: str, wrong: Any) -> None:
    row, records = example()
    record = records[-1]
    (record["info"] if part == "info" else record["data"][part])[key] = wrong
    with pytest.raises(ValueError):
        verify(row, records)


def test_consistent_but_wrong_cohort() -> None:
    row, records = example()
    for r in records:
        r["data"]["tags"]["unikt.split"] = "legacy 1000 students, fixed split"
    with pytest.raises(ValueError, match="split"):
        verify(row, records)


def test_missing_duplicate_and_wrong_metric_family() -> None:
    row, records = example()
    for group in (records[:-1], records + records[:1], records[:-1] + records[:1]):
        with pytest.raises(ValueError):
            verify(row, group)
    for record in records:
        record["data"]["metrics"] = {
            k.replace("mean_", ""): v for k, v in record["data"]["metrics"].items()
        }
    with pytest.raises(ValueError):
        verify(row, records)


def test_scores_and_legacy_split_are_checked() -> None:
    row, records = example()
    for key in ("auc", "acc", "auc_std", "acc_std"):
        with pytest.raises(ValueError, match=key):
            verify(dict(row, **{key: row[key] + 0.00001}), records)
    row["reproduction"]["legacy_split"] = False
    with pytest.raises(ValueError):
        verify(row, records)


def test_only_registered_additions_in_isolation() -> None:
    row, _ = example()
    base = json.dumps([dict(row, model="DKT")]).encode()
    for model in ("unknown", "ABKT", "AKTQ", "ukt"):
        with pytest.raises(ValueError):
            board.validate(
                base,
                json.dumps([*json.loads(base), dict(row, model=model)]).encode(),
                PAPER,
                UI,
                {board.LIVE},
                COMMIT,
            )
    with pytest.raises(ValueError, match="separate"):
        board.validate(
            base,
            json.dumps([*json.loads(base), row]).encode(),
            PAPER,
            UI,
            {board.LIVE, board.UI},
            COMMIT,
        )


def test_source_hash_binds_path_and_contents() -> None:
    path = "model/SimpleKT/x.py"
    with patch.object(
        board,
        "git",
        side_effect=[b"SimpleKT\nlayers\n", (path + "\n").encode(), b"sample"],
    ):
        assert (
            board.fingerprint(COMMIT, "simpleKT")
            == hashlib.sha256(path.encode() + b"\0sample").hexdigest()[:12]
        )


def raw_run(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "info": record["info"],
        "data": {
            part: [{"key": k, "value": v} for k, v in entries.items()]
            for part, entries in record["data"].items()
        },
    }


def test_mlflow_replay_and_fail_closed() -> None:
    row, records = example()
    baseline = [dict(row, model="DKT")]
    old = json.dumps(baseline).encode()
    new = json.dumps([*baseline, row]).encode()
    exp = {"lifecycle_stage": "active", "experiment_id": "5", "name": "ednet_kt1/UKT"}
    raw = [raw_run(r) for r in records]
    _, archive = example()
    archive[0]["data"]["tags"]["mlflow.source.git.commit"] = "d" * 40
    with (
        patch.object(board, "search", side_effect=[[exp], [raw_run(archive[0]), *raw]]),
        patch.object(board, "check_revision") as checked,
    ):
        assert board.validate(old, new, PAPER, UI, {board.LIVE}, COMMIT) == 1
        checked.assert_called_once()
    for response in ([], [exp, exp]):
        with (
            patch.object(board, "search", return_value=response),
            pytest.raises(ValueError, match="unique"),
        ):
            board.validate(old, new, PAPER, UI, {board.LIVE}, COMMIT)
    with (
        patch.object(board, "search", side_effect=[[exp], [*raw, raw[0]]]),
        pytest.raises(ValueError, match="five"),
    ):
        board.validate(old, new, PAPER, UI, {board.LIVE}, COMMIT)
    with patch.object(board, "search", side_effect=TimeoutError):
        assert board.validate(old, old, PAPER, UI, set(), COMMIT) == 0
        with pytest.raises(TimeoutError):
            board.validate(old, new, PAPER, UI, {board.LIVE}, COMMIT)


@pytest.mark.parametrize("name", ["BDGKT", "ClusterKT"])
def test_unflagged_revision_still_requires_fix(name: str) -> None:
    with patch.object(board, "git", side_effect=[b"", ValueError("pre-fix")]) as git:
        with pytest.raises(ValueError, match="pre-fix"):
            board.check_revision(COMMIT, "b" * 40, name, "c" * 12)
        git.assert_called_with("merge-base", "--is-ancestor", board.FIX_130, "b" * 40)


def test_code_fingerprint_and_aliases() -> None:
    assert board.norm("ASSISTments17-PQ") == board.norm("assistments17_per_que")
    assert board.norm("ASSISTments17") != board.norm("ASSISTments17-PQ")
    assert board.norm("DKT+") != board.norm("DKT")
    with (
        patch.object(board, "git"),
        patch.object(board, "fingerprint", return_value="b" * 12),
        pytest.raises(ValueError, match="hash"),
    ):
        board.check_revision(COMMIT, COMMIT, "UKT", "d" * 12)
