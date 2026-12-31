"""Verify a leaderboard change using the base revision and public UniKT MLflow.

Run from the repository root with full Git history. The score PR supplies data
only; CI runs this script from the base commit. See .github/LEADERBOARD.md.
"""

import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
from collections.abc import Iterable
from typing import Any, NoReturn
from urllib.request import Request, urlopen

UI = "docs/source/_static/arena.js"
PAGE = "docs/source/evaluation/leaderboard.md"
LIVE = "docs/source/_static/arena/leaderboard-live.json"
PAPER = "docs/source/_static/arena/leaderboard.json"
PAPER_SHA = "e0c5b1702b4377ebb20524ce701280054f9ebc0770751ff6d4b52c29ce73dc5c"
FIX_130 = "c25138b71cf73200836a36aab170fc5769943022"
TRACKER = "https://dagshub.com/szhhwh/UniKT.mlflow/api/2.0/mlflow/"
Row = dict[str, Any]


def require(ok: object, reason: str) -> None:
    """Fail closed, including under python -O."""
    if not ok:
        raise ValueError(reason)


def git(*args: str) -> bytes:
    """Read repository data without evaluating any files from the PR."""
    return subprocess.check_output(["git", *args])


def pairs(entries: Iterable[tuple[str, Any]]) -> Row:
    """Reject ambiguous JSON and duplicate MLflow keys."""
    result = {}
    for k, v in entries:
        require(k not in result, "duplicate field")
        result[k] = v
    return result


def nonfinite(_: str) -> NoReturn:
    """Refuse Python's non-standard JSON numbers."""
    raise ValueError("non-finite JSON value")


def norm(value: str) -> str:
    """Match aliases without collapsing DKT+ into DKT or ASSIST17-PQ into ASSIST17."""
    require(isinstance(value, str) and value.isascii(), "invalid identifier")
    name = re.sub("[^a-z0-9]", "", value.lower().replace("dkt+", "dktplus"))
    require(name, "empty identifier")
    return {"practiceanatomy": "anatomy", "assistments17perque": "assistments17pq"}.get(
        name, name
    )


def key(row: Row) -> tuple[str, str]:
    """Uniqueness is per dataset setting and model, independent of notes or protocol."""
    return norm(row["dataset"]), norm(row["model"])


def index(raw: bytes) -> dict[tuple[str, str], Row]:
    """Read the literal board, preserving all row fields."""
    rows = json.loads(raw, object_pairs_hook=pairs, parse_constant=nonfinite)
    require(isinstance(rows, list) and rows, "expected nonempty leaderboard")
    result = {}
    for row in rows:
        k = key(row)
        require(k not in result, f"duplicate leaderboard entry {k}")
        result[k] = row
    return result


def registry(ui: bytes) -> dict[str, str]:
    """Check the public version selector and use its exact model names and granularity."""
    js = ui.decode()
    versions = js.partition("var VERSIONS = [")[2].partition("];")[0]
    require(
        re.findall(r'\b(?:key|src):\s*"([^"]+)"', versions)
        == ["latest", "leaderboard-live.json", "paper", "leaderboard.json"]
        and "var currentVersionKey = VERSIONS[0].key;" in js
        and 'var PAPER_COMMIT = "f45f9a7";' in js
        and "label: latestCommit()" in versions
        and "label: PAPER_COMMIT" in versions
        and "fetchVersion(v.src)" in js
        and "versionCache[v.key] = decorateRows(rows);" in js
        and "var initial = VERSIONS.filter(function (v) { return versionCache[v.key]; })[0];"
        in " ".join(js.split())
        and "currentVersionKey = initial.key;" in js
        and "allData = versionCache[initial.key];" in js,
        "unexpected Latest / paper version selector",
    )
    models = js.partition("var MODEL_META = {")[2].partition("};")[0]
    result = pairs(re.findall(r'"([^"]+)":\s*\{\s*gran:\s*"(KC|Q)"', models))
    require(result, "missing model registry")
    return result


def cohorts(ui: bytes) -> dict[str, int]:
    """Use retained student counts, including subsampling, from the same registry."""
    data = ui.decode().partition("var DATASET_META = {")[2].partition("};")[0]
    return pairs(
        (name, int(n))
        for name, n in re.findall(r'"([^"]+)":\s*\{\s*students:\s*(\d+)', data)
    )


def search(resource: str, **query: Any) -> list[Row]:
    """Read all active pages of a fixed public endpoint. Never use PR-provided URLs."""
    rows = []
    for _ in range(100):
        request = Request(
            TRACKER + resource + "/search",
            data=json.dumps({"max_results": 1000, **query}).encode(),
            headers={"Content-Type": "application/json", "Cache-Control": "no-cache"},
        )
        with urlopen(request, timeout=30) as response:
            page = json.load(response, object_pairs_hook=pairs)
        require(not ("error" in page or "error_code" in page), "MLflow search failed")
        rows.extend(page.get(resource, []))
        if not page.get("next_page_token"):
            return rows
        query["page_token"] = page["next_page_token"]
    raise ValueError("MLflow pagination limit reached")


def fingerprint(commit: str, model: str) -> str:
    """Reproduce utils/training/provenance.py's digest from committed Git blobs."""
    # Display names can differ from source paths (simpleKT, DKT+, Deep-IRT).
    # The LPKT-S trainer shares its directory with LPKT.
    directories = (
        git("ls-tree", "-d", "--name-only", f"{commit}:model").decode().splitlines()
    )
    canonical = norm("LPKT" if model == "LPKT-S" else model)
    matches = [folder for folder in directories if norm(folder) == canonical]
    require(len(matches) == 1, "ambiguous or missing model directory")
    root = f"model/{matches[0]}/"
    paths = (
        git("ls-tree", "-r", "--name-only", commit, "--", root, "model/layers/")
        .decode()
        .splitlines()
    )
    files = [p for p in paths if p.endswith(".py")]
    require(
        any(p.startswith(root) for p in files), "no model source at recorded commit"
    )
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(
            path.encode() + b"\0" + git("cat-file", "blob", f"{commit}:{path}")
        )
    return digest.hexdigest()[:12]


def check_revision(base: str, commit: str, model: str, code_hash: str) -> None:
    """Only admit source on the reviewed base, including the leakage fixes where needed."""
    git("merge-base", "--is-ancestor", commit, base)
    if model in {"ClusterKT", "BDGKT"}:
        git("merge-base", "--is-ancestor", FIX_130, commit)
    require(fingerprint(commit, model) == code_hash, "model code hash mismatch")


def verify_folds(
    row: Row, runs: list[Row], granularity: str, base: str, students: int
) -> None:
    """Recompute the published means and sample deviations from five independent run IDs."""
    require(len(runs) == 5, "expected exactly five active runs for this commit")
    prefix = "test/mean_" if granularity == "KC" else "test/"
    legacy = row["reproduction"]["legacy_split"]
    require(not legacy or row["dataset"] == "EdNet-KT1", "unknown legacy split")
    expected_split = ("legacy " if legacy else "") + f"{students} students, fixed split"
    scores: dict[str, list[float]] = {"auc": [], "acc": []}
    seen: dict[str, set[str]] = {k: set() for k in ("fold", "run", "checkpoint")}
    config = None
    provenance = None
    for run in runs:
        info, data = run["info"], run["data"]
        params, tags, metrics = data["params"], data["tags"], data["metrics"]
        require(
            info["status"] == "FINISHED" and info["lifecycle_stage"] == "active",
            "unfinished run",
        )
        require(
            tags.get("unikt.upstream_leak") in (None, "false")
            and tags.get("unikt.audit_status") in (None, "approved")
            and tags.get("mlflow.source.git.dirty") in (None, "false"),
            "flagged or dirty run",
        )
        require(
            params["data.dataset"] == tags["unikt.dataset"]
            and params["experiment.model_name"] == tags["unikt.model"]
            and (norm(tags["unikt.dataset"]), norm(tags["unikt.model"])) == key(row),
            "model or dataset mismatch",
        )
        require(
            params["data.kfold"] == "5"
            and params["general.seed"] == "42"
            and float(params["data.test_ratio"]) == 0.2,
            "unexpected split or seed",
        )
        fold = tags["unikt.fold"]
        require(
            fold == params["data.fold"] and fold in {"0", "1", "2", "3", "4"},
            "invalid fold",
        )
        seen["fold"].add(fold)
        require(re.fullmatch("[0-9a-f]{32}", info["run_id"]), "invalid run ID")
        seen["run"].add(info["run_id"])
        checkpoint = tags["unikt.checkpoint_sha256"]
        window = tags["unikt.window_sha256"]
        require(
            all(re.fullmatch("[0-9a-f]{64}", s) for s in (checkpoint, window)),
            "invalid evidence digest",
        )
        seen["checkpoint"].add(checkpoint)
        settings = {k: v for k, v in params.items() if k != "data.fold"}
        commit = tags["mlflow.source.git.commit"]
        code = tags["unikt.code_hash"]
        split = tags["unikt.split"]
        require(
            re.fullmatch("[0-9a-f]{40}", commit) and split == expected_split,
            "invalid revision or split",
        )
        source = (commit, code, window, split)
        if config is None:
            config, provenance = settings, source
        require(
            (config, provenance) == (settings, source),
            "mixed configuration, code or test split",
        )
        for metric, values in scores.items():
            value = metrics.get(prefix + metric)
            require(
                type(value) in (float, int)
                and math.isfinite(value)
                and 0 <= value <= 1,
                f"invalid {prefix}{metric}",
            )
            values.append(value)
    for label, ids in seen.items():
        require(len(ids) == 5, f"duplicate {label}")
    require(
        type(row["reproduction"]["legacy_split"]) is bool
        and type(row["reproduction"]["seed"]) is int
        and row["reproduction"]
        == {
            "commit": commit[:7],
            "seed": 42,
            "legacy_split": split.startswith("legacy "),
        },
        "wrong reproduction metadata",
    )
    for metric, values in scores.items():
        for name, expected in [
            (metric, round(statistics.mean(values), 5)),
            (metric + "_std", round(statistics.stdev(values), 6)),
        ]:
            require(
                type(row[name]) in (int, float) and row[name] == expected,
                f"incorrect {name}",
            )
    check_revision(base, commit, row["model"], code)


def public_runs(row: Row, experiments: list[Row]) -> list[Row]:
    """Resolve exactly one public experiment, with no per-fold cherry-picking."""
    matches = [
        e
        for e in experiments
        if e["lifecycle_stage"] == "active"
        and e["name"].count("/") == 1
        and tuple(map(norm, e["name"].split("/"))) == key(row)
    ]
    require(len(matches) == 1, "expected a unique public MLflow experiment")
    eid = matches[0]["experiment_id"]
    runs = []
    for run in search("runs", experiment_ids=[eid]):
        require(run["info"]["experiment_id"] == eid, "mixed experiments")
        data = {
            part: pairs((v["key"], v["value"]) for v in run["data"].get(part, []))
            for part in ("tags", "metrics", "params")
        }
        runs.append({"info": run["info"], "data": data})
    # A pre-fix run can coexist with a new reproduction. Never select individual
    # folds within a revision. A short-SHA collision also fails the five-run check.
    revision = row["reproduction"]["commit"]
    require(
        re.fullmatch("[0-9a-f]{7}", revision), "expected seven-character source commit"
    )
    return [
        run
        for run in runs
        if run["data"]["tags"].get("mlflow.source.git.commit", "").startswith(revision)
    ]


def validate(
    before: bytes, after: bytes, paper: bytes, ui: bytes, changed: set[str], base: str
) -> int:
    """Check local invariants first. Only newly submitted scores need network access."""
    require(
        hashlib.sha256(paper).hexdigest() == PAPER_SHA, "frozen paper board changed"
    )
    models = registry(ui)
    students = cohorts(ui)
    previous, current = index(before), index(after)
    require(
        all(
            r["dataset"] in students and r["model"] in models for r in current.values()
        ),
        "missing public dataset or model",
    )
    require(
        all(
            k in current
            and json.dumps(current[k], sort_keys=True) == json.dumps(r, sort_keys=True)
            for k, r in previous.items()
        ),
        "existing Latest row removed or modified",
    )
    if before == after:
        return 0
    require(
        changed == {LIVE}, "separate score additions from all code and policy changes"
    )
    additions = [current[k] for k in sorted(current.keys() - previous.keys())]
    require(additions, "no new leaderboard entries")
    for row in additions:
        name = row["model"]
        require(
            name in models and name != "ABKT",
            "model not registered for the unified board",
        )
        require(
            set(row)
            == {
                "dataset",
                "model",
                "protocol",
                "notes",
                "auc",
                "acc",
                "auc_std",
                "acc_std",
                "reproduction",
            }
            and row["protocol"] == "unified",
            "unexpected row fields or protocol",
        )
        existing = {
            r["notes"]
            for r in previous.values()
            if r["dataset"] == row["dataset"] and r["protocol"] == "unified"
        }
        require(existing == {row["notes"]}, "unknown or mismatched dataset setting")
    experiments = search("experiments")
    for row in additions:
        try:
            verify_folds(
                row,
                public_runs(row, experiments),
                models[row["model"]],
                base,
                students[row["dataset"]],
            )
        except (KeyError, ValueError, subprocess.CalledProcessError) as exc:
            raise ValueError(f"Invalid MLflow evidence for {key(row)}: {exc}") from exc
    return len(additions)


def main(base: str, head: str = "HEAD") -> None:
    """Read both revisions without executing the proposed checkout."""
    require(re.fullmatch("[0-9a-f]{40}", base), "expected a full base revision")
    require(
        head == "HEAD" or re.fullmatch("[0-9a-f]{40}", head), "invalid head revision"
    )
    git("cat-file", "-e", f"{head}:scripts/check_leaderboard.py")
    require(
        b"../_static/arena.js" in git("cat-file", "blob", f"{head}:{PAGE}"),
        "missing leaderboard renderer",
    )
    paths = (
        git("diff", "--name-only", "--no-renames", "-z", base, head, "--")
        .decode()
        .split("\0")
    )
    count = validate(
        git("cat-file", "blob", f"{base}:{LIVE}"),
        git("cat-file", "blob", f"{head}:{LIVE}"),
        git("cat-file", "blob", f"{head}:{PAPER}"),
        git("cat-file", "blob", f"{head}:{UI}"),
        set(filter(None, paths)),
        base,
    )
    print(f"Leaderboard check passed: {count} new Latest rows.")


if __name__ == "__main__":
    main(*sys.argv[1:])
