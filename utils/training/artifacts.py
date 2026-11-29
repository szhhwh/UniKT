"""Run-directory artifacts collected for experiment tracking.

Kept separate from the backends: which files a run produces is a property of
the training run, not of the tracking service.
"""

import glob
import os

from ..core import get_logger

logger = get_logger(__name__)

# Checkpoints (*.pth) are deliberately absent: they are tens of megabytes and
# belong in object storage or DVC, not in a tracking server's artifact store.
ARTIFACT_GLOBS = (
    "run_config.yaml",
    "run_metadata.yaml",
    "run.log",
    "metrics_*.csv",
    "batch_metrics_*.csv",
    "early_stopping*.csv",
    "timing*.csv",
)

# Keeps a stray large CSV (per-batch logs on a huge dataset) out of the upload.
MAX_ARTIFACT_BYTES = 20 * 1024 * 1024


def collect_run_artifacts(log_dir: str | None) -> list[str]:
    """List run-directory files worth uploading as tracking artifacts.

    Matches :data:`ARTIFACT_GLOBS` and drops anything above
    :data:`MAX_ARTIFACT_BYTES`; checkpoints are never matched. Returns an empty
    list when ``log_dir`` does not exist, so callers can pass it
    unconditionally.

    Args:
        log_dir: Run output directory.

    Returns:
        Absolute file paths, sorted.
    """
    if not log_dir or not os.path.isdir(log_dir):
        return []
    # abspath first: callers pass a relative run dir (ExperimentManager's default
    # base_dir is "runs"), and uploads happen from the trainer's cwd. root_dir
    # keeps glob metacharacters in the dir name (e.g. "ablation[1]") out of the
    # pattern, which would otherwise match nothing and silently skip everything.
    root = os.path.abspath(log_dir)
    names: set[str] = set()
    for pattern in ARTIFACT_GLOBS:
        names.update(glob.glob(pattern, root_dir=root))
    kept: list[str] = []
    for name in sorted(names):
        path = os.path.join(root, name)
        try:
            if not os.path.isfile(path):
                continue
            if os.path.getsize(path) > MAX_ARTIFACT_BYTES:
                logger.debug(f"Skipping oversized artifact: {path}")
                continue
        except OSError as e:
            # A file removed or replaced between listing and stat must not abort
            # the run's closing sequence.
            logger.debug(f"Skipping unreadable artifact {path}: {e}")
            continue
        kept.append(path)
    return kept


__all__ = ["ARTIFACT_GLOBS", "MAX_ARTIFACT_BYTES", "collect_run_artifacts"]
