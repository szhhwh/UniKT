"""Code provenance for experiment tracking: git state and model source hash.

The values use MLflow's documented system-tag names so they render in the
tracking UI, and the helpers stay backend-agnostic: any tracking backend that
can store tags can record them.

Framework code outside ``model/`` is intentionally out of both digests; it is
covered by the git commit instead.
"""

import hashlib
import subprocess
from pathlib import Path

from ..core import get_logger
from .redaction import redact_credentials

logger = get_logger(__name__)


def repo_root() -> str:
    """Repository root, derived from this module's location.

    Returns:
        Absolute path of the repository root.
    """
    return str(Path(__file__).resolve().parents[2])


def git_provenance(root: str) -> dict[str, str]:
    """Collect the code provenance MLflow records on a run, as system tags.

    Uses the documented ``mlflow.source.git.*`` tag names so the values show up
    in the UI and in DagsHub's commit link. Missing git or a non-repo directory
    yields an empty mapping instead of raising.

    Args:
        root: Repository directory to inspect.

    Returns:
        Mapping of tag name to value (commit, branch, repo URL, dirty flag).
    """

    def run(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", "-C", root, *args],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as e:
            logger.debug(f"git {' '.join(args)} failed: {e}")
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    commit = run("rev-parse", "HEAD")
    if not commit:
        logger.debug(f"No git commit at {root}; run records no code version")
        return {}
    tags = {"mlflow.source.git.commit": commit}
    branch = run("rev-parse", "--abbrev-ref", "HEAD")
    if branch:
        tags["mlflow.source.git.branch"] = branch
    repo_url = run("config", "--get", "remote.origin.url")
    if repo_url:
        # A private remote may carry inline credentials; these tags are stored
        # server-side and shown in the UI.
        tags["mlflow.source.git.repoURL"] = redact_credentials(repo_url)
    status = run("status", "--porcelain")
    if status is not None:
        tags["mlflow.source.git.dirty"] = "true" if status else "false"
    return tags


def model_code_root(model_name: str, root: str) -> str | None:
    """Locate the directory holding ``model_name``'s source files.

    Registry names do not always match directory names (``AKTQ`` lives in
    ``model/AKT``), so the three-file convention (``<Name>_trainer.py`` and
    friends) is what identifies the directory.

    Args:
        model_name: Registered model name from the run config.
        root: Repository root.

    Returns:
        Absolute directory, or ``None`` when nothing matches.
    """
    model_dir = Path(root) / "model"
    if not model_dir.is_dir():
        return None
    for suffix in ("_trainer.py", "_model.py", "_data.py"):
        target = f"{model_name}{suffix}"
        for entry in sorted(model_dir.iterdir()):
            if entry.is_dir() and (entry / target).is_file():
                return str(entry)
    fallback = model_dir / model_name
    if fallback.is_dir():
        return str(fallback)
    # Variants share their base model's directory (LPKTS -> model/LPKT), so the
    # longest directory name that prefixes the model name wins.
    prefixes = [
        entry
        for entry in sorted(model_dir.iterdir())
        if entry.is_dir() and model_name.startswith(entry.name)
    ]
    if prefixes:
        match = max(prefixes, key=lambda entry: len(entry.name))
        logger.debug(f"Model {model_name!r} has no own files; using {match.name!r}")
        return str(match)
    logger.debug(f"No model directory resolved for {model_name!r}")
    return None


def model_code_hash(model_name: str, root: str) -> str | None:
    """Fingerprint a model's source code, to tell code versions apart.

    Hashes every ``*.py`` under the model's own directory plus the shared
    ``model/layers`` components — the two places a change alters what the model
    computes. Framework code outside ``model/`` is deliberately excluded.

    Args:
        model_name: Registered model name from the run config.
        root: Repository root.

    Returns:
        First 12 hex characters of the digest, or ``None`` when the model
        directory cannot be resolved.
    """
    model_root = model_code_root(model_name, root)
    if model_root is None:
        return None
    bases = [Path(model_root), Path(root) / "model" / "layers"]
    digest = hashlib.sha256()
    files: list[Path] = []
    for base in bases:
        if base.is_dir():
            files.extend(sorted(base.rglob("*.py")))
    unreadable: list[str] = []
    for path in sorted(files):
        try:
            digest.update(str(path.relative_to(root)).encode())
            digest.update(b"\0")
            digest.update(path.read_bytes())
        except (OSError, ValueError) as e:
            # Excluding a file would let two different code versions share one
            # fingerprint, which is the opposite of what this value is for.
            unreadable.append(f"{path}: {e}")
    if unreadable:
        logger.warning(
            f"Model code fingerprint skipped ({len(unreadable)} unreadable file(s), "
            f"first: {unreadable[0]})"
        )
        return None
    return digest.hexdigest()[:12] if files else None


__all__ = ["git_provenance", "model_code_hash", "model_code_root", "repo_root"]
