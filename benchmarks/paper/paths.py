"""Portable, side-effect-free paths for paper experiments.

Configuration is read on each call so explicit CLI/environment settings also
reach child processes. No resolver creates directories, downloads binaries, or
launches external commands. Historical evidence is never rewritten here.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import sys


LIFTED_JAR_SHA256 = "1651dc05d96c74a50c74f5b0e69386e521725afb0dcec07b8b8aa44ed1341d14"


def paper_root() -> Path:
    return Path(__file__).resolve().parent


def _configured(name: str, default: Path | str) -> Path:
    return Path(os.environ.get(name) or default).expanduser()


def repository_root() -> Path:
    configured = os.environ.get("WFOMC_REPO")
    if configured:
        return Path(configured).expanduser().resolve()
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (parent / "src/wfomc").is_dir():
            return parent
    raise RuntimeError("Cannot locate the WFOMC checkout; set WFOMC_REPO or --repo.")


def python_executable() -> Path:
    return _configured("WFOMC_PYTHON", sys.executable)


def _java_tool(name: str, variable: str) -> Path:
    if os.environ.get(variable):
        return Path(os.environ[variable]).expanduser()
    if os.environ.get("JAVA_HOME"):
        return Path(os.environ["JAVA_HOME"]).expanduser() / "bin" / name
    return Path(shutil.which(name) or name)


def java_executable() -> Path:
    return _java_tool("java", "WFOMC_JAVA")


def javac_executable() -> Path:
    return _java_tool("javac", "WFOMC_JAVAC")


def lifted_jar() -> Path:
    return _configured("WFOMC_LIFTED_JAR", repository_root() / ".cache/wfomc/lifted/fojt.jar").absolute()


def output_root() -> Path:
    return _configured("WFOMC_PAPER_OUTPUT", repository_root() / "benchmark-results/paper/runs").absolute()


def artifact_root(required: bool = False) -> Path:
    root = _configured("WFOMC_PAPER_ARCHIVE", repository_root() / "benchmark-results/paper/archive").absolute()
    if required and not root.is_dir():
        raise FileNotFoundError(
            f"Historical experiment artifacts are not available at {root}; "
            "set WFOMC_PAPER_ARCHIVE or --archive-root to the directory "
            "containing the unchanged artifact tree."
        )
    return root


def artifact_path(relative: str | Path, required: bool = True) -> Path:
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Historical artifact paths must be relative and cannot escape the archive root.")
    path = artifact_root(required=required) / relative
    if required and not path.exists():
        raise FileNotFoundError(f"Missing historical artifact: {path}")
    return path


def validate_repository(path: Path) -> None:
    if not (path / "pyproject.toml").is_file() or not (path / "src/wfomc").is_dir():
        raise ValueError(f"Not a WFOMC checkout: {path}")


def validate_executable(path: Path, label: str) -> None:
    candidate = shutil.which(str(path))
    if candidate is None and not (path.is_file() and os.access(path, os.X_OK)):
        raise FileNotFoundError(f"Missing {label} executable: {path}; configure its path explicitly.")


def validate_lifted_jar(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing pinned LVE/LJT JAR: {path}; set WFOMC_LIFTED_JAR or --jar. "
            "See benchmarks/README.md for the upstream URL and checksum."
        )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != LIFTED_JAR_SHA256:
        raise ValueError(f"LVE/LJT JAR checksum mismatch: expected {LIFTED_JAR_SHA256}, got {digest}")


def validate_output(path: Path, repo: Path | None = None, archive: Path | None = None) -> None:
    """Protect source/evidence trees without creating or deleting anything."""
    path = path.expanduser().resolve()
    repo = (repo or repository_root()).resolve()
    archive = (archive or artifact_root()).resolve()
    actual_checkout = Path(__file__).resolve().parents[2]
    protected = [root / name for root in {repo, actual_checkout}
                 for name in ("src", "benchmarks", "tests", "models", "docs", ".git")]
    if path == repo or any(path == root or path.is_relative_to(root) for root in protected):
        raise ValueError(f"Experiment output must not overwrite repository sources: {path}")
    if path == archive or path.is_relative_to(archive):
        raise ValueError(f"Experiment output must not overwrite historical evidence: {path}")
