#!/usr/bin/env python3
"""Rerun the frozen scout with an explicitly supplied unmodified jar."""

# Resolve the maintained repository paths without depending on the caller's cwd.
import sys as _migration_sys
from pathlib import Path as _MigrationPath
for _migration_parent in _MigrationPath(__file__).resolve().parents:
    if (_migration_parent / "benchmarks/paper/paths.py").is_file():
        _migration_sys.path[:0] = [str(_migration_parent), str(_migration_parent / "src"),
                                   str(_migration_parent / "benchmarks/paper"),
                                   str(_MigrationPath(__file__).resolve().parent)]
        break
from benchmarks.paper.paths import (
    repository_root as _repository_root, python_executable as _python_executable,
    java_executable as _java_executable, javac_executable as _javac_executable,
    lifted_jar as _lifted_jar, paper_root as _paper_root,
)
from importlib import import_module as _migration_import_module
_migration = _migration_import_module("benchmarks.paper.lve-ljt-pilot-20261027.integration")
_output_for = _migration.output_for
_archive_for = _migration.archive_for


from pathlib import Path
import sys

import run_enum_scout as scout


if __name__ == "__main__":
    if "--help" in sys.argv[1:] or "-h" in sys.argv[1:]:
        print("Usage: reproduce.py /absolute/path/fojt.jar [--tag NEW_TAG] [scout options]")
        raise SystemExit(0)
    if len(sys.argv) < 2:
        raise SystemExit("Usage: reproduce.py /absolute/path/fojt.jar [--tag NEW_TAG] [scout options]")
    scout.JAR = Path(sys.argv[1]).resolve(strict=True)
    # Reuse the exact adapter source frozen before the recorded scout, not a
    # possibly changed adapter in the parent pilot directory.
    scout.PROJECT = _migration.PILOT_ROOT / "fixtures/encoding-scout"
    sys.argv = [sys.argv[0]] + sys.argv[2:]
    scout.main()
