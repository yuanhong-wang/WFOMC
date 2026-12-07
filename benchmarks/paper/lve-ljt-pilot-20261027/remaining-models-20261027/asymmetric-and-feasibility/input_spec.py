"""Exact Cell Asymmetric input transcribed from the paper supplement."""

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


import re


EDGES = ((1, 2), (1, 5), (1, 6), (1, 7), (2, 4), (2, 5), (2, 7),
         (3, 4), (3, 5), (3, 7), (4, 6), (4, 7), (5, 7), (5, 8),
         (6, 7), (6, 8), (7, 8))


def validate_supplement(path):
    section = path.read_text().split("Cell asymmetric &", 1)[1].split("\\bottomrule", 1)[0]
    found = tuple((int(i), int(j)) for i, j in re.findall(r"(\d+)\\!-\\!(\d+)", section))
    assert found == EDGES, (found, EDGES)
    assert len(set(EDGES)) == 17 and all(1 <= i < j <= 8 for i, j in EDGES)
