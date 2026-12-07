#!/usr/bin/env python3
"""Supply only the missing input graph to the frozen, existing BP pilot worker."""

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


import argparse
import importlib.util
from pathlib import Path

from input_spec import EDGES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-worker", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--n", type=int, required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("frozen_bp_worker", args.base_worker)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    original_input = base.model_spec

    def model_spec(family):
        if family == "asymmetric":
            return 8, tuple((i - 1, j - 1) for i, j in EDGES)
        return original_input(family)

    base.model_spec = model_spec
    return base.main(["--repo-root", str(args.repo), "--family", "asymmetric", "--domain", str(args.n)])


if __name__ == "__main__":
    raise SystemExit(main())
