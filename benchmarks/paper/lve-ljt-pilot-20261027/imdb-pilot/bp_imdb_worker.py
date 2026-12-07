#!/usr/bin/env python3
"""One cold BP-DP evaluation of the paper's original three-clause IMDB MLN."""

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
import json
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--n", type=int, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from wfomc import AlgoName, Domain, parse_mln_problem_file, solve

    source = args.repo / "models/paper/imdb-worked-under-fo2.mln"
    started = time.perf_counter()
    problem = parse_mln_problem_file(source)
    parsed = time.perf_counter()
    answer = solve(problem.problem, Domain.of_size(args.n), algo=AlgoName.BOUNDARY_PROFILE)
    solved = time.perf_counter()
    value = answer.constant_value()
    if value is None:
        raise RuntimeError("IMDB result was not constant")
    print(json.dumps({
        "engine": "bp", "status": "ok", "n": args.n,
        "parse_s": parsed - started, "solve_s": solved - parsed,
        "total_s": solved - started, "value_exact": str(value), "z": float(value),
        "scope": "original MLN input; solve includes compilation and decomposition search",
    }))


if __name__ == "__main__":
    main()
