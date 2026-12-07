#!/usr/bin/env python3
"""One cold, original-source WebKB BP evaluation with exact result audit."""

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
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--exact-output", type=Path, required=True)
    args = parser.parse_args()
    sys.set_int_max_str_digits(0)
    sys.path.insert(0, str(args.repo / "src"))
    from wfomc import AlgoName, Domain, parse_mln_problem_file, solve

    started = time.perf_counter()
    parsed = parse_mln_problem_file(args.repo / "models/paper/webkb-link-classification.mln")
    parsing_finished = time.perf_counter()
    result = solve(parsed.problem, Domain.of_size(args.n), algo=AlgoName.BOUNDARY_PROFILE)
    solving_finished = time.perf_counter()
    value = result.constant_value()
    if not isinstance(value, Fraction) or value <= 0:
        raise RuntimeError("Expected a positive exact rational WebKB partition")
    exact = str(value)
    args.exact_output.write_text(exact + "\n")
    log_z = math.log(value.numerator) - math.log(value.denominator)
    print(json.dumps({"status": "ok", "engine": "bp", "n": args.n,
                      "parse_s": parsing_finished - started,
                      "solve_s": solving_finished - parsing_finished,
                      "total_s": solving_finished - started,
                      "log_z": log_z, "exact_value_sha256": hashlib.sha256(exact.encode()).hexdigest(),
                      "exact_output": str(args.exact_output),
                      "numerator_bits": value.numerator.bit_length(),
                      "denominator_bits": value.denominator.bit_length(),
                      "arithmetic": "exact Fraction from production FLINT result"}))


if __name__ == "__main__":
    main()
