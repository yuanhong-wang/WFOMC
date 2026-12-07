#!/usr/bin/env python3
"""Exact BP-DP pilot from scalar cell weights/R, not logical cell compilation.

Each invocation is one cold process. total_s includes production decomposition
search, local tables, plan materialization, and numerical evaluation. Imports,
argument parsing, scalar model construction, validation, and serialization are
reported separately or excluded. The caller should also retain process wall time.
"""
from __future__ import annotations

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


import time
SCRIPT_STARTED = time.perf_counter()

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
from itertools import product
import json
from math import factorial
from pathlib import Path
import platform
import subprocess
import sys


def model_spec(family):
    """Paper's eight-cell typed relation graphs; colours are optional controls."""
    family = family.removeprefix("typed-").removesuffix("-relation-k8")
    if family in ("colours4", "colors4", "colours5", "colors5"):
        p = int(family[-1])
        return p, tuple((i, j) for i in range(p) for j in range(i + 1, p))
    p = 8
    if family == "path":
        edges = tuple((i, i + 1) for i in range(p - 1))
    elif family == "tree":
        edges = tuple(((i - 1) // 2, i) for i in range(1, p))
    elif family == "cycle":
        edges = tuple((i, i + 1) for i in range(p - 1)) + ((0, p - 1),)
    else:
        raise ValueError(f"unsupported scalar pilot family: {family}")
    return p, edges


def brute_force(p, edges, n):
    """Sum 2^m over complete assignments of the n labelled objects to p cells."""
    allowed = {tuple(sorted(edge)) for edge in edges}
    answer = 0
    for labels in product(range(p), repeat=n):
        m = sum(tuple(sorted((labels[i], labels[j]))) in allowed
                for i in range(n) for j in range(i + 1, n))
        answer += 1 << m
    return answer


def histogram_sum(p, edges, n):
    """Independent exact master sum, with labelled-object multinomial factors."""
    fact = tuple(factorial(k) for k in range(n + 1))

    def counts(remaining, slots):
        if slots == 1:
            yield (remaining,)
        else:
            for first in range(remaining + 1):
                for rest in counts(remaining - first, slots - 1):
                    yield (first,) + rest

    answer = 0
    for k in counts(n, p):
        denominator = 1
        for count in k:
            denominator *= fact[count]
        exponent = sum(k[i] * k[j] for i, j in edges)
        answer += fact[n] // denominator * (1 << exponent)
    return answer


def ordinary_widths(tree, matrix):
    """Recompute theorem widths after balanced expansion of any macro blocks."""
    p = len(matrix)
    d = q = 0

    def dimension(members):
        outside = [j for j in range(p) if j not in members]
        return len({tuple(matrix[i][j] for j in outside) for i in members})

    def balanced(members):
        nonlocal d, q
        d = max(d, dimension(members))
        if len(members) > 1:
            middle = len(members) // 2
            left, right = members[:middle], members[middle:]
            q = max(q, dimension(left) + dimension(right))
            balanced(left)
            balanced(right)

    def visit(index):
        nonlocal d, q
        node = tree.nodes[index]
        d = max(d, dimension(node.members))
        if node.kind.value == "join":
            left, right = tree.nodes[node.left], tree.nodes[node.right]
            q = max(q, dimension(left.members) + dimension(right.members))
            visit(node.left)
            visit(node.right)
        else:
            balanced(tuple(sorted(node.members)))

    visit(tree.root)
    return d, q


def provenance(repo):
    def git(*args):
        return subprocess.check_output(("git", *args), cwd=repo, text=True).strip()

    paths = ("src/wfomc/arithmetic.py", "src/wfomc/algo/boundary_profile/plan.py",
             "src/wfomc/algo/boundary_profile/input.py",
             "src/wfomc/algo/boundary_profile/kernel.py")
    return {"repo_root": str(repo), "git_sha": git("rev-parse", "HEAD"),
            "git_status_porcelain": git("status", "--porcelain"),
            "git_diff_sha256": hashlib.sha256(git("diff", "HEAD").encode()).hexdigest(),
            "source_sha256": {path: hashlib.sha256((repo / path).read_bytes()).hexdigest()
                              for path in paths},
            "worker_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "python": sys.version, "python_executable": sys.executable,
            "platform": platform.platform()}


def run_case(args, api):
    ArithmeticBackend, ArithmeticContext, Component, tables, build, materialize, evaluate = api
    setup_started = time.perf_counter()
    p, edges = model_spec(args.family)
    allowed = {tuple(sorted(edge)) for edge in edges}
    scalar_matrix = tuple(tuple(2 if tuple(sorted((i, j))) in allowed else 1
                                for j in range(p)) for i in range(p))
    arithmetic = ArithmeticContext(ArithmeticBackend.FMPQ)
    weights = tuple(arithmetic.one() for _ in range(p))
    matrix = tuple(tuple(arithmetic.from_int(value) for value in row) for row in scalar_matrix)
    model_creation_s = time.perf_counter() - setup_started

    total_started = time.perf_counter()
    started = time.perf_counter()
    tree = build(weights, matrix, arithmetic, planner_strategy="auto")
    search_s = time.perf_counter() - started
    started = time.perf_counter()
    w_tables = tables(weights, matrix, args.domain, arithmetic)
    local_tables_s = time.perf_counter() - started
    component = Component(cell_weights=weights, w_tables=w_tables, r_matrix=matrix,
                          graph_weight=arithmetic.one())
    started = time.perf_counter()
    plan = materialize(tree, component, args.domain, arithmetic)
    materialization_s = time.perf_counter() - started
    started = time.perf_counter()
    value, stats = evaluate(component, plan, args.domain, arithmetic)
    dp_s = time.perf_counter() - started
    total_s = time.perf_counter() - total_started

    # Everything below is outside the reported numerical evaluation interval.
    validation_started = time.perf_counter()
    if args.domain <= 4 or args.verify:
        direct = brute_force(p, edges, args.domain)
        histogram = histogram_sum(p, edges, args.domain)
        if not (value == direct == histogram):
            raise AssertionError(f"answers disagree: BP={value}, labels={direct}, histogram={histogram}")
        validation = {"performed": True, "label_enumeration": str(direct),
                      "histogram_sum": str(histogram), "all_equal": True}
    else:
        validation = {"performed": False, "reason": "independent enumeration restricted to tiny n"}
    validation_s = time.perf_counter() - validation_started
    d, q = ordinary_widths(tree, scalar_matrix)
    return {"family": args.family, "domain_size": args.domain,
            "measurement_scope": "post-cell-compilation scalar W,R evaluation; includes decomposition search; not end-to-end logical WFOMC",
            "arithmetic": "exact FMPQ", "cell_weights": [1] * p,
            "interaction_edges": edges, "p": p, "d": d, "q": q,
            "width_definition": "ordinary binary widths; specialized blocks expanded by sorted balanced splits",
            "implementation_bp_width": tree.bp_width, "implementation_join_width": tree.join_width,
            "node_kind_counts": dict(Counter(node.kind.value for node in tree.nodes)),
            "strategy": tree.strategy, "value_exact": str(value),
            "value_sha256": hashlib.sha256(str(value).encode()).hexdigest(),
            "model_creation_s": model_creation_s, "search_s": search_s,
            "local_tables_s": local_tables_s, "materialization_s": materialization_s,
            "dp_s": dp_s, "total_s": total_s,
            "unattributed_numerical_overhead_s": total_s - search_s - local_tables_s - materialization_s - dp_s,
            "stats": asdict(stats), "validation": validation, "validation_s": validation_s}


def main(argv=None):
    parsing_started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=_repository_root())
    parser.add_argument("--family", default="path")
    parser.add_argument("--domain", "--domain-size", dest="domain", type=int, default=4)
    parser.add_argument("--verify", action="store_true", help="also enumerate n<=6 independently")
    parser.add_argument("--self-test", action="store_true", help="verify path/tree/cycle at n=2,4")
    args = parser.parse_args(argv)
    args.repo_root = args.repo_root.resolve()
    if args.domain < 0 or (args.verify and args.domain > 6):
        parser.error("domain must be nonnegative; --verify is restricted to n<=6")
    model_spec(args.family)
    parse_s = time.perf_counter() - parsing_started
    imports_started = time.perf_counter()
    sys.path[:0] = [str(args.repo_root / "src"), str(args.repo_root)]
    from wfomc.arithmetic import ArithmeticBackend, ArithmeticContext
    from wfomc.algo.boundary_profile.input import BoundaryProfileComponent, local_weight_tables
    from wfomc.algo.boundary_profile.plan import build_boundary_profile_tree, materialize_boundary_profile_plan
    from wfomc.algo.boundary_profile.kernel import evaluate_boundary_profile
    imports_s = time.perf_counter() - imports_started
    api = (ArithmeticBackend, ArithmeticContext, BoundaryProfileComponent, local_weight_tables,
           build_boundary_profile_tree, materialize_boundary_profile_plan, evaluate_boundary_profile)
    if args.self_test:
        records = []
        for family in ("path", "tree", "cycle"):
            for n in (2, 4):
                args.family, args.domain = family, n
                records.append(run_case(args, api))
        result = {"self_test": True, "tests": len(records), "all_equal": True, "records": records}
    else:
        result = run_case(args, api)
    result.update(argument_parsing_s=parse_s, production_import_s=imports_s,
                  elapsed_before_provenance_s=time.perf_counter() - SCRIPT_STARTED,
                  provenance=provenance(args.repo_root))
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
