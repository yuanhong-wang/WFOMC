#!/usr/bin/env python3
"""Explicitly labelled analytic pair-elimination control, NOT native retained-F.

The released engine still performs all remaining inference. Analytic preparation
is constant-sized: sum the symmetric Boolean friendship pair and combine the
two unary attributes into one four-valued PRV. This is not a new LVE solver.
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


import argparse
from decimal import Decimal, localcontext
from fractions import Fraction
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import run_fs_signed as base

ROOT = Path(__file__).resolve().parent
# Enumeration order is declared below and inspected through the native API.
STATES = ((False, False), (False, True), (True, False), (True, True))


def pair_kernel(left, right):
    smoking, allowed = left
    other_smoking, other_allowed = right
    edge = (Fraction(1) if smoking == other_smoking else 1 / base.WEIGHT)
    return (1 + int(allowed and other_allowed) * edge) / 2


def correction(n):
    return 2 ** math.comb(n, 2) * base.WEIGHT ** (n * n)


def log_c(n):
    with localcontext() as context:
        context.prec = 100
        return +(math.comb(n, 2) * Decimal(2).ln()
                 + n * n * (Decimal(27) / 10).ln())


def model_text(n, include_diagonal=False):
    text = ("// ANALYTIC PAIR-MARGINALIZED CONTROL, not retained-F inference.\n"
            "// J=(Sm,A); NULL forbidden in both branches.\n"
            "// Each ordered-pair potential is the nonnegative sqrt of h/2.\n"
            "type Person;\n" f"guaranteed Person p[{n}];\n"
            "type Joint;\nguaranteed Joint j00,j01,j10,j11;\n"
            "random Boolean Probe;\nrandom Joint J(Person);\n")
    unary = ([-math.sqrt(2), 1, -math.sqrt(2), 1, 0] if include_diagonal
             else [-1, 1, -1, 1, 0]) + [.25] * 4 + [0]
    text += ("parfactor Person X. MultiArrayPotential[[" + ",".join(map(str, unary))
             + "]] (Probe,J(X));\n")
    values = []
    for probe, i, j in itertools.product((True, False), range(5), range(5)):
        value = math.sqrt(float(pair_kernel(STATES[i], STATES[j]))) if probe and i < 4 and j < 4 else 1
        values.append(repr(value))
    declaration = ("parfactor Person X, Person V." if include_diagonal
                   else "parfactor Person X, Person V : X != V.")
    text += (declaration + " MultiArrayPotential[["
             + ",".join(values) + "]] (Probe,J(X),J(V));\nquery Probe;\n")
    return text


def exact_mass(n):
    total = Fraction()
    for assignment in itertools.product(STATES, repeat=n):
        weight = Fraction((-1) ** sum(not a for _, a in assignment))
        for i in range(n):
            for j in range(i + 1, n):
                weight *= pair_kernel(assignment[i], assignment[j])
        total += weight
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="pair-marginalized-scout")
    parser.add_argument("--domains", nargs="+", type=int, default=[2, 3, 4, 6, 8, 12, 16, 24, 32])
    parser.add_argument("--timeout", type=float, default=15)
    parser.add_argument("--include-diagonal", action="store_true",
                        help="Equivalent constraint-free pair representation with unary diagonal correction")
    args = parser.parse_args()
    checks = []
    for n in (2, 3, 4):
        expected = base.BASE.exact_oracle(base.FAMILY, n)
        actual = exact_mass(n) * correction(n)
        if expected != actual:
            raise AssertionError((n, expected, actual))
        checks.append({"n": n, "exact_pair_mass": str(exact_mass(n)), "original_count": str(expected), "exact_match": True})
    output = _output_for(__file__, args.tag)
    output.mkdir(parents=True, exist_ok=False)
    for name in ("models", "stdout", "stderr", "classes", "source-snapshot"):
        (output / name).mkdir()
    for path in (Path(__file__), Path(base.__file__), base.PILOT / "CountAdapter.java", base.HELPER):
        shutil.copyfile(path, output / "source-snapshot" / path.name)
    compiled = subprocess.run([str(_javac_executable()), "-cp", str(base.JAR), "-d", str(output / "classes"),
                               str(output / "source-snapshot/CountAdapter.java")],
                              capture_output=True, text=True, timeout=30)
    (output / "stderr/javac.log").write_text(compiled.stdout + compiled.stderr)
    compiled.check_returncode()
    # Inspect the finite native enum; do not assume NULL is absent or first.
    inspector = base.PILOT / "scaling-20261027/encoding-scout/InspectRange.java"
    inspector_source = inspector.read_text().replace('getType("Cell")', 'getType("Joint")')
    inspector_copy = output / "source-snapshot/InspectRange.java"
    inspector_copy.write_text(inspector_source)
    subprocess.run([str(_javac_executable()), "-cp", str(base.JAR), "-d", str(output / "classes"), str(inspector_copy)], check=True, timeout=30)
    manifest = {"protocol": "analytic pair-eliminated and joint-converted input; NOT native end-to-end retained-F lifting",
                "native_engine_options": {"alpha": 0, "ondemand": False, "parameterised": False, "verbose": False},
                "domains": args.domains, "repetitions": 1, "timeout_s": args.timeout, "heap": "1GiB",
                "correction": "C=2^(n choose 2)*(27/10)^(n^2)", "false_branch_mass": 1,
                "four_joint_states": STATES, "pair_kernel": "(1+1[A and B]*(27/10)^(-1[Sm!=Sm']))/2",
                "ordered_pair_encoding": ("nonnegative sqrt(pair_kernel), all ordered pairs; signed unary divided by sqrt(diagonal kernel)"
                                          if args.include_diagonal else "nonnegative sqrt(pair_kernel), X!=V; native binary64"),
                "count_validation": "exact reference and log odds absolute error <=1e-8; every accepted answer checked",
                "preparation": "analytic binary-pair summation and unary joint conversion outside native engine; model generation separately recorded; no domain grounding",
                "correctness_checks": checks, "jar_sha256": base.sha(base.JAR), "runner_sha256": base.sha(__file__),
                "adapter_sha256": base.sha(base.PILOT / "CountAdapter.java"), "frozen_base_runner_sha256": base.sha(base.__file__)}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    stopped, rows = {}, []
    with (output / "results.jsonl").open("x") as stream:
        for n in args.domains:
            generated = time.perf_counter()
            model = output / "models" / f"fs-pair-marginalized-n{n}.blog"
            model.write_text(model_text(n, args.include_diagonal))
            generation_s = time.perf_counter() - generated
            if n == args.domains[0]:
                inspected = subprocess.run([str(_java_executable()), "-cp", str(output / "classes") + os.pathsep + str(base.JAR), "InspectRange", str(model)],
                                           capture_output=True, text=True, timeout=10)
                (output / "native-range.json").write_text(inspected.stdout)
                inspected.check_returncode()
                actual_range = json.loads(inspected.stdout)
                if (actual_range["range"][:4] != ["j00", "j01", "j10", "j11"]
                        or actual_range["null_index"] != 4 or actual_range["size"] != 5):
                    raise RuntimeError("Native enum range differs from serialized table layout")
            # Do not spend time computing a larger oracle after all native paths failed.
            oracle = base.BASE.rational_summary(base.BASE.exact_oracle(base.FAMILY, n)) if len(stopped) < 2 else None
            for engine in ("lve", "ljt"):
                key = f"pair-n{n}-{engine}"
                row = {"n": n, "engine": engine, "representation": "analytic-pair-marginalized", "model": str(model),
                       "model_sha256": base.sha(model), "model_generation_s": generation_s}
                if engine in stopped:
                    row.update(status="not_attempted", reason=stopped[engine])
                else:
                    command = [str(base.JAVA), "-Xmx1g", "-cp", str(output / "classes") + os.pathsep + str(base.JAR),
                               "CountAdapter", engine, str(model)]
                    row.update(base.bounded(command, output / "stdout" / (key + ".log"), output / "stderr" / (key + ".log"), args.timeout))
                    if row["process_status"] == "process_ok":
                        measurement = row["measurement"]
                        pt, pf = (measurement.get("prob_true"), measurement.get("prob_false")) if measurement else (None, None)
                        if pt is None or pf is None or pt <= 0 or pf <= 0:
                            row.update(status="invalid_posterior")
                        else:
                            expected = float(Decimal(oracle["log_z_decimal"]) - log_c(n))
                            observed = math.log(pt) - math.log(pf)
                            error = abs(expected - observed)
                            row.update(status="ok" if error <= 1e-8 else "answer_mismatch", oracle=oracle,
                                       expected_log_odds=expected, observed_log_odds=observed, log_odds_absolute_error=error)
                    if row["status"] != "ok":
                        stopped[engine] = f"{key}: {row['status']}"
                rows.append(row)
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                print(key, row["status"], flush=True)
    (output / "summary.json").write_text(json.dumps({"records": rows, "native_lifting": "requires separate actual operator diagnostic"}, indent=2) + "\n")


if __name__ == "__main__":
    main()
