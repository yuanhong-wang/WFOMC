#!/usr/bin/env python3
"""Cold-process LVE/LJT scaling with a locally rescaled IMDB count reduction.

The engine JAR and CountAdapter remain unchanged. No full-Z float is formed.
Every invocation runs the same native single Probe query; only factor constants
are rescaled, with an explicitly recorded, analytically known correction C.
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
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import statistics
import subprocess
import time


WEIGHTS = tuple(repr(math.exp(theta)) for theta in (1.5, 0.1, 1.3))
SMALL_DOMAINS = (2, 4, 8)
SCALING_DOMAINS = (16, 32, 64, 128, 256)
RESIDUAL_ABS_TOL = 1e-9
LOGZ_ABS_TOL = 1e-7
LOGZ_REL_TOL = 1e-10


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scaled_tables():
    a, b, c = map(float, WEIGHTS)
    return {
        "unary": [value / (1 + a) for value in (a, a, a, 1)] + [0.25] * 4,
        "movie": [value / (2 * b) for value in (b, b, 1, b)] + [0.5] * 4,
        "worked": [value / (2 * c) for value in (1, c, c, c)] + [0.5] * 4,
    }


def analytic_values(n):
    """Oracle uses the original pilot's finite decimal representations of exp.

    Ratios printed in the BLOG tables are rounded to binary64 independently;
    their tiny rounding difference is covered by the stated validation tolerance.
    """
    with localcontext() as context:
        context.prec = 120
        a, b, c = map(Decimal, WEIGHTS)
        kappa = 2 * a / (1 + a)
        rho = (1 + b) * (1 + c) / (4 * b * c)
        log_c = n * (1 + a).ln() + n * n * (4 * b * c).ln()
        residual = n * (1 + kappa * rho ** n).ln()
        log_z = log_c + residual
        return {
            "log_c_decimal": str(log_c),
            "expected_log_odds_decimal": str(residual),
            "expected_log_z_decimal": str(log_z),
            "expected_odds_decimal": str(residual.exp()),
            "kappa_decimal": str(kappa),
            "rho_decimal": str(rho),
        }


def original_z(n):
    with localcontext() as context:
        context.prec = 120
        a, b, c = map(Decimal, WEIGHTS)
        return +(((1 + a) * (4 * b * c) ** n
                  + 2 * a * ((1 + b) * (1 + c)) ** n) ** n)


def brute_original_z(n):
    """Independent labelled-world oracle, including both binary diagonals."""
    with localcontext() as context:
        context.prec = 120
        a, b, c = map(Decimal, WEIGHTS)
        total = Decimal(0)
        for values in itertools.product((False, True), repeat=2 * n + 2 * n * n):
            directors, actors = values[:n], values[n:2 * n]
            movies = values[2 * n:2 * n + n * n]
            worked = values[2 * n + n * n:]
            weight = Decimal(1)
            for x in range(n):
                weight *= a if directors[x] or actors[x] else 1
                for y in range(n):
                    weight *= b if movies[y * n + x] or not directors[x] else 1
                    weight *= c if not worked[x * n + y] or not directors[x] else 1
            total += weight
        return +total


def brute_scaled_z(n, probe):
    """Brute force the actual printed (rounded) tables, independent of oracle."""
    tables = {name: list(map(Decimal, map(repr, table)))
              for name, table in scaled_tables().items()}
    offset = 0 if probe else 4
    with localcontext() as context:
        context.prec = 120
        total = Decimal(0)
        for values in itertools.product((True, False), repeat=2 * n + 2 * n * n):
            directors, actors = values[:n], values[n:2 * n]
            movies = values[2 * n:2 * n + n * n]
            worked = values[2 * n + n * n:]
            weight = Decimal(1)
            for x in range(n):
                d = 0 if directors[x] else 1
                actor = 0 if actors[x] else 1
                weight *= tables["unary"][offset + 2 * d + actor]
                for y in range(n):
                    m = 0 if movies[y * n + x] else 1
                    w = 0 if worked[x * n + y] else 1
                    weight *= tables["movie"][offset + 2 * m + d]
                    weight *= tables["worked"][offset + 2 * w + d]
            total += weight
        return +total


def blog_text(n):
    tables = scaled_tables()
    def table(name):
        return ", ".join(map(repr, tables[name]))
    return (
        "// Original paper IMDB, equivalent count via a numerically scaled Probe mixture.\n"
        "// Boolean order true,false. All ordered X,Y pairs INCLUDE X=Y.\n"
        "// TRUE divides unary/Movie/Worked by (1+a),2b,2c; FALSE Z is 1.\n"
        "// Recover logZ=log(Ptrue/Pfalse)+n*log(1+a)+n^2*log(4bc).\n"
        f"type Person;\nguaranteed Person p[{n}];\n"
        "random Boolean Director(Person);\nrandom Boolean Actor(Person);\n"
        "random Boolean MovieMember(Person, Person);\n"
        "random Boolean WorkedUnder(Person, Person);\nrandom Boolean Probe;\n"
        f"parfactor Person X. MultiArrayPotential[[{table('unary')}]] "
        "(Probe, Director(X), Actor(X));\n"
        f"parfactor Person X, Person Y. MultiArrayPotential[[{table('movie')}]] "
        "(Probe, MovieMember(Y,X), Director(X));\n"
        f"parfactor Person X, Person Y. MultiArrayPotential[[{table('worked')}]] "
        "(Probe, WorkedUnder(X,Y), Director(X));\nquery Probe;\n"
    )


def bounded_run(command, cwd, timeout):
    started = time.perf_counter()
    process = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        output, _ = process.communicate(timeout=timeout)
        status = "process-ok" if process.returncode == 0 else "error"
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        output, _ = process.communicate()
        status = "timeout"
    return {"command": command, "process_status": status,
            "returncode": process.returncode,
            "process_wall_s": time.perf_counter() - started, "stdout": output}


def json_measurement(output):
    records = [json.loads(line) for line in output.splitlines()
               if line.startswith("{") and line.endswith("}")]
    return records[-1] if records else None


def validate_measurement(measurement, case):
    if measurement["z"] is not None or measurement["domain_n"] != -1:
        raise ValueError("The unchanged adapter must not receive an eight-cell n")
    pt, pf = measurement["prob_true"], measurement["prob_false"]
    if not (math.isfinite(pt) and math.isfinite(pf) and pt > 0 and pf > 0):
        raise ValueError("Both native posterior bins must be finite and positive")
    log_odds = math.log(pt) - math.log(pf)
    expected_residual = float(case["expected_log_odds_decimal"])
    log_c = float(case["log_c_decimal"])
    recovered_log_z = log_c + log_odds
    expected_log_z = float(case["expected_log_z_decimal"])
    residual_error = abs(log_odds - expected_residual)
    logz_error = abs(recovered_log_z - expected_log_z)
    posterior_sum_error = abs(pt + pf - 1)
    valid = (measurement["status"] == "ok" and residual_error <= RESIDUAL_ABS_TOL
             and logz_error <= LOGZ_ABS_TOL + LOGZ_REL_TOL * abs(expected_log_z)
             and posterior_sum_error <= 1e-12)
    result = {"recovered_log_odds": log_odds, "recovered_log_z": recovered_log_z,
              "residual_abs_error": residual_error, "logz_abs_error": logz_error,
              "posterior_sum_error": posterior_sum_error, "answer_matches": valid,
              "status": "ok" if valid else "answer_mismatch"}
    if case["n"] in SMALL_DOMAINS:
        # Independent consistency check with the original unscaled pilot count.
        original = float(original_z(case["n"]))
        result["small_original_z_relative_error"] = abs(math.exp(recovered_log_z) / original - 1)
        if result["small_original_z_relative_error"] > 1e-9:
            result.update(answer_matches=False, status="answer_mismatch")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jar", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--tag", default="results-r3")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    output = _output_for(__file__, args.tag)
    output.mkdir(parents=True, exist_ok=False)
    for name in ("models", "logs", "classes", "source-snapshot"):
        (output / name).mkdir()
    for n in (1, 2):
        assert abs(brute_original_z(n) / original_z(n) - 1) < Decimal("1e-110")
        assert brute_scaled_z(n, False) == 1
        assert abs(float(brute_scaled_z(n, True).ln())
                   - float(analytic_values(n)["expected_log_odds_decimal"])) < 1e-12
    original_adapter = root.parents[1] / "CountAdapter.java"
    frozen_adapter = output / "source-snapshot/CountAdapter.java"
    shutil.copyfile(original_adapter, frozen_adapter)
    shutil.copyfile(__file__, output / "source-snapshot/run_imdb_scaled.py")
    compile_command = [str(_javac_executable()), "-cp", str(args.jar), "-d", str(output / "classes"), str(frozen_adapter)]
    compilation = bounded_run(compile_command, root, args.timeout)
    (output / "logs/javac.log").write_text(compilation.pop("stdout"))
    if compilation["process_status"] != "process-ok":
        raise RuntimeError(f"Adapter compilation failed: {compilation}")
    cases = []
    for n in SMALL_DOMAINS + SCALING_DOMAINS:
        model = output / "models" / f"imdb-scaled-n{n}.blog"
        model.write_text(blog_text(n))
        cases.append({"n": n, "model": str(model), "model_sha256": sha(model),
                      "stage": "validation" if n in SMALL_DOMAINS else "scaling",
                      "repetitions": 1 if n in SMALL_DOMAINS else 3,
                      **analytic_values(n)})
    source = args.repo / "models/paper/imdb-worked-under-fo2.mln"
    git_head = subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True).strip()
    git_diff = subprocess.check_output(["git", "-C", str(args.repo), "diff", "--binary", "HEAD"])
    manifest = {
        "task": "IMDB original partition function recovered in log form from a scaled native Probe query",
        "numerical_conditioning_not_algorithm_change": True,
        "factor_semantics": "original MLN weights a=e^1.5,b=e^.1,c=e^1.3; all ordered pairs including diagonals",
        "true_branch_scaling": "unary/(1+a), Movie/(2b), Worked/(2c)",
        "false_branch_scaling": "unary table 1/4, Movie and Worked tables 1/2; false partition=1",
        "recovery": "logZ=log(pt)-log(pf)+n*log(1+a)+n^2*log(4bc)",
        "oracle_residual": "n*log1p(kappa*rho^n), kappa=2a/(1+a), rho=(1+b)(1+c)/(4bc)",
        "oracle_precision_decimal_digits": 120,
        "oracle_bruteforce_checks": [1, 2],
        "residual_abs_tolerance": RESIDUAL_ABS_TOL,
        "logz_abs_tolerance": LOGZ_ABS_TOL, "logz_relative_tolerance": LOGZ_REL_TOL,
        "weights_double_repr": dict(zip(("exp1.5", "exp0.1", "exp1.3"), WEIGHTS)),
        "scaled_tables_double_repr": scaled_tables(),
        "source_mln": str(source), "source_mln_sha256": sha(source),
        "jar": str(args.jar), "jar_sha256": sha(args.jar),
        "adapter_source_snapshot": str(frozen_adapter), "adapter_sha256": sha(frozen_adapter),
        "runner_sha256": sha(__file__), "repo": str(args.repo), "repo_head": git_head,
        "repo_diff_sha256": hashlib.sha256(git_diff).hexdigest(),
        "platform": platform.platform(), "python_version": platform.python_version(),
        "java_version": subprocess.run([str(_java_executable()), "-version"], capture_output=True, text=True).stderr,
        "scope": "fresh process per trial; total_s includes parse+construct+native inference, excludes JVM startup",
        "process_wall_scope": "includes JVM startup and adapter output/validation process costs",
        "java_heap_limit": "1 GiB", "timeout_s": args.timeout,
        "engine_options": {"alpha": 0, "ondemand": False, "parameterised": False},
        "adapter_compilation": compilation, "expected_trials": 36, "cases": cases,
        "environment": {key: os.environ.get(key) for key in ("PATH", "JAVA_HOME", "JAVA_TOOL_OPTIONS")},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    records = []
    with (output / "results.jsonl").open("x") as stream:
        for case in cases:
            if case["stage"] == "scaling" and any(row["status"] != "ok" for row in records
                                                   if row["stage"] == "validation"):
                raise RuntimeError("Small-case validation failed; scaling stage was not started")
            for rep in range(case["repetitions"]):
                for engine in ("lve", "ljt"):
                    key = f"imdb-scaled-n{case['n']}-{engine}-r{rep}"
                    command = [str(_java_executable()), "-Xmx1g", "-cp", str(output / "classes") + os.pathsep
                               + str(args.jar), "CountAdapter", engine, case["model"]]
                    record = bounded_run(command, root, args.timeout)
                    stdout = record.pop("stdout")
                    log = output / "logs" / (key + ".log")
                    log.write_text(stdout)
                    record.update({"key": key, "engine": engine, "rep": rep, "log": str(log), **case})
                    record["status"] = record["process_status"]
                    try:
                        measurement = json_measurement(stdout)
                        record["measurement"] = measurement
                        if record["process_status"] == "process-ok":
                            if measurement is None:
                                record["status"] = "missing_measurement"
                            else:
                                record.update(validate_measurement(measurement, case))
                    except (KeyError, TypeError, ValueError, OverflowError) as error:
                        record.update(status="invalid_answer", validation_error=str(error))
                    records.append(record)
                    stream.write(json.dumps(record, sort_keys=True) + "\n")
                    stream.flush()
                    print(key, record["status"], f"{record['process_wall_s']:.4f}s", flush=True)
    summaries = []
    for case in cases:
        for engine in ("lve", "ljt"):
            cohort = [row for row in records if row["n"] == case["n"] and row["engine"] == engine]
            valid = [row for row in cohort if row["status"] == "ok"]
            item = {"n": case["n"], "engine": engine, "stage": case["stage"],
                    "statuses": [row["status"] for row in cohort], "successful_repetitions": len(valid)}
            for field in ("process_wall_s",):
                item["median_" + field] = statistics.median(row[field] for row in valid) if valid else None
            for field in ("parse_s", "construct_s", "inference_s", "total_s"):
                item["median_" + field] = statistics.median(row["measurement"][field] for row in valid) if valid else None
            for field in ("residual_abs_error", "logz_abs_error", "posterior_sum_error"):
                item["max_" + field] = max((row[field] for row in valid), default=None)
            summaries.append(item)
    summary = {"records": len(records), "expected_trials": 36,
               "all_passed": len(records) == 36 and all(row["status"] == "ok" for row in records),
               "summaries": summaries}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
