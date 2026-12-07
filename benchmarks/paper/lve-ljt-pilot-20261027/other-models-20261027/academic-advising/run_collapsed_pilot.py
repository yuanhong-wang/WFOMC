#!/usr/bin/env python3
"""Separate equivalence-preserving binary-elimination representation diagnostic.

Advises is analytically summed out before native inference, producing one
pairwise potential on six unary bits and Probe. This preprocessing scope is
NOT the original relational encoding, whose failures remain in results-r3.
No engine implementation is changed and no oracle Z is put into a potential.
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
from collections import Counter
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time

import psutil

import run_academic_pilot as base


ROOT = Path(__file__).resolve().parent


def pair_value(probe, fx, hx, lx, fy, hy, ly):
    """Normalized exact marginalization over one originally constrained edge."""
    if not fx or fy:
        return .5
    if not probe:
        return 1.0  # two neutral allowed edge assignments / common scale 2
    source, target = base.area_index(hx, lx), base.area_index(hy, ly)
    penalty = 1 if source == target else 1 / base.MATCH[source]
    return (1 + base.WEIGHTS["edge"] * penalty) / 2


def blog_text(n):
    text = ("// ALTERNATIVE representation: analytically eliminate every Advises atom.\n"
            "// Hard role/area constraints remain bijective Boolean encodings.\n"
            "// Diagonal edge was forced false; its marginalized pair factor is 1.\n"
            "// Divide every pair factor in BOTH Probe branches by 2 (cancels in odds).\n"
            "// Positive-implication baseline B^(n*n) restored outside inference.\n"
            f"type Person;\nguaranteed Person p[{n}];\n"
            "random Boolean Faculty(Person);\nrandom Boolean AreaHigh(Person);\nrandom Boolean AreaLow(Person);\nrandom Boolean Probe;\n")
    text += "parfactor Person X. " + base.potential(["Probe", "Faculty(X)"], lambda probe, faculty:
        base.WEIGHTS["faculty" if faculty else "student"] if probe else 1)
    text += "parfactor Person X. " + base.potential(["Probe", "AreaHigh(X)", "AreaLow(X)"], lambda probe, high, low:
        base.WEIGHTS[base.AREAS[base.area_index(high, low)]] if probe else 1)
    text += "parfactor Person X, Person Y. " + base.potential(
        ["Probe", "Faculty(X)", "AreaHigh(X)", "AreaLow(X)", "Faculty(Y)", "AreaHigh(Y)", "AreaLow(Y)"], pair_value)
    return text + "query Probe;\n"


def collapsed_label_sum(n, probe):
    """Independent exhaustive unary-label sum for n1/2 encoding validation."""
    import itertools
    terms = []
    for labels in itertools.product(range(8), repeat=n):
        value = 1.0
        for label in labels:
            if probe:
                value *= float(base.WEIGHTS["faculty" if label < 4 else "student"] * base.WEIGHTS[base.AREAS[label % 4]])
        for x in labels:
            for y in labels:
                ax, ay = x % 4, y % 4
                value *= float(pair_value(probe, x < 4, ax < 2, ax % 2 == 0,
                                          y < 4, ay < 2, ay % 2 == 0))
        terms.append(value)
    return math.fsum(terms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--jar", type=Path, default=_lifted_jar())
    parser.add_argument("--output", type=Path, default=_output_for(__file__, 'collapsed-results-r3'))
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--memory-gib", type=float, default=4)
    args = parser.parse_args()
    args.repo, output = args.repo.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for name in ("logs", "models", "classes", "source-snapshot"):
        (output / name).mkdir()
    adapter = base.PILOT / "CountAdapter.java"
    frozen_adapter = output / "source-snapshot/CountAdapter.java"
    for source in (adapter, Path(__file__).resolve(), Path(base.__file__).resolve()):
        shutil.copyfile(source, output / "source-snapshot" / source.name)
    checks = []
    for n in (1, 2):
        neutral = collapsed_label_sum(n, False)
        recovered = math.log(collapsed_label_sum(n, True)) + n * n * math.log(2) + base.correction_log(n)
        assert math.isclose(neutral * 2 ** (n * n), base.reference_z(n), rel_tol=1e-14)
        assert abs(recovered - base.rational_summary(base.brute_z(n))["logZ"]) < 1e-10
        checks.append({"n": n, "recovered_logZ": recovered, "reference_after_common_scale": neutral,
                       "brute_logZ": base.rational_summary(base.brute_z(n))["logZ"]})
    compile_command = [str(base.JAVAC), "-cp", str(args.jar), "-d", str(output / "classes"), str(frozen_adapter)]
    compilation = base.bounded(compile_command, output / "logs/javac.log", args.timeout, args.memory_gib)
    if compilation["returncode"] != 0:
        raise RuntimeError(f"Adapter compilation failed: {compilation}")
    cases = []
    for n in (1, 2, 4, 8, 16):
        model = output / "models" / f"academic-collapsed-n{n}.blog"
        started = time.perf_counter()
        model.write_text(blog_text(n))
        generated = time.perf_counter() - started
        cases.append({"n": n, "model": str(model), "model_sha256": base.sha(model),
                      "model_generation_s": generated, "reference_z_exact": str(base.reference_z(n)),
                      "correction_log": base.correction_log(n), "expected_logZ": base.histogram_log_z(n)})
    source_mln = args.repo / "models/paper/academic-advising.mln"
    manifest = {"task": "SEPARATE analytically-collapsed AcademicAdvising native representation diagnostic",
        "not_original_relational_encoding": True, "engines": ["lve", "ljt"],
        "bp_comparator_existing_output": str(_archive_for(__file__, "results-r3/results.jsonl")), "no_bp_reruns": True,
        "original_relational_failures_preserved": str(_archive_for(__file__, "results-r3/results.jsonl")),
        "preprocessing": "sum each original hard-constrained binary Advises(X,Y) exactly; remaining pair potential has six unary bits and Probe; loops forced false before summing",
        "target_pair_before_common_scale": "Faculty(X) and Student(Y): 1+exp(-.4)*(1 if equal areas else 1/exp(match_weight(source_area))); otherwise 1",
        "false_probe_pair_before_common_scale": "2 for Faculty-to-Student pairs, otherwise 1; unary soft weights neutral",
        "common_scale": "divide every ordered-pair factor by 2 in BOTH Probe branches; cancels exactly in posterior odds",
        "recovery": "logZ=log(prob_true)-log(prob_false)+log(reference_z)+n^2*sum log(exp(match_weight)); no oracle partition function in input",
        "reference": "4^n sum_f binomial(n,f)2^(f(n-f)); same hard-constrained neutral original model",
        "scope": "native timing excludes analytic elimination/model generation; per-case model_generation_s reported; compare as a separate representation/preprocessing condition",
        "oracle_checks": checks, "logZ_absolute_tolerance": 1e-7,
        "runner_sha256": base.sha(__file__), "helper_source_sha256": base.sha(base.__file__),
        "jar": str(args.jar), "jar_sha256": base.sha(args.jar), "adapter_sha256": base.sha(adapter),
        "source_mln": str(source_mln), "source_mln_sha256": base.sha(source_mln),
        "repo_head": subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True).strip(),
        "repo_status_porcelain": subprocess.check_output(["git", "-C", str(args.repo), "status", "--porcelain"], text=True).strip(),
        "java": str(base.JAVA), "java_version": subprocess.run([str(base.JAVA), "-version"], capture_output=True, text=True).stderr,
        "python": sys.executable, "platform": platform.platform(), "logical_cpu_count": psutil.cpu_count(),
        "physical_cpu_count": psutil.cpu_count(logical=False), "cpu_affinity": "not set", "calls_serial": True,
        "timeout_s": args.timeout, "rss_limit_gib": args.memory_gib, "java_heap": "1 GiB",
        "repetitions": {"1": 1, "2": 1, "4": 3, "8": 3, "16": 3},
        "cases": cases, "adapter_compilation": compilation}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    stopped, records = {}, []
    with (output / "results.jsonl").open("x") as stream:
        for case in cases:
            n = case["n"]
            for engine in ("lve", "ljt"):
                for rep in range(1 if n in (1, 2) else 3):
                    row = {"n": n, "rep": rep, "engine": engine, "representation": "binary-eliminated",
                           "expected_logZ": case["expected_logZ"]}
                    if engine in stopped:
                        row.update(status="not_attempted", reason=stopped[engine], measurement=None)
                    else:
                        command = [str(base.JAVA), "-Xmx1g", "-cp", str(output / "classes") + os.pathsep + str(args.jar), "CountAdapter", engine, case["model"]]
                        row.update(base.bounded(command, output / "logs" / f"academic-collapsed-n{n}-{engine}-r{rep}.log", args.timeout, args.memory_gib))
                        measure = row["measurement"]
                        if row["status"] == "ok" and measure:
                            try:
                                if measure["z"] is not None:
                                    raise ValueError("Unexpected eight-cell adapter mode")
                                recovered = math.log(measure["prob_true"]) - math.log(measure["prob_false"]) + math.log(base.reference_z(n)) + case["correction_log"]
                                error = abs(recovered - case["expected_logZ"])
                                row.update(recovered_logZ=recovered, logZ_absolute_error=error, answer_matches=error <= 1e-7,
                                           status="ok" if error <= 1e-7 else "answer_mismatch")
                            except (ValueError, TypeError, KeyError, OverflowError) as error:
                                row.update(status="invalid_answer", validation_error=str(error))
                        if row["status"] != "ok":
                            stopped[engine] = f"stop after n={n},r={rep},status={row['status']}; no larger cases"
                    records.append(row)
                    stream.write(json.dumps(row, sort_keys=True) + "\n")
                    stream.flush()
                    print(f"collapsed n={n} {engine} r={rep} {row['status']} wall={row.get('process_wall_s')}", flush=True)
    summaries = []
    for case in cases:
        for engine in ("lve", "ljt"):
            cohort = [row for row in records if row["n"] == case["n"] and row["engine"] == engine]
            valid = [row for row in cohort if row["status"] == "ok"]
            summaries.append({"n": case["n"], "engine": engine, "statuses": [row["status"] for row in cohort],
                "successful_repetitions": len(valid), "median_process_wall_s": statistics.median(row["process_wall_s"] for row in valid) if valid else None,
                "median_inprocess_total_s": statistics.median(row["measurement"]["total_s"] for row in valid) if valid else None,
                "max_logZ_absolute_error": max((row["logZ_absolute_error"] for row in valid), default=None)})
    (output / "summary.json").write_text(json.dumps({"records": len(records), "status_counts": dict(Counter(row["status"] for row in records)), "summaries": summaries}, indent=2) + "\n")


if __name__ == "__main__":
    main()
