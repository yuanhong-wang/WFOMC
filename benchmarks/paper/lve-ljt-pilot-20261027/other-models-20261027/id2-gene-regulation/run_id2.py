#!/usr/bin/env python3
"""Bounded native LVE/LJT versus original-input exact BP ID2 pilot."""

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
import sys
import time


ROOT = Path(__file__).resolve().parent
WEIGHT = math.exp(1.0)
EXACT_WEIGHT = Fraction(WEIGHT)
DOMAINS = (1, 2, 4, 8, 16)
ENGINES = ("lve", "ljt", "bp")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rational_summary(value):
    if not isinstance(value, Fraction) or value <= 0:
        raise ValueError("Expected a positive exact Fraction")
    digest = hashlib.sha256()
    for integer in (value.numerator, value.denominator):
        payload = integer.to_bytes((integer.bit_length() + 7) // 8, "big")
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    with localcontext() as context:
        context.prec = 100
        log_z = Decimal(value.numerator).ln() - Decimal(value.denominator).ln()
    return {"value_sha256": digest.hexdigest(), "numerator_bits": value.numerator.bit_length(),
            "denominator_bits": value.denominator.bit_length(), "log_z_decimal": str(log_z)}


def exact_oracle(n):
    """Four source-(L,N)-group conditioning, independently derived from clauses.

    z00,z01,z11 sum Regulates for an ordered pair with zero, one, two active
    implication antecedents. P and C occur only at the target, so integrate
    those two bits separately for each target after fixing the four L,N counts.
    Diagonal pairs are included in the same product, without exclusions.
    """
    e = EXACT_WEIGHT
    z0, z1, z2 = 2 * e * e, e * e + e, e * e + 1
    powers = [[z ** k for k in range(n + 1)] for z in (z0, z1, z2)]
    factorial = [math.factorial(k) for k in range(n + 1)]
    total = Fraction(0)
    for m00 in range(n + 1):
        for m01 in range(n - m00 + 1):
            for m10 in range(n - m00 - m01 + 1):
                m11 = n - m00 - m01 - m10
                n0, n1 = m00 + m10, m01 + m11
                l0, l1 = m00 + m01, m10 + m11
                none = powers[0][n]
                by_n = powers[0][n0] * powers[1][n1]
                by_l = powers[0][l0] * powers[1][l1]
                both = powers[0][m00] * powers[1][m01 + m10] * powers[2][m11]
                f0, f1 = 2 * (none + by_n), none + by_n + by_l + both
                mult = factorial[n] // (factorial[m00] * factorial[m01]
                                        * factorial[m10] * factorial[m11])
                total += mult * f0 ** l0 * f1 ** l1
    return total


def brute_original(n):
    """Full original five-unary-plus-binary labelled-world enumeration."""
    e = EXACT_WEIGHT
    counts = [0] * (2 * n * n + 1)
    for bits in itertools.product((False, True), repeat=5 * n + n * n):
        level, other = bits[:n], bits[n:2 * n]
        if any(level[x] == other[x] for x in range(n)):
            continue
        plasma, cell, negative = bits[2 * n:3 * n], bits[3 * n:4 * n], bits[4 * n:5 * n]
        regulates = bits[5 * n:]
        satisfied = 0
        for x in range(n):
            for y in range(n):
                r = regulates[x * n + y]
                satisfied += not (plasma[y] and level[y] and level[x]) or r
                satisfied += not (cell[y] and negative[x]) or r
        counts[satisfied] += 1
    return sum((count * e ** degree for degree, count in enumerate(counts)), Fraction(0))


def oracle_case(n):
    started = time.perf_counter()
    value = exact_oracle(n)
    summary = rational_summary(value)
    with localcontext() as context:
        context.prec = 100
        e = Decimal(EXACT_WEIGHT.numerator) / Decimal(EXACT_WEIGHT.denominator)
        log_c = n * Decimal(16).ln() + n * n * (2 * e * e).ln()
        log_z = Decimal(summary["log_z_decimal"])
        residual = log_z - log_c
    return {"n": n, "stage": "validation" if n <= 2 else "scaling",
            "repetitions": 1 if n <= 2 else 3,
            "oracle_exact_hash": summary["value_sha256"],
            "oracle_numerator_bits": summary["numerator_bits"],
            "oracle_denominator_bits": summary["denominator_bits"],
            "expected_log_z_decimal": summary["log_z_decimal"],
            "log_c_decimal": str(log_c), "expected_log_odds_decimal": str(residual),
            "oracle_s": time.perf_counter() - started}


def table_values(kind):
    values = []
    count = 5 if kind == "rule1" else 4
    for bits in itertools.product((True, False), repeat=count):
        probe, *terms = bits
        if kind == "rule1":
            plasma_y, level_y, level_x, regulates = terms
            antecedent = plasma_y and level_y and level_x
        else:
            cell_y, negative_x, regulates = terms
            antecedent = cell_y and negative_x
        values.append(1.0 / WEIGHT if probe and antecedent and not regulates else 1.0)
    return values


def blog_text(n):
    def table(kind):
        return ", ".join(map(repr, table_values(kind)))
    return (
        "// Original ID2 two soft rules; Other=not Level3 is a bijective hard-rule elimination.\n"
        "// Four free unary attributes, all ordered Regulates pairs INCLUDING diagonals.\n"
        "// Common unary and Regulates weights 1/2; true rule factors phi/exp(1), false=1.\n"
        "// falseZ=1; C=16^n*(2*exp(1)^2)^(n^2); logZ=log(pt)-log(pf)+log(C).\n"
        f"type Gene;\nguaranteed Gene g[{n}];\n"
        "random Boolean SiID2Level3(Gene);\nrandom Boolean PlasmaMembrane(Gene);\n"
        "random Boolean CellProliferation(Gene);\n"
        "random Boolean NegativeRegulationCellProliferation(Gene);\n"
        "random Boolean Regulates(Gene,Gene);\nrandom Boolean Probe;\n"
        + "".join("parfactor Gene X. MultiArrayPotential[[0.5,0.5]] (" + pred + "(X));\n"
                  for pred in ("SiID2Level3", "PlasmaMembrane", "CellProliferation",
                               "NegativeRegulationCellProliferation"))
        + "parfactor Gene X, Gene Y. MultiArrayPotential[[0.5,0.5]] (Regulates(X,Y));\n"
        + f"parfactor Gene X, Gene Y. MultiArrayPotential[[{table('rule1')}]] "
        "(Probe, PlasmaMembrane(Y), SiID2Level3(Y), SiID2Level3(X), Regulates(X,Y));\n"
        + f"parfactor Gene X, Gene Y. MultiArrayPotential[[{table('rule2')}]] "
        "(Probe, CellProliferation(Y), NegativeRegulationCellProliferation(X), Regulates(X,Y));\n"
        "query Probe;\n"
    )


def bp_worker(args):
    sys.path.insert(0, str(args.repo / "src"))
    from wfomc import AlgoName, AlgoOptions, Domain, WeightOptions, compile_problem, parse_mln_problem_file, solve
    source = args.repo / "models/paper/id2-gene-regulation.mln"
    started = time.perf_counter()
    instance = parse_mln_problem_file(source)
    parsed = time.perf_counter()
    options = AlgoOptions(weight_options=WeightOptions(precision="exact"))
    compiled = compile_problem(instance.problem, algo=AlgoName.BOUNDARY_PROFILE, options=options)
    compiled_at = time.perf_counter()
    answer = solve(compiled, Domain.of_size(args.n), algo=AlgoName.BOUNDARY_PROFILE)
    solved = time.perf_counter()
    result = rational_summary(answer.constant_value())
    print(json.dumps({"engine": "bp", "status": "ok", "n": args.n,
                      "parse_s": parsed - started, "logical_compile_s": compiled_at - parsed,
                      "solve_s": solved - parsed, "inference_s": solved - compiled_at,
                      "total_s": solved - started, **result,
                      "arithmetic": "exact FMPQ selected for nonsymbolic rational MLN weights",
                      "input": "unchanged original ID2 MLN including hard Other/Level3 constraint",
                      "scope": "cold parse+logical compile+production solve including tree search; imports/result hash excluded"}), flush=True)


def bounded(command, log, timeout, memory_gib, env):
    import psutil
    started = time.perf_counter()
    peak = 0
    termination = None
    with log.open("x") as stream:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        monitored = psutil.Process(process.pid)
        while process.poll() is None:
            try:
                processes = [monitored] + monitored.children(recursive=True)
                rss = sum(child.memory_info().rss for child in processes if child.is_running())
                peak = max(peak, rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            if peak > memory_gib * 1024 ** 3:
                termination = "memory"
            elif time.perf_counter() - started > timeout:
                termination = "timeout"
            if termination:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                break
            time.sleep(.02)
        process.wait()
    measurement = None
    for line in log.read_text().splitlines():
        if line.startswith("{") and line.endswith("}"):
            measurement = json.loads(line)
    status = termination or ("error" if process.returncode else "process-ok")
    return {"command": command, "process_status": status, "returncode": process.returncode,
            "process_wall_s": time.perf_counter() - started, "peak_rss_bytes": peak,
            "log": str(log), "measurement": measurement}


def validate(measurement, case, engine):
    expected_log_z = float(case["expected_log_z_decimal"])
    if engine == "bp":
        measured_log_z = float(measurement["log_z_decimal"])
        valid = measurement["value_sha256"] == case["oracle_exact_hash"]
        return {"answer_matches": valid, "status": "ok" if valid else "answer_mismatch",
                "exact_hash_matches": valid,
                "logz_abs_error": abs(measured_log_z - expected_log_z)}
    if measurement["z"] is not None or measurement["domain_n"] != -1:
        raise ValueError("Adapter must not receive an eight-cell n")
    pt, pf = measurement["prob_true"], measurement["prob_false"]
    if not (math.isfinite(pt) and math.isfinite(pf) and pt > 0 and pf > 0):
        raise ValueError("Both posterior bins must be finite and positive")
    log_odds = math.log(pt) - math.log(pf)
    recovered = log_odds + float(case["log_c_decimal"])
    residual_error = abs(log_odds - float(case["expected_log_odds_decimal"]))
    logz_error = abs(recovered - expected_log_z)
    posterior_error = abs(pt + pf - 1)
    valid = (measurement["status"] == "ok" and residual_error <= 1e-8
             and logz_error <= 1e-7 + 1e-10 * abs(expected_log_z) and posterior_error <= 1e-12)
    return {"answer_matches": valid, "status": "ok" if valid else "answer_mismatch",
            "recovered_log_odds": log_odds, "recovered_log_z": recovered,
            "residual_abs_error": residual_error, "logz_abs_error": logz_error,
            "posterior_sum_error": posterior_error}


def summarize(records):
    summary = []
    for n in DOMAINS:
        for engine in ENGINES:
            cohort = [row for row in records if row["n"] == n and row["engine"] == engine]
            valid = [row for row in cohort if row["status"] == "ok"]
            item = {"n": n, "engine": engine, "statuses": [row["status"] for row in cohort],
                    "successful_repetitions": len(valid)}
            item["median_process_wall_s"] = statistics.median(row["process_wall_s"] for row in valid) if valid else None
            for field in ("parse_s", "inference_s", "total_s"):
                item["median_" + field] = statistics.median(row["measurement"][field] for row in valid) if valid else None
            item["max_peak_rss_bytes"] = max((row.get("peak_rss_bytes", 0) for row in cohort), default=0)
            summary.append(item)
    return {"planned_slots": len(records), "attempted_slots": sum(row["status"] != "not_attempted" for row in records),
            "successful_slots": sum(row["status"] == "ok" for row in records), "summaries": summary}


def controller(args):
    output = _output_for(__file__, args.tag)
    output.mkdir(parents=True, exist_ok=False)
    for name in ("logs", "models", "classes", "source-snapshot"):
        (output / name).mkdir()
    # Exact independent original-world checks, before running any backend.
    checks = []
    for n in (1, 2):
        brute, conditioned = brute_original(n), exact_oracle(n)
        if brute != conditioned:
            raise RuntimeError(f"Independent n={n} oracle disagreement")
        checks.append({"n": n, "exact_match": True, **rational_summary(brute)})
    cases = [oracle_case(n) for n in DOMAINS]
    for case in cases:
        model = output / "models" / f"id2-n{case['n']}.blog"
        model.write_text(blog_text(case["n"]))
        case.update(model=str(model), model_sha256=sha(model))
    source = args.repo / "models/paper/id2-gene-regulation.mln"
    adapter_source = ROOT.parents[1] / "CountAdapter.java"
    frozen_adapter = output / "source-snapshot/CountAdapter.java"
    shutil.copyfile(adapter_source, frozen_adapter)
    shutil.copyfile(__file__, output / "source-snapshot/run_id2.py")
    shutil.copyfile(source, output / "source-snapshot/id2-gene-regulation.mln")
    compile_command = [str(_javac_executable()), "-cp", str(args.jar), "-d", str(output / "classes"), str(frozen_adapter)]
    compilation = subprocess.run(compile_command, text=True, capture_output=True, timeout=30)
    (output / "logs/javac.log").write_text(compilation.stdout + compilation.stderr)
    if compilation.returncode:
        raise RuntimeError("Unchanged native adapter compilation failed")
    git_head = subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True).strip()
    git_diff = subprocess.check_output(["git", "-C", str(args.repo), "diff", "--binary", "HEAD"])
    relevant = [args.repo / "src/wfomc/engine/orchestration.py", args.repo / "src/wfomc/engine/compilation.py",
                args.repo / "src/wfomc/options.py", args.repo / "src/wfomc/arithmetic.py"]
    relevant += list((args.repo / "src/wfomc/algo/boundary_profile").glob("*.py"))
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONPATH=str(args.repo / "src"))
    manifest = {"family": "ID2GeneRegulation", "original_source_mln": str(source), "source_mln_sha256": sha(source),
                "kind": "new bounded pilot, not pooled with historical paper baselines",
                "bijection": "Hard Other=not Level3; omit Other in native input, one extension per four-free-unary assignment",
                "original_unary_symbols": 5, "free_unary_bits": 4, "free_ground_variables": "4*n+n^2",
                "diagonals": "all n^2 ordered Regulates pairs, including x=y",
                "weight_binary64_repr": repr(WEIGHT), "weight_exact_fraction": str(EXACT_WEIGHT),
                "common_scaling_factors": "four unary 1/2 priors and Regulates 1/2 prior",
                "gated_soft_factors": "Probe true: original phi/exp(1); Probe false: 1",
                "false_reference_z": 1, "correction_c": "16^n*(2*e^2)^(n^2)",
                "recovery": "logZ=log(pt)-log(pf)+n*log16+n^2*log(2*e^2)",
                "oracle": "exact four-(L,N)-group conditioning, multinomial sum; not BP or native solver output",
                "oracle_world_enumeration_checks": checks, "oracle_terms": "binomial(n+3,3)",
                "residual_abs_tolerance": 1e-8, "logz_tolerance": "1e-7+1e-10*abs(expected_logZ)",
                "bp_validation": "exact numerator/denominator hash equals independent Fraction oracle",
                "timeout_s": args.timeout, "aggregate_rss_limit_gib": args.memory_gib, "java_heap_limit": "1GiB",
                "stop_policy": "first non-ok backend trial stops all its remaining trials/sizes; explicit not_attempted rows retained",
                "planned_slots": 33, "cases": cases, "engines": ENGINES,
                "jar": str(args.jar), "jar_sha256": sha(args.jar),
                "adapter_source_snapshot": str(frozen_adapter), "adapter_sha256": sha(frozen_adapter),
                "runner_sha256": sha(__file__), "bp_python": str(args.bp_python), "controller_python": sys.executable,
                "repo": str(args.repo), "repo_head": git_head, "repo_diff_sha256": hashlib.sha256(git_diff).hexdigest(),
                "source_sha256": {str(path.relative_to(args.repo)): sha(path) for path in relevant},
                "platform": platform.platform(), "java_version": subprocess.run([str(_java_executable()), "-version"], capture_output=True, text=True).stderr,
                "options": {"alpha": 0, "ondemand": False, "parameterised": False, "bp_precision": "exact FMPQ"},
                "environment": {key: env.get(key) for key in ("PATH", "GANAK", "DYLD_LIBRARY_PATH", "LD_LIBRARY_PATH", "PYTHONHASHSEED")},
                "timing_scope": "fresh process each trial; total_s excludes language/JVM startup and imports; process_wall_s includes them"}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    records, stopped = [], {}
    with (output / "results.jsonl").open("x") as stream:
        for case in cases:
            for rep in range(case["repetitions"]):
                for engine in ENGINES:
                    key = f"id2-n{case['n']}-{engine}-r{rep}"
                    row = {"key": key, "engine": engine, "rep": rep, **case}
                    if engine in stopped:
                        row.update(status="not_attempted", reason="backend stopped after " + stopped[engine])
                    else:
                        if engine == "bp":
                            command = [str(args.bp_python), str(Path(__file__).resolve()), "--worker", "--repo", str(args.repo), "--n", str(case["n"])]
                        else:
                            command = [str(_java_executable()), "-Xmx1g", "-cp", str(output / "classes") + os.pathsep + str(args.jar),
                                       "CountAdapter", engine, case["model"]]
                        row.update(bounded(command, output / "logs" / (key + ".log"), args.timeout, args.memory_gib, env))
                        row["status"] = row["process_status"]
                        if row["process_status"] == "process-ok":
                            try:
                                if row["measurement"] is None:
                                    row["status"] = "missing_measurement"
                                else:
                                    row.update(validate(row["measurement"], case, engine))
                            except (ValueError, KeyError, TypeError, OverflowError) as error:
                                row.update(status="invalid_answer", validation_error=str(error))
                        if row["status"] != "ok":
                            stopped[engine] = key + " (" + row["status"] + ")"
                    records.append(row)
                    stream.write(json.dumps(row, sort_keys=True) + "\n")
                    stream.flush()
                    print(key, row["status"], f"{row.get('process_wall_s', 0):.3f}s", flush=True)
                    (output / "summary.json").write_text(json.dumps(summarize(records), indent=2) + "\n")
    print(json.dumps(summarize(records), indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--jar", type=Path, default=_lifted_jar())
    parser.add_argument("--bp-python", type=Path, default=_python_executable())
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--memory-gib", type=float, default=4)
    parser.add_argument("--tag", default="results-r3")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--n", type=int)
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    if args.worker:
        bp_worker(args)
    else:
        controller(args)


if __name__ == "__main__":
    main()
