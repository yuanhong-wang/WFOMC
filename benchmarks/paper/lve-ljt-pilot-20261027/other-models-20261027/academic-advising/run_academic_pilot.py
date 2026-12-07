#!/usr/bin/env python3
"""Faithful AcademicAdvising native-LVE/LJT versus production-BP pilot.

Native inputs encode the eight valid role/area combinations bijectively by
three Boolean bits. Advises is retained, including explicit hard-zero loops.
Probe's false branch retains all hard constraints and neutralizes only soft
weights. No oracle partition function is supplied to either inference engine.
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
from dataclasses import asdict
from fractions import Fraction
import hashlib
import importlib.util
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
PILOT = ROOT.parents[1]
DIAGNOSTICS = _paper_root() / "run_odsq_diagnostics.py"
JAVA = _java_executable()
JAVAC = _javac_executable()
THETAS = {"edge": -.40, "AI-match": 1.45, "Systems-match": 1.10,
          "Theory-match": .85, "Graphics-match": .65,
          "faculty": .18, "student": -.12,
          "AI": .16, "Systems": .07, "Theory": -.04, "Graphics": -.11}
WEIGHTS = {key: Fraction(math.exp(value)) for key, value in THETAS.items()}
AREAS = ("AI", "Systems", "Theory", "Graphics")
MATCH = tuple(WEIGHTS[area + "-match"] for area in AREAS)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def correction_log(n):
    return n * n * math.fsum(math.log(value) for value in MATCH)


def reference_z(n):
    """4^n choices of areas; f(n-f) freely chosen faculty-to-student edges."""
    return 4 ** n * sum(math.comb(n, f) * 2 ** (f * (n - f)) for f in range(n + 1))


def compositions(n, k):
    if k == 1:
        yield (n,)
    else:
        for first in range(n + 1):
            for rest in compositions(n - first, k - 1):
                yield (first,) + rest


def histogram_log_z(n):
    """Independent labelled-type histogram sum after analytically summing edges."""
    unary = [math.log(WEIGHTS[role] * WEIGHTS[area])
             for role in ("faculty", "student") for area in AREAS]
    pair = [[math.log(1 + WEIGHTS["edge"] * (1 if i == j else 1 / MATCH[i]))
             for j in range(4)] for i in range(4)]
    factorial = [math.lgamma(k + 1) for k in range(n + 1)]
    terms = []
    for counts in compositions(n, 8):
        logterm = factorial[n] - math.fsum(factorial[c] for c in counts)
        logterm += math.fsum(c * weight for c, weight in zip(counts, unary))
        logterm += math.fsum(counts[i] * counts[4 + j] * pair[i][j]
                            for i in range(4) for j in range(4))
        terms.append(logterm)
    peak = max(terms)
    return correction_log(n) + peak + math.log(math.fsum(math.exp(value - peak) for value in terms))


def brute_z(n, neutral=False):
    """Independent labelled-world enumeration; explicitly rejects every bad edge.

    Role/area bits enumerate exactly the one-role/one-area hard-constrained
    assignments. Binary worlds include all n^2 atoms, including diagonals.
    """
    total = Fraction(0)
    for types in itertools.product(range(8), repeat=n):
        roles = [value < 4 for value in types]
        areas = [value % 4 for value in types]
        for edges in itertools.product((False, True), repeat=n * n):
            if any(edges[x * n + y] and (x == y or not roles[x] or roles[y])
                   for x in range(n) for y in range(n)):
                continue
            value = Fraction(1)
            if not neutral:
                for x in range(n):
                    value *= WEIGHTS["faculty" if roles[x] else "student"] * WEIGHTS[AREAS[areas[x]]]
                    for y in range(n):
                        edge = edges[x * n + y]
                        if edge:
                            value *= WEIGHTS["edge"]
                        for area in range(4):
                            if not (edge and areas[x] == area and areas[y] != area):
                                value *= MATCH[area]
            total += value
    return total


def potential(arguments, function):
    values = [repr(float(function(*assignment))) for assignment in itertools.product((True, False), repeat=len(arguments))]
    return "MultiArrayPotential[[" + ", ".join(values) + "]] (" + ", ".join(arguments) + ");\n"


def area_index(high, low):
    return (0 if high else 2) + (0 if low else 1)


def blog_text(n):
    text = ("// Bijective one-role/four-area encoding of original AcademicAdvising.\n"
            "// Student(X)=!Faculty(X); area bits TT/TF/FT/FF=AI/Systems/Theory/Graphics.\n"
            "// Both Probe branches retain all hard constraints. No evidence or oracle Z.\n"
            "// Divide positive implications by their weight per grounding; apply known correction outside inference.\n"
            f"type Person;\nguaranteed Person p[{n}];\n"
            "random Boolean Faculty(Person);\nrandom Boolean AreaHigh(Person);\nrandom Boolean AreaLow(Person);\n"
            "random Boolean Advises(Person, Person);\nrandom Boolean Probe;\n")
    text += "parfactor Person X. " + potential(["Probe", "Faculty(X)"], lambda probe, faculty:
        WEIGHTS["faculty" if faculty else "student"] if probe else 1)
    text += "parfactor Person X. " + potential(["Probe", "AreaHigh(X)", "AreaLow(X)"], lambda probe, high, low:
        WEIGHTS[AREAS[area_index(high, low)]] if probe else 1)
    text += "parfactor Person X. " + potential(["Advises(X,X)"], lambda edge: 0 if edge else 1)
    text += "parfactor Person X, Person Y. " + potential(["Advises(X,Y)", "Faculty(X)"], lambda edge, faculty:
        0 if edge and not faculty else 1)
    text += "parfactor Person X, Person Y. " + potential(["Advises(X,Y)", "Faculty(Y)"], lambda edge, faculty:
        0 if edge and faculty else 1)
    text += "parfactor Person X, Person Y. " + potential(["Probe", "Advises(X,Y)"], lambda probe, edge:
        WEIGHTS["edge"] if probe and edge else 1)
    text += "parfactor Person X, Person Y. " + potential(
        ["Probe", "Advises(X,Y)", "AreaHigh(X)", "AreaLow(X)", "AreaHigh(Y)", "AreaLow(Y)"],
        lambda probe, edge, hx, lx, hy, ly: 1 / MATCH[area_index(hx, lx)]
        if probe and edge and area_index(hx, lx) != area_index(hy, ly) else 1)
    return text + "query Probe;\n"


def rational_summary(value):
    if not isinstance(value, Fraction) or value <= 0:
        raise ValueError("Expected a positive exact rational")
    digest = hashlib.sha256()
    for integer in (value.numerator, value.denominator):
        payload = integer.to_bytes((integer.bit_length() + 7) // 8, "big")
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return {"value_type": "fractions.Fraction", "value_sha256": digest.hexdigest(),
            "numerator_bits": value.numerator.bit_length(), "denominator_bits": value.denominator.bit_length(),
            "logZ": math.log(value.numerator) - math.log(value.denominator)}


def bp_worker(args):
    started = time.perf_counter()
    sys.path[:0] = [str(args.repo / "src"), str(args.repo)]
    from wfomc import AlgoName, Domain, RuntimeContext, compile_problem, parse_mln_problem_file, solve
    spec = importlib.util.spec_from_file_location("odsq_diagnostics", DIAGNOSTICS)
    diag = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = diag
    spec.loader.exec_module(diag)
    imported = time.perf_counter()
    source = args.repo / "models/paper/academic-advising.mln"
    instance = parse_mln_problem_file(source)
    parsed = time.perf_counter()
    runtime, domain = RuntimeContext(), Domain.of_size(args.n)
    with diag.Instrumentation(None) as instrumentation:
        solving = time.perf_counter()
        with instrumentation.ledger.stage("logical_compile"):
            compiled = compile_problem(instance.problem, algo=AlgoName.BOUNDARY_PROFILE, runtime=runtime)
        answer = solve(compiled, domain, algo=AlgoName.BOUNDARY_PROFILE, runtime=runtime)
        solved = time.perf_counter()
    print(json.dumps({"engine": "bp", "status": "ok", "n": args.n,
        "import_s": imported - started, "parse_s": parsed - imported,
        "solve_s": solved - solving, "total_s": parsed - imported + solved - solving,
        **instrumentation.ledger.report(solved - solving), **rational_summary(answer.constant_value()),
        "components": [diag.describe_component(c) for template in instrumentation.templates for c in template.components],
        "actual_dp_stats": [{"strategy": plan.strategy, **asdict(stats)} for plan, stats in instrumentation.dp_results],
        "source_sha256": sha(source), "worker_sha256": sha(__file__), "frozen_diagnostics_sha256": sha(DIAGNOSTICS)}), flush=True)


def bounded(command, log, timeout, memory_gib, env=None):
    import psutil
    started, peak, status = time.perf_counter(), 0, None
    with log.open("x") as stream:
        process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                   env=env, start_new_session=True)
        handle = psutil.Process(process.pid)
        while process.poll() is None:
            try:
                peak = max(peak, sum(p.memory_info().rss for p in [handle] + handle.children(recursive=True) if p.is_running()))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            if peak > memory_gib * 1024 ** 3:
                status = "memory"
            elif time.perf_counter() - started > timeout:
                status = "timeout"
            if status:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                break
            time.sleep(.05)
        process.wait()
    measure = None
    for line in log.read_text().splitlines():
        if line.startswith("{") and line.endswith("}"):
            try:
                measure = json.loads(line)
            except json.JSONDecodeError:
                pass
    status = status or ("error" if process.returncode else measure.get("status", "missing_measurement") if measure else "missing_measurement")
    return {"command": command, "status": status, "returncode": process.returncode,
            "process_wall_s": time.perf_counter() - started, "peak_rss_bytes": peak,
            "log": str(log), "measurement": measure}


def controller(args):
    import psutil
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for name in ("logs", "models", "classes", "source-snapshot"):
        (output / name).mkdir()
    adapter = PILOT / "CountAdapter.java"
    frozen_adapter = output / "source-snapshot/CountAdapter.java"
    shutil.copyfile(adapter, frozen_adapter)
    shutil.copyfile(__file__, output / "source-snapshot/run_academic_pilot.py")
    source = args.repo / "models/paper/academic-advising.mln"
    validation = []
    for n in (1, 2):
        exact = brute_z(n)
        reference = brute_z(n, neutral=True)
        expected = histogram_log_z(n)
        assert reference == reference_z(n)
        assert abs(rational_summary(exact)["logZ"] - expected) < 1e-10
        validation.append({"n": n, "brute_z_sha256": rational_summary(exact)["value_sha256"],
                           "brute_reference_exact": str(reference), "histogram_logZ": expected})
    compile_command = [str(JAVAC), "-cp", str(args.jar), "-d", str(output / "classes"), str(frozen_adapter)]
    compilation = bounded(compile_command, output / "logs/javac.log", args.timeout, args.memory_gib)
    if compilation["returncode"] != 0:
        raise RuntimeError(f"Adapter compilation failed: {compilation}")
    cases = []
    for n in (1, 2, 4, 8, 16):
        model = output / "models" / f"academic-n{n}.blog"
        model.write_text(blog_text(n))
        cases.append({"n": n, "model": str(model), "model_sha256": sha(model),
                      "reference_z_exact": str(reference_z(n)), "correction_log": correction_log(n),
                      "expected_logZ": histogram_log_z(n)})
    manifest = {"task": "original AcademicAdvising partition function; native answerQueries via Probe", "status_note": "new local pilot, not historical baselines",
        "repo": str(args.repo), "repo_head": subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True).strip(),
        "repo_status_porcelain": subprocess.check_output(["git", "-C", str(args.repo), "status", "--porcelain"], text=True).strip(),
        "source_mln": str(source), "source_mln_sha256": sha(source), "runner_sha256": sha(__file__),
        "jar": str(args.jar), "jar_sha256": sha(args.jar), "adapter_sha256": sha(adapter),
        "java": str(JAVA), "java_version": subprocess.run([str(JAVA), "-version"], capture_output=True, text=True).stderr,
        "python": sys.executable, "python_version": sys.version, "platform": platform.platform(),
        "logical_cpu_count": psutil.cpu_count(), "physical_cpu_count": psutil.cpu_count(logical=False), "cpu_affinity": "not set",
        "timeout_s": args.timeout, "rss_limit_gib": args.memory_gib, "java_heap": "1 GiB", "repetitions_larger_domains": 3,
        "validation_domains_repetitions": {"1": 1, "2": 1}, "independent_oracle_checks": validation,
        "representation": "8 valid unary types bijective to Faculty/AreaHigh/AreaLow bits; Advises retained; hard-zero loops and non-Faculty-to-Student edges in both Probe branches",
        "reference": "4^n * sum_f binomial(n,f)*2^(f*(n-f)); no soft weights; all hard rules retained",
        "normalization": "divide each positive implication factor by exp(theta) for ALL n^2 groundings; add n^2*sum log(exact-parser-exp(theta)) outside inference; no oracle Z enters model",
        "native_recovery": "logZ=log(prob_true)-log(prob_false)+log(reference_z)+correction_log; posterior bins read directly",
        "logZ_absolute_tolerance": 1e-7, "cases": cases, "adapter_compilation": compilation,
        "environment": {key: os.environ.get(key) for key in ("PATH", "GANAK", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH")},
        "resource_scope": "whole fresh process including imports/result serialization; aggregate descendant RSS; 50ms polling"}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONPATH=str(args.repo / "src"))
    stopped, records = {}, []
    with (output / "results.jsonl").open("x") as stream:
        for case in cases:
            n = case["n"]
            for engine in ("lve", "ljt", "bp"):
                for rep in range(1 if n in (1, 2) else 3):
                    row = {"n": n, "rep": rep, "engine": engine, "expected_logZ": case["expected_logZ"]}
                    if engine in stopped:
                        row.update(status="not_attempted", reason=stopped[engine], measurement=None)
                    else:
                        if engine == "bp":
                            command = [sys.executable, str(Path(__file__).resolve()), "--bp-worker", "--repo", str(args.repo), "--n", str(n)]
                        else:
                            command = [str(JAVA), "-Xmx1g", "-cp", str(output / "classes") + os.pathsep + str(args.jar), "CountAdapter", engine, case["model"]]
                        row.update(bounded(command, output / "logs" / f"academic-n{n}-{engine}-r{rep}.log", args.timeout, args.memory_gib, env if engine == "bp" else None))
                        measure = row["measurement"]
                        if row["status"] == "ok" and measure:
                            try:
                                if engine == "bp":
                                    recovered = measure["logZ"]
                                else:
                                    if measure["z"] is not None:
                                        raise ValueError("Unexpected eight-cell adapter mode")
                                    recovered = math.log(measure["prob_true"]) - math.log(measure["prob_false"]) + math.log(reference_z(n)) + case["correction_log"]
                                error = abs(recovered - case["expected_logZ"])
                                row.update(recovered_logZ=recovered, logZ_absolute_error=error, answer_matches=error <= 1e-7,
                                           status="ok" if error <= 1e-7 else "answer_mismatch")
                            except (ValueError, TypeError, KeyError, OverflowError) as error:
                                row.update(status="invalid_answer", validation_error=str(error))
                        if row["status"] != "ok":
                            stopped[engine] = f"{engine} stopped after n={n},r={rep},status={row['status']}; no larger runs"
                    records.append(row)
                    stream.write(json.dumps(row, sort_keys=True) + "\n")
                    stream.flush()
                    print(f"n={n} {engine} r={rep} {row['status']} wall={row.get('process_wall_s')}", flush=True)
    summaries = []
    for case in cases:
        for engine in ("lve", "ljt", "bp"):
            cohort = [row for row in records if row["n"] == case["n"] and row["engine"] == engine]
            valid = [row for row in cohort if row["status"] == "ok"]
            summaries.append({"n": case["n"], "engine": engine, "statuses": [row["status"] for row in cohort],
                "successful_repetitions": len(valid), "median_process_wall_s": statistics.median(row["process_wall_s"] for row in valid) if valid else None,
                "median_inprocess_total_s": statistics.median(row["measurement"]["total_s"] for row in valid) if valid else None,
                "max_logZ_absolute_error": max((row["logZ_absolute_error"] for row in valid), default=None)})
    (output / "summary.json").write_text(json.dumps({"records": len(records), "summaries": summaries}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--jar", type=Path, default=_lifted_jar())
    parser.add_argument("--output", type=Path, default=_output_for(__file__, 'results-r3'))
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--memory-gib", type=float, default=4)
    parser.add_argument("--bp-worker", action="store_true")
    parser.add_argument("--n", type=int)
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    if args.bp_worker:
        bp_worker(args)
    else:
        controller(args)


if __name__ == "__main__":
    main()
