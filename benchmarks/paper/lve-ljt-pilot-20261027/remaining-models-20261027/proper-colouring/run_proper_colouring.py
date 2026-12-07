#!/usr/bin/env python3
"""Bounded proper c-coloured simple-graph native LVE/LJT/BP diagnostic.

BP receives the original production benchmark formula. Native inputs use a
bijective guarded Boolean colour representation and analytically eliminate the
undirected edge. No degree constraints are present. Every planned slot survives
as a success/failure/not_attempted record; no historical baseline is changed.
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
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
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


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compositions(n, parts):
    if parts == 1:
        yield (n,)
    else:
        for first in range(n + 1):
            for rest in compositions(n - first, parts - 1):
                yield (first,) + rest


def exact_oracle(c, n):
    """Labelled colour histograms; one free binary edge per unequal-colour pair."""
    factorials = [math.factorial(k) for k in range(n + 1)]
    total = 0
    for counts in compositions(n, c):
        multiplicity = factorials[n] // math.prod(factorials[k] for k in counts)
        cross_pairs = sum(counts[i] * counts[j] for i in range(c) for j in range(i + 1, c))
        total += multiplicity * 2 ** cross_pairs
    return total


def ground_oracle(c, n):
    """Independent original-world enumeration: labelled colours, simple edges."""
    pairs = list(itertools.combinations(range(n), 2))
    total = 0
    for labels in itertools.product(range(c), repeat=n):
        for edges in itertools.product((False, True), repeat=len(pairs)):
            if all(not edge or labels[x] != labels[y] for edge, (x, y) in zip(edges, pairs)):
                total += 1
    return total


def exact_summary(value):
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


def label_index(bits):
    result = 0
    for bit in bits:
        result = 2 * result + (0 if bit else 1)
    return result


def potential(arguments, function):
    entries = [repr(float(function(*assignment)))
               for assignment in itertools.product((True, False), repeat=len(arguments))]
    return "MultiArrayPotential[[" + ", ".join(entries) + "]] (" + ", ".join(arguments) + ");\n"


def blog_text(c, n):
    bits = (c - 1).bit_length()
    text = ("// Original properly c-coloured simple graph, with undirected edges summed exactly.\n"
            "// Guarded Boolean colour bits are bijective; no degree constraints.\n"
            "// Ordered psi(i,j)=2 if i<j else 1; psi(i,j)*psi(j,i)=2 iff i!=j.\n"
            "// Both Probe pair branches divided by 2; this common factor cancels in odds.\n"
            f"type Person;\nguaranteed Person p[{n}];\n")
    text += "".join(f"random Boolean Bit{k}(Person);\n" for k in range(bits))
    text += "random Boolean Probe;\n"
    unary = [f"Bit{k}(X)" for k in range(bits)]
    text += "parfactor Person X. " + potential(unary, lambda *values: 1 if label_index(values) < c else 0)
    pair = ["Probe"] + unary + [f"Bit{k}(Y)" for k in range(bits)]
    text += "parfactor Person X, Person Y. " + potential(pair, lambda probe, *values:
        1 if probe and label_index(values[:bits]) < label_index(values[bits:]) else .5)
    return text + "query Probe;\n"


def bp_worker(args):
    imported = time.perf_counter()
    sys.path[:0] = [str(args.repo / "src"), str(args.repo)]
    from benchmarks.cases import core_case
    from wfomc import AlgoName, RuntimeContext, compile_problem, solve
    spec = importlib.util.spec_from_file_location("proper_colour_odsq", DIAGNOSTICS)
    diag = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = diag
    spec.loader.exec_module(diag)
    imports_s = time.perf_counter() - imported
    started = time.perf_counter()
    case = core_case(f"properly-{args.c}-coloured-graph", args.n)
    instance = case.build_problem_for("boundary-profile")
    built = time.perf_counter()
    runtime = RuntimeContext()
    with diag.Instrumentation(None) as instrumentation:
        solving = time.perf_counter()
        with instrumentation.ledger.stage("logical_compile"):
            compiled = compile_problem(instance.problem, algo=AlgoName.BOUNDARY_PROFILE, runtime=runtime)
        answer = solve(compiled, instance.domain, algo=AlgoName.BOUNDARY_PROFILE, runtime=runtime)
        solved = time.perf_counter()
    print(json.dumps({"engine": "bp", "status": "ok", "c": args.c, "n": args.n,
        "import_s": imports_s, "input_construction_s": built - started,
        "solve_s": solved - solving, "total_s": built - started + solved - solving,
        **instrumentation.ledger.report(solved - solving), **exact_summary(answer.constant_value()),
        "case_key": case.key, "correction_divisor": case.correction_divisor_for("boundary-profile"),
        "components": [diag.describe_component(component) for template in instrumentation.templates for component in template.components],
        "actual_dp_stats": [{"strategy": plan.strategy, **asdict(stats)} for plan, stats in instrumentation.dp_results],
        "scope": "cold ORIGINAL benchmark formula construction plus production compile/solve; no cell-interface fallback",
        "worker_sha256": sha(__file__), "diagnostics_sha256": sha(DIAGNOSTICS)}), flush=True)


@contextmanager
def native_lock(path):
    """Shared with the other remaining-model controllers; waiting is not timing."""
    started = time.perf_counter()
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        waited = time.perf_counter() - started
        try:
            yield waited
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def bounded(command, log, timeout, memory_gib, env=None):
    import psutil
    started, peak, status = time.perf_counter(), 0, None
    with log.open("x") as output:
        process = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                                   env=env, start_new_session=True)
        observed = psutil.Process(process.pid)
        while process.poll() is None:
            try:
                peak = max(peak, sum(p.memory_info().rss for p in [observed] + observed.children(recursive=True) if p.is_running()))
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


def validate_record(record, case):
    if record["status"] != "ok":
        return
    measure = record["measurement"]
    try:
        if measure is None or not math.isfinite(measure["total_s"]) or measure["total_s"] < 0:
            raise ValueError("Missing or nonfinite timing")
        if record["engine"] == "bp":
            recovered = measure["logZ"]
            if measure["value_sha256"] != case["expected_exact_sha256"]:
                raise ValueError("Exact BP answer differs from independent integer oracle")
        else:
            for key in ("prob_true", "prob_false"):
                if not math.isfinite(measure[key]) or measure[key] <= 0:
                    raise ValueError(f"Nonfinite/nonpositive {key}")
            if not math.isclose(measure["posterior_sum"], 1, rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError("Posterior is not normalized")
            if measure["z"] is not None:
                raise ValueError("Incorrect eight-cell adapter mode")
            recovered = math.log(measure["prob_true"]) - math.log(measure["prob_false"]) + case["n"] * math.log(case["c"])
        if not math.isfinite(recovered):
            raise ValueError("Nonfinite recovered logZ")
        error = abs(recovered - case["expected_logZ"])
        record.update(recovered_logZ=recovered, logZ_absolute_error=error,
                      answer_matches=error <= 1e-8, status="ok" if error <= 1e-8 else "answer_mismatch")
    except (TypeError, ValueError, KeyError, OverflowError) as error:
        record.update(status="invalid_answer", validation_error=str(error))


def controller(args):
    import psutil
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for name in ("logs", "models", "classes", "source-snapshot"):
        (output / name).mkdir()
    adapter = PILOT / "CountAdapter.java"
    for source in (adapter, Path(__file__).resolve(), args.repo / "benchmarks/cases.py", DIAGNOSTICS):
        shutil.copyfile(source, output / "source-snapshot" / source.name)
    compiler_command = [str(JAVAC), "-cp", str(args.jar), "-d", str(output / "classes"), str(output / "source-snapshot/CountAdapter.java")]
    compilation = bounded(compiler_command, output / "logs/javac.log", args.timeout, args.memory_gib)
    if compilation["returncode"] != 0:
        raise RuntimeError(f"Adapter compilation failed: {compilation}")
    sys.path[:0] = [str(args.repo / "src"), str(args.repo)]
    from benchmarks.cases import _properly_k_coloured_graph_definition
    cases, source_definitions, checks = [], [], []
    for c in (2, 3, 4, 5):
        formula, weights = _properly_k_coloured_graph_definition(c)
        source_definitions.append({"c": c, "formula": formula, "weights": weights})
        for n in (1, 2, 3):
            world_count, histogram_count = ground_oracle(c, n), exact_oracle(c, n)
            assert world_count == histogram_count
            checks.append({"c": c, "n": n, "ground_count_exact": str(world_count), "histogram_count_exact": str(histogram_count)})
        for n in (1, 2, 4, 8, 16, 32):
            model = output / "models" / f"proper-c{c}-n{n}.blog"
            started = time.perf_counter()
            model.write_text(blog_text(c, n))
            model_s = time.perf_counter() - started
            expected = exact_oracle(c, n)
            cases.append({"c": c, "n": n, "model": str(model), "model_sha256": sha(model),
                "model_preprocessing_s": model_s, "expected_exact": str(expected),
                "expected_exact_sha256": exact_summary(Fraction(expected))["value_sha256"],
                "expected_logZ": math.log(expected), "reference_unscaled_exact": str(c ** n),
                "common_ordered_pair_scale": .5, "false_branch_partition_log": n * math.log(c) - n * n * math.log(2)})
    manifest = {"family": "properly c-coloured simple graphs, c=2,3,4,5; NO degree constraints",
        "scope": "new local exploratory diagnostic, not historical baselines; BP ORIGINAL logical factory versus analytically edge-marginalized native inputs",
        "source_api": "benchmarks.cases.core_case('properly-{c}-coloured-graph', n).build_problem_for('boundary-profile')",
        "source_definitions": source_definitions, "oracle": "sum_{k1+...+kc=n} multinomial(n;k1,...,kc)*2^(sum_{i<j}ki*kj)",
        "ground_world_checks": checks,
        "native_bijection": "ceil(log2(c)) Boolean bits, invalid labels guarded by zero potentials in BOTH Probe branches",
        "native_edge_elimination": "ordered psi(i,j)=2 if i<j, otherwise1, so psi(i,j)psi(j,i)=2 iff i!=j and psi(i,i)=1; exactly one optional undirected edge per unequal-colour unordered object pair",
        "normalization": "every ordered-pair potential divided by2 in BOTH branches; common2^(-n^2) cancels; false branch unscaled count c^n",
        "native_recovery": "logZ=log(prob_true)-log(prob_false)+n*log(c); no oracle target Z enters any factor",
        "precision": "BP exact FMPQ/Fraction for integer weights; native binary64 potential/marginal arithmetic",
        "repo": str(args.repo), "repo_head": subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True).strip(),
        "repo_status_porcelain": subprocess.check_output(["git", "-C", str(args.repo), "status", "--porcelain"], text=True).strip(),
        "generator_sha256": sha(args.repo / "benchmarks/cases.py"), "runner_sha256": sha(__file__),
        "diagnostics_sha256": sha(DIAGNOSTICS), "jar": str(args.jar), "jar_sha256": sha(args.jar), "adapter_sha256": sha(adapter),
        "java": str(JAVA), "java_version": subprocess.run([str(JAVA), "-version"], capture_output=True, text=True).stderr,
        "python": sys.executable, "python_version": sys.version, "platform": platform.platform(),
        "logical_cpu_count": psutil.cpu_count(), "physical_cpu_count": psutil.cpu_count(logical=False),
        "cpu_affinity": "not set", "cross_family_concurrency": "possible; native3GiB processes serialized by shared advisory lock",
        "native_lock": str(args.native_lock), "timeout_s": args.timeout, "rss_limit_gib": args.memory_gib, "java_heap": "3 GiB uniformly",
        "repetitions": {"1": 1, "2": 1, "4": 3, "8": 3, "16": 3, "32": 3},
        "n32_condition": f"attempt only if all3 n16 calls of that colour/backend succeed and median process_wall_s < {args.fast_threshold}",
        "stop_policy": "first non-success stops all remaining slots for that colour/backend; explicitnot_attempted; no budget increase",
        "logZ_absolute_tolerance": 1e-8, "resource_scope": "whole fresh process including imports/post-solve validation; aggregate descendant RSS sampled50ms",
        "environment_bp": {"PYTHONHASHSEED": "0", "PYTHONPATH": str(args.repo / "src")}, "cases": cases,
        "adapter_compilation": compilation}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONPATH=str(args.repo / "src"))
    stopped, records = {}, []
    with (output / "results.jsonl").open("x") as stream:
        for case in cases:
            c, n = case["c"], case["n"]
            for engine in ("lve", "ljt", "bp"):
                key = (c, engine)
                if n == 32 and key not in stopped:
                    previous = [r for r in records if r["c"] == c and r["n"] == 16 and r["engine"] == engine]
                    if len(previous) != 3 or any(r["status"] != "ok" for r in previous) or statistics.median(r["process_wall_s"] for r in previous) >= args.fast_threshold:
                        stopped[key] = "n32 conditional extension not attempted: n16 successful cohort not below prespecified fast threshold"
                for rep in range(1 if n in (1, 2) else 3):
                    row = {"c": c, "n": n, "rep": rep, "engine": engine, "expected_logZ": case["expected_logZ"]}
                    if key in stopped:
                        row.update(status="not_attempted", reason=stopped[key], measurement=None)
                    else:
                        log = output / "logs" / f"c{c}-n{n}-{engine}-r{rep}.log"
                        if engine == "bp":
                            command = [sys.executable, str(Path(__file__).resolve()), "--bp-worker", "--repo", str(args.repo), "--c", str(c), "--n", str(n)]
                            row.update(bounded(command, log, args.timeout, args.memory_gib, env))
                        else:
                            command = [str(JAVA), "-Xmx3g", "-cp", str(output / "classes") + os.pathsep + str(args.jar), "CountAdapter", engine, case["model"]]
                            with native_lock(args.native_lock) as waited:
                                row.update(bounded(command, log, args.timeout, args.memory_gib))
                            row["native_lock_wait_s"] = waited
                        validate_record(row, case)
                        if row["status"] != "ok":
                            stopped[key] = f"stopped after c={c},n={n},rep={rep},status={row['status']}"
                    records.append(row)
                    stream.write(json.dumps(row, sort_keys=True) + "\n")
                    stream.flush()
                    print(f"c={c} n={n} {engine} r={rep} {row['status']} wall={row.get('process_wall_s')}", flush=True)
    summaries = []
    for case in cases:
        for engine in ("lve", "ljt", "bp"):
            cohort = [r for r in records if r["c"] == case["c"] and r["n"] == case["n"] and r["engine"] == engine]
            good = [r for r in cohort if r["status"] == "ok"]
            complete = len(good) == len(cohort)
            summaries.append({"c": case["c"], "n": case["n"], "engine": engine,
                "statuses": [r["status"] for r in cohort], "successful_repetitions": len(good), "complete_successful_cohort": complete,
                "median_inprocess_total_s": statistics.median(r["measurement"]["total_s"] for r in good) if complete else None,
                "median_process_wall_s": statistics.median(r["process_wall_s"] for r in good) if complete else None,
                "max_logZ_error": max((r["logZ_absolute_error"] for r in good), default=None)})
    (output / "summary.json").write_text(json.dumps({"records": len(records), "status_counts": dict(Counter(r["status"] for r in records)), "summaries": summaries}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--jar", type=Path, default=_lifted_jar())
    parser.add_argument("--output", type=Path, default=_output_for(__file__, 'results-r3'))
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--memory-gib", type=float, default=4)
    parser.add_argument("--fast-threshold", type=float, default=5)
    parser.add_argument("--native-lock", type=Path, default=_migration.native_lock())
    parser.add_argument("--bp-worker", action="store_true")
    parser.add_argument("--c", type=int)
    parser.add_argument("--n", type=int)
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    if args.bp_worker:
        bp_worker(args)
    else:
        controller(args)


if __name__ == "__main__":
    main()
