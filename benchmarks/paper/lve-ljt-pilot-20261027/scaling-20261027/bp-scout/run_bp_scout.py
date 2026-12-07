#!/usr/bin/env python3
"""Bounded, fresh-process, original-input IMDB BP-DP scaling scout.

This is a one-repetition diagnostic, not a replacement for the paper baselines.
The controller retains all statuses; the worker never converts Z to a float.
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
from decimal import Decimal, localcontext
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
DIAGNOSTICS = _paper_root() / "run_odsq_diagnostics.py"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def expected_log_z(n):
    """Stable independent closed form, using precisely the parser's weights.

    Z = [(1+a)(4bc)^n + 2a((1+b)(1+c))^n]^n.
    The MLN parser uses Fraction(math.exp(theta)); Decimal.from_float therefore
    describes the same binary-double weights, not a different decimal rounding.
    """
    with localcontext() as context:
        context.prec = 80
        a, b, c = (Decimal.from_float(math.exp(theta)) for theta in (1.5, .1, 1.3))
        first = (1 + a).ln() + n * (4 * b * c).ln()
        second = (2 * a).ln() + n * ((1 + b) * (1 + c)).ln()
        peak = max(first, second)
        return +(n * (peak + ((first - peak).exp() + (second - peak).exp()).ln()))


def rational_summary(value):
    """Hash exact canonical numerator/denominator bytes without decimal dumps."""
    if not isinstance(value, Fraction) or value <= 0:
        raise ValueError(f"Expected a positive exact rational, got {type(value).__name__}")
    digest = hashlib.sha256()
    for integer in (value.numerator, value.denominator):
        payload = integer.to_bytes((integer.bit_length() + 7) // 8, "big")
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return {"value_type": "fractions.Fraction", "value_sha256": digest.hexdigest(),
            "hash_encoding": "positive numerator then denominator; 8-byte big-endian byte-length prefix each",
            "numerator_bits": value.numerator.bit_length(),
            "denominator_bits": value.denominator.bit_length(),
            "logZ": math.log(value.numerator) - math.log(value.denominator)}


def load_diagnostics():
    spec = importlib.util.spec_from_file_location("odsq_frozen_diagnostics", DIAGNOSTICS)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def worker(args):
    imported = time.perf_counter()
    sys.path.insert(0, str(args.repo))
    sys.path.insert(0, str(args.repo / "src"))
    from wfomc import AlgoName, Domain, RuntimeContext, compile_problem, parse_mln_problem_file, solve
    diag = load_diagnostics()
    import_s = time.perf_counter() - imported
    source = args.repo / "models/paper/imdb-worked-under-fo2.mln"
    started = time.perf_counter()
    instance = parse_mln_problem_file(source)
    parsed = time.perf_counter()
    runtime = RuntimeContext()
    domain = Domain.of_size(args.n)
    with diag.Instrumentation(None) as instrumentation:
        solve_started = time.perf_counter()
        with instrumentation.ledger.stage("logical_compile"):
            compiled = compile_problem(instance.problem, algo=AlgoName.BOUNDARY_PROFILE, runtime=runtime)
        answer = solve(compiled, domain, algo=AlgoName.BOUNDARY_PROFILE, runtime=runtime)
        solved = time.perf_counter()
    # All exact-value inspection, hashes, width diagnostics, and serialization
    # are outside the measured parse/solve intervals.
    result = rational_summary(answer.constant_value())
    expected = expected_log_z(args.n)
    log_error = abs(result["logZ"] - float(expected))
    tolerance = max(1e-8, 1e-12 * abs(float(expected)))
    components = [diag.describe_component(component)
                  for template in instrumentation.templates for component in template.components]
    stats = [{"strategy": plan.strategy, "estimated_states": plan.estimated_states,
              "estimated_join_pairs": plan.estimated_join_pairs, **asdict(run_stats)}
             for plan, run_stats in instrumentation.dp_results]
    timing = instrumentation.ledger.report(solved - solve_started)
    git_head = subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True).strip()
    git_status = subprocess.check_output(["git", "-C", str(args.repo), "status", "--porcelain"], text=True).strip()
    print(json.dumps({"engine": "bp", "status": "ok" if log_error <= tolerance else "answer_mismatch",
                      "n": args.n, "import_s": import_s, "parse_s": parsed - started,
                      "solve_s": solved - solve_started, "total_s": parsed - started + solved - solve_started,
                      "search_s": timing["exclusive_stages_s"]["tree_search"],
                      "dp_s": timing["exclusive_stages_s"]["dp"],
                      **timing, **result, "expected_logZ_decimal": str(expected),
                      "logZ_absolute_error": log_error, "logZ_absolute_tolerance": tolerance,
                      "answer_matches": log_error <= tolerance,
                      "components": components, "actual_dp_stats": stats,
                      "source_mln": str(source), "source_mln_sha256": sha(source),
                      "repo_head": git_head, "repo_status_porcelain": git_status,
                      "worker_sha256": sha(__file__), "diagnostics_sha256": sha(DIAGNOSTICS),
                      "scope": "cold original-MLN parse plus production solve; search included; imports and result inspection excluded"}), flush=True)


def bounded(command, log, timeout, memory_gib, env):
    import psutil
    started = time.perf_counter()
    peak = 0
    status = None
    with log.open("x") as output:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=output,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        monitored = psutil.Process(process.pid)
        while process.poll() is None:
            try:
                descendants = monitored.children(recursive=True)
                rss = sum(p.memory_info().rss for p in [monitored] + descendants if p.is_running())
                peak = max(peak, rss)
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
    measurement = None
    for line in log.read_text().splitlines():
        if line.startswith("{") and line.endswith("}"):
            try:
                measurement = json.loads(line)
            except json.JSONDecodeError:
                pass
    status = status or ("error" if process.returncode else
                        measurement.get("status", "missing_measurement") if measurement else "missing_measurement")
    return {"command": command, "status": status, "returncode": process.returncode,
            "process_wall_s": time.perf_counter() - started, "peak_rss_bytes": peak,
            "log": str(log), "measurement": measurement}


def controller(args):
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "logs").mkdir()
    domains = [int(n) for n in args.domains.split(",")]
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONPATH=str(args.repo / "src"))
    source = args.repo / "models/paper/imdb-worked-under-fo2.mln"
    manifest = {"kind": "one-repetition bounded scaling scout; not paper baselines",
                "domains": domains, "repetitions": 1, "fresh_process_per_case": True,
                "timeout_s": args.timeout, "aggregate_descendant_rss_limit_gib": args.memory_gib,
                "python": sys.executable, "python_version": sys.version, "platform": platform.platform(),
                "source_mln": str(source), "source_mln_sha256": sha(source),
                "repo_head": subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True).strip(),
                "runner_sha256": sha(__file__), "frozen_diagnostics_sha256": sha(DIAGNOSTICS),
                "environment": {key: env.get(key) for key in ("PATH", "GANAK", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "PYTHONHASHSEED")},
                "oracle": "n*log((1+a)*(4*b*c)^n+2*a*((1+b)*(1+c))^n); log-sum-exp, Decimal80, exact parser binary-double weights",
                "resource_scope": "entire fresh worker process, including imports and post-solve validation"}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    records = []
    with (args.output / "results.jsonl").open("x") as stream:
        for n in domains:
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--repo", str(args.repo), "--n", str(n)]
            row = {"n": n, "engine": "bp", **bounded(command, args.output / "logs" / f"imdb-n{n}.log", args.timeout, args.memory_gib, env)}
            records.append(row)
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            stream.flush()
            measure = row["measurement"] or {}
            print(f"n={n} status={row['status']} wall={row['process_wall_s']:.3f}s solve={measure.get('solve_s')} search={measure.get('search_s')}", flush=True)
    (args.output / "summary.json").write_text(json.dumps(records, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--n", type=int)
    parser.add_argument("--domains", default="16,32,64")
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--memory-gib", type=float, default=4)
    parser.add_argument("--output", type=Path, default=_output_for(__file__, 'results-scout'))
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    if args.worker:
        if args.n is None or args.n < 1:
            parser.error("worker requires positive --n")
        worker(args)
    else:
        controller(args)


if __name__ == "__main__":
    main()
