#!/usr/bin/env python3
"""Independently validated, bounded native LVE/LJT and original-input BP pilot."""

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
import sys
import time


WEIGHTS = tuple(repr(math.exp(theta)) for theta in (1.5, 0.1, 1.3))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def analytic_z(n):
    """Finite decimal values are exactly those printed into the BLOG tables."""
    with localcontext() as context:
        context.prec = 100
        a, b, c = map(Decimal, WEIGHTS)
        h0, h1 = 4 * b * c, (1 + b) * (1 + c)
        return +(((1 + a) * h0 ** n + 2 * a * h1 ** n) ** n)


def brute_z(n):
    """Independent full labelled-world enumeration, including binary diagonals."""
    with localcontext() as context:
        context.prec = 100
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


def blog_text(n):
    a, b, c = WEIGHTS
    u = [a, a, a, "1"] + ["1"] * 4
    v = [b, b, "1", b] + ["1"] * 4
    w = ["1", c, c, c] + ["1"] * 4
    return (
        "// The paper's flattened, three-clause IMDB MLN. Boolean order: true,false.\n"
        "// All X,Y pairs, including X=Y. No extra priors or evidence.\n"
        f"type Person;\nguaranteed Person p[{n}];\n"
        "random Boolean Director(Person);\nrandom Boolean Actor(Person);\n"
        "random Boolean MovieMember(Person, Person);\n"
        "random Boolean WorkedUnder(Person, Person);\nrandom Boolean Probe;\n"
        "parfactor Person X. MultiArrayPotential[[" + ", ".join(u)
        + "]] (Probe, Director(X), Actor(X));\n"
        "parfactor Person X, Person Y. MultiArrayPotential[[" + ", ".join(v)
        + "]] (Probe, MovieMember(Y,X), Director(X));\n"
        "parfactor Person X, Person Y. MultiArrayPotential[[" + ", ".join(w)
        + "]] (Probe, WorkedUnder(X,Y), Director(X));\nquery Probe;\n"
    )


def bounded_run(command, cwd, timeout, env=None):
    started = time.perf_counter()
    process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        output, _ = process.communicate(timeout=timeout)
        status = "process-ok" if process.returncode == 0 else "error"
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        output, _ = process.communicate()
        status = "timeout"
    return {"command": command, "process_status": status, "returncode": process.returncode,
            "process_wall_s": time.perf_counter() - started, "stdout": output}


def json_measurement(output):
    records = []
    for line in output.splitlines():
        if line.startswith("{") and line.endswith("}"):
            records.append(json.loads(line))
    return records[-1] if records else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jar", type=Path, required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--bp-python", type=Path, required=True)
    parser.add_argument("--domains", default="2,4,8")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=15)
    parser.add_argument("--tag", default="results-r3")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    output = _output_for(__file__, args.tag)
    output.mkdir(parents=True, exist_ok=False)
    for name in ("models", "logs", "classes", "source-snapshot"):
        (output / name).mkdir()
    domains = [int(value) for value in args.domains.split(",")]
    for n in (1, 2):
        assert abs(brute_z(n) / analytic_z(n) - 1) < Decimal("1e-90")
    original_adapter = root.parent / "CountAdapter.java"
    frozen_adapter = output / "source-snapshot/CountAdapter.java"
    shutil.copyfile(original_adapter, frozen_adapter)
    compile_command = [str(_javac_executable()), "-cp", str(args.jar), "-d", str(output / "classes"), str(frozen_adapter)]
    compilation = bounded_run(compile_command, root, args.timeout)
    (output / "logs/javac.log").write_text(compilation.pop("stdout"))
    if compilation["process_status"] != "process-ok":
        raise RuntimeError(f"Adapter compilation failed: {compilation}")
    source = args.repo / "models/paper/imdb-worked-under-fo2.mln"
    cases = []
    for n in domains:
        model = output / "models" / f"imdb-n{n}.blog"
        model.write_text(blog_text(n))
        cases.append({"n": n, "model": str(model), "model_sha256": sha(model),
                      "expected_z_decimal": str(analytic_z(n)),
                      "reference_z0_exact": str(2 ** (2 * n + 2 * n * n))})
    git_head = subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True).strip()
    git_diff = subprocess.check_output(["git", "-C", str(args.repo), "diff", "--binary", "HEAD"])
    manifest = {
        "task": "IMDB unnormalized partition function, original three weighted clauses",
        "status_note": "pilot only; do not pool with historical paper baselines",
        "source_mln": str(source), "source_mln_sha256": sha(source),
        "weights_double_repr": dict(zip(("exp1.5", "exp0.1", "exp1.3"), WEIGHTS)),
        "factor_semantics": "e^theta for each satisfied grounding, otherwise 1; loops retained",
        "oracle": "[(1+a)*(4*b*c)^n+2*a*((1+b)*(1+c))^n]^n",
        "oracle_bruteforce_checks": [1, 2], "relative_tolerance": 1e-9,
        "probe_reference": "2^(2*n+2*n^2); both posterior bins read directly; no 1-p subtraction",
        "jar": str(args.jar), "jar_sha256": sha(args.jar),
        "adapter_source_snapshot": str(frozen_adapter), "adapter_sha256": sha(frozen_adapter),
        "runner_sha256": sha(__file__), "bp_worker_sha256": sha(root / "bp_imdb_worker.py"),
        "repo": str(args.repo), "repo_head": git_head,
        "repo_diff_sha256": hashlib.sha256(git_diff).hexdigest(),
        "bp_python": str(args.bp_python), "platform": platform.platform(),
        "java_version": subprocess.run([str(_java_executable()), "-version"], capture_output=True, text=True).stderr,
        "environment": {key: os.environ.get(key) for key in
                        ("PATH", "GANAK", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "PYTHONHASHSEED")},
        "repetitions": args.repetitions, "timeout_s": args.timeout,
        "java_heap_limit": "1 GiB", "bp_memory_limit": None,
        "adapter_compilation": compilation, "cases": cases,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    records = []
    bp_env = dict(os.environ, PYTHONPATH=str(args.repo / "src"), PYTHONHASHSEED="0")
    with (output / "results.jsonl").open("x") as stream:
        for case in cases:
            for rep in range(args.repetitions):
                for engine in ("lve", "ljt", "bp"):
                    key = f"imdb-n{case['n']}-{engine}-r{rep}"
                    if engine == "bp":
                        command = [str(args.bp_python), str(root / "bp_imdb_worker.py"),
                                   "--repo", str(args.repo), "--n", str(case["n"])]
                    else:
                        command = [str(_java_executable()), "-Xmx1g", "-cp", str(output / "classes") + os.pathsep
                                   + str(args.jar), "CountAdapter", engine, case["model"]]
                    record = bounded_run(command, root, args.timeout, bp_env if engine == "bp" else None)
                    stdout = record.pop("stdout")
                    log = output / "logs" / (key + ".log")
                    log.write_text(stdout)
                    record.update({"key": key, "engine": engine, "rep": rep,
                                   "log": str(log), **case})
                    measurement = json_measurement(stdout)
                    record["measurement"] = measurement
                    record["status"] = record["process_status"]
                    if record["process_status"] == "process-ok" and measurement is not None:
                        try:
                            if engine == "bp":
                                recovered = measurement["z"]
                            else:
                                if measurement["z"] is not None:
                                    raise ValueError("Adapter was erroneously given an eight-cell n")
                                recovered = measurement["odds"] * int(case["reference_z0_exact"])
                            expected = float(case["expected_z_decimal"])
                            relative_error = abs(recovered / expected - 1)
                            valid = math.isfinite(recovered) and relative_error <= 1e-9
                            record.update({"recovered_z": recovered, "relative_error": relative_error,
                                           "answer_matches": valid,
                                           "status": "ok" if valid else "answer_mismatch"})
                        except (KeyError, TypeError, ValueError, OverflowError) as error:
                            record.update({"status": "invalid_answer", "validation_error": str(error)})
                    elif record["process_status"] == "process-ok":
                        record["status"] = "missing_measurement"
                    records.append(record)
                    stream.write(json.dumps(record, sort_keys=True) + "\n")
                    stream.flush()
                    print(key, record["status"], f"{record['process_wall_s']:.4f}s", flush=True)
    summaries = []
    for case in cases:
        for engine in ("lve", "ljt", "bp"):
            cohort = [row for row in records if row["n"] == case["n"] and row["engine"] == engine]
            valid = [row for row in cohort if row["status"] == "ok"]
            summaries.append({"n": case["n"], "engine": engine,
                              "statuses": [row["status"] for row in cohort],
                              "successful_repetitions": len(valid),
                              "median_process_wall_s": statistics.median(row["process_wall_s"] for row in valid) if valid else None,
                              "median_inprocess_total_s": statistics.median(row["measurement"]["total_s"] for row in valid) if valid else None,
                              "max_relative_error": max((row["relative_error"] for row in valid), default=None)})
    (output / "summary.json").write_text(json.dumps({"records": len(records), "summaries": summaries}, indent=2) + "\n")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
