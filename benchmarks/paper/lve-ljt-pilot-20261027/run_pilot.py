#!/usr/bin/env python3
"""Bounded, independently logged LVE/LJT pilot on equivalent count models.

The two-input type interaction has entries 2 only for an oriented edge
(i,j), i<j. Both object orders are instantiated, so their product is exactly
the symmetric paper interaction, without rounding sqrt(2). Diagonal entries
are one, hence including X=Y is harmless. Three bits encode the eight types.
A global binary selector permits recovery from native posterior inference:
Z = 8^n P(Probe=true)/P(Probe=false). Reduction overhead is retained.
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
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import time

EDGES = {
    "path": [(i, i + 1) for i in range(1, 8)],
    "tree": [(1, 2), (1, 3), (2, 4), (2, 5), (3, 6), (3, 7), (4, 8)],
    "cycle": [(i, i + 1) for i in range(1, 8)] + [(1, 8)],
}


def blog_text(family: str, n: int) -> str:
    edges = set(EDGES[family])
    values = [2 if (i, j) in edges else 1
              for i in range(1, 9) for j in range(1, 9)]
    # Boolean values in this BLOG dialect are ordered true, false.
    values += [1] * 64
    return (f"// Paper eight-cell {family}; E marginalized, eight types in three bits.\n"
            f"type Person;\nguaranteed Person p[{n}];\n"
            "random Boolean B0(Person);\nrandom Boolean B1(Person);\n"
            "random Boolean B2(Person);\nrandom Boolean Probe;\n"
            "parfactor Person X, Person Y. MultiArrayPotential[["
            + ", ".join(map(str, values))
            + "]] (Probe, B0(X), B1(X), B2(X), B0(Y), B1(Y), B2(Y));\n"
            + "query Probe;\n")


def compositions(p: int, n: int):
    if p == 1:
        yield (n,)
    else:
        for first in range(n + 1):
            for suffix in compositions(p - 1, n - first):
                yield (first,) + suffix


def exact_histogram_count(family: str, n: int) -> int:
    total = 0
    factorials = [math.factorial(k) for k in range(n + 1)]
    for k in compositions(8, n):
        coefficient = factorials[n] // math.prod(factorials[v] for v in k)
        exponent = sum(k[i - 1] * k[j - 1] for i, j in EDGES[family])
        total += coefficient * (1 << exponent)
    return total


def exact_label_count(family: str, n: int) -> int:
    edges = set(EDGES[family])
    total = 0
    for assignment in itertools.product(range(1, 9), repeat=n):
        exponent = sum(tuple(sorted((assignment[x], assignment[y]))) in edges
                       for x in range(n) for y in range(x + 1, n))
        total += 1 << exponent
    return total


def bounded_run(command: list[str], timeout: float, cwd: Path):
    start = time.perf_counter()
    process = subprocess.Popen(command, cwd=cwd, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True,
                               start_new_session=True)
    try:
        stdout, _ = process.communicate(timeout=timeout)
        status = "ok" if process.returncode == 0 else "error"
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        stdout, _ = process.communicate()
        status = "timeout"
    wall = time.perf_counter() - start
    return {"command": command, "status": status, "returncode": process.returncode,
            "process_wall_s": wall, "stdout": stdout}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--jar", type=Path, required=True)
    parser.add_argument("--java", default=str(_java_executable()))
    parser.add_argument("--python", required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--families", default="path,tree,cycle")
    parser.add_argument("--domains", default="4,8,12")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    output = _output_for(__file__, args.tag)
    output.mkdir(parents=True, exist_ok=False)
    models = output / "models"
    logs = output / "logs"
    models.mkdir()
    logs.mkdir()
    families = args.families.split(",")
    domains = list(map(int, args.domains.split(",")))
    cases = []
    for family in families:
        for n in domains:
            exact = exact_histogram_count(family, n)
            if n <= 4:
                assert exact_label_count(family, n) == exact
            model = models / f"{family}-n{n}.blog"
            model.write_text(blog_text(family, n))
            cases.append({"family": family, "n": n, "exact": str(exact),
                          "model": str(model),
                          "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest()})
    manifest = {"task": "partition function through native posterior odds, post-compilation pilot",
                "platform": platform.platform(), "jar": str(args.jar),
                "jar_sha256": hashlib.sha256(args.jar.read_bytes()).hexdigest(),
                "repo": str(args.repo), "repetitions": args.repetitions,
                "timeout_s": args.timeout, "java_heap_limit": "1 GiB",
                "java_engines": {"lve": "fove.LiftedVarElim", "ljt": "fojt.LiftedJTEngine"},
                "reference_branch": "all factors one, Z0=8^n",
                "precision": {"bp": "exact FMPQ", "lve_ljt": "native double; numerical check rel_tol=1e-9"},
                "cases": cases}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if args.prepare_only:
        print(output, flush=True)
        return
    with (output / "results.jsonl").open("x") as stream:
        for case in cases:
            for rep in range(args.repetitions):
                for engine in ("lve", "ljt", "bp"):
                    key = f"{case['family']}-n{case['n']}-{engine}-r{rep}"
                    if engine == "bp":
                        command = [args.python, str(args.work / "bp_worker.py"),
                                   "--repo-root", str(args.repo), "--family", case["family"],
                                   "--domain", str(case["n"])]
                    else:
                        command = [args.java, "-Xmx1g", "-cp",
                                   str(args.work) + os.pathsep + str(args.jar),
                                   "CountAdapter", engine, case["model"], str(case["n"])]
                    result = bounded_run(command, args.timeout, args.work)
                    (logs / f"{key}.log").write_text(result.pop("stdout"))
                    stdout = (logs / f"{key}.log").read_text()
                    parsed = [json.loads(line) for line in stdout.splitlines()
                              if line.startswith("{") and line.endswith("}")]
                    result.update({"key": key, "engine": engine, "rep": rep, **case})
                    if result["status"] == "ok" and parsed:
                        result["measurement"] = parsed[-1]
                        value = parsed[-1].get("z", parsed[-1].get("value_exact"))
                        try:
                            if engine == "bp":
                                valid = str(value) == case["exact"]
                            else:
                                valid = math.isclose(float(value), float(case["exact"]),
                                                     rel_tol=1e-9, abs_tol=1e-8)
                            result["answer_matches"] = valid
                            if not valid:
                                result["status"] = "answer_mismatch"
                        except (TypeError, ValueError, OverflowError):
                            result["status"] = "invalid_answer"
                    elif result["status"] == "ok":
                        result["status"] = "missing_measurement"
                    stream.write(json.dumps(result, sort_keys=True) + "\n")
                    stream.flush()
                    print(key, result["status"], f"{result['process_wall_s']:.4f}s", flush=True)


if __name__ == "__main__":
    main()
