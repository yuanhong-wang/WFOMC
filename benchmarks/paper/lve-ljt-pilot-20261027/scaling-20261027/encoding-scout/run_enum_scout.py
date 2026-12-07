#!/usr/bin/env python3
"""Scout a faithful eight-valued categorical encoding with a hard NULL guard."""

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
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
JAR = _lifted_jar()
EDGES = {"path": [(i, i + 1) for i in range(1, 8)],
         "tree": [(1, 2), (1, 3), (2, 4), (2, 5), (3, 6), (3, 7), (4, 8)],
         "cycle": [(i, i + 1) for i in range(1, 8)] + [(1, 8)]}


def model_text(family, n):
    edges = set(EDGES[family])
    true_values = [2 if (i, j) in edges else 1 for i in range(1, 10) for j in range(1, 10)]
    values = true_values + [1] * 81
    return ("// Enum order c1..c8,NULL verified with the unmodified Type API.\n"
            f"type Person;\nguaranteed Person p[{n}];\n"
            "type Cell;\nguaranteed Cell c[8];\nrandom Cell CellOf(Person);\n"
            "random Boolean Probe;\n"
            "parfactor Person X. MultiArrayPotential[[1,1,1,1,1,1,1,1,0]] (CellOf(X));\n"
            "parfactor Person X, Person Y. MultiArrayPotential[["
            + ",".join(map(str, values)) + "]] (Probe,CellOf(X),CellOf(Y));\nquery Probe;\n")


def exact_count(family, n):
    factorials = [math.factorial(i) for i in range(n + 1)]
    def compositions(slots, remaining):
        if slots == 1:
            yield (remaining,)
        else:
            for first in range(remaining + 1):
                for suffix in compositions(slots - 1, remaining - first):
                    yield (first,) + suffix
    total = 0
    for counts in compositions(8, n):
        multiplicity = factorials[n] // math.prod(factorials[k] for k in counts)
        exponent = sum(counts[i - 1] * counts[j - 1] for i, j in EDGES[family])
        total += multiplicity * (1 << exponent)
    return total


def run(command, timeout):
    started = time.perf_counter()
    process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        stdout, _ = process.communicate(timeout=timeout)
        status = "process-ok" if process.returncode == 0 else "error"
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        stdout, _ = process.communicate()
        status = "timeout"
    return {"command": command, "process_status": status, "returncode": process.returncode,
            "process_wall_s": time.perf_counter() - started, "stdout": stdout}


def parsed_json(text):
    rows = [json.loads(line) for line in text.splitlines()
            if line.startswith("{") and line.endswith("}")]
    return rows[-1] if rows else None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--families", default="path,tree,cycle")
    parser.add_argument("--domains", default="2,4,8,12,16")
    parser.add_argument("--tag", default="results")
    args = parser.parse_args()
    output = _output_for(__file__, args.tag)
    output.mkdir(parents=True, exist_ok=False)
    (output / "models").mkdir()
    (output / "classes").mkdir()
    (output / "logs").mkdir()
    shutil.copyfile(PROJECT / "CountAdapter.java", output / "CountAdapter.java")
    compile_command = [str(_javac_executable()), "-cp", str(JAR), "-d", str(output / "classes"),
                       str(output / "CountAdapter.java"), str(ROOT / "InspectRange.java")]
    compiled = run(compile_command, 30)
    (output / "logs/javac.log").write_text(compiled.pop("stdout"))
    assert compiled["process_status"] == "process-ok", compiled
    initial_model = output / "models/path-n2.blog"
    initial_model.write_text(model_text("path", 2))
    classpath = str(output / "classes") + os.pathsep + str(JAR)
    inspected = run([str(_java_executable()), "-Xmx1g", "-cp", classpath, "InspectRange", str(initial_model)], 30)
    (output / "logs/type-range.log").write_text(inspected.pop("stdout"))
    range_info = parsed_json((output / "logs/type-range.log").read_text())
    assert range_info["size"] == 9 and range_info["null_index"] == 8, range_info
    manifest = {"task": "encoding scout, not a formal scaling benchmark",
                "enum_range": range_info, "guard": "NULL has zero weight in both selector branches",
                "reference_z0": "8^n, because the shared guard excludes NULL",
                "jar": str(JAR), "jar_sha256": sha(JAR),
                "adapter_sha256": sha(output / "CountAdapter.java"),
                "runner_sha256": sha(__file__), "compile": compiled,
                "timeout_s": 30, "java_heap_limit": "1 GiB",
                "families": args.families.split(","), "domains": list(map(int, args.domains.split(",")))}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    records = []
    with (output / "results.jsonl").open("x") as stream:
        for family in args.families.split(","):
            valid_small = {engine: True for engine in ("lve", "ljt")}
            for n in map(int, args.domains.split(",")):
                eligible = [engine for engine in valid_small if n <= 4 or valid_small[engine]]
                if not eligible:
                    break
                exact = exact_count(family, n)
                model = output / "models" / f"{family}-n{n}.blog"
                model.write_text(model_text(family, n))
                for engine in eligible:
                    command = [str(_java_executable()), "-Xmx1g", "-cp", classpath, "CountAdapter", engine, str(model), str(n)]
                    record = run(command, 30)
                    stdout = record.pop("stdout")
                    log = output / "logs" / f"{family}-n{n}-{engine}.log"
                    log.write_text(stdout)
                    measurement = parsed_json(stdout)
                    record.update({"family": family, "n": n, "engine": engine,
                                   "exact_count": str(exact), "model": str(model),
                                   "model_sha256": sha(model), "log": str(log), "measurement": measurement})
                    record["status"] = record["process_status"]
                    if record["process_status"] == "process-ok" and measurement is not None:
                        z = measurement.get("z")
                        try:
                            error = abs(z / float(exact) - 1)
                            valid = measurement["status"] == "ok" and math.isfinite(z) and error <= 1e-9
                        except (TypeError, ValueError, OverflowError):
                            error, valid = None, False
                        record.update({"relative_error": error, "answer_matches": valid,
                                       "status": "ok" if valid else "answer_mismatch"})
                    elif record["process_status"] == "process-ok":
                        record["status"] = "missing_measurement"
                    if record["status"] != "ok":
                        valid_small[engine] = False
                    records.append(record)
                    stream.write(json.dumps(record) + "\n")
                    stream.flush()
                    print(family, n, engine, record["status"], f"{record['process_wall_s']:.3f}s", flush=True)
    print(json.dumps([{key: row.get(key) for key in ("family", "n", "engine", "status", "process_wall_s", "relative_error")}
                      for row in records], indent=2))


if __name__ == "__main__":
    main()
