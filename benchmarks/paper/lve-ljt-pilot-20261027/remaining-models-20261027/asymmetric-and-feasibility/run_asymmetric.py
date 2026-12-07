#!/usr/bin/env python3
"""Bounded Cell Asymmetric post-compilation pilot with all scheduled slots."""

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
import importlib.util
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

import psutil

from input_spec import EDGES, validate_supplement


ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_helper(path):
    spec = importlib.util.spec_from_file_location("frozen_pilot_helper", path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    helper.EDGES["asymmetric"] = list(EDGES)
    return helper


def bounded_run(command, log, cwd, env=None):
    started, maximum, reason = time.perf_counter(), 0, None
    with log.open("w") as stream:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        monitored = psutil.Process(process.pid)
        while process.poll() is None:
            try:
                maximum = max(maximum, sum(item.memory_info().rss
                                          for item in [monitored] + monitored.children(recursive=True)
                                          if item.is_running()))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            if maximum > 4 << 30:
                reason = "memory"
            elif time.perf_counter() - started > 30:
                reason = "timeout"
            if reason:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                break
            try:
                process.wait(timeout=.025)
            except subprocess.TimeoutExpired:
                pass
    return {"command": command, "returncode": process.returncode,
            "process_status": reason or ("process-ok" if process.returncode == 0 else "error"),
            "process_wall_s": time.perf_counter() - started,
            "peak_rss_bytes_sampled": maximum, "rss_sampling_interval_s": .025,
            "log": str(log), "timeout_s": 30, "rss_limit_bytes": 4 << 30}


def parse_measurement(log):
    rows = [json.loads(line) for line in log.read_text(errors="replace").splitlines()
            if line.startswith("{") and line.endswith("}")]
    return rows[-1] if rows else None


def error_kind(log):
    text = log.read_text(errors="replace")
    if "Requested array size exceeds VM limit" in text:
        return "vm_array_limit"
    if "Java heap space" in text:
        return "java_heap_space"
    if "no lifted inference operators can be applied" in text:
        return "no_available_operators"
    return "other"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=_repository_root())
    parser.add_argument("--jar", type=Path, default=_lifted_jar())
    parser.add_argument("--bp-python", default=str(_python_executable()))
    parser.add_argument("--domains", default="1,2,4,8,12,16")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--tag", default="results-r3")
    parser.add_argument("--supplement", type=Path, required=True,
                        help="Original benchmark_problem_instances.tex; validates the transcribed asymmetric graph")
    args = parser.parse_args()
    supplement = args.supplement.resolve()
    validate_supplement(supplement)
    output = _output_for(__file__, args.tag)
    output.mkdir(parents=True, exist_ok=False)
    for name in ("models", "logs", "classes", "source-snapshot"):
        (output / name).mkdir()
    snapshots = {}
    for name in ("CountAdapter.java", "bp_worker.py", "run_pilot.py"):
        copied = output / "source-snapshot" / name
        shutil.copyfile(PILOT / name, copied)
        snapshots[name] = {"path": str(copied), "sha256": sha(copied)}
    helper = load_helper(output / "source-snapshot/run_pilot.py")
    command = [str(_javac_executable()), "-cp", str(args.jar), "-d", str(output / "classes"),
               str(output / "source-snapshot/CountAdapter.java")]
    compilation = bounded_run(command, output / "logs/javac.log", ROOT)
    assert compilation["process_status"] == "process-ok", compilation
    cases = []
    for n in map(int, args.domains.split(",")):
        started = time.perf_counter()
        exact = helper.exact_histogram_count("asymmetric", n)
        validation = {"histogram_states": math.comb(n + 7, 7), "exact_histogram_count": str(exact)}
        if n <= 4:
            labels = helper.exact_label_count("asymmetric", n)
            assert labels == exact
            validation.update({"independent_label_enumeration": str(labels), "all_equal": True})
        preparation = time.perf_counter() - started
        model = output / "models" / f"asymmetric-n{n}.blog"
        model.write_text(helper.blog_text("asymmetric", n))
        cases.append({"n": n, "exact_count": str(exact), "model": str(model),
                      "model_sha256": sha(model), "oracle_preparation_s": preparation,
                      "validation": validation})
    manifest = {"family": "paper Cell Asymmetric", "edges_1_based": EDGES,
                "scope": "post-cell-compilation scalar W,R; E marginalized; not end-to-end logical compilation",
                "native_encoding": "three Boolean label bits, ordered asymmetric 1/2 pair factors; Probe=false all1",
                "reference_z0": "8^n; both native posterior bins captured directly",
                "source_supplement": str(supplement), "source_supplement_sha256": sha(supplement),
                "jar": str(args.jar), "jar_sha256": sha(args.jar), "source_snapshots": snapshots,
                "runner_sha256": sha(__file__), "wrapper_sha256": sha(ROOT / "bp_asymmetric_worker.py"),
                "input_spec_sha256": sha(ROOT / "input_spec.py"), "compile": compilation,
                "cases": cases, "repetitions": args.repetitions, "engines": ["lve", "ljt", "bp"],
                "timeout_s": 30, "rss_limit_bytes": 4 << 30, "java_heap_limit": "1 GiB",
                "relative_tolerance": 1e-9, "java_version": subprocess.run([str(_java_executable()), "-version"], capture_output=True, text=True).stderr,
                "platform": platform.platform(), "python": os.sys.executable, "bp_python": args.bp_python,
                "repo_head": subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True).strip(),
                "repo_diff_sha256": hashlib.sha256(subprocess.check_output(["git", "-C", str(args.repo), "diff", "--binary", "HEAD"])).hexdigest(),
                "environment": {key: os.environ.get(key) for key in ("PATH", "GANAK", "PYTHONHASHSEED", "LD_LIBRARY_PATH")}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    failures, records = {}, []
    classpath = str(output / "classes") + os.pathsep + str(args.jar)
    env = dict(os.environ, PYTHONPATH=str(args.repo / "src"), PYTHONHASHSEED="0")
    with (output / "results.jsonl").open("x") as stream:
        for case in cases:
            for engine in ("lve", "ljt", "bp"):
                for rep in range(args.repetitions):
                    key = f"asymmetric-n{case['n']}-{engine}-r{rep}"
                    record = {"key": key, "engine": engine, "rep": rep, **case}
                    if engine in failures:
                        record.update({"status": "not_attempted", "reason": "stop_after_first_failure",
                                       "stopped_by": failures[engine], "process_wall_s": None})
                    else:
                        if engine == "bp":
                            command = [args.bp_python, str(ROOT / "bp_asymmetric_worker.py"),
                                       "--base-worker", str(output / "source-snapshot/bp_worker.py"),
                                       "--repo", str(args.repo), "--n", str(case["n"])]
                        else:
                            command = [str(_java_executable()), "-Xmx1g", "-cp", classpath, "CountAdapter", engine,
                                       case["model"], str(case["n"])]
                        result = bounded_run(command, output / "logs" / (key + ".log"), ROOT,
                                             env if engine == "bp" else None)
                        record.update(result)
                        parsed = parse_measurement(Path(record["log"]))
                        record["measurement"] = parsed
                        record["status"] = result["process_status"]
                        if result["process_status"] == "process-ok" and parsed is not None:
                            try:
                                if engine == "bp":
                                    valid = parsed["value_exact"] == case["exact_count"]
                                    error = 0. if valid else abs(float(parsed["value_exact"]) / int(case["exact_count"]) - 1)
                                else:
                                    assert parsed["status"] == "ok" and parsed["prob_true"] > 0 and parsed["prob_false"] > 0
                                    error = abs(parsed["z"] / int(case["exact_count"]) - 1)
                                    valid = math.isfinite(error) and error <= 1e-9
                                record.update({"relative_error": error, "answer_matches": valid,
                                               "status": "ok" if valid else "answer_mismatch"})
                            except (AssertionError, KeyError, TypeError, ValueError, OverflowError) as error:
                                record.update({"status": "invalid_answer", "validation_error": str(error)})
                        elif result["process_status"] == "process-ok":
                            record["status"] = "missing_measurement"
                        if record["status"] != "ok":
                            record["error_kind"] = error_kind(Path(record["log"])) if record["status"] == "error" else record["status"]
                            failures[engine] = key
                    records.append(record)
                    stream.write(json.dumps(record, sort_keys=True) + "\n")
                    stream.flush()
                    print(key, record["status"], record.get("process_wall_s"), flush=True)
    summaries = []
    for case in cases:
        for engine in ("lve", "ljt", "bp"):
            rows = [row for row in records if row["n"] == case["n"] and row["engine"] == engine]
            valid = [row for row in rows if row["status"] == "ok"]
            complete = len(valid) == args.repetitions
            summaries.append({"n": case["n"], "engine": engine,
                              "statuses": [row["status"] for row in rows],
                              "attempted": sum(row["status"] != "not_attempted" for row in rows),
                              "successful_repetitions": len(valid),
                              "median_process_wall_s": statistics.median(row["process_wall_s"] for row in valid) if complete else None,
                              "median_inprocess_total_s": statistics.median(row["measurement"]["total_s"] for row in valid) if complete else None,
                              "max_relative_error": max((row["relative_error"] for row in valid), default=None)})
    (output / "summary.json").write_text(json.dumps({"planned_slots": len(records), "summaries": summaries}, indent=2) + "\n")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
