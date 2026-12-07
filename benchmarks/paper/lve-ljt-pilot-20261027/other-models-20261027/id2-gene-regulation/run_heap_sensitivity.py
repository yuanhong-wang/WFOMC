#!/usr/bin/env python3
"""Separate, sequential 3 GiB Java-heap control; original logs stay unchanged."""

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
import json
import os
from pathlib import Path
import shutil
import subprocess

from run_id2 import ROOT, bounded, sha, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="heap-sensitivity-3g")
    args = parser.parse_args()
    base = ROOT / "results-r3"
    base_manifest = json.loads((base / "manifest.json").read_text())
    output = _output_for(__file__, args.tag)
    output.mkdir(parents=True, exist_ok=False)
    for name in ("logs", "models", "classes", "source-snapshot"):
        (output / name).mkdir()
    adapter = output / "source-snapshot/CountAdapter.java"
    shutil.copyfile(base_manifest["adapter_source_snapshot"], adapter)
    shutil.copyfile(__file__, output / "source-snapshot/run_heap_sensitivity.py")
    jar = base_manifest["jar"]
    compilation = subprocess.run([str(_javac_executable()), "-cp", jar, "-d", str(output / "classes"), str(adapter)],
                                 text=True, capture_output=True, timeout=30)
    (output / "logs/javac.log").write_text(compilation.stdout + compilation.stderr)
    if compilation.returncode:
        raise RuntimeError("Unchanged adapter did not compile")
    cases = []
    for original in base_manifest["cases"]:
        if original["n"] not in (8, 16):
            continue
        model = output / "models" / Path(original["model"]).name
        shutil.copyfile(original["model"], model)
        if sha(model) != original["model_sha256"]:
            raise RuntimeError("Copied model differs from the original pilot")
        cases.append({**original, "model": str(model), "repetitions": 3 if original["n"] == 8 else 1})
    manifest = {"kind": "separate Java heap sensitivity, no change to model/engine/query",
                "base_manifest": str(base / "manifest.json"), "base_manifest_sha256": sha(base / "manifest.json"),
                "jar": jar, "jar_sha256": sha(jar), "adapter_sha256": sha(adapter),
                "runner_sha256": sha(__file__), "base_runner_sha256": sha(ROOT / "run_id2.py"),
                "java_heap_limit": "3GiB", "timeout_s": 30, "aggregate_rss_limit_gib": 4,
                "concurrency": 1, "planned_slots": 4, "cases": cases,
                "protocol": "n8 first trial counts as rep0; if successful complete reps1/2, then one n16 scout; first non-ok stops all remaining slots"}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    records = []
    stopped = None
    env = dict(os.environ, PYTHONHASHSEED="0")
    with (output / "results.jsonl").open("x") as stream:
        for case in cases:
            for rep in range(case["repetitions"]):
                key = f"id2-n{case['n']}-lve-3g-r{rep}"
                row = {"key": key, "engine": "lve", "rep": rep, "java_heap": "3GiB", **case}
                if stopped:
                    row.update(status="not_attempted", reason=stopped)
                else:
                    command = [str(_java_executable()), "-Xmx3g", "-cp", str(output / "classes") + os.pathsep + jar,
                               "CountAdapter", "lve", case["model"]]
                    log = output / "logs" / (key + ".log")
                    row.update(bounded(command, log, 30, 4, env))
                    row["status"] = row["process_status"]
                    if "OutOfMemoryError" in log.read_text():
                        row.update(status="java_heap_memory", diagnostic="native java.lang.OutOfMemoryError retained verbatim in log")
                    elif row["process_status"] == "process-ok":
                        try:
                            if row["measurement"] is None:
                                row["status"] = "missing_measurement"
                            else:
                                row.update(validate(row["measurement"], case, "lve"))
                        except (ValueError, KeyError, TypeError, OverflowError) as error:
                            row.update(status="invalid_answer", validation_error=str(error))
                    if row["status"] != "ok":
                        stopped = key + " (" + row["status"] + ")"
                records.append(row)
                stream.write(json.dumps(row, sort_keys=True) + "\n")
                stream.flush()
                print(key, row["status"], f"{row.get('process_wall_s', 0):.3f}s", flush=True)
    summary = {"planned_slots": 4, "attempted_slots": sum(row["status"] != "not_attempted" for row in records),
               "successful_slots": sum(row["status"] == "ok" for row in records),
               "statuses": {row["key"]: row["status"] for row in records}, "records": records}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    _migration.historical_only()
