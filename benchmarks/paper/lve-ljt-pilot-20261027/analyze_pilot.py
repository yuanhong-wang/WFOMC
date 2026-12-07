#!/usr/bin/env python3
"""Validate all attempted slots; summarize only complete successful triples."""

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

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import statistics
import subprocess


def main():
    root = Path(__file__).resolve().parent
    run = root / "pilot-r3"
    manifest = json.loads((run / "manifest.json").read_text())
    rows = [json.loads(line) for line in (run / "results.jsonl").read_text().splitlines()]
    expected = {(f"{case['family']}-n{case['n']}-{engine}-r{rep}")
                for case in manifest["cases"] for rep in range(manifest["repetitions"])
                for engine in ("lve", "ljt", "bp")}
    keys = [r["key"] for r in rows]
    assert len(keys) == len(set(keys))
    assert set(keys) == expected
    grouped = defaultdict(list)
    errors = []
    for row in rows:
        grouped[row["family"], row["n"], row["engine"]].append(row)
        if row["status"] == "ok":
            assert row["answer_matches"] is True
        else:
            log = (run / "logs" / f"{row['key']}.log").read_text()
            kind = ("vm_array_limit" if "Requested array size exceeds VM limit" in log
                    else "unclassified")
            errors.append({"key": row["key"], "raw_status": row["status"],
                           "failure_kind": kind})
    summary = []
    for (family, n, engine), records in sorted(grouped.items()):
        success = all(r["status"] == "ok" for r in records)
        entry = {"family": family, "n": n, "engine": engine,
                 "repetitions": len(records), "all_three_ok": success,
                 "statuses": dict(Counter(r["status"] for r in records))}
        if success:
            entry["median_total_s"] = statistics.median(r["measurement"]["total_s"] for r in records)
            entry["median_process_wall_s"] = statistics.median(r["process_wall_s"] for r in records)
            if engine == "bp":
                entry["q"] = records[0]["measurement"]["q"]
        summary.append(entry)
    source_hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                     for name in ("run_pilot.py", "bp_worker.py", "CountAdapter.java", "analyze_pilot.py")}
    provenance = {"java_version": subprocess.run([str(_java_executable()), "-version"], capture_output=True, text=True).stderr,
                  "source_sha256": source_hashes,
                  "jar_sha256": manifest["jar_sha256"],
                  "author_binary_url": "https://raw.githubusercontent.com/StatisticalRelationalAI/LiftedCausalInference/2fa9fd6b21e70345ffef62424a4107e4f022e7a5/instances/ljt-v1.0-jar-with-dependencies.jar",
                  "downloaded_mirror_url": "https://raw.githubusercontent.com/tristndev/ComPI/7ad5db4e249406bee952390cbf260c67f6a9eb0b/3_PInBench/fojt.jar"}
    report = {"attempted": len(rows), "expected": len(expected),
              "raw_status_counts": dict(Counter(r["status"] for r in rows)),
              "all_successes_validated": True, "failures": errors, "summary": summary,
              "max_relative_java_error": max(abs(r["measurement"]["z"] / int(r["exact"]) - 1)
                                             for r in rows if r["engine"] != "bp" and r["status"] == "ok")}
    (root / "analysis.json").write_text(json.dumps(report, indent=2) + "\n")
    (root / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    with (root / "summary.csv").open("w") as stream:
        fields = ["family", "n", "engine", "repetitions", "all_three_ok", "median_total_s", "median_process_wall_s", "q", "statuses"]
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(summary)
    print(json.dumps({k: report[k] for k in ("attempted", "expected", "raw_status_counts", "all_successes_validated", "max_relative_java_error")}, indent=2))


if __name__ == "__main__":
    _migration.historical_only()
