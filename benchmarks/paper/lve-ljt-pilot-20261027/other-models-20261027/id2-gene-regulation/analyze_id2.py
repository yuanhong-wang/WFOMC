#!/usr/bin/env python3
"""Read immutable raw runs; refine VM diagnostics without rewriting records."""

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


from collections import Counter
import json
from pathlib import Path
import statistics

from run_id2 import ROOT, sha


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def refined_status(row):
    if row.get("log"):
        log = Path(row["log"]).read_text()
        if "Requested array size exceeds VM limit" in log:
            return "java_array_size_limit"
        if "java.lang.OutOfMemoryError: Java heap space" in log:
            return "java_heap_space"
    return row["status"]


def main():
    baseline = read_rows(ROOT / "results-r3/results.jsonl")
    sensitivity = read_rows(ROOT / "heap-sensitivity-3g/results.jsonl")
    groups = []
    for protocol, rows in (("original-1g", baseline), ("heap-sensitivity-3g", sensitivity)):
        for n, engine in sorted({(row["n"], row["engine"]) for row in rows}):
            cohort = [row for row in rows if row["n"] == n and row["engine"] == engine]
            valid = [row for row in cohort if row["status"] == "ok"]
            complete = len(valid) == len(cohort)
            groups.append({"protocol": protocol, "n": n, "engine": engine,
                           "slots": len(cohort), "ok": len(valid),
                           "raw_statuses": [row["status"] for row in cohort],
                           "refined_statuses": [refined_status(row) for row in cohort],
                           "complete_successful_cohort": complete,
                           "median_total_s_successes_only": statistics.median(row["measurement"]["total_s"] for row in valid) if valid else None,
                           "median_process_wall_s_successes_only": statistics.median(row["process_wall_s"] for row in valid) if valid else None,
                           "peak_rss_bytes": max((row.get("peak_rss_bytes", 0) for row in cohort), default=0)})
    bp8 = [row for row in baseline if row["n"] == 8 and row["engine"] == "bp" and row["status"] == "ok"]
    lve8 = [row for row in sensitivity if row["n"] == 8 and row["status"] == "ok"]
    bp_total = statistics.median(row["measurement"]["total_s"] for row in bp8)
    lve_total = statistics.median(row["measurement"]["total_s"] for row in lve8)
    bp_wall = statistics.median(row["process_wall_s"] for row in bp8)
    lve_wall = statistics.median(row["process_wall_s"] for row in lve8)
    all_rows = baseline + sensitivity
    report = {
        "base_raw_status_counts": dict(Counter(row["status"] for row in baseline)),
        "sensitivity_raw_status_counts": dict(Counter(row["status"] for row in sensitivity)),
        "refined_failures": [{"protocol": protocol, "key": row["key"], "raw_status": row["status"],
                              "refined_status": refined_status(row), "log": row.get("log")}
                             for protocol, rows in (("original-1g", baseline), ("heap-sensitivity-3g", sensitivity))
                             for row in rows if row["status"] not in ("ok", "not_attempted")],
        "cohorts": groups,
        "n8_three_repetition_comparison": {"bp_total_s": bp_total, "lve_3g_total_s": lve_total,
                                            "lve_over_bp_total_ratio": lve_total / bp_total,
                                            "bp_process_wall_s": bp_wall, "lve_3g_process_wall_s": lve_wall,
                                            "lve_over_bp_wall_ratio": lve_wall / bp_wall,
                                            "bp_peak_rss_bytes": max(row["peak_rss_bytes"] for row in bp8),
                                            "lve_3g_peak_rss_bytes": max(row["peak_rss_bytes"] for row in lve8)},
        "validation": {"independent_original_world_enumeration_n": [1, 2],
                       "all_successful_bp_hashes_equal_exact_independent_oracle": all(row.get("exact_hash_matches", False) for row in baseline if row["engine"] == "bp" and row["status"] == "ok"),
                       "max_native_residual_abs_error": max(row.get("residual_abs_error", 0) for row in all_rows),
                       "max_logz_abs_error": max(row.get("logz_abs_error", 0) for row in all_rows)},
        "qualifications": ["Results concern this released implementation, exact input encoding, options, and resource protocol; not theoretical LVE/LJT inapplicability.",
                           "Native engines count via one conditioned global-Probe marginal; BP counts the original MLN directly with exact rational arithmetic.",
                           "The original 1GiB Java heap and separate 3GiB sensitivity are not pooled.",
                           "BP n16 has one exact success, one timeout, and one not-attempted slot; its successful-only timing is censored, not a completed three-repetition result.",
                           "JVM array-size limit is distinguished from heap exhaustion and the external aggregate-RSS limit."],
        "input_hashes": {str(path.relative_to(ROOT)): sha(path) for path in
                         (ROOT / "results-r3/results.jsonl", ROOT / "results-r3/manifest.json",
                          ROOT / "heap-sensitivity-3g/results.jsonl", ROOT / "heap-sensitivity-3g/manifest.json")},
        "frozen_artifact_hashes": {
            str(path.relative_to(ROOT)): sha(path)
            for protocol in ("results-r3", "heap-sensitivity-3g")
            for directory in ("source-snapshot", "models", "classes")
            for path in sorted((ROOT / protocol / directory).iterdir()) if path.is_file()
        },
        "analysis_script_sha256": sha(__file__),
    }
    (ROOT / "analysis.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    _migration.historical_only()
