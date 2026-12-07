#!/usr/bin/env python3
"""Sequential repeated fresh-process runs of the unchanged BP scout worker."""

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
import platform
import shutil
import statistics
import subprocess
import sys

import psutil

from run_bp_scout import DIAGNOSTICS, ROOT, bounded, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--domains", default="16,32,64")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--memory-gib", type=float, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    args.output = args.output.resolve()
    domains = [int(n) for n in args.domains.split(",")]
    if args.repetitions < 1 or not domains or min(domains) < 1:
        parser.error("positive repetitions and domains required")
    args.output.mkdir(parents=True, exist_ok=False)
    for name in ("logs", "source-snapshot"):
        (args.output / name).mkdir()
    worker = ROOT / "run_bp_scout.py"
    for path in (worker, Path(__file__).resolve()):
        shutil.copyfile(path, args.output / "source-snapshot" / path.name)
    source = args.repo / "models/paper/imdb-worked-under-fo2.mln"
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONPATH=str(args.repo / "src"))
    manifest = {"kind": "bounded original-input IMDB BP diagnostic; not historical baselines",
                "domains": domains, "repetitions": args.repetitions,
                "expected_calls": len(domains) * args.repetitions,
                "fresh_process_per_call": True, "sequential_calls": True,
                "timeout_s": args.timeout, "aggregate_descendant_rss_limit_gib": args.memory_gib,
                "logical_cpu_count": psutil.cpu_count(logical=True),
                "physical_cpu_count": psutil.cpu_count(logical=False),
                "cpu_affinity": "not set; platform scheduler chooses placement",
                "concurrency_note": "BP calls are serial; separate native-LVE/LJT diagnostic may run concurrently",
                "python": sys.executable, "python_version": sys.version, "platform": platform.platform(),
                "source_mln": str(source), "source_mln_sha256": sha(source),
                "repo_head": subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True).strip(),
                "repo_status_porcelain": subprocess.check_output(["git", "-C", str(args.repo), "status", "--porcelain"], text=True).strip(),
                "runner_sha256": sha(__file__), "worker_sha256": sha(worker),
                "frozen_diagnostics_sha256": sha(DIAGNOSTICS),
                "environment": {key: env.get(key) for key in ("PATH", "GANAK", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "PYTHONHASHSEED")},
                "resource_scope": "entire fresh worker, including imports and post-solve validation",
                "oracle": "see unchanged worker; exact rational logZ vs Decimal80 closed-form log-sum-exp"}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    records = []
    with (args.output / "results.jsonl").open("x") as stream:
        for n in domains:
            for rep in range(args.repetitions):
                command = [sys.executable, str(worker), "--worker", "--repo", str(args.repo), "--n", str(n)]
                row = {"n": n, "rep": rep, "engine": "bp", **bounded(
                    command, args.output / "logs" / f"imdb-n{n}-r{rep}.log", args.timeout, args.memory_gib, env)}
                records.append(row)
                stream.write(json.dumps(row, sort_keys=True) + "\n")
                stream.flush()
                measure = row["measurement"] or {}
                print(f"n={n} r={rep} status={row['status']} wall={row['process_wall_s']:.3f}s solve={measure.get('solve_s')} search={measure.get('search_s')}", flush=True)
    summaries = []
    for n in domains:
        cohort = [row for row in records if row["n"] == n]
        valid = [row for row in cohort if row["status"] == "ok"]
        entry = {"n": n, "statuses": [row["status"] for row in cohort],
                 "successful_repetitions": len(valid),
                 "exact_hashes_agree": len({row["measurement"]["value_sha256"] for row in valid}) == 1 if valid else None,
                 "max_peak_rss_bytes": max(row["peak_rss_bytes"] for row in cohort)}
        for key in ("parse_s", "solve_s", "total_s", "search_s", "dp_s"):
            entry["median_" + key] = statistics.median(row["measurement"][key] for row in valid) if valid else None
        entry["median_process_wall_s"] = statistics.median(row["process_wall_s"] for row in valid) if valid else None
        summaries.append(entry)
    (args.output / "summary.json").write_text(json.dumps({"records": len(records), "summaries": summaries}, indent=2) + "\n")


if __name__ == "__main__":
    main()
