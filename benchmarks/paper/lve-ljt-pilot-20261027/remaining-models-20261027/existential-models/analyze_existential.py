#!/usr/bin/env python3
"""Audit immutable existential-model trial records; never rerun inference."""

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

from run_existential import ROOT,sha


def main():
    output=ROOT/"results-r1"
    rows=[json.loads(line) for line in (output/"results.jsonl").read_text().splitlines()]
    failed=[]
    for row in rows:
        if row["status"] not in ("ok","not_attempted"):
            item={key:row.get(key) for key in ("key","status","log","process_wall_s","residual_abs_error")}
            if row.get("log") and "ClassCastException" in Path(row["log"]).read_text():
                item["diagnostic"]="ClassCastException CountingTerm to FuncAppTerm in FOJT construction"
            if row["status"]=="answer_mismatch":
                item.update(expected_z=3,recovered_z=2.025,qualification="Unvalidated candidate representation; do not attribute fault to the general LVE algorithm")
            failed.append(item)
    report={
        "planned_slots":50,"attempted_slots":sum(row["status"]!="not_attempted" for row in rows),
        "status_counts":dict(Counter(row["status"] for row in rows)),
        "native_count_validated_answers":sum(row["status"]=="ok" and row["representation"]=="native-count" for row in rows),
        "finite_ground_validated_answers":sum(row["status"]=="ok" and row["representation"]=="finite-ground" for row in rows),
        "paper_bp_exact_validated_answers":sum(row["status"]=="ok" and row["engine"]=="bp" for row in rows),
        "all_successful_bp_exact_hashes_match":all(row.get("exact_hash_matches",False) for row in rows if row["engine"]=="bp" and row["status"]=="ok"),
        "max_successful_native_residual_abs_error":max(row.get("residual_abs_error",0) for row in rows if row["status"]=="ok"),
        "failures":failed,
        "valid_runtime_points":[{key:row.get(key) for key in ("key","family","representation","engine","n","process_wall_s","peak_rss_bytes")}
                                | {"total_s":row["measurement"]["total_s"]} for row in rows if row["status"]=="ok"],
        "qualifications":["Single trial per size, not a repeated timing estimate.",
                          "Native-count inputs are candidate encodings that failed validation; no native-count timing is accepted as a valid count benchmark.",
                          "Finite-ground uses explicit nullary Boolean variables and finite-n row-OR tables; these are not fully lifted inputs.",
                          "BP uses the actual paper benchmark's input builder and exact rational arithmetic; the native engines use a Probe count reduction and binary64.",
                          "Timeout, heap-space failure, and candidate answer mismatch do not establish theoretical LVE/LJT inapplicability.",
                          "Java heap is 1GiB while the common external aggregate-RSS limit is4GiB; no larger-heap sensitivity was run here."],
        "raw_hashes":{name:sha(output/name) for name in ("manifest.json","results.jsonl","summary.json")},
        "frozen_artifact_hashes":{str(path.relative_to(ROOT)):sha(path) for directory in ("models","source-snapshot","classes")
                                  for path in sorted((output/directory).iterdir()) if path.is_file()},
        "table_audit_hashes":{name:sha(ROOT/name) for name in ("InspectNativeTables.java","InspectNativeTables.class","native-count-table-audit.txt")},
        "analysis_script_sha256":sha(__file__)}
    (ROOT/"analysis.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({key:report[key] for key in ("planned_slots","attempted_slots","status_counts","native_count_validated_answers","finite_ground_validated_answers","paper_bp_exact_validated_answers","max_successful_native_residual_abs_error")},indent=2))


if __name__ == "__main__":
    _migration.historical_only()
