#!/usr/bin/env python3
"""Separate quiet LJT alpha=1 control after the equivalent alpha=0 failures.

The unchanged CountAdapter exposes alpha through its optional eight-cell n
argument, so we pass model,1,1 solely to set alpha. Its displayed eight-cell Z
and logZ are explicitly ignored; raw Probe bins alone validate original FS.
No engine, factor, schedule implementation, or shared adapter is modified.
"""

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
from collections import Counter
import json
import math
import os
from pathlib import Path
import shutil

import run_encoding_controls as controls


ROOT = Path(__file__).resolve().parent
base = controls.base


def validate_alpha1(row, oracle):
    raw = row["measurement"]
    if raw is None:
        return {"status": "missing_measurement"}
    if raw.get("alpha") != 1 or raw.get("domain_n") != 1:
        return {"status": "invalid_answer", "validation_error": "adapter alpha control arguments not applied"}
    # Only the display/recovery fields are masked in a validation COPY. The
    # actual posterior, model n, and untouched raw measurement remain recorded.
    validation_copy = dict(raw, domain_n=-1, z=None)
    result = base.validate({"engine": "ljt", "n": row["n"], "measurement": validation_copy}, oracle)
    result.update(adapter_eight_cell_z_ignored=True, adapter_eight_cell_log_z_ignored=True,
                  recovery="ONLY log(prob_true)-log(prob_false)+originalFSlogC; not adapter z/log_z")
    return result


def controller(args):
    output = (_output_for(__file__, args.tag)).resolve()
    output.mkdir(parents=True, exist_ok=False)
    for name in ("models", "stdout", "stderr", "classes", "source-snapshot"):
        (output / name).mkdir()
    adapter = base.PILOT / "CountAdapter.java"
    for source in (Path(__file__).resolve(), Path(controls.__file__).resolve(), Path(base.__file__).resolve(), adapter):
        shutil.copyfile(source, output / "source-snapshot" / source.name)
    default_manifest = _archive_for(__file__, "encoding-controls-n2-n3/manifest.json")
    default_records = _archive_for(__file__, "encoding-controls-n2-n3/results.jsonl")
    previous = [json.loads(line) for line in default_records.read_text().splitlines()]
    cases = []
    for variant in controls.VARIANTS:
        default_n2 = next(row for row in previous if row["variant"] == variant and row["n"] == 2 and row["engine"] == "ljt")
        if default_n2["status"] == "ok":
            raise ValueError("alpha1 sensitivity not justified: defaultalpha already passed")
        if default_n2["status"] in ("parse_error", "model_semantic_error"):
            raise ValueError("Do not repeat a parser/semantic error under an unrelated fusion setting")
        for n in (2, 3):
            model = output / "models" / f"fs-{variant}-n{n}.blog"
            model.write_text(controls.model_text(n, variant))
            oracle = base.BASE.rational_summary(base.BASE.exact_oracle(base.FAMILY, n))
            cases.append({"variant": variant, "n": n, "model": str(model), "model_sha256": controls.sha(model), "oracle": oracle})
    compile_command = [str(_javac_executable()), "-cp", str(args.jar), "-d", str(output / "classes"), str(output / "source-snapshot/CountAdapter.java")]
    compilation = base.bounded(compile_command, output / "stdout/javac.log", output / "stderr/javac.log", args.timeout)
    if compilation["returncode"] != 0:
        raise RuntimeError("Unchanged CountAdapter compilation failed")
    manifest = {"protocol": "SEPARATE LJT native official alpha=1 fusion sensitivity; quiet original CountAdapter",
        "domains": [2, 3], "variants": controls.VARIANTS, "engine": "ljt", "planned_slots": 4, "repetitions": 1,
        "native_options": {"alpha": 1, "ondemand": False, "parameterised": False, "verbose": False},
        "adapter_args": "CountAdapter ljt model.blog 1 1; first1 is ONLY adapter display-mode argument, not FS domain",
        "ignored_fields": ["z", "log_z", "reference_z0"], "recovery": "original Probe posterior logodds + FS logC(n), actual n frommodel",
        "default_failures_manifest": str(default_manifest), "default_manifest_sha256": controls.sha(default_manifest),
        "default_records_sha256": controls.sha(default_records), "default_failures_preserved": True,
        "no_engine_changes": True, "no_bp_reruns": True, "no_ground_fallback": True,
        "timeout_s": args.timeout, "rss_limit_gib": 4, "java_heap_gib": 1,
        "stop_policy": "first n2 failure skips n3 for same variant; no enlargement or repeated identical parseerror",
        "runner_sha256": controls.sha(__file__), "controls_runner_sha256": controls.sha(controls.__file__),
        "signed_runner_sha256": controls.sha(base.__file__), "adapter_sha256": controls.sha(adapter),
        "jar": str(args.jar), "jar_sha256": controls.sha(args.jar), "cases": cases, "adapter_compilation": compilation}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    rows, stopped = [], {}
    with (output / "results.jsonl").open("x") as stream:
        for case in cases:
            variant, n = case["variant"], case["n"]
            row = {"variant": variant, "n": n, "engine": "ljt", "alpha": 1, "rep": 0,
                   "model": case["model"], "model_sha256": case["model_sha256"]}
            if variant in stopped:
                row.update(status="not_attempted", reason=stopped[variant], measurement=None)
            else:
                name = f"{variant}-n{n}-ljt-alpha1"
                command = [str(base.JAVA), "-Xmx1g", "-cp", str(output / "classes") + os.pathsep + str(args.jar), "CountAdapter", "ljt", case["model"], "1", "1"]
                row.update(base.bounded(command, output / "stdout" / (name + ".log"), output / "stderr" / (name + ".log"), args.timeout))
                controls.classify_failure(row)
                if row["process_status"] == "process_ok":
                    row.update(validate_alpha1(row, case["oracle"]))
                if row["status"] != "ok":
                    stopped[variant] = f"stopped after n={n},alpha1,status={row['status']}"
            rows.append(row)
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            stream.flush()
            print(variant, n, "ljt-alpha1", row["status"], row.get("process_wall_s"), flush=True)
    summary = {"slots": len(rows), "status_counts": dict(Counter(row["status"] for row in rows)), "single_trials": True,
               "rows": [{key: row.get(key) for key in ("variant", "n", "engine", "alpha", "status", "process_wall_s", "reason")}
                         | {"total_s": row["measurement"].get("total_s") if row.get("measurement") and row["status"] == "ok" else None} for row in rows]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def self_test():
    n = 2
    value = base.BASE.exact_oracle(base.FAMILY, n)
    oracle = base.BASE.rational_summary(value)
    ratio = float(value / (2 ** (n * n + n) * base.WEIGHT ** (n * n)))
    pt, pf = ratio / (1 + ratio), 1 / (1 + ratio)
    raw = {"status": "ok", "total_s": .1, "alpha": 1, "domain_n": 1, "z": 8 * ratio,
           "log_z": math.log(8 * ratio), "prob_true": pt, "prob_false": pf}
    row = {"n": n, "measurement": raw}
    result = validate_alpha1(row, oracle)
    assert result["status"] == "ok"
    assert raw["domain_n"] == 1 and raw["z"] == 8 * ratio
    assert result["adapter_eight_cell_z_ignored"]
    raw["prob_true"] = 0
    raw["prob_false"] = 1
    assert validate_alpha1(row, oracle)["status"] == "invalid_posterior"
    print("alpha1 raw-bin validation COPY self-test PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jar", type=Path, default=base.JAR)
    parser.add_argument("--tag", default="encoding-controls-ljt-alpha1")
    parser.add_argument("--timeout", type=float, default=10)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test() if args.self_test else controller(args)


if __name__ == "__main__":
    main()
