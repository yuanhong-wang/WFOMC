#!/usr/bin/env python3
"""Correctness-only official ordinary VE controls on two unchanged n=2 inputs."""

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

from fractions import Fraction
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
JAR = _lifted_jar()
SOURCE = ROOT / "GroundVerificationAdapter.java"
SPEC = importlib.util.spec_from_file_location("bounded_native_ground_control", ROOT / "run_fs_diagnostics.py")
OBSERVER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(OBSERVER)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if digest(JAR) != OBSERVER.JAR_SHA:
        raise SystemExit("Unexpected official binary hash")
    output = _output_for(__file__, 'ground-ve-control')
    output.mkdir(parents=True, exist_ok=False)
    classes = output / "classes"
    classes.mkdir()
    subprocess.run([str(_javac_executable()), "-cp", str(JAR), "-d", str(classes), str(SOURCE)],
                   check=True, capture_output=True, timeout=30)
    rows = []
    controls = (("retained-f", ROOT / "small-scout-n2-n3/models/fs-signed-n2.blog", Fraction(37, 864)),
                ("pair-marginalized-v2", ROOT / "pair-marginalized-scout-v2/models/fs-pair-marginalized-n2.blog", Fraction(37, 27)))
    for name, model, expected in controls:
        command = [str(_java_executable()), "-Xmx1g", "-cp", f"{classes}:{JAR}",
                   "GroundVerificationAdapter", "ve", str(model)]
        observed = OBSERVER.observe(command, output/f"{name}.log", 15, 1048576, 4*1024**3)
        payloads = [json.loads(line) for line in (output/f"{name}.log").read_text().splitlines()
                    if line.startswith('{"engine":')]
        native = payloads[-1] if payloads else None
        expected_pt = expected/(1+expected)
        validated = bool(observed["returncode"] == 0 and native
                         and native["prob_true"] is not None and native["prob_false"] is not None
                         and native["prob_false"] > 0
                         and abs(native["prob_true"]-float(expected_pt)) <= 1e-10
                         and abs(native["prob_false"]-float(1-expected_pt)) <= 1e-10
                         and abs(native["odds"]-float(expected)) <= 1e-10)
        row = {"representation": name, "model": str(model), "model_sha256": digest(model),
               "command": command, "expected_odds_exact": str(expected),
               "expected_probe_true_exact": str(expected_pt), "native_result": native,
               "validated_correct": validated, "verification_only": True, "timing_eligible": False}
        row.update(observed)
        rows.append(row)
    report = {"scope": "Official ve.VarElimEngine through the unchanged native parser; correctness only",
              "adapter_sha256": digest(SOURCE), "frozen_count_adapter_sha256": digest(ROOT.parent/"CountAdapter.java"),
              "runner_sha256": digest(Path(__file__)), "supervisor_sha256": digest(ROOT/"run_fs_diagnostics.py"),
              "jar_sha256": digest(JAR), "wall_limit_s": 15, "java_heap": "1GiB",
              "aggregate_rss_limit_bytes": 4*1024**3,
              "java_version": subprocess.run([str(_java_executable()), "-version"], capture_output=True,
                                              text=True, timeout=10).stderr,
              "runs": rows,
              "caveat": "A ground-VE pass verifies this native small input path, not LVE/LJT correctness or full lifted execution."}
    (output/"result.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({"runs": [{"representation": row["representation"],
                    "returncode": row["returncode"], "validated_correct": row["validated_correct"],
                    "expected_odds": row["expected_odds_exact"],
                    "observed_odds": row["native_result"] and row["native_result"]["odds"]} for row in rows]}))


if __name__ == "__main__":
    _migration.historical_only()
