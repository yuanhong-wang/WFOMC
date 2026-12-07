#!/usr/bin/env python3
"""One correctness-only alpha=1 LJT control using the frozen silent adapter."""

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

import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
JAR = _lifted_jar()
SOURCE = ROOT.parent / "CountAdapter.java"
MODEL = ROOT / "pair-marginalized-no-constraint-scout/models/fs-pair-marginalized-n2.blog"
SPEC = importlib.util.spec_from_file_location("bounded_alpha_control", ROOT/"run_fs_diagnostics.py")
OBSERVER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(OBSERVER)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    output = _output_for(__file__, 'pair-no-constraint-ljt-alpha1-control')
    output.mkdir(parents=True, exist_ok=False)
    classes = output/"classes"
    classes.mkdir()
    subprocess.run([str(_javac_executable()), "-cp", str(JAR), "-d", str(classes), str(SOURCE)],
                   check=True, timeout=30, capture_output=True)
    # The frozen CLI accepts alpha only as the fourth argument. The n=2 argument
    # changes ONLY its post-inference eight-cell Z printout, never native inference.
    # Those inapplicable Z/reference fields are explicitly excluded from validation.
    command = [str(_java_executable()), "-Xmx1g", "-cp", f"{classes}:{JAR}",
               "CountAdapter", "ljt", str(MODEL), "2", "1"]
    result = OBSERVER.observe(command, output/"native.log", 10, 1048576, 4*1024**3)
    payloads = [json.loads(line) for line in (output/"native.log").read_text().splitlines()
                if line.startswith('{"engine":')]
    raw = payloads[-1] if payloads else None
    posterior = {key: raw[key] for key in ("prob_true", "prob_false", "odds", "alpha")} if raw else None
    valid = bool(result["returncode"] == 0 and posterior
                 and posterior["prob_true"] is not None and posterior["prob_false"] is not None
                 and abs(posterior["prob_true"]-37/64) <= 1e-10
                 and abs(posterior["prob_false"]-27/64) <= 1e-10)
    result.update({"model_sha256": digest(MODEL), "adapter_sha256": digest(SOURCE),
                   "jar_sha256": digest(JAR), "script_sha256": digest(Path(__file__)),
                   "command": command, "alpha": 1, "native_posterior": posterior,
                   "validated_correct": valid, "expected_true_exact": "37/64",
                   "expected_false_exact": "27/64", "verification_only": True,
                   "adapter_eight_cell_z_fields_ignored": True})
    (output/"result.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({"returncode": result["returncode"], "stop_reason": result["stop_reason"],
                      "posterior": posterior, "validated_correct": valid}))


if __name__ == "__main__":
    _migration.historical_only()
