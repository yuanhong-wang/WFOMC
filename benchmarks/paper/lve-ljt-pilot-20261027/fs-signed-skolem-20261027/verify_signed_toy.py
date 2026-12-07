#!/usr/bin/env python3
"""Check only basic signed summation via the unchanged silent native adapter."""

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
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
JAR = _lifted_jar()
ADAPTER = ROOT.parent / "CountAdapter.java"
MODEL = ROOT / "signed-toy.blog"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    output = _output_for(__file__, 'signed-toy-control')
    output.mkdir(parents=True, exist_ok=False)
    classes = output / "classes"
    classes.mkdir()
    subprocess.run([str(_javac_executable()), "-cp", str(JAR), "-d", str(classes), str(ADAPTER)],
                   check=True, capture_output=True, timeout=30)
    rows = []
    for engine in ("lve", "ljt"):
        command = [str(_java_executable()), "-Xmx128m", "-cp", f"{classes}:{JAR}",
                   "CountAdapter", engine, str(MODEL)]
        result = subprocess.run(command, text=True, capture_output=True, timeout=10)
        (output/f"{engine}.stdout.log").write_text(result.stdout)
        (output/f"{engine}.stderr.log").write_text(result.stderr)
        payloads = [json.loads(line) for line in result.stdout.splitlines()
                    if line.startswith('{"engine":')]
        native = payloads[-1] if payloads else None
        correct = bool(result.returncode == 0 and native
                       and abs(native["prob_true"]-1/3) <= 1e-12
                       and abs(native["prob_false"]-2/3) <= 1e-12)
        rows.append({"engine": engine, "command": command, "returncode": result.returncode,
                     "native_result": native, "validated_basic_signed_sum": correct,
                     "expected_true_exact": "1/3", "expected_false_exact": "2/3",
                     "timing_eligible": False})
    report = {"scope": "Nullary signed factor control, not full-FS support or performance evidence",
              "model_sha256": digest(MODEL), "adapter_sha256": digest(ADAPTER),
              "jar_sha256": digest(JAR), "verifier_sha256": digest(Path(__file__)),
              "java_version": subprocess.run([str(_java_executable()), "-version"], capture_output=True,
                                              text=True, timeout=10).stderr,
              "runs": rows,
              "does_not_establish": ["arbitrary signed-factor algorithm support",
                                     "floating-point stability of cancellation at scale",
                                     "valid lifted execution on the full FS benchmark"]}
    (output/"result.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({"runs": [{"engine": row["engine"],
          "validated_basic_signed_sum": row["validated_basic_signed_sum"],
          "posterior": row["native_result"] and [row["native_result"]["prob_true"],
                                                   row["native_result"]["prob_false"]]}
          for row in rows]}))


if __name__ == "__main__":
    _migration.historical_only()
