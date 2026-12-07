"""Bounded, native-CLI smoke tests for the paper's two-colour graph count."""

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


import json
import math
import pathlib
import re
import subprocess
import sys
import time


ROOT = pathlib.Path(__file__).resolve().parent
JAR = _lifted_jar()


def run(engine, model_name):
    model = ROOT / model_name
    tag = model.stem + "." + engine.rsplit(".", 1)[-1]
    command = [str(_java_executable()), "-Xmx512m", "-jar", str(JAR), "-e", engine, str(model)]
    started = time.perf_counter()
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=10)
        status = "process-ok" if result.returncode == 0 else "error"
        returncode = result.returncode
        stdout, stderr = result.stdout, result.stderr
    except subprocess.TimeoutExpired as error:
        status = "timeout"
        returncode = None
        stdout = error.stdout or ""
        stderr = error.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
    elapsed = time.perf_counter() - started
    domain_size = int(re.search(r"guaranteed Person p\[(\d+)\]", model.read_text()).group(1))
    exact_count = sum(math.comb(domain_size, count) * 2 ** (count * (domain_size - count))
                      for count in range(domain_size + 1))
    reference_mass = 2 ** domain_size
    probabilities = {value: float(probability) for probability, value in
                     re.findall(r"^\s+([\d.eE+-]+)\s+(true|false)\s*$", stdout, re.MULTILINE)}
    p_true = probabilities.get("true")
    p_false = probabilities.get("false")
    recovered = (reference_mass * p_true / p_false
                 if p_true is not None and p_false is not None and p_false > 0 else None)
    validated = recovered is not None and math.isclose(recovered, exact_count, rel_tol=1e-10, abs_tol=1e-10)
    (ROOT / (tag + ".stdout.log")).write_text(stdout, encoding="utf-8")
    (ROOT / (tag + ".stderr.log")).write_text(stderr, encoding="utf-8")
    metadata = {
        "status": status,
        "returncode": returncode,
        "wall_s": elapsed,
        "command": command,
        "timeout_s": 10,
        "java_heap": "512m",
        "domain_size": domain_size,
        "exact_count": exact_count,
        "exact_count_source": "sum_k binom(n,k) 2**(k*(n-k))",
        "reference_mass": reference_mass,
        "p_true": p_true,
        "p_false": p_false,
        "recovered_count": recovered,
        "count_validation_passed": validated,
        "stdout_log": str(ROOT / (tag + ".stdout.log")),
        "stderr_log": str(ROOT / (tag + ".stderr.log")),
    }
    (ROOT / (tag + ".metadata.json")).write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata))
    print(stdout)
    print(stderr)
    return status == "process-ok" and validated


if __name__ == "__main__":
    _migration.historical_only()
