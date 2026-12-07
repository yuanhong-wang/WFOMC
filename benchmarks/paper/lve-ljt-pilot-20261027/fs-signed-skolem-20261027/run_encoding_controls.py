#!/usr/bin/env python3
"""Quiet, bounded equivalent FS signed-input controls; no engine/runner edits.

Control 1 token-renames logical Y to V. Control 2 additionally restricts every
two-logvar target constraint/feature factor to X!=V, while the common uniform
F prior still covers all pairs and the gated hard no-loop rule is retained.
"""

from __future__ import annotations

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
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import run_fs_signed as base


ROOT = Path(__file__).resolve().parent
VARIANTS = ("rename-Y-to-V", "offdiagonal-X-V")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_text(n, variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    # Logical-variable tokens only: F, S, A and all random-function names stay.
    text = re.sub(r"\bY\b", "V", base.signed_text(n))
    if variant == VARIANTS[0]:
        return "// EQUIVALENT CONTROL: logical-variable token Y renamed to V.\n" + text
    lines = []
    for line in text.splitlines():
        if line.startswith("parfactor Person X, Person V."):
            is_uniform_F_prior = line.endswith("(F(X,V));") and "[[0.5,0.5]]" in line
            if not is_uniform_F_prior:
                line = line.replace("parfactor Person X, Person V.", "parfactor Person X, Person V : X != V.", 1)
        lines.append(line)
    return ("// EQUIVALENT CONTROL: drop only tautological/neutral diagonal target factors.\n"
            "// Common uniform F prior remains all-pairs; gated no-loop rule retained; C unchanged.\n"
            + "\n".join(lines) + "\n")


def serialized_mass(text, n, probe):
    """Small-world evaluator of actual emitted table entries and X!=V scopes."""
    atoms = [("F", x, y) for x in range(n) for y in range(n)]
    atoms += [(name, x) for name in ("S", "A") for x in range(n)]
    indices = {atom: index for index, atom in enumerate(atoms)}
    factors = []
    for line in text.splitlines():
        if not line.startswith("parfactor"):
            continue
        declaration, table, arguments = re.match(r"parfactor (.*?)\. MultiArrayPotential\[\[(.*?)\]\] \((.*)\);", line).groups()
        if ":" in declaration:
            quantifiers, constraint = declaration.split(":", 1)
            if constraint.strip() != "X != V":
                raise ValueError(f"Unrecognized control constraint: {constraint}")
        else:
            quantifiers, constraint = declaration, None
        variables = [part.strip().split()[-1] for part in quantifiers.split(",")]
        arguments = re.findall(r"Probe|[FSA]\([^)]*\)", arguments)
        values = list(map(float, table.split(",")))
        for assignment in itertools.product(range(n), repeat=len(variables)):
            substitution = dict(zip(variables, assignment))
            if constraint and substitution["X"] == substitution["V"]:
                continue
            scope = []
            for term in arguments:
                if term == "Probe":
                    scope.append(None)
                else:
                    function, argument_text = term[:-1].split("(")
                    scope.append(indices[(function,) + tuple(substitution[name] for name in argument_text.split(","))])
            factors.append((values, scope))
    terms = []
    for world in itertools.product((False, True), repeat=len(atoms)):
        weight = 1.
        for values, scope in factors:
            index = 0
            for atom in scope:
                truth = probe if atom is None else world[atom]
                index = 2 * index + (0 if truth else 1)
            weight *= values[index]
            if weight == 0:
                break
        terms.append(weight)
    return math.fsum(terms)


def classify_failure(row):
    if row["process_status"] in ("timeout", "rss_limit", "java_array_size_limit", "java_heap_space"):
        return
    if row["returncode"] == 0:
        return
    text = (Path(row["stdout_log"]).read_text(errors="replace") + "\n" + Path(row["stderr_log"]).read_text(errors="replace")).lower()
    if any(marker in text for marker in ("syntax error", "parse error", "couldn't repair", "could not repair", "unrecoverable syntax")):
        row["status"] = "parse_error"
    elif "semantic checks failed" in text or "compilation reported" in text:
        row["status"] = "model_semantic_error"


def controller(args):
    output = (_output_for(__file__, args.tag)).resolve()
    output.mkdir(parents=True, exist_ok=False)
    for name in ("models", "stdout", "stderr", "classes", "source-snapshot"):
        (output / name).mkdir()
    adapter = base.PILOT / "CountAdapter.java"
    for source in (Path(__file__).resolve(), Path(base.__file__).resolve(), base.HELPER, adapter):
        shutil.copyfile(source, output / "source-snapshot" / source.name)
    cases, checks = [], []
    for variant in VARIANTS:
        for n in (2, 3):
            text = model_text(n, variant)
            true = serialized_mass(text, n, True)
            false = serialized_mass(text, n, False)
            expected_true = float(base.exact_signed_mass(n, True)[0])
            if not math.isclose(true, expected_true, rel_tol=1e-12, abs_tol=1e-15) or not math.isclose(false, 1, rel_tol=1e-12):
                raise AssertionError("Equivalent control failed independent serialized small-world check")
            path = output / "models" / f"fs-{variant}-n{n}.blog"
            path.write_text(text)
            oracle = base.BASE.rational_summary(base.BASE.exact_oracle(base.FAMILY, n))
            checks.append({"variant": variant, "n": n, "serialized_true_mass": true, "expected_true_mass": expected_true,
                           "serialized_false_mass": false, "correction_unchanged": str(base.log_c(n)), "verified": True})
            cases.append({"variant": variant, "n": n, "model": str(path), "model_sha256": sha(path), "oracle": oracle})
    compile_command = [str(_javac_executable()), "-cp", str(args.jar), "-d", str(output / "classes"), str(output / "source-snapshot/CountAdapter.java")]
    compilation = base.bounded(compile_command, output / "stdout/javac.log", output / "stderr/javac.log", args.timeout)
    if compilation["returncode"] != 0:
        raise RuntimeError("Unchanged quiet CountAdapter failed to compile")
    comparator = _archive_for(__file__, "small-scout-n2-n3/results.jsonl")
    manifest = {"kind": "equivalent signed-FS input controls; quiet original adapter, no engine changes or fallback",
        "variants": VARIANTS, "domains": [2, 3], "engines": ["lve", "ljt"], "repetitions": 1, "planned_slots": 8,
        "rename_control": "word-token Y->V only; F/S/A random-function names unchanged",
        "offdiagonal_control": "restrict target F->A, symmetry and homophily factors to X!=V; uniform F prior remains all-pairs, hardno-loop unary retained",
        "equivalence": "Probe=true F(X,X)=false makes omitted diagonal F->A neutral; diagonal symmetry and homophily tautological; Probe=false all omitted target factors are1",
        "correction": "unchanged C=2^(n^2+n)*(27/10)^(n^2), including diagonal pair-feature baseline; falseZ=1",
        "syntax_tested": "parfactor Person X, Person V : X != V. MultiArrayPotential[...]",
        "independent_serialized_checks": checks, "cases": cases,
        "stop_policy": "first count/parse/semantic/resource failure per variant/backend skips n3; no enlargement; no repeated identical error",
        "timeout_s": args.timeout, "aggregate_rss_limit_gib": 4, "java_heap_gib": 1,
        "heap_sensitivity": "no3GiB run performed; a separate control would require actual1GiB heap-space error and coordination",
        "timing": "quiet original CountAdapter; cold1call per slot; no verbose or execution instrumentation; actual lifting verified separately",
        "runner_sha256": sha(__file__), "signed_runner_sha256": sha(base.__file__), "existential_helper_sha256": sha(base.HELPER),
        "jar": str(args.jar), "jar_sha256": sha(args.jar), "adapter_sha256": sha(adapter),
        "java": str(base.JAVA), "java_version": subprocess.run([str(base.JAVA), "-version"], capture_output=True, text=True).stderr,
        "python": sys.executable, "original_paper_bp_records": str(comparator), "original_paper_bp_records_sha256": sha(comparator),
        "no_bp_reruns": True, "adapter_compilation": compilation}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    records, stopped = [], {}
    with (output / "results.jsonl").open("x") as stream:
        for case in cases:
            for engine in ("lve", "ljt"):
                row = {"variant": case["variant"], "n": case["n"], "engine": engine, "rep": 0,
                       "model": case["model"], "model_sha256": case["model_sha256"]}
                key = (case["variant"], engine)
                if key in stopped:
                    row.update(status="not_attempted", reason=stopped[key], measurement=None)
                else:
                    name = f"{case['variant']}-n{case['n']}-{engine}"
                    command = [str(base.JAVA), "-Xmx1g", "-cp", str(output / "classes") + os.pathsep + str(args.jar), "CountAdapter", engine, case["model"]]
                    row.update(base.bounded(command, output / "stdout" / (name + ".log"), output / "stderr" / (name + ".log"), args.timeout))
                    classify_failure(row)
                    if row["process_status"] == "process_ok":
                        row.update(base.validate(row, case["oracle"]))
                    if row["status"] != "ok":
                        stopped[key] = f"stop after n={case['n']}, status={row['status']}"
                records.append(row)
                stream.write(json.dumps(row, sort_keys=True) + "\n")
                stream.flush()
                print(case["variant"], case["n"], engine, row["status"], row.get("process_wall_s"), flush=True)
    summary = {"slots": len(records), "status_counts": dict(Counter(row["status"] for row in records)),
        "single_trials": True, "rows": [{key: row.get(key) for key in ("variant", "n", "engine", "status", "process_wall_s", "reason")}
                    | {"total_s": row["measurement"].get("total_s") if row.get("measurement") and row["status"] == "ok" else None} for row in records]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def self_test():
    for variant in VARIANTS:
        for n in (2, 3):
            text = model_text(n, variant)
            assert not re.search(r"\bY\b", "\n".join(line for line in text.splitlines() if not line.startswith("//")))
            assert "[[0.5,0.5]] (F(X,V));" in text
            assert "(Probe,F(X,X));" in text
            assert text.count(": X != V.") == (0 if variant == VARIANTS[0] else 3)
            assert math.isclose(serialized_mass(text, n, False), 1, rel_tol=1e-12)
            assert math.isclose(serialized_mass(text, n, True), float(base.exact_signed_mass(n, True)[0]), rel_tol=1e-12)
    print("Equivalent-input serialized checks PASS for both variants at n2/3")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jar", type=Path, default=base.JAR)
    parser.add_argument("--tag", default="encoding-controls-n2-n3")
    parser.add_argument("--timeout", type=float, default=10)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test() if args.self_test else controller(args)


if __name__ == "__main__":
    main()
