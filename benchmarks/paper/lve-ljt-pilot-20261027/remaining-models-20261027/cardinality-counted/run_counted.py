#!/usr/bin/env python3
"""Separate native counting-term representation for fourteen C2 benchmark families.

Degree constraints use native #(Node Y)[E(X,Y)] histograms, never a list of
named row atoms. All restrictions are gated by Probe; uniform common relation
and valid-colour priors give a unit false reference. No engine/source edits.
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
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parents[1]
HELPER = ROOT.parent / "cardinality-grounded/run_cardinality.py"
REPO = _repository_root()
JAR = _lifted_jar()
JAVA = _java_executable()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_helper(path=HELPER):
    spec = importlib.util.spec_from_file_location("counted_parent_helper", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


BASE = load_helper()
FAMILIES = BASE.FAMILIES


def count_factor(n, degree, term):
    """Native Boolean histogram order is true-count n,n-1,...,0.

    The engine's counting semantics supplies histogram multiplicities. Entries
    are delta_degree for Probe=true and identically one for Probe=false.
    """
    values = [float(count == degree) for count in range(n, -1, -1)] + [1.] * (n + 1)
    return "MultiArrayPotential[[" + ",".join(map(str, values)) + "]] (Probe," + term + ");\n"


def blog_text(family, n, helper=BASE):
    cfg = helper.config(family)
    layers = [f"E{i}" for i in range(cfg["layers"])]
    text = ("// NATIVE COUNTING TERMS, not partially grounded degree rows.\n"
            "// Count histogram states have true-count n..0; multiplicities are native.\n"
            "// All target restrictions gated by Probe; common priors give Z_false=1.\n"
            f"type Node;\nguaranteed Node p[{n}];\nrandom Boolean Probe;\n")
    for relation in layers:
        text += f"random Boolean {relation}(Node,Node);\n"
        text += "parfactor Node X, Node Y. " + helper.potential([f"{relation}(X,Y)"], lambda _: .5)
        if cfg["irreflexive"]:
            text += "parfactor Node X. " + helper.potential(["Probe", f"{relation}(X,X)"], lambda probe, edge: not (probe and edge))
        if cfg["symmetric"]:
            text += "parfactor Node X, Node Y. " + helper.potential(["Probe", f"{relation}(X,Y)", f"{relation}(Y,X)"], lambda probe, left, right: not probe or left == right)
        text += "parfactor Node X. " + count_factor(n, cfg["degree"], f"#(Node Y)[{relation}(X,Y)]")
        if cfg["incoming"]:
            text += "parfactor Node Y. " + count_factor(n, 1, f"#(Node X)[{relation}(X,Y)]")
    if len(layers) > 1:
        text += "parfactor Node X, Node Y. " + helper.potential(["Probe"] + [f"{relation}(X,Y)" for relation in layers], lambda probe, *edges: not probe or sum(edges) <= 1)
    colours = cfg["colours"]
    if colours > 1:
        bits = (colours - 1).bit_length()
        for bit in range(bits):
            text += f"random Boolean C{bit}(Node);\n"

        def label(values):
            return sum((not value) << (bits - 1 - index) for index, value in enumerate(values))

        text += "parfactor Node X. " + helper.potential([f"C{i}(X)" for i in range(bits)], lambda *values: 1 / colours if label(values) < colours else 0)
        text += "parfactor Node X, Node Y. " + helper.potential(
            ["Probe", "E0(X,Y)"] + [f"C{i}(X)" for i in range(bits)] + [f"C{i}(Y)" for i in range(bits)],
            lambda probe, edge, *values: not (probe and edge and label(values[:bits]) == label(values[bits:])))
    correction = cfg["layers"] * n * n * math.log(2) + n * math.log(colours)
    return text + "query Probe;\n", correction


def serialized_mass(family, n, probe):
    """Independent evaluation of emitted count and atom tables on ground worlds.

    This evaluator is only a small-case oracle. It does not ground the input
    supplied to either native engine or contribute to measured inference time.
    """
    text, _ = blog_text(family, n)
    relations = re.findall(r"random Boolean (E\d+)\(Node,Node\)", text)
    colours = re.findall(r"random Boolean (C\d+)\(Node\)", text)
    atoms = [(name, x, y) for name in relations for x in range(n) for y in range(n)]
    atoms += [(name, x) for name in colours for x in range(n)]
    indices = {atom: index for index, atom in enumerate(atoms)}
    factors = []
    term_pattern = r"#\(Node [XY]\)\[E\d+\([XY],[XY]\)\]|Probe|[EC]\d+\([^)]*\)"
    for line in text.splitlines():
        if not line.startswith("parfactor"):
            continue
        declarations, values, argument_text = re.match(r"parfactor (.*?)\. MultiArrayPotential\[\[(.*?)\]\] \((.*)\);", line).groups()
        variables = [part.strip().split()[-1] for part in declarations.split(",")]
        arguments = re.findall(term_pattern, argument_text)
        table = list(map(float, values.split(",")))
        for assignment in itertools.product(range(n), repeat=len(variables)):
            substitution = dict(zip(variables, assignment))
            scope = []
            for argument in arguments:
                if argument == "Probe":
                    scope.append(("probe", None, 2))
                elif argument.startswith("#"):
                    bound, name, left, right = re.fullmatch(r"#\(Node ([XY])\)\[(E\d+)\(([XY]),([XY])\)\]", argument).groups()
                    bound_atoms = []
                    for value in range(n):
                        subst = dict(substitution, **{bound: value})
                        bound_atoms.append(indices[(name, subst[left], subst[right])])
                    scope.append(("count", bound_atoms, n + 1))
                else:
                    name, arguments_text = argument[:-1].split("(")
                    index = indices[(name,) + tuple(substitution[name] for name in arguments_text.split(","))]
                    scope.append(("atom", index, 2))
            factors.append((table, scope))
    terms = []
    for world in itertools.product((True, False), repeat=len(atoms)):
        weight = 1.
        for table, scope in factors:
            index = 0
            for kind, item, arity in scope:
                if kind == "probe":
                    offset = 0 if probe else 1
                elif kind == "count":
                    offset = n - sum(world[atom] for atom in item)
                else:
                    offset = 0 if world[item] else 1
                index = index * arity + offset
            weight *= table[index]
            if weight == 0:
                break
        terms.append(weight)
    return math.fsum(terms)


def controller(args):
    output = (_output_for(__file__, args.tag)).resolve()
    output.mkdir(parents=True, exist_ok=False)
    for name in ("models", "logs", "classes", "source-snapshot"):
        (output / name).mkdir()
    for source in (Path(__file__).resolve(), HELPER, PILOT / "CountAdapter.java"):
        shutil.copyfile(source, output / "source-snapshot" / source.name)
    helper = load_helper(output / "source-snapshot/run_cardinality.py")
    checks = []
    for family in args.families:
        false_mass = serialized_mass(family, 2, False)
        true_mass = serialized_mass(family, 2, True)
        _, correction = blog_text(family, 2, helper)
        expected = helper.oracle(family, 2)
        recovered = true_mass * math.exp(correction)
        if not math.isclose(false_mass, 1, rel_tol=1e-12, abs_tol=1e-12) or not math.isclose(recovered, expected, rel_tol=1e-12, abs_tol=1e-12):
            raise AssertionError(f"Serialized count semantics mismatch for {family}")
        checks.append({"family": family, "n": 2, "false_partition": false_mass,
                       "true_partition": true_mass, "recovered_target": recovered, "oracle_exact": str(expected)})
    compile_command = [str(_javac_executable()), "-cp", str(args.jar), "-d", str(output / "classes"), str(output / "source-snapshot/CountAdapter.java")]
    compilation = helper.bounded(compile_command, output / "logs/javac.log", args.timeout)
    if compilation["returncode"] != 0:
        raise RuntimeError("Unchanged adapter compilation failed")
    cases = []
    for family in args.families:
        for n in args.domains:
            started = time.perf_counter()
            expected = helper.oracle(family, n)
            oracle_s = time.perf_counter() - started
            started = time.perf_counter()
            text, correction = blog_text(family, n, helper)
            model = output / "models" / f"{family}-n{n}.blog"
            model.write_text(text)
            cases.append({"family": family, "n": n, "oracle_exact": str(expected), "oracle_s": oracle_s,
                          "model": str(model), "model_sha256": sha(model), "correction_log": correction,
                          "model_generation_s": time.perf_counter() - started})
    comparator = _archive_for(__file__, "../cardinality-grounded/results-scout/results.jsonl")
    source_paths = ("benchmarks/cases.py", "benchmarks/run_paper.py")
    manifest = {"scope": "SEPARATE native counting-term representation; NO named-constant degree rows; no BP reruns",
        "families": args.families, "domains": args.domains, "repetitions": 1, "planned_slots": len(cases) * 2,
        "degree_encoding": "#(Node Y)[E(X,Y)] for rows and #(Node X)[E(X,Y)] for columns; one-count histogram true-bin order n..0",
        "histogram_multiplicity": "supplied by native counting-term semantics; do not put binomial coefficients into delta-degree factors",
        "target_histogram_entries": "Probe=true delta_{count,degree}; Probe=false all1; n+1 values per Probe branch",
        "false_reference_z": 1, "recovery": "logZ=log(pt)-log(pf)+layers*n^2*log2+n*log(colours); all hardrestrictions gated; uniform common priors",
        "independent_serialized_count_semantics_n2": checks, "count_oracle": "frozen parent helper mathematical enumerators/formulas",
        "helper_source": str(HELPER), "helper_sha256": sha(output / "source-snapshot/run_cardinality.py"),
        "runner_sha256": sha(__file__), "jar": str(args.jar), "jar_sha256": sha(args.jar),
        "adapter_sha256": sha(PILOT / "CountAdapter.java"), "java": str(JAVA),
        "java_version": subprocess.run([str(JAVA), "-version"], capture_output=True, text=True).stderr,
        "python": sys.executable, "python_version": sys.version, "platform": platform.platform(),
        "repo": str(args.repo), "repo_head": subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True).strip(),
        "repo_status_porcelain": subprocess.check_output(["git", "-C", str(args.repo), "status", "--porcelain"], text=True).strip(),
        "source_sha256": {str(path): sha(args.repo / path) for path in source_paths},
        "bp_comparator_existing_records": str(comparator), "bp_comparator_records_sha256": sha(comparator) if comparator.exists() else None,
        "no_bp_reruns": True, "timeout_s": args.timeout, "rss_limit_gib": 4, "java_heap_gib": 1,
        "timing_scope": "single fresh native process per slot; model/oracle creation excluded; total_s excludes JVMstartup; process_wall_s includes it",
        "precision": "native binary64; parent BP comparator exact FMPQ with original source reductions/corrections",
        "cpu_affinity": "not set; possible cross-family concurrency; calls serial within this controller",
        "stop_policy": "require n2 successful validation before n4/6; first non-ok stops backend/family with explicitnot_attempted entries",
        "zero_cases": "zero oracle counts retained, requiring exact pt=0 and finite positive pf; not positive-runtime scaling evidence",
        "log_count_absolute_tolerance": 1e-8, "cases": cases, "adapter_compilation": compilation}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    stopped, records = {}, []
    with (output / "results.jsonl").open("x") as stream:
        for case in cases:
            for engine in ("lve", "ljt"):
                row = {**case, "engine": engine, "rep": 0, "representation": "native-counting-term"}
                key = (case["family"], engine)
                if key in stopped:
                    row.update(status="not_attempted", reason=stopped[key], measurement=None)
                else:
                    command = [str(JAVA), "-Xmx1g", "-cp", str(output / "classes") + os.pathsep + str(args.jar), "CountAdapter", engine, case["model"]]
                    row.update(helper.bounded(command, output / "logs" / f"{case['family']}-n{case['n']}-{engine}.log", args.timeout))
                    if row["status"] == "process_ok":
                        row.update(helper.validate(row, int(case["oracle_exact"]), case["correction_log"]))
                    if row["status"] != "ok":
                        stopped[key] = f"stop after n={case['n']},status={row['status']}"
                records.append(row)
                stream.write(json.dumps(row, sort_keys=True) + "\n")
                stream.flush()
                print(case["family"], case["n"], engine, row["status"], row.get("process_wall_s"), flush=True)
    summary = {"slots": len(records), "statuses": dict(Counter(r["status"] for r in records)), "single_trial_not_medians": True,
               "rows": [{key: row.get(key) for key in ("family", "n", "engine", "status", "oracle_exact", "process_wall_s", "reason")}
                         | {"total_s": row["measurement"].get("total_s") if row.get("measurement") else None} for row in records]}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--jar", type=Path, default=JAR)
    parser.add_argument("--tag", default="results-scout")
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument("--domains", nargs="+", type=int, default=[2, 4, 6])
    parser.add_argument("--timeout", type=float, default=30)
    args = parser.parse_args()
    if not args.domains or args.domains[0] != 2 or args.domains != sorted(set(args.domains)):
        parser.error("domains must start at2 and increase without duplicates")
    controller(args)


if __name__ == "__main__":
    main()
