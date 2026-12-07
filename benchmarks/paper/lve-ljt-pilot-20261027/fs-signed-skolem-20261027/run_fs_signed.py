#!/usr/bin/env python3
"""Cold, quiet native FS signed-existential-elimination correctness scout.

The original F/S model is retained. Signed unary A and F(X,Y)->A(X) replace
the nonisolation existential; all native parfactors have at most two ordinary
unordered logical variables. There is no counting-term or grounded fallback.
Actual operator/lifting diagnosis is deliberately separate from quiet timing.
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
from decimal import Decimal, localcontext
from fractions import Fraction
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
import signal
import statistics
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent
HELPER = PILOT / "remaining-models-20261027/existential-models/run_existential.py"
REPO = _repository_root()
JAR = _lifted_jar()
JAVA = _java_executable()
WEIGHT = Fraction(27, 10)
FAMILY = "friends-smokers"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_helper(path=HELPER):
    spec = importlib.util.spec_from_file_location("fs_signed_existential_helper", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


BASE = load_helper()


def log_c(n):
    with localcontext() as context:
        context.prec = 100
        return +((n * n + n) * Decimal(2).ln() + n * n * (Decimal(27) / 10).ln())


def bool_factor(terms, function, quantifiers):
    values = [str(float(function(*bits))) for bits in itertools.product((True, False), repeat=len(terms))]
    return "parfactor " + quantifiers + ". MultiArrayPotential[[" + ",".join(values) + "]] (" + ",".join(terms) + ");\n"


def signed_text(n):
    text = ("// Signed existential elimination of ORIGINAL Friends-Smokers.\n"
            "// No counting terms, ordered domain, finite-row OR, or grounded fallback.\n"
            "// Sum A with weights (1,-1) under F(X,Y)->A(X) removes isolated rows.\n"
            "// A weights are gated: Probe=false uses (.5,.5), not signed cancellation.\n"
            f"type Person;\nguaranteed Person p[{n}];\n"
            "random Boolean Probe;\nrandom Boolean F(Person,Person);\n"
            "random Boolean S(Person);\nrandom Boolean A(Person);\n")
    text += bool_factor(["S(X)"], lambda _: .5, "Person X")
    text += bool_factor(["F(X,Y)"], lambda _: .5, "Person X, Person Y")
    text += bool_factor(["Probe", "A(X)"], lambda probe, a: (1 if a else -1) if probe else .5, "Person X")
    text += bool_factor(["Probe", "F(X,Y)", "A(X)"], lambda probe, f, a: not probe or not f or a, "Person X, Person Y")
    text += bool_factor(["Probe", "F(X,X)"], lambda probe, f: not probe or not f, "Person X")
    text += bool_factor(["Probe", "F(X,Y)", "F(Y,X)"], lambda probe, f, reverse: not probe or f == reverse, "Person X, Person Y")
    text += bool_factor(["Probe", "F(X,Y)", "S(X)", "S(Y)"],
                        lambda probe, f, sx, sy: Fraction(1, 1) / WEIGHT if probe and f and sx and not sy else 1,
                        "Person X, Person Y")
    return text + "query Probe;\n"


def exact_signed_mass(n, probe):
    """Independent explicit signed-A sum for n2/3, using exact rational factors."""
    total, absolute = Fraction(0), Fraction(0)
    common = Fraction(1, 2) ** (n * n + n)
    for edges in itertools.product((False, True), repeat=n * n):
        if probe and (any(edges[x * n + x] for x in range(n)) or
                      any(edges[x * n + y] != edges[y * n + x] for x in range(n) for y in range(n))):
            continue
        for smokers in itertools.product((False, True), repeat=n):
            feature = Fraction(1)
            if probe:
                violations = sum(edges[x * n + y] and smokers[x] and not smokers[y]
                                 for x in range(n) for y in range(n))
                feature = WEIGHT ** (-violations)
            for auxiliaries in itertools.product((False, True), repeat=n):
                if probe and any(edges[x * n + y] and not auxiliaries[x]
                                 for x in range(n) for y in range(n)):
                    continue
                signed = (-1) ** sum(not value for value in auxiliaries) if probe else Fraction(1, 2) ** n
                term = common * feature * signed
                total += term
                absolute += abs(term)
    return total, absolute


def serialized_mass(n, probe):
    """Independently evaluate the emitted Boolean tables, including signed bins."""
    atoms = [("F", x, y) for x in range(n) for y in range(n)]
    atoms += [(name, x) for name in ("S", "A") for x in range(n)]
    indices = {atom: index for index, atom in enumerate(atoms)}
    factors = []
    for line in signed_text(n).splitlines():
        if not line.startswith("parfactor"):
            continue
        declarations, table, arguments = re.match(r"parfactor (.*?)\. MultiArrayPotential\[\[(.*?)\]\] \((.*)\);", line).groups()
        variables = [part.strip().split()[-1] for part in declarations.split(",")]
        scopes = re.findall(r"Probe|[FSA]\([^)]*\)", arguments)
        values = list(map(float, table.split(",")))
        for assignment in itertools.product(range(n), repeat=len(variables)):
            substitution = dict(zip(variables, assignment))
            scope = []
            for term in scopes:
                if term == "Probe":
                    scope.append(None)
                else:
                    name, arguments_text = term[:-1].split("(")
                    scope.append(indices[(name,) + tuple(substitution[arg] for arg in arguments_text.split(","))])
            factors.append((values, scope))
    weights = []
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
        weights.append(weight)
    return math.fsum(weights)


def bp_worker(args):
    sys.path[:0] = [str(args.repo / "src"), str(args.repo)]
    from benchmarks.run_paper import build_paper_benchmark_case
    from wfomc import AlgoName, AlgoOptions, Domain, WeightOptions, compile_problem, solve
    started = time.perf_counter()
    case = build_paper_benchmark_case(FAMILY, args.n)
    instance = case.build_problem_for("boundary-profile")
    built = time.perf_counter()
    compiled = compile_problem(instance.problem, algo=AlgoName.BOUNDARY_PROFILE,
                               options=AlgoOptions(weight_options=WeightOptions(precision="exact")))
    compiled_at = time.perf_counter()
    answer = solve(compiled, Domain.of_size(args.n), algo=AlgoName.BOUNDARY_PROFILE)
    solved = time.perf_counter()
    value = Fraction(answer.constant_value()) / case.correction_divisor_for("boundary-profile")
    print(json.dumps({"status": "ok", "engine": "bp", "family": FAMILY, "n": args.n,
        "build_s": built - started, "logical_compile_s": compiled_at - built,
        "inference_s": solved - compiled_at, "total_s": solved - started,
        **BASE.rational_summary(value), "precision": "exact FMPQ/Fraction",
        "paper_case_key": case.key, "input_variant": case.input_variant_for("boundary-profile"),
        "correction_divisor": str(case.correction_divisor_for("boundary-profile")),
        "scope": "unchanged original paper FS source factory, including aux and existential; cold build+compile+solve; imports/hash excluded"}), flush=True)


def bounded(command, stdout_log, stderr_log, timeout, env=None):
    import psutil
    started, peak, termination = time.perf_counter(), 0, None
    with stdout_log.open("x") as stdout, stderr_log.open("x") as stderr:
        process = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr,
                                   env=env, start_new_session=True)
        observed = psutil.Process(process.pid)
        while process.poll() is None:
            try:
                peak = max(peak, sum(p.memory_info().rss for p in [observed] + observed.children(recursive=True) if p.is_running()))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            if peak > 4 * 1024 ** 3:
                termination = "rss_limit"
            elif time.perf_counter() - started > timeout:
                termination = "timeout"
            if termination:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                break
            time.sleep(.02)
        process.wait()
    text = stdout_log.read_text(errors="replace")
    errors = stderr_log.read_text(errors="replace")
    measurement = None
    for line in text.splitlines():
        if line.startswith("{") and line.endswith("}"):
            try:
                measurement = json.loads(line)
            except json.JSONDecodeError:
                pass
    status = termination or ("process_ok" if process.returncode == 0 else "error")
    if termination is None:
        if "Requested array size exceeds VM limit" in errors:
            status = "java_array_size_limit"
        elif "Java heap space" in errors:
            status = "java_heap_space"
    return {"process_status": status, "status": status, "command": command, "returncode": process.returncode,
        "process_wall_s": time.perf_counter() - started, "peak_rss_bytes": peak,
        "stdout_log": str(stdout_log), "stderr_log": str(stderr_log), "measurement": measurement}


def validate(row, oracle):
    measured = row["measurement"]
    if measured is None:
        return {"status": "missing_measurement"}
    if not isinstance(measured.get("total_s"), (float, int)) or not math.isfinite(measured["total_s"]) or measured["total_s"] < 0:
        return {"status": "invalid_answer", "validation_error": "nonfinite total_s"}
    if row["engine"] == "bp":
        same = measured["value_sha256"] == oracle["value_sha256"]
        return {"status": "ok" if same else "answer_mismatch", "exact_hash_matches": same}
    pt, pf = measured.get("prob_true"), measured.get("prob_false")
    if not (isinstance(pt, (float, int)) and isinstance(pf, (float, int)) and
            math.isfinite(pt) and math.isfinite(pf) and pt > 0 and pf > 0):
        return {"status": "invalid_posterior", "validation_error": "signed elimination did not yield two positive finite aggregate bins"}
    if measured.get("status") != "ok" or measured.get("domain_n") != -1 or measured.get("z") is not None:
        return {"status": "invalid_answer", "validation_error": "wrong adapter mode or native status"}
    if not math.isclose(pt + pf, 1, rel_tol=1e-10, abs_tol=1e-12):
        return {"status": "invalid_posterior", "validation_error": "aggregate bins do not normalize"}
    correction = log_c(row["n"])
    expected = float(Decimal(oracle["log_z_decimal"]) - correction)
    observed = math.log(pt) - math.log(pf)
    error = abs(observed - expected)
    return {"status": "ok" if error <= 1e-8 else "answer_mismatch", "answer_matches": error <= 1e-8,
        "log_c_decimal": str(correction), "expected_log_odds": expected, "observed_log_odds": observed,
        "log_odds_absolute_error": error, "recovered_log_z": float(correction) + observed,
        "lifting_status": "unconfirmed by timing adapter; separate operator diagnostic required"}


def controller(args):
    output = (_output_for(__file__, args.tag)).resolve()
    output.mkdir(parents=True, exist_ok=False)
    for name in ("models", "stdout", "stderr", "classes", "source-snapshot"):
        (output / name).mkdir()
    adapter = PILOT / "CountAdapter.java"
    for source in (Path(__file__).resolve(), HELPER, adapter, args.repo / "models/friends-smokes.wfomcs"):
        shutil.copyfile(source, output / "source-snapshot" / source.name)
    helper = load_helper(output / "source-snapshot/run_existential.py")
    oracles, checks, cases = {}, [], []
    for n in (2, 3):
        original = helper.exact_oracle(FAMILY, n)
        if original != helper.brute_original(FAMILY, n):
            raise AssertionError("Original ground-world enumeration disagrees with independent oracle")
        true, absolute = exact_signed_mass(n, True)
        false, _ = exact_signed_mass(n, False)
        correction_exact = 2 ** (n * n + n) * WEIGHT ** (n * n)
        if true * correction_exact != original or false != 1:
            raise AssertionError("Exact signed existential elimination validation failed")
        serialized_true, serialized_false = serialized_mass(n, True), serialized_mass(n, False)
        if not math.isclose(serialized_true, float(true), rel_tol=1e-12, abs_tol=1e-15) or not math.isclose(serialized_false, 1, rel_tol=1e-12):
            raise AssertionError("Serialized signed Boolean tables do not preserve original count/reference")
        checks.append({"n": n, "original_exact": str(original), "signed_true_exact": str(true),
            "signed_false_exact": str(false), "serialized_true": serialized_true, "serialized_false": serialized_false,
            "c_exact": str(correction_exact), "signed_absolute_mass": str(absolute), "absolute_to_signed_mass_ratio": float(absolute / true),
            "original_ground_check": True, "exact_signed_check": True, "serialized_table_check": True})
    for n in args.domains:
        oracle = helper.rational_summary(helper.exact_oracle(FAMILY, n))
        oracles[n] = oracle
        model = output / "models" / f"fs-signed-n{n}.blog"
        started = time.perf_counter()
        model.write_text(signed_text(n))
        cases.append({"n": n, "model": str(model), "model_sha256": sha(model),
            "model_generation_s": time.perf_counter() - started, "log_c_decimal": str(log_c(n)), "oracle": oracle})
    compile_command = [str(_javac_executable()), "-cp", str(args.jar), "-d", str(output / "classes"), str(output / "source-snapshot/CountAdapter.java")]
    compiled = bounded(compile_command, output / "stdout/javac.log", output / "stderr/javac.log", args.timeout)
    if compiled["returncode"] != 0:
        raise RuntimeError("Unchanged quiet native adapter failed to compile")
    manifest = {"family": FAMILY, "representation": "signed existential elimination, two unordered ordinary logical variables; NO grounded or counting-term fallback",
        "domains": args.domains, "repetitions": args.repetitions, "planned_slots": len(args.domains) * args.repetitions * len(args.engines),
        "native_engine_options": {"alpha": 0, "ondemand": False, "parameterised": False, "verbose": False},
        "native_reduction": "retain F/S, replace forall X exists Y F(X,Y) by forall X,Y F(X,Y)->A(X), signed unary A weights(1,-1) in target branch; original uniquely determined feature aux replaced by equivalent pair feature",
        "probe_false_A_weights": [.5, .5], "probe_true_A_weights": [1, -1],
        "common_F_S_prior": [.5, .5], "hard_and_feature_gated_by_Probe": True,
        "true_normalized_count": "Z/C", "false_partition": 1, "c": "2^(n^2+n)*(27/10)^(n^2)",
        "diagonals": "all pair-feature groundings, including X=Y, retained; irreflexive F and symmetry gated in true branch",
        "precision": "native signed binary64 arithmetic versus original BP exact FMPQ; log odds checked without float(Z)",
        "validation_checks": checks, "oracles": {str(n): value for n, value in oracles.items()}, "cases": cases,
        "stop_policy": "first failed count/resource check per backend stops larger n; no fallback or automatic budget increase",
        "timing_scope": "cold quiet native answerQueries; no verbose/statistics instrumentation; model/oracle creation excluded; BP original paper factory including aux/existential",
        "lifting_confirmation": "timing adapter does not expose execution operators; separate diagnostic owner verifies actual lifting; do not infer fully lifted execution from input form",
        "timeout_s": args.timeout, "aggregate_rss_limit_gib": 4, "java_heap_gib": 1,
        "java": str(JAVA), "java_version": subprocess.run([str(JAVA), "-version"], capture_output=True, text=True).stderr,
        "jar": str(args.jar), "jar_sha256": sha(args.jar), "adapter_sha256": sha(adapter),
        "runner_sha256": sha(__file__), "helper_sha256": sha(output / "source-snapshot/run_existential.py"),
        "source_mln": str(args.repo / "models/friends-smokes.wfomcs"), "source_mln_sha256": sha(args.repo / "models/friends-smokes.wfomcs"),
        "repo": str(args.repo), "repo_head": subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True).strip(),
        "repo_status_porcelain": subprocess.check_output(["git", "-C", str(args.repo), "status", "--porcelain"], text=True).strip(),
        "python": sys.executable, "python_version": sys.version, "platform": platform.platform(),
        "cpu_affinity": "not set; calls serial but other diagnostics may run concurrently",
        "environment": {key: os.environ.get(key) for key in ("PATH", "GANAK", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH")},
        "bp_environment": {"PYTHONHASHSEED": "0", "PYTHONPATH": str(args.repo / "src")}, "adapter_compilation": compiled}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    env = dict(os.environ, PYTHONHASHSEED="0", PYTHONPATH=str(args.repo / "src"))
    records, stopped = [], {}
    with (output / "results.jsonl").open("x") as stream:
        for case in cases:
            n = case["n"]
            for engine in args.engines:
                for rep in range(args.repetitions):
                    key = f"fs-signed-n{n}-{engine}-r{rep}"
                    row = {"key": key, "family": FAMILY, "representation": "paper-original" if engine == "bp" else "signed-skolem-lifted-input", "engine": engine, "n": n, "rep": rep}
                    if engine in stopped:
                        row.update(status="not_attempted", reason=stopped[engine], measurement=None)
                    else:
                        if engine == "bp":
                            command = [str(args.bp_python), str(Path(__file__).resolve()), "--bp-worker", "--repo", str(args.repo), "--n", str(n)]
                        else:
                            command = [str(JAVA), "-Xmx1g", "-cp", str(output / "classes") + os.pathsep + str(args.jar), "CountAdapter", engine, case["model"]]
                            row.update(model=case["model"], model_sha256=case["model_sha256"])
                        row.update(bounded(command, output / "stdout" / (key + ".log"), output / "stderr" / (key + ".log"), args.timeout, env if engine == "bp" else None))
                        if row["process_status"] == "process_ok":
                            row.update(validate(row, oracles[n]))
                        if row["status"] != "ok":
                            stopped[engine] = f"stopped after {key}: {row['status']}"
                    records.append(row)
                    stream.write(json.dumps(row, sort_keys=True) + "\n")
                    stream.flush()
                    print(key, row["status"], f"{row.get('process_wall_s', 0):.4f}s", flush=True)
    summary = {"slots": len(records), "status_counts": dict(Counter(row["status"] for row in records)), "cohorts": []}
    for n in args.domains:
        for engine in args.engines:
            cohort = [row for row in records if row["n"] == n and row["engine"] == engine]
            successful = [row for row in cohort if row["status"] == "ok"]
            complete = len(successful) == len(cohort)
            summary["cohorts"].append({"n": n, "engine": engine, "statuses": [row["status"] for row in cohort], "complete_successful_cohort": complete,
                "total_s": statistics.median(row["measurement"]["total_s"] for row in successful) if complete else None,
                "process_wall_s": statistics.median(row["process_wall_s"] for row in successful) if complete else None,
                "repetitions": len(cohort), "timing_kind": "single_trial" if args.repetitions == 1 else "median_of_complete_successful_cohort"})
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--jar", type=Path, default=JAR)
    parser.add_argument("--bp-python", type=Path, default=_python_executable())
    parser.add_argument("--tag", default="small-scout-n2-n3")
    parser.add_argument("--domains", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--engines", choices=("lve", "ljt", "bp"), nargs="+", default=["lve", "ljt", "bp"])
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--bp-worker", action="store_true")
    parser.add_argument("--n", type=int)
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    if args.bp_worker:
        bp_worker(args)
    else:
        if args.domains[:2] != [2, 3] or args.domains != sorted(set(args.domains)) or args.repetitions < 1:
            parser.error("domains must begin2,3, increase without duplicates; positive repetitions required")
        controller(args)


if __name__ == "__main__":
    main()
