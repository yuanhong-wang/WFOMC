#!/usr/bin/env python3
"""Serial three-repetition FS pair-preprocessed native LVE / original-input BP.

The pair builder is imported unchanged and ALWAYS uses include_diagonal=True.
The independent exact oracle below is an integer inclusion-exclusion sum, not
another BP calculation. Native model generation is charged once PER call.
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
from decimal import Decimal
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import statistics
import subprocess
import sys
import time

import run_pair_marginalized as pair


ROOT = Path(__file__).resolve().parent
base = pair.base
DOMAINS = (4, 8, 16, 32, 48, 64, 80, 96, 128)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ExactFSOracle:
    """O(n^2) exact integer oracle, derived by summing isolated smoke labels.

    a=27/10, b=(a+1)/(2a)=37/54 and M_r=floor(r^2/4).
    B_r=sum_s binom(r,s)*37^(s(r-s))*54^(M_r-s(r-s)). Then
    Z=a^(n^2)/54^M_n * sum_r (-1)^(n-r)binom(n,r)
      *2^(n-r+binom(r,2))*B_r*54^(M_n-M_r).

    This is the original graph-isolation inclusion-exclusion with the 2^(n-r)
    smoking assignments of isolated vertices summed first. FLINT only performs
    integer/rational arithmetic; no inference solver is used by this oracle.
    """

    def __init__(self, max_n):
        from flint import fmpz
        self.max_n = max_n
        max_m = max_n * max_n // 4
        self.p37, self.p54 = [fmpz(1)], [fmpz(1)]
        for _ in range(max_m):
            self.p37.append(self.p37[-1] * 37)
            self.p54.append(self.p54[-1] * 54)
        self.b = []
        for r in range(max_n + 1):
            m = r * r // 4
            value = fmpz(0)
            for s in range(r // 2 + 1):
                exponent = s * (r - s)
                multiplicity = 1 if 2 * s == r else 2
                value += multiplicity * math.comb(r, s) * self.p37[exponent] * self.p54[m - exponent]
            self.b.append(value)

    def value(self, n):
        from flint import fmpq, fmpz
        if not 0 <= n <= self.max_n:
            raise ValueError("Oracle domain outside prepared range")
        m = n * n // 4
        numerator = fmpz(0)
        for r in range(n + 1):
            coefficient = (-1) ** (n - r) * math.comb(n, r)
            exponent = n - r + math.comb(r, 2)
            numerator += coefficient * (1 << exponent) * self.b[r] * self.p54[m - r * r // 4]
        value = fmpq(numerator * fmpz(27) ** (n * n), self.p54[m] * fmpz(10) ** (n * n))
        return Fraction(int(value.p), int(value.q))


def oracle_audit(path, max_n=128):
    _migration.validate_output(Path(path))
    started = time.perf_counter()
    oracle = ExactFSOracle(max_n)
    prepared = time.perf_counter() - started
    checks = []
    for n in range(2, 33):
        before = time.perf_counter()
        expected = base.BASE.exact_oracle(base.FAMILY, n)
        old_s = time.perf_counter() - before
        before = time.perf_counter()
        actual = oracle.value(n)
        new_s = time.perf_counter() - before
        if actual != expected:
            raise AssertionError(f"Independent FLINT oracle differs at n={n}")
        checks.append({"n": n, "exact_match": True, "original_fraction_oracle_s": old_s,
                       "integer_oracle_evaluation_s": new_s, **base.BASE.rational_summary(actual)})
    costs = []
    for n in (64, 128):
        if n > max_n:
            continue
        before = time.perf_counter()
        value = oracle.value(n)
        elapsed = time.perf_counter() - before
        before = time.perf_counter()
        summary = base.BASE.rational_summary(value)
        inspected = time.perf_counter() - before
        costs.append({"n": n, "evaluation_s": elapsed, "hash_and_decimal_log_s": inspected, **summary})
    result = {"independent_integer_oracle": ExactFSOracle.__doc__, "max_n": max_n,
              "shared_preparation_s": prepared, "crosscheck_original_n2_through_n32": checks,
              "larger_costs": costs, "runner_sha256": sha(__file__),
              "original_helper_sha256": sha(base.HELPER), "python": sys.version}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"oracle_audit": str(path), "shared_preparation_s": prepared,
                      "exact_crosschecks": len(checks), "larger_costs": costs}, indent=2), flush=True)
    return result


def bounded(command, stdout_log, stderr_log, timeout, env):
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
    measurement = None
    text = stdout_log.read_text(errors="replace")
    error = stderr_log.read_text(errors="replace")
    for line in text.splitlines():
        if line.startswith("{") and line.endswith("}"):
            try:
                measurement = json.loads(line)
            except json.JSONDecodeError:
                pass
    status = termination or ("process_ok" if process.returncode == 0 else "error")
    if termination is None:
        if "Requested array size exceeds VM limit" in error:
            status = "java_array_size_limit"
        elif "Java heap space" in error:
            status = "java_heap_space"
    return {"process_status": status, "status": status, "pid": process.pid, "command": command,
            "returncode": process.returncode, "process_wall_s": time.perf_counter() - started,
            "peak_rss_bytes": peak, "stdout_log": str(stdout_log), "stderr_log": str(stderr_log),
            "measurement": measurement}


def validate(row, oracle):
    measured = row["measurement"]
    if measured is None:
        return {"status": "missing_measurement"}
    if not isinstance(measured.get("total_s"), (int, float)) or not math.isfinite(measured["total_s"]) or measured["total_s"] < 0:
        return {"status": "invalid_answer", "validation_error": "nonfinite engine total"}
    if row["engine"] == "bp":
        matched = measured["value_sha256"] == oracle["value_sha256"]
        return {"status": "ok" if matched else "answer_mismatch", "exact_hash_matches": matched}
    pt, pf = measured.get("prob_true"), measured.get("prob_false")
    if not (isinstance(pt, (float, int)) and isinstance(pf, (float, int)) and
            math.isfinite(pt) and math.isfinite(pf) and pt > 0 and pf > 0):
        return {"status": "invalid_posterior"}
    if measured.get("status") != "ok" or measured.get("domain_n") != -1 or measured.get("z") is not None:
        return {"status": "invalid_answer", "validation_error": "wrong adapter mode/status"}
    if not math.isclose(pt + pf, 1, rel_tol=1e-10, abs_tol=1e-12):
        return {"status": "invalid_posterior"}
    expected = float(Decimal(oracle["log_z_decimal"]) - pair.log_c(row["n"]))
    observed = math.log(pt) - math.log(pf)
    error = abs(observed - expected)
    return {"status": "ok" if error <= 1e-8 else "answer_mismatch", "answer_matches": error <= 1e-8,
            "expected_log_odds": expected, "observed_log_odds": observed, "log_odds_absolute_error": error}


def make_summary(rows, domains, repetitions):
    cohorts = []
    for n in domains:
        for engine in ("lve", "bp"):
            selected = [row for row in rows if row["n"] == n and row["engine"] == engine]
            if not selected:
                continue
            good = [row for row in selected if row["status"] == "ok"]
            complete = len(selected) == repetitions and len(good) == repetitions
            cohort = {"n": n, "engine": engine, "statuses": [row["status"] for row in selected],
                      "successful_repetitions": len(good), "complete_successful_cohort": complete}
            for field in ("engine_cold_total_s", "external_preprocessing_s", "charged_total_s", "process_wall_s", "charged_process_wall_s"):
                cohort["median_" + field] = statistics.median(row[field] for row in good) if complete else None
            cohorts.append(cohort)
    return {"slots": len(rows), "status_counts": dict(Counter(row["status"] for row in rows)),
            "cohorts": cohorts, "no_successful_only_medians": True}


def controller(args):
    import psutil
    output = (_output_for(__file__, args.tag)).resolve()
    output.mkdir(parents=True, exist_ok=False)
    for name in ("models", "stdout", "stderr", "classes", "source-snapshot"):
        (output / name).mkdir()
    adapter = base.PILOT / "CountAdapter.java"
    inspector = _migration.PILOT_ROOT / "fixtures/joint-range/InspectRange.java"
    for source in (Path(__file__).resolve(), Path(pair.__file__).resolve(), Path(base.__file__).resolve(), base.HELPER,
                   adapter, inspector, args.repo / "models/friends-smokes.wfomcs"):
        shutil.copyfile(source, output / "source-snapshot" / source.name)
    audit_path = ROOT / args.oracle_audit
    audit = json.loads(audit_path.read_text())
    if len(audit["crosscheck_original_n2_through_n32"]) != 31 or not all(item["exact_match"] for item in audit["crosscheck_original_n2_through_n32"]):
        raise ValueError("Missing exact n2..32 independent oracle validation")
    if audit["runner_sha256"] != sha(__file__):
        raise ValueError("Oracle audit and scaling runner source hashes differ")
    shutil.copyfile(audit_path, output / "oracle-validation.json")
    started = time.perf_counter()
    independent = ExactFSOracle(max(args.domains))
    oracle_preparation_s = time.perf_counter() - started
    oracles, oracle_costs = {}, []
    for n in args.domains:
        started = time.perf_counter()
        value = independent.value(n)
        evaluated = time.perf_counter()
        oracles[n] = base.BASE.rational_summary(value)
        oracle_costs.append({"n": n, "evaluation_s": evaluated - started,
                             "hash_and_decimal_log_s": time.perf_counter() - evaluated})
    environment = dict(os.environ)
    compile_command = [str(_javac_executable()), "-cp", str(base.JAR), "-d", str(output / "classes"),
                       str(output / "source-snapshot/CountAdapter.java"), str(output / "source-snapshot/InspectRange.java")]
    compiled = bounded(compile_command, output / "stdout/javac.log", output / "stderr/javac.log", 30, environment)
    if compiled["returncode"] != 0:
        raise RuntimeError("Quiet original adapter/range inspector compilation failed")
    range_model = output / "models/range-inspection-n2.blog"
    range_model.write_text(pair.model_text(2, include_diagonal=True))
    range_command = [str(base.JAVA), "-cp", str(output / "classes") + os.pathsep + str(base.JAR), "InspectRange", str(range_model)]
    inspected = bounded(range_command, output / "stdout/native-range.json", output / "stderr/native-range.log", 10, environment)
    native_range = json.loads((output / "stdout/native-range.json").read_text())
    if inspected["returncode"] or native_range["range"][:4] != ["j00", "j01", "j10", "j11"] or native_range["null_index"] != 4 or native_range["size"] != 5:
        raise ValueError("Actual native Joint range differs from pair potential table")
    manifest = {"protocol": "formal serial3fresh repetitions: native pair-preprocessed LVE vs original-paper BP",
        "domains": args.domains, "repetitions": args.repetitions, "engines": ["lve", "bp"],
        "planned_slots": len(args.domains) * args.repetitions * 2, "include_diagonal": True,
        "native_preprocessing": "unchanged run_pair_marginalized.model_text(n, include_diagonal=True); constant-sized Boolean-pair marginalization and four-state unary joint conversion, NULL prohibited",
        "builder_size": "two fixed potential tables (unary10 entries, orderedpair50 entries); only domain declaration depends on n; no domain grounding",
        "diagonal_correction": "all orderedpairs, signed unary divided by sqrt(diagonal pair kernel); originalFS diagonal feature constants restored by C",
        "correction": "C=2^(n choose2)*(27/10)^(n^2); false reference1; no oracle target Z in model",
        "native_engine_options": {"alpha": 0, "ondemand": False, "parameterised": False, "verbose": False},
        "bp_input": "run_fs_signed.py --bp-worker, unchanged original paper benchmark factory including feature aux/existential; exacthash validation",
        "precision": "native binary64 signed/sqrt potentials versus BP exact FMPQ/Fraction; not an equal-precision or equal-representation comparison",
        "timing": {"engine_cold_total_s": "original engine-reported parse+construct+infer; BP sourcebuild+compile+solve",
                   "external_preprocessing_s": "fresh per-native-call pair builder plus model write; BP0 because original factorybuild already in engine total",
                   "charged_total_s": "external_preprocessing_s + engine_cold_total_s",
                   "process_wall_s": "entire fresh worker including startup/import/postsolve serialization",
                   "charged_process_wall_s": "external_preprocessing_s + process_wall_s"},
        "resource_scope": "percall30s includes fresh model generation + worker; aggregate descendant RSS4GiB sampled20ms; nativeJavaheap1GiB",
        "timeout_s": args.timeout, "rss_limit_gib": 4, "java_heap_gib": 1,
        "stop_policy": "first resource/accuracy/other failure stops that engine's remaining repetitions and larger-domain slots; allnot_attempted explicit",
        "independent_oracle": ExactFSOracle.__doc__, "oracle_shared_preparation_s": oracle_preparation_s, "oracle_per_domain_costs": oracle_costs,
        "oracle_validation_sha256": sha(output / "oracle-validation.json"), "oracles": {str(n): value for n, value in oracles.items()},
        "previous_lifting_evidence": "separate quiet-independent diagnostics at n2/3/32; formal timing has no verbose instrumentation; no blanket lifting assertion for uninspected larger n",
        "runner_sha256": sha(__file__), "pair_builder_sha256": sha(pair.__file__), "bp_worker_sha256": sha(base.__file__),
        "original_oracle_helper_sha256": sha(base.HELPER), "adapter_sha256": sha(adapter), "inspector_sha256": sha(inspector),
        "jar": str(base.JAR), "jar_sha256": sha(base.JAR), "native_enum_range": native_range,
        "java": str(base.JAVA), "java_version": subprocess.run([str(base.JAVA), "-version"], capture_output=True, text=True).stderr,
        "python": sys.executable, "bp_python": str(args.bp_python), "python_version": sys.version, "platform": platform.platform(),
        "logical_cpu_count": psutil.cpu_count(), "physical_cpu_count": psutil.cpu_count(logical=False),
        "calls_serial": True, "cpu_affinity": "not set", "coordination": "root confirmed otherheavy numerical/diagnostic jobs completed beforelaunch",
        "repo": str(args.repo), "repo_head": subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True).strip(),
        "repo_status_porcelain": subprocess.check_output(["git", "-C", str(args.repo), "status", "--porcelain"], text=True).strip(),
        "source_mln_sha256": sha(args.repo / "models/friends-smokes.wfomcs"), "adapter_compilation": compiled, "range_inspection": inspected,
        "environment": {key: environment.get(key) for key in ("PATH", "GANAK", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH")},
        "bp_environment": {"PYTHONHASHSEED": "0", "PYTHONPATH": str(args.repo / "src")}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    bp_environment = dict(environment, PYTHONHASHSEED="0", PYTHONPATH=str(args.repo / "src"))
    records, stopped = [], {}
    with (output / "results.jsonl").open("x") as stream:
        for n in args.domains:
            for engine in ("lve", "bp"):
                for rep in range(args.repetitions):
                    name = f"fs-pair-scaling-n{n}-{engine}-r{rep}"
                    row = {"key": name, "n": n, "engine": engine, "rep": rep,
                           "representation": "analytic-pair-no-constraint" if engine == "lve" else "original-paper-input"}
                    if engine in stopped:
                        row.update(status="not_attempted", reason=stopped[engine], measurement=None)
                    else:
                        preprocessing = 0.
                        if engine == "lve":
                            started = time.perf_counter()
                            text = pair.model_text(n, include_diagonal=True)
                            built = time.perf_counter()
                            model = output / "models" / f"fs-pair-n{n}-r{rep}.blog"
                            model.write_text(text)
                            written = time.perf_counter()
                            preprocessing = written - started
                            row.update(model=str(model), model_sha256=sha(model), model_builder_s=built - started,
                                       model_write_s=written - built)
                            command = [str(base.JAVA), "-Xmx1g", "-cp", str(output / "classes") + os.pathsep + str(base.JAR), "CountAdapter", "lve", str(model)]
                        else:
                            command = [str(args.bp_python), str(Path(base.__file__).resolve()), "--bp-worker", "--repo", str(args.repo), "--n", str(n)]
                        row["external_preprocessing_s"] = preprocessing
                        remaining = args.timeout - preprocessing
                        if remaining <= 0:
                            row.update(status="preprocessing_timeout", measurement=None)
                        else:
                            row.update(bounded(command, output / "stdout" / (name + ".log"), output / "stderr" / (name + ".log"), remaining,
                                               environment if engine == "lve" else bp_environment))
                            row["charged_process_wall_s"] = preprocessing + row["process_wall_s"]
                            if row["process_status"] == "process_ok":
                                row.update(validate(row, oracles[n]))
                            if row["status"] == "ok":
                                row["engine_cold_total_s"] = row["measurement"]["total_s"]
                                row["charged_total_s"] = preprocessing + row["engine_cold_total_s"]
                        if row["status"] != "ok":
                            stopped[engine] = f"{name}: {row['status']}"
                    records.append(row)
                    stream.write(json.dumps(row, sort_keys=True) + "\n")
                    stream.flush()
                    (output / "summary.json").write_text(json.dumps(make_summary(records, args.domains, args.repetitions), indent=2) + "\n")
                    print(name, row["status"], f"wall={row.get('charged_process_wall_s')}", f"charged_total={row.get('charged_total_s')}", flush=True)


def audit_results(path):
    manifest = json.loads((path / "manifest.json").read_text())
    rows = [json.loads(line) for line in (path / "results.jsonl").read_text().splitlines()]
    expected = {(n, engine, rep) for n in manifest["domains"] for engine in ("lve", "bp") for rep in range(manifest["repetitions"])}
    assert len(rows) == len(expected) and {(r["n"], r["engine"], r["rep"]) for r in rows} == expected
    assert manifest["include_diagonal"] is True and manifest["repo_status_porcelain"] == ""
    for name, field in (("run_pair_scaling.py", "runner_sha256"), ("run_pair_marginalized.py", "pair_builder_sha256"),
                        ("run_fs_signed.py", "bp_worker_sha256"), ("run_existential.py", "original_oracle_helper_sha256"),
                        ("CountAdapter.java", "adapter_sha256")):
        assert sha(path / "source-snapshot" / name) == manifest[field]
    assert sha(manifest["jar"]) == manifest["jar_sha256"]
    pids = [r["pid"] for r in rows if "pid" in r]
    assert len(pids) == len(set(pids))
    for engine in ("lve", "bp"):
        stopped = False
        for row in (r for r in rows if r["engine"] == engine):
            if stopped:
                assert row["status"] == "not_attempted" and row["reason"] and row["measurement"] is None
                continue
            if row["status"] != "ok":
                stopped = True
                continue
            assert row["peak_rss_bytes"] < 4 * 1024 ** 3
            assert math.isclose(row["charged_total_s"], row["external_preprocessing_s"] + row["measurement"]["total_s"], rel_tol=1e-12)
            assert math.isclose(row["charged_process_wall_s"], row["external_preprocessing_s"] + row["process_wall_s"], rel_tol=1e-12)
            assert validate(row, manifest["oracles"][str(row["n"])])["status"] == "ok"
            if engine == "lve":
                assert sha(row["model"]) == row["model_sha256"]
                assert Path(row["model"]).read_text() == pair.model_text(row["n"], include_diagonal=True)
    summary = make_summary(rows, manifest["domains"], manifest["repetitions"])
    assert summary == json.loads((path / "summary.json").read_text())
    print(json.dumps({"audit": "PASS", "slots": len(rows), "statuses": summary["status_counts"], "fresh_process_pids": len(pids)}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=base.REPO)
    parser.add_argument("--bp-python", type=Path, default=_python_executable())
    parser.add_argument("--tag", default="pair-scaling-r3")
    parser.add_argument("--domains", type=int, nargs="+", default=list(DOMAINS))
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--oracle-audit", type=Path,
                        default=_output_for(__file__, "pair-scaling-oracle-validation.json"),
                        help="Audit for these migrated source bytes; generate explicitly with --validate-oracle-only")
    parser.add_argument("--validate-oracle-only", action="store_true")
    parser.add_argument("--audit-results", type=Path)
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    if args.audit_results:
        audit_results(args.audit_results.resolve())
    elif args.validate_oracle_only:
        oracle_audit(args.oracle_audit.resolve())
    else:
        controller(args)


if __name__ == "__main__":
    main()
