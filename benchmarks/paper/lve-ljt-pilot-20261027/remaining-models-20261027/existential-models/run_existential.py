#!/usr/bin/env python3
"""Positive native-count and separately labelled grounded existential pilots."""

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
import itertools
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


ROOT = Path(__file__).resolve().parent
FAMILIES = ("friends-smokers", "loopless-digraph-without-isolates")
DOMAINS = (2, 3, 4, 6, 8)
A = Fraction(27, 10)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rational_summary(value):
    value = Fraction(value)
    if value <= 0:
        raise ValueError("Expected positive count")
    digest = hashlib.sha256()
    for integer in (value.numerator, value.denominator):
        payload = integer.to_bytes((integer.bit_length() + 7) // 8, "big")
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    with localcontext() as context:
        context.prec = 100
        log_z = Decimal(value.numerator).ln() - Decimal(value.denominator).ln()
    return {"value_sha256": digest.hexdigest(), "log_z_decimal": str(log_z),
            "numerator_bits": value.numerator.bit_length(), "denominator_bits": value.denominator.bit_length()}


def exact_oracle(family, n):
    if family == FAMILIES[1]:
        return Fraction(sum((-1) ** k * math.comb(n, k) * 2 ** ((n-k) * (n-k-1))
                            for k in range(n + 1)))
    total = Fraction(0)
    m = math.comb(n, 2)
    for s in range(n + 1):
        for i in range(s + 1):
            for j in range(n - s + 1):
                r = n - i - j
                same = math.comb(s - i, 2) + math.comb(n - s - j, 2)
                different = (s - i) * (n - s - j)
                coefficient = (-1) ** (i+j) * math.comb(n, s) * math.comb(s, i) * math.comb(n-s, j)
                total += coefficient * A ** (n + 2 * (m - math.comb(r, 2))) \
                    * (2 * A * A) ** same * (A*A + A) ** different
    return total


def brute_original(family, n):
    """Original labelled E/F matrix; reject loops, then symmetry/nonisolation."""
    total = Fraction(0)
    for edges in itertools.product((False, True), repeat=n*n):
        if any(edges[x*n+x] for x in range(n)):
            continue
        if family == FAMILIES[0]:
            if any(edges[x*n+y] != edges[y*n+x] for x in range(n) for y in range(n)):
                continue
            if any(not any(edges[x*n+y] for y in range(n)) for x in range(n)):
                continue
            for smokers in itertools.product((False, True), repeat=n):
                satisfied = sum(not (edges[x*n+y] and smokers[x]) or smokers[y]
                                for x in range(n) for y in range(n))
                total += A ** satisfied
        elif all(any(edges[x*n+y] or edges[y*n+x] for y in range(n)) for x in range(n)):
            total += 1
    return total


def potential(values, terms, quantifiers=None):
    prefix = f"parfactor {quantifiers}." if quantifiers else "factor"
    return prefix + " MultiArrayPotential[[" + ", ".join(map(str, values)) + "]] (" + ", ".join(terms) + ");\n"


def bool_table(arity, function):
    return [function(*bits) for bits in itertools.product((True, False), repeat=arity)]


def native_count_text(family, n):
    text = f"// Lifted native single-PRV counting input; every original nonisolation constraint retained.\ntype Person;\nguaranteed Person p[{n}];\nrandom Boolean Probe;\n"
    if family == FAMILIES[0]:
        text += "random Boolean F(Person,Person);\nrandom Boolean S(Person);\n"
        text += potential([.5,.5], ["S(X)"], "Person X")
        text += potential([.5,.5], ["F(X,Y)"], "Person X, Person Y")
        text += potential(bool_table(2, lambda probe, f: int(not probe or not f)), ["Probe", "F(X,X)"], "Person X")
        text += potential(bool_table(3, lambda probe, f, reverse: int(not probe or f == reverse)),
                          ["Probe", "F(X,Y)", "F(Y,X)"], "Person X, Person Y")
        text += potential([1] * n + [0] + [1] * (n+1),
                          ["Probe", "#(Person Y)[F(X,Y)]"], "Person X")
        text += potential(bool_table(4, lambda probe, f, sx, sy: 1.0 / float(A) if probe and f and sx and not sy else 1),
                          ["Probe", "F(X,Y)", "S(X)", "S(Y)"], "Person X, Person Y")
    else:
        text += "random Boolean E(Person,Person);\nrandom Boolean Incident(Person,Person);\n"
        text += potential([.5,.5], ["E(X,Y)"], "Person X, Person Y")
        text += potential(bool_table(3, lambda incident, forward, reverse: int(incident == (forward or reverse))),
                          ["Incident(X,Y)", "E(X,Y)", "E(Y,X)"], "Person X, Person Y")
        text += potential(bool_table(2, lambda probe, edge: int(not probe or not edge)), ["Probe", "E(X,X)"], "Person X")
        text += potential([1] * n + [0] + [1] * (n+1),
                          ["Probe", "#(Person Y)[Incident(X,Y)]"], "Person X")
    return text + "query Probe;\n"


def ground_text(family, n):
    """Finite-n explicit row-OR factors; NOT a fully lifted representation."""
    directed = family == FAMILIES[1]
    pairs = [(i,j) for i in range(n) for j in range(n) if i != j and (directed or i < j)]
    edge_name = {pair: f"Arc{pair[0]}_{pair[1]}" for pair in pairs}
    def edge(i, j):
        return edge_name[(i,j) if directed or i < j else (j,i)]
    variables = list(edge_name.values()) + ([] if directed else [f"Smoke{i}" for i in range(n)])
    text = "// EXPLICIT FINITE-n GROUNDED INPUT: no loops; undirected friendship symmetry by one edge per unordered pair.\nrandom Boolean Probe;\n"
    text += "".join("random Boolean " + name + ";\n" for name in variables)
    text += "".join(potential([.5,.5], [name]) for name in variables)
    for i in range(n):
        incident = ([edge(i,j) for j in range(n) if j != i]
                    + ([edge(j,i) for j in range(n) if j != i] if directed else []))
        text += potential(bool_table(1 + len(incident), lambda probe, *row: int(not probe or any(row))), ["Probe"] + incident)
    if not directed:
        for i,j in pairs:
            text += potential(bool_table(4, lambda probe, e, si, sj: 1.0 / float(A) if probe and e and si != sj else 1),
                              ["Probe", edge(i,j), f"Smoke{i}", f"Smoke{j}"])
    return text + "query Probe;\n"


def log_c(family, n, representation):
    with localcontext() as context:
        context.prec = 100
        free = (n*n if representation == "native-count" else n*(n-1))
        if family == FAMILIES[0]:
            free = n*n+n if representation == "native-count" else math.comb(n,2)+n
            return free * Decimal(2).ln() + n*n * (Decimal(27)/10).ln()
        return free * Decimal(2).ln()


def bp_worker(args):
    sys.path.insert(0, str(args.repo))
    sys.path.insert(0, str(args.repo / "src"))
    from benchmarks.run_paper import build_paper_benchmark_case
    from wfomc import AlgoName, AlgoOptions, Domain, WeightOptions, compile_problem, solve
    started = time.perf_counter()
    case = build_paper_benchmark_case(args.family, args.n)
    instance = case.build_problem_for("boundary-profile")
    parsed = time.perf_counter()
    compiled = compile_problem(instance.problem, algo=AlgoName.BOUNDARY_PROFILE,
                               options=AlgoOptions(weight_options=WeightOptions(precision="exact")))
    built = time.perf_counter()
    answer = solve(compiled, Domain.of_size(args.n), algo=AlgoName.BOUNDARY_PROFILE)
    solved = time.perf_counter()
    value = answer.constant_value()
    if case.correction_divisor != 1:
        value /= case.correction_divisor
    print(json.dumps({"engine": "bp", "status": "ok", "family": args.family, "n": args.n,
                      "parse_s": parsed-started, "logical_compile_s": built-parsed,
                      "inference_s": solved-built, "total_s": solved-started,
                      **rational_summary(value), "arithmetic": "exact FMPQ",
                      "paper_case_key": case.key, "input_variant": case.input_variant_for("boundary-profile"),
                      "scope": "actual paper benchmark BP input, cold source construction+compile+solve; imports/hash excluded"}), flush=True)


def bounded(command, log, timeout, env):
    import psutil
    started = time.perf_counter()
    peak, termination = 0, None
    with log.open("x") as stream:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        monitored = psutil.Process(process.pid)
        while process.poll() is None:
            try:
                peak = max(peak, sum(p.memory_info().rss for p in [monitored] + monitored.children(recursive=True) if p.is_running()))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            if peak > 4 * 1024**3:
                termination = "memory"
            elif time.perf_counter()-started > timeout:
                termination = "timeout"
            if termination:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                break
            time.sleep(.02)
        process.wait()
    contents = log.read_text()
    measurement = None
    for line in contents.splitlines():
        if line.startswith("{") and line.endswith("}"):
            measurement = json.loads(line)
    status = termination or ("error" if process.returncode else "process-ok")
    if "Requested array size exceeds VM limit" in contents:
        status = "java_array_size_limit"
    elif "java.lang.OutOfMemoryError: Java heap space" in contents:
        status = "java_heap_space"
    return {"command": command, "process_status": status, "returncode": process.returncode,
            "process_wall_s": time.perf_counter()-started, "peak_rss_bytes": peak, "log": str(log), "measurement": measurement}


def validate(row, oracle):
    measured = row["measurement"]
    if measured is None:
        return {"status": "missing_measurement"}
    if row["engine"] == "bp":
        valid = measured["value_sha256"] == oracle["value_sha256"]
        return {"status": "ok" if valid else "answer_mismatch", "exact_hash_matches": valid}
    if measured["domain_n"] != -1 or measured["z"] is not None:
        raise ValueError("Native adapter incorrectly received eight-cell n")
    pt, pf = measured["prob_true"], measured["prob_false"]
    if not (math.isfinite(pt) and math.isfinite(pf) and pt > 0 and pf > 0):
        raise ValueError("Native posterior must have two positive finite bins")
    correction = log_c(row["family"], row["n"], row["representation"])
    expected_residual = float(Decimal(oracle["log_z_decimal"]) - correction)
    observed_residual = math.log(pt)-math.log(pf)
    error = abs(expected_residual-observed_residual)
    valid = measured["status"] == "ok" and error <= 1e-8 and abs(pt+pf-1) <= 1e-12
    return {"status": "ok" if valid else "answer_mismatch", "log_c_decimal": str(correction),
            "expected_log_odds": expected_residual, "observed_log_odds": observed_residual,
            "residual_abs_error": error, "recovered_log_z": float(correction)+observed_residual}


def summary(records):
    cohorts = []
    for family, representation, engine, n in sorted({(r["family"],r["representation"],r["engine"],r["n"]) for r in records}):
        rows = [r for r in records if (r["family"],r["representation"],r["engine"],r["n"]) == (family,representation,engine,n)]
        ok = [r for r in rows if r["status"] == "ok"]
        cohorts.append({"family": family, "representation": representation, "engine": engine, "n": n,
                        "statuses": [r["status"] for r in rows],
                        "total_s": statistics.median(r["measurement"]["total_s"] for r in ok) if ok else None,
                        "process_wall_s": statistics.median(r["process_wall_s"] for r in ok) if ok else None})
    return {"slots": len(records), "status_counts": dict(Counter(r["status"] for r in records)), "cohorts": cohorts}


def controller(args):
    output = _output_for(__file__, args.tag)
    output.mkdir(parents=True, exist_ok=False)
    for name in ("models", "logs", "classes", "source-snapshot"):
        (output/name).mkdir()
    oracles = {}
    checks = []
    for family in FAMILIES:
        for n in DOMAINS:
            value = exact_oracle(family,n)
            oracles[(family,n)] = rational_summary(value)
            if n in (2,3):
                if brute_original(family,n) != value:
                    raise RuntimeError("Independent ground-enumeration oracle mismatch")
                checks.append({"family":family,"n":n,"exact_match":True})
    models = {}
    for family in FAMILIES:
        for representation, builder in (("native-count", native_count_text),("finite-ground",ground_text)):
            for n in DOMAINS:
                path = output/"models"/f"{family}-{representation}-n{n}.blog"
                path.write_text(builder(family,n))
                models[(family,representation,n)] = {"model":str(path),"model_sha256":sha(path)}
    adapter = output/"source-snapshot/CountAdapter.java"
    shutil.copyfile(ROOT.parents[1]/"CountAdapter.java",adapter)
    shutil.copyfile(__file__,output/"source-snapshot/run_existential.py")
    compile_result = subprocess.run([str(_javac_executable()),"-cp",str(args.jar),"-d",str(output/"classes"),str(adapter)], capture_output=True,text=True,timeout=30)
    (output/"logs/javac.log").write_text(compile_result.stdout+compile_result.stderr)
    if compile_result.returncode:
        raise RuntimeError("Unchanged native adapter compilation failed")
    source_paths = [args.repo/"models/friends-smokes.wfomcs",args.repo/"benchmarks/cases.py",args.repo/"benchmarks/run_paper.py"]
    for path in source_paths:
        shutil.copyfile(path,output/"source-snapshot"/path.name)
    code_paths = list((args.repo/"src/wfomc/algo/boundary_profile").glob("*.py"))
    code_paths += [args.repo/"src/wfomc/engine/orchestration.py",args.repo/"src/wfomc/engine/compilation.py",
                   args.repo/"src/wfomc/arithmetic.py",args.repo/"src/wfomc/options.py",
                   args.repo/"src/wfomc/parser/transformers/wfomcs.py"]
    manifest = {"families":FAMILIES,"domains":DOMAINS,"repetitions":1,
                "protocol":"single-trial bounded pilot; separate native-count and finite-ground protocols",
                "native_count_histogram_order":"Boolean true,false; count n histograms (n,0)...(0,n), all-false LAST",
                "native_count_digraph_aux":"Incident iff(E(X,Y) or E(Y,X)), common deterministic 0/1, unique extension, no prior on Incident",
                "native_positive_potentials":"nonnegative potentials only, including exact zero hard constraints; no signed native reduction",
                "finite_ground_scope":"explicit finite-n nullary Boolean variables and row-OR hard factors; NOT fully lifted",
                "fs_bijections":"Feature aux uniquely determined; finite-ground additionally uses one F per unordered pair and fixes loops false",
                "fs_corrections":"native-count C=2^(n²+n)*2.7^(n²); finite-ground C=2^(n(n-1)/2+n)*2.7^(n²)",
                "digraph_corrections":"native-count C=2^(n²); finite-ground C=2^(n(n-1)); all false branches Z=1",
                "oracle":"independent inclusion-exclusion over isolated vertices; FS also sum smoking counts, exact Fraction27/10",
                "oracle_ground_checks":checks,"oracles":{f"{family}/n{n}":o for (family,n),o in oracles.items()},
                "timeout_s":args.timeout,"aggregate_rss_limit_gib":4,"java_heap":"1GiB",
                "options":{"alpha":0,"ondemand":False,"parameterised":False},
                "stop_policy":"first failed trial per family/representation/backend stops its larger sizes; finite-ground protocol only for backend whose native-count protocol fails",
                "jar":str(args.jar),"jar_sha256":sha(args.jar),"adapter_sha256":sha(adapter),"runner_sha256":sha(__file__),
                "bp_python":str(args.bp_python),"repo":str(args.repo),
                "source_hashes":{str(p.relative_to(args.repo)):sha(p) for p in source_paths},
                "bp_code_hashes":{str(p.relative_to(args.repo)):sha(p) for p in code_paths},
                "environment":{key:os.environ.get(key) for key in ("PATH","GANAK","LD_LIBRARY_PATH","DYLD_LIBRARY_PATH","PYTHONHASHSEED")},
                "repo_head":subprocess.check_output(["git","-C",str(args.repo),"rev-parse","HEAD"],text=True).strip(),
                "repo_diff_sha256":hashlib.sha256(subprocess.check_output(["git","-C",str(args.repo),"diff","--binary","HEAD"])).hexdigest(),
                "java_version":subprocess.run([str(_java_executable()),"-version"],capture_output=True,text=True).stderr,"platform":platform.platform()}
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    env = dict(os.environ,PYTHONHASHSEED="0",PYTHONPATH=str(args.repo/"src"))
    records, stopped = [], {}
    with (output/"results.jsonl").open("x") as stream:
        def trial(family,representation,engine,n,skip_reason=None):
            key=f"{family}-{representation}-{engine}-n{n}"
            row={"key":key,"family":family,"representation":representation,"engine":engine,"n":n,"rep":0}
            stop_key=(family,representation,engine)
            if skip_reason or stop_key in stopped:
                row.update(status="not_attempted",reason=skip_reason or stopped[stop_key])
            else:
                if engine=="bp":
                    command=[str(args.bp_python),str(Path(__file__).resolve()),"--worker","--repo",str(args.repo),"--family",family,"--n",str(n)]
                else:
                    row.update(models[(family,representation,n)])
                    command=[str(_java_executable()),"-Xmx1g","-cp",str(output/"classes")+os.pathsep+str(args.jar),"CountAdapter",engine,row["model"]]
                row.update(bounded(command,output/"logs"/(key+".log"),args.timeout,env))
                row["status"]=row["process_status"]
                if row["status"]=="process-ok":
                    try:
                        row.update(validate(row,oracles[(family,n)]))
                    except (ValueError,KeyError,TypeError,OverflowError) as error:
                        row.update(status="invalid_answer",validation_error=str(error))
                if row["status"]!="ok":
                    stopped[stop_key]=key+" ("+row["status"]+")"
            records.append(row)
            stream.write(json.dumps(row,sort_keys=True)+"\n");stream.flush()
            (output/"summary.json").write_text(json.dumps(summary(records),indent=2)+"\n")
            print(key,row["status"],f"{row.get('process_wall_s',0):.3f}s",flush=True)
        for family in FAMILIES:
            for n in DOMAINS:
                for engine in ("lve","ljt"):
                    trial(family,"native-count",engine,n)
            for n in DOMAINS:
                for engine in ("lve","ljt"):
                    native_failed=(family,"native-count",engine) in stopped
                    trial(family,"finite-ground",engine,n,None if native_failed else "Native-count protocol completed; grounded fallback not required")
            for n in DOMAINS:
                trial(family,"paper-bp-input","bp",n)
    print(json.dumps(summary(records),indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,required=True)
    parser.add_argument("--jar",type=Path,default=_lifted_jar())
    parser.add_argument("--bp-python",type=Path,default=_python_executable())
    parser.add_argument("--timeout",type=float,default=30)
    parser.add_argument("--tag",default="results-r1")
    parser.add_argument("--worker",action="store_true")
    parser.add_argument("--family",choices=FAMILIES)
    parser.add_argument("--n",type=int)
    args=parser.parse_args();args.repo=args.repo.resolve()
    bp_worker(args) if args.worker else controller(args)


if __name__=="__main__":
    main()
