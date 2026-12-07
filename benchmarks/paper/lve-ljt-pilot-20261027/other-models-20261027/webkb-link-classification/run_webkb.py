#!/usr/bin/env python3
"""Faithful, normalized-reference WebKB LVE/LJT/BP pilot; no solver changes."""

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
from decimal import Decimal, localcontext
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
import time

import psutil


ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parents[1]
LABELS = ("Student", "Faculty", "Staff", "Department", "Course", "Project", "Publication", "Other")
THETAS = (.13, .17, -.03, .06, .21, .02, -.08, -.16)
RULES = ((3, 1, 1.15), (3, 2, .80), (3, 4, 1.20),
         (0, 4, 1.35), (1, 6, 1.05), (5, 6, .95))
U = tuple(math.exp(theta) for theta in THETAS)
R = tuple(math.exp(theta) for _, _, theta in RULES)
LINK = math.exp(-.30)
MU = max(U)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_source(source):
    lines = [line.strip() for line in source.read_text().splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    soft = [line for line in lines if line[0] in "-0123456789"]
    expected = ["-0.30 Links(X,Y)"]
    expected += [f"{theta:.2f} {LABELS[i]}(X) & Links(X,Y) -> {LABELS[j]}(Y)" for i, j, theta in RULES]
    expected += [f"{theta:.2f} {label}(X)" for label, theta in zip(LABELS, THETAS)]
    assert soft == expected, (soft, expected)
    hard = [line for line in lines if line.endswith(".")]
    expected_hard = [" | ".join(label + "(X)" for label in LABELS) + "."]
    expected_hard += [f"~{LABELS[i]}(X) | ~{LABELS[j]}(X)."
                      for i in range(8) for j in range(i + 1, 8)]
    expected_hard += ["~Links(X,X)."]
    assert hard == expected_hard, (hard, expected_hard)


def world_oracle(n):
    """Enumerate 8^n * 2^(n(n-1)) valid original worlds, not compiled states."""
    with localcontext() as context:
        context.prec = 100
        unary = tuple(Decimal(repr(value)) for value in U)
        rules = tuple(Decimal(repr(value)) for value in R)
        prior = Decimal(repr(LINK))
        edges = [(x, y) for x in range(n) for y in range(n) if x != y]
        total = Decimal(0)
        for labels in itertools.product(range(8), repeat=n):
            for links in itertools.product((False, True), repeat=len(edges)):
                graph = dict(zip(edges, links))
                value = math.prod(unary[label] for label in labels)
                for x in range(n):
                    for y in range(n):
                        linked = graph.get((x, y), False)
                        if linked:
                            value *= prior
                        for (src, dst, _), weight in zip(RULES, rules):
                            if not (labels[x] == src and linked) or labels[y] == dst:
                                value *= weight
                total += value
        return +total


def pair_weights():
    constant = math.prod(R)
    q = []
    for i in range(8):
        row = []
        for j in range(8):
            true_link = LINK * math.prod(weight for (src, dst, _), weight in zip(RULES, R)
                                         if i != src or j == dst)
            row.append(constant + true_link)
        q.append(row)
    return constant, q


def compositions(slots, total):
    if slots == 1:
        yield (total,)
    else:
        for first in range(total + 1):
            for suffix in compositions(slots - 1, total - first):
                yield (first,) + suffix


def histogram_log_oracle(n):
    """Independent stable label-histogram sum after analytically summing Links."""
    constant, q = pair_weights()
    local = [math.log(u) + math.log(constant) for u in U]
    diagonal = [math.log(q[i][i]) for i in range(8)]
    cross = [(i, j, math.log(q[i][j]) + math.log(q[j][i]))
             for i in range(8) for j in range(i + 1, 8)]
    log_factorials = [math.lgamma(k + 1) for k in range(n + 1)]
    maximum, accumulated, states = -math.inf, 0., 0
    for counts in compositions(8, n):
        term = log_factorials[n] - sum(log_factorials[k] for k in counts)
        term += sum(k * local[i] + k * (k - 1) * diagonal[i] for i, k in enumerate(counts))
        term += sum(counts[i] * counts[j] * weight for i, j, weight in cross)
        if term > maximum:
            accumulated = accumulated * math.exp(maximum - term) + 1
            maximum = term
        else:
            accumulated += math.exp(term - maximum)
        states += 1
    return maximum + math.log(accumulated), states


def table(values):
    return ",".join(repr(float(value)) for value in values)


def blog_text(n, representation="retained-links"):
    text = ("// Paper WebKB: bijective three-bit labels; no model/solver changes.\n"
            f"type Page;\nguaranteed Page p[{n}];\n"
            "random Boolean B0(Page);\nrandom Boolean B1(Page);\nrandom Boolean B2(Page);\n"
            "random Boolean Probe;\n")
    bits_x = "B0(X),B1(X),B2(X)"
    bits_y = "B0(Y),B1(Y),B2(Y)"
    if representation == "retained-links":
        text += "random Boolean Links(Page,Page);\n"
        text += "parfactor Page X. MultiArrayPotential[[0,2]] (Links(X,X));\n"
        text += ("parfactor Page X. MultiArrayPotential[[" + table([u / (8 * MU) for u in U] + [.125] * 8)
                 + "]] (Probe," + bits_x + ");\n")
        text += ("parfactor Page X, Page Y. MultiArrayPotential[["
                 + table([LINK / 2, .5, .5, .5]) + "]] (Probe,Links(X,Y));\n")
        for (src, dst, _), weight in zip(RULES, R):
            values = []
            for probe, linked in itertools.product((True, False), repeat=2):
                for i in range(8):
                    for j in range(8):
                        values.append(1 / weight if probe and linked and i == src and j != dst else 1)
            text += ("parfactor Page X, Page Y. MultiArrayPotential[[" + table(values)
                     + "]] (Probe,Links(X,Y)," + bits_x + "," + bits_y + ");\n")
        correction = n * math.log(8) + n * (n - 1) * math.log(2) + n * math.log(MU) + n * n * sum(map(math.log, R))
    else:
        constant, q = pair_weights()
        corrected_local = [U[i] * constant / q[i][i] for i in range(8)]
        local_max = max(corrected_local)
        pair_max = max(map(max, q))
        text += ("// Links marginalized analytically; unary division cancels included X=Y pair factors.\n"
                 "parfactor Page X. MultiArrayPotential[["
                 + table([u / (8 * local_max) for u in corrected_local] + [.125] * 8)
                 + "]] (Probe," + bits_x + ");\n")
        text += ("parfactor Page X, Page Y. MultiArrayPotential[["
                 + table([q[i][j] / pair_max for i in range(8) for j in range(8)] + [1] * 64)
                 + "]] (Probe," + bits_x + "," + bits_y + ");\n")
        correction = n * math.log(8) + n * math.log(local_max) + n * n * math.log(pair_max)
    return text + "query Probe;\n", correction


def bounded_run(command, log, timeout, rss_limit, cwd, env=None):
    started = time.perf_counter()
    maximum_rss, limit_reason = 0, None
    with log.open("w") as output:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=output,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        monitored = psutil.Process(process.pid)
        while process.poll() is None:
            try:
                group = [monitored] + monitored.children(recursive=True)
                rss = sum(item.memory_info().rss for item in group if item.is_running())
                maximum_rss = max(maximum_rss, rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            elapsed = time.perf_counter() - started
            if maximum_rss > rss_limit:
                limit_reason = "memory"
            elif elapsed > timeout:
                limit_reason = "timeout"
            if limit_reason is not None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                break
            try:
                process.wait(timeout=.025)
            except subprocess.TimeoutExpired:
                pass
    return {"command": command, "process_status": limit_reason or ("process-ok" if process.returncode == 0 else "error"),
            "returncode": process.returncode, "process_wall_s": time.perf_counter() - started,
            "peak_rss_bytes_sampled": maximum_rss, "rss_sampling_interval_s": .025,
            "timeout_s": timeout, "rss_limit_bytes": rss_limit, "log": str(log)}


def measurement(log):
    rows = []
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("{") and line.endswith("}"):
            rows.append(json.loads(line))
    return rows[-1] if rows else None


def relative_error_from_logs(actual, expected):
    difference = actual - expected
    return abs(math.expm1(difference)) if difference < 700 else math.inf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=_repository_root())
    parser.add_argument("--jar", type=Path, default=_lifted_jar())
    parser.add_argument("--bp-python", type=Path, default=_python_executable())
    parser.add_argument("--domains", default="1,2,4,8,16")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--representation", choices=("retained-links", "marginalized-links"), default="retained-links")
    parser.add_argument("--tag", default="retained-links-r3")
    args = parser.parse_args()
    source = args.repo / "models/paper/webkb-link-classification.mln"
    validate_source(source)
    output = _output_for(__file__, args.tag)
    output.mkdir(parents=True, exist_ok=False)
    for name in ("models", "logs", "classes", "source-snapshot", "exact"):
        (output / name).mkdir()
    shutil.copyfile(PILOT / "CountAdapter.java", output / "source-snapshot/CountAdapter.java")
    compile_command = [str(_javac_executable()), "-cp", str(args.jar), "-d", str(output / "classes"),
                       str(output / "source-snapshot/CountAdapter.java")]
    compilation = bounded_run(compile_command, output / "logs/javac.log", 30, 4 << 30, ROOT)
    assert compilation["process_status"] == "process-ok", compilation
    cases, checks = [], []
    for n in map(int, args.domains.split(",")):
        started = time.perf_counter()
        log_z, states = histogram_log_oracle(n)
        oracle_seconds = time.perf_counter() - started
        if n <= 2:
            direct = world_oracle(n)
            direct_log = float(direct.ln())
            assert abs(log_z - direct_log) <= 1e-12, (n, log_z, direct_log)
            checks.append({"n": n, "worlds": 8 ** n * 2 ** (n * (n - 1)),
                           "world_z_decimal": str(direct), "world_log_z": direct_log})
        started = time.perf_counter()
        text, correction = blog_text(n, args.representation)
        model = output / "models" / f"webkb-n{n}.blog"
        model.write_text(text)
        cases.append({"n": n, "oracle_log_z": log_z, "histogram_states": states,
                      "oracle_preparation_s": oracle_seconds, "model": str(model),
                      "model_sha256": sha(model), "model_preparation_s": time.perf_counter() - started,
                      "log_z_correction": correction, "reference_z0": 1})
    manifest = {"model": "paper WebKB link classification", "representation": args.representation,
                "source_mln": str(source), "source_mln_sha256": sha(source),
                "labels": LABELS, "unary_weights_repr": list(map(repr, U)),
                "transitions": RULES, "transition_weights_repr": list(map(repr, R)), "link_prior_repr": repr(LINK),
                "normalization": "shared known uniform reference Z0=1; original logZ recovered with recorded correction",
                "diagonals": "all n^2 soft groundings; retained representation hard Links(X,X) factor [0,2]",
                "world_checks": checks, "cases": cases, "repetitions": args.repetitions,
                "planned_engines": ["lve", "ljt", "bp"], "timeout_s": 30, "rss_limit_bytes": 4 << 30,
                "java_heap_limit": "1 GiB", "relative_tolerance": 1e-9,
                "jar": str(args.jar), "jar_sha256": sha(args.jar),
                "adapter_sha256": sha(output / "source-snapshot/CountAdapter.java"),
                "runner_sha256": sha(__file__), "bp_worker_sha256": sha(ROOT / "bp_worker.py"),
                "repo_head": subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True).strip(),
                "repo_diff_sha256": hashlib.sha256(subprocess.check_output(["git", "-C", str(args.repo), "diff", "--binary", "HEAD"])).hexdigest(),
                "python": os.sys.executable, "bp_python": str(args.bp_python), "platform": platform.platform(),
                "java_version": subprocess.run([str(_java_executable()), "-version"], capture_output=True, text=True).stderr,
                "environment": {key: os.environ.get(key) for key in ("PATH", "GANAK", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "PYTHONHASHSEED")},
                "compile": compilation}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    failures, records = {}, []
    classpath = str(output / "classes") + os.pathsep + str(args.jar)
    env = dict(os.environ, PYTHONPATH=str(args.repo / "src"), PYTHONHASHSEED="0")
    with (output / "results.jsonl").open("x") as stream:
        for case in cases:
            for engine in ("lve", "ljt", "bp"):
                for rep in range(args.repetitions):
                    key = f"webkb-n{case['n']}-{engine}-r{rep}"
                    record = {"key": key, "engine": engine, "rep": rep, **case}
                    if engine in failures:
                        record.update({"status": "not_attempted", "reason": "stop_after_first_failure",
                                       "stopped_by": failures[engine], "process_wall_s": None})
                    else:
                        if engine == "bp":
                            command = [str(args.bp_python), str(ROOT / "bp_worker.py"), "--repo", str(args.repo),
                                       "--n", str(case["n"]), "--exact-output", str(output / "exact" / (key + ".txt"))]
                        else:
                            command = [str(_java_executable()), "-Xmx1g", "-cp", classpath, "CountAdapter", engine, case["model"]]
                        result = bounded_run(command, output / "logs" / (key + ".log"), 30, 4 << 30, ROOT,
                                             env if engine == "bp" else None)
                        record.update(result)
                        record["status"] = result["process_status"]
                        parsed = measurement(Path(record["log"]))
                        record["measurement"] = parsed
                        if result["process_status"] == "process-ok" and parsed is not None:
                            try:
                                assert parsed["status"] == "ok"
                                if engine == "bp":
                                    log_z = parsed["log_z"]
                                else:
                                    assert parsed["z"] is None
                                    assert parsed["prob_true"] > 0 and parsed["prob_false"] > 0
                                    assert math.isclose(parsed["posterior_sum"], 1, rel_tol=1e-10)
                                    log_z = math.log(parsed["prob_true"]) - math.log(parsed["prob_false"]) + case["log_z_correction"]
                                error = relative_error_from_logs(log_z, case["oracle_log_z"])
                                record.update({"recovered_log_z": log_z, "relative_error": error,
                                               "answer_matches": error <= 1e-9,
                                               "status": "ok" if error <= 1e-9 else "answer_mismatch"})
                            except (AssertionError, KeyError, TypeError, ValueError, OverflowError) as error:
                                record.update({"status": "invalid_answer", "validation_error": str(error)})
                        elif result["process_status"] == "process-ok":
                            record["status"] = "missing_measurement"
                        if record["status"] != "ok":
                            failures[engine] = key
                    records.append(record)
                    stream.write(json.dumps(record, sort_keys=True) + "\n")
                    stream.flush()
                    print(key, record["status"], record.get("process_wall_s"), flush=True)
    summaries = []
    for case in cases:
        for engine in ("lve", "ljt", "bp"):
            rows = [row for row in records if row["n"] == case["n"] and row["engine"] == engine]
            good = [row for row in rows if row["status"] == "ok"]
            complete = len(good) == args.repetitions
            summaries.append({"n": case["n"], "engine": engine, "statuses": [row["status"] for row in rows],
                              "attempted": sum(row["status"] != "not_attempted" for row in rows),
                              "successful_repetitions": len(good), "complete_successful_cohort": complete,
                              "median_process_wall_s": statistics.median(row["process_wall_s"] for row in good) if complete else None,
                              "median_inprocess_total_s": statistics.median(row["measurement"]["total_s"] for row in good) if complete else None,
                              "max_relative_error": max((row["relative_error"] for row in good), default=None)})
    (output / "summary.json").write_text(json.dumps({"planned_slots": len(records), "summaries": summaries}, indent=2) + "\n")
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
