#!/usr/bin/env python3
"""All-paper-grid BP diagnostics with first-domain seeds and disposable calls.

Linux/fork is required for experiments. No solver or frozen v2 file is changed.
Each (family, protocol, repetition) owns one seed process and an append-only
JSONL. Every domain is attempted; a failed disposable child cannot erase either
earlier samples or the seed's immutable first-domain structural caches.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import queue
import resource
import signal
import subprocess
import sys
import threading
import time
import traceback

import psutil

PROTOCOLS = ("cold", "tree-reuse", "cell-graph-reuse")
FROZEN_SHA = "6c909a633128e078150fb444118acd373a81ccb6bd0df872805fd61688c9a290"
PLANNER_MEMOS = ("partition", "state_bound", "projection", "cross_pairs",
                 "_structural_metrics", "_is_exponential_table",
                 "is_independent", "is_symmetric_clique")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def append_row(path, row):
    with path.open("a") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_rows(path):
    if not path.exists():
        return []
    rows = []
    lines = path.read_text().splitlines()
    for index, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            # Never silently discard a partially written final checkpoint.
            raise ValueError(f"invalid checkpoint {path}:{index + 1}")
    return rows


def load_diagnostics():
    path = Path(__file__).resolve().parent.parent / "run_odsq_diagnostics.py"
    if sha(path) != FROZEN_SHA:
        raise ValueError("frozen v2 harness hash mismatch")
    spec = importlib.util.spec_from_file_location("odsq_frozen_v2", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def clear_transient_planner_memos():
    """Called only outside timers, in an isolated seed with no active search."""
    from wfomc.algo.boundary_profile.plan import _PlanningContext
    actual = {name for name, method in vars(_PlanningContext).items()
              if hasattr(method, "cache_clear")}
    if actual != set(PLANNER_MEMOS):
        raise ValueError(f"unaudited planner cache methods: {actual}")
    counts = {}
    for name in PLANNER_MEMOS:
        method = getattr(_PlanningContext, name)
        counts[name] = method.cache_info().currsize
        method.cache_clear()
    gc.collect()
    return counts


def merge_accounting(preparation, call):
    if preparation is None:
        return call
    stages = {name: preparation["exclusive_stages_s"][name] + call["exclusive_stages_s"][name]
              for name in call["exclusive_stages_s"]}
    calls = {name: preparation["stage_calls"][name] + call["stage_calls"][name]
             for name in call["stage_calls"]}
    wall = preparation["wall_total_s"] + call["wall_total_s"]
    residual = preparation["residual_s"] + call["residual_s"]
    if abs(wall - sum(stages.values()) - residual) > max(1e-8, wall * 1e-8):
        raise AssertionError("combined stage accounting mismatch")
    return {"wall_total_s": wall, "exclusive_stages_s": stages, "stage_calls": calls,
            "residual_s": residual, "accounted_plus_residual_s": sum(stages.values()) + residual}


def cache_counts(tree_cache, structural_cache):
    return {"tree_calls": tree_cache.calls if tree_cache else 0,
            "tree_cache_hits": tree_cache.hits if tree_cache else 0,
            "tree_cache_misses": tree_cache.misses if tree_cache else 0,
            "template_structural_cache_calls": structural_cache.calls if structural_cache else 0,
            "template_structural_cache_hits": structural_cache.hits if structural_cache else 0,
            "template_structural_cache_misses": structural_cache.misses if structural_cache else 0}


def rss_tree(pid):
    try:
        process = psutil.Process(pid)
        processes = (process, *process.children(recursive=True))
    except psutil.Error:
        return 0
    total = 0
    for item in processes:
        try:
            total += item.memory_info().rss
        except psutil.Error:
            pass
    return total


def kill_group(pid):
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def child_measure(args, diagnostics, instance, case, tree_cache, structural_cache,
                  seeded_first, seed, directory):
    """Executed in a fresh fork; all solver timing is inside this process."""
    from dataclasses import asdict
    from wfomc import AlgoName, RuntimeContext, compile_problem, solve
    before = cache_counts(tree_cache, structural_cache)
    runtime = seed["runtime"] if seeded_first else RuntimeContext()
    with diagnostics.Instrumentation(tree_cache, structural_cache) as instrumentation:
        atomic_json(directory / "phase.json", {"phase": "timed", "started": time.monotonic()})
        started = time.perf_counter()
        if seeded_first:
            compiled = seed["compiled"]
        else:
            with instrumentation.ledger.stage("logical_compile"):
                compiled = compile_problem(instance.problem, algo=AlgoName.BOUNDARY_PROFILE, runtime=runtime)
        value = solve(compiled, instance.domain, algo=AlgoName.BOUNDARY_PROFILE, runtime=runtime)
        elapsed = time.perf_counter() - started
    atomic_json(directory / "phase.json", {"phase": "postprocessing", "started": time.monotonic()})
    call_accounting = instrumentation.ledger.report(elapsed)
    accounting = merge_accounting(seed["accounting"] if seeded_first else None, call_accounting)
    templates = seed["templates"] if seeded_first else instrumentation.templates
    used = {id(plan.tree) for plan in instrumentation.materializations}
    components = [diagnostics.describe_component(component) for template in templates
                  for component in template.components if not used or id(component.tree) in used]
    stats = [{"strategy": plan.strategy, "implementation_bp_width": plan.bp_width,
              "implementation_join_width": plan.join_width,
              "estimated_states": plan.estimated_states,
              "estimated_join_pairs": plan.estimated_join_pairs, **asdict(actual)}
             for plan, actual in instrumentation.dp_results]
    after = cache_counts(tree_cache, structural_cache)
    counters = {key: after[key] - before[key] for key in after}
    if tree_cache is None:
        counters.update(tree_calls=instrumentation.ledger.calls["tree_search"],
                        tree_cache_misses=instrumentation.ledger.calls["tree_search"])
    if seeded_first:
        counters = {key: counters[key] + seed["counters"][key] for key in counters}
    raw = str(value)
    sample = {"status": "ok", **accounting, **counters,
              "child_solver_wall_s": elapsed,
              "charged_seed_preparation_s": seed["accounting"]["wall_total_s"] if seeded_first else 0,
              "components": components, "actual_dp_stats": stats,
              "result_sha256": diagnostics.digest(raw), "result_type": diagnostics.typed_text(value.raw)[0],
              "result_string_length": len(raw),
              "unexpected_first_seed_cache_miss": bool(not seeded_first and args.protocol != "cold" and
                  ((tree_cache is not None and counters["tree_cache_misses"]) or
                   (structural_cache is not None and counters["template_structural_cache_misses"]))) }
    sample["child_self_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024)
    sample["post_call_planner_memo_entries_cleared"] = clear_transient_planner_memos()
    atomic_json(directory / "sample.json", sample)


def run_child(args, diagnostics, instance, case, tree_cache, structural_cache, first, seed, directory):
    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    pid = os.fork()
    if pid == 0:
        os.setsid()
        with (directory / "stderr.log").open("w") as log:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            try:
                child_measure(args, diagnostics, instance, case, tree_cache, structural_cache, first, seed, directory)
                os._exit(0)
            except BaseException:
                traceback.print_exc()
                log.flush()
                os._exit(1)
    peak, status, exit_status = 0, "ok", None
    phase = {"phase": "starting", "started": started}
    preparation = seed["accounting"]["wall_total_s"] if first else 0
    while True:
        finished, exit_status = os.waitpid(pid, os.WNOHANG)
        if finished:
            break
        peak = max(peak, rss_tree(pid))
        phase_path = directory / "phase.json"
        phase = json.loads(phase_path.read_text()) if phase_path.exists() else {"phase": "starting", "started": started}
        elapsed = time.monotonic() - phase["started"]
        if peak > args.memory_gib * 1024**3:
            status = "memory"
        elif phase["phase"] == "timed" and elapsed + preparation > args.timeout:
            status = "timeout"
        elif phase["phase"] != "timed" and elapsed > 120:
            status = "postprocessing-timeout" if phase["phase"] == "postprocessing" else "startup-timeout"
        if status != "ok":
            kill_group(pid)
            os.waitpid(pid, 0)
            break
        time.sleep(0.05)
    result_path = directory / "sample.json"
    if status == "ok" and os.waitstatus_to_exitcode(exit_status) == 0 and result_path.exists():
        row = json.loads(result_path.read_text())
        # A very short call can finish between monitor polls. Enforce the
        # effective measured budget retrospectively as well, including seed prep.
        if row["wall_total_s"] > args.timeout:
            row.update(status="timeout", failed_phase="completed-after-effective-deadline",
                       completed_after_deadline_wall_s=row["wall_total_s"],
                       completed_after_deadline_result_sha256=row.get("result_sha256"),
                       wall_total_s=None, result_sha256=None)
        if row.get("child_self_peak_rss_bytes", 0) > args.memory_gib * 1024**3:
            row.update(status="memory", failed_phase="completed-with-kernel-rss-over-limit",
                       completed_over_memory_result_sha256=row.get("result_sha256"),
                       wall_total_s=None, result_sha256=None)
    else:
        if status == "ok":
            status = "error"
        row = {"status": status, "wall_total_s": None, "exclusive_stages_s": None,
               "stage_calls": None, "residual_s": None, "components": [],
               "actual_dp_stats": None, "result_sha256": None,
               "charged_seed_preparation_s": preparation,
               "failed_phase": phase.get("phase", "unknown"),
               "completed_seed_preparation": seed["accounting"] if first else None}
    peak = max(peak, row.get("child_self_peak_rss_bytes", 0))
    row.update(child_pid=pid, child_peak_rss_mib=peak / 1024**2,
               supervised_child_wall_s=time.monotonic() - started, artifact_directory=str(directory))
    return row


def worker_main(args):
    sys.path[:0] = [str(args.repo_root), str(args.repo_root / "src")]
    diagnostics = load_diagnostics()
    from benchmarks.run_paper import PAPER_DOMAIN_GRIDS, build_paper_benchmark_case
    from wfomc import AlgoName, RuntimeContext, compile_problem, instantiate_problem
    grids = dict(PAPER_DOMAIN_GRIDS)
    domains = grids[args.family] if args.domains is None else tuple(map(int, args.domains.split(",")))
    cases = [build_paper_benchmark_case(args.family, n) for n in domains]
    instances = [case.build_problem_for("boundary-profile") for case in cases]
    directory = args.output_dir / args.family / args.protocol / f"r{args.repetition}"
    directory.mkdir(parents=True, exist_ok=True)
    rows_path, control = directory / "samples.jsonl", directory / "control.json"
    atomic_json(control, {"phase": "starting", "started": time.monotonic(), "session": args.session})
    completed = {row["domain_size"] for row in read_rows(rows_path)}
    metadata = {"schema_version": 3, "family": args.family, "protocol": args.protocol,
                "repetition": args.repetition, "domains": list(domains),
                "case_keys": [case.key for case in cases],
                "problem_key_sha256": [diagnostics.digest(repr(instance.problem.cache_key_parts())) for instance in instances],
                "cardinality_constraint_key_sha256": [diagnostics.digest(
                    instance.problem.cardinality_constraints.cache_key_parts()) for instance in instances],
                "provenance": diagnostics.source_provenance(args.repo_root),
                "full_grid_script_sha256": sha(Path(__file__)),
                "timeout_s_per_call": args.timeout, "memory_gib_per_call": args.memory_gib,
                "reuse_definition": "nonadaptive first-domain structural seed; first sample charges compile+instantiate preparation once; later children compile current problem and inherit only seed tree/template cache",
                "excluded_overhead": "input construction, fork/supervision, checkpointing, postprocessing, transient memo cleanup",
                "resource_definition": f"{args.timeout}s effective solver call incl charged seed prep, {args.memory_gib}GiB disposable-child+descendant RSS; seed preparation separately supervised under same limits"}
    meta_path = directory / "metadata.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) != metadata:
        raise ValueError("resume metadata/provenance mismatch")
    if not meta_path.exists():
        atomic_json(meta_path, metadata)
    if completed == set(domains):
        atomic_json(directory / "done.json", {"status": "complete", "samples": len(completed)})
        return 0
    tree_cache = diagnostics.EqualityCache() if args.protocol == "tree-reuse" else None
    structural_cache = diagnostics.TemplateCache() if args.protocol == "cell-graph-reuse" else None
    seed = None
    if args.protocol != "cold" and not args.no_seed:
        with diagnostics.Instrumentation(tree_cache, structural_cache) as instrumentation:
            atomic_json(control, {"phase": "seed_preparation", "started": time.monotonic(), "session": args.session})
            started = time.perf_counter()
            runtime = RuntimeContext()
            with instrumentation.ledger.stage("logical_compile"):
                compiled = compile_problem(instances[0].problem, algo=AlgoName.BOUNDARY_PROFILE, runtime=runtime)
            instantiate_problem(compiled, instances[0].domain, runtime=runtime)
            elapsed = time.perf_counter() - started
            peak_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
                1 if sys.platform == "darwin" else 1024)
            failure_kind = "timeout" if elapsed > args.timeout else (
                "memory" if peak_bytes > args.memory_gib * 1024**3 else None)
            if failure_kind:
                atomic_json(control, {"phase": "seed_preparation", "started": time.monotonic(),
                                      "session": args.session, "failure_kind": failure_kind})
                raise RuntimeError(f"seed preparation exceeded {failure_kind} limit")
        atomic_json(control, {"phase": "seed_cleanup", "started": time.monotonic(), "session": args.session})
        seed = {"runtime": runtime, "compiled": compiled, "templates": instrumentation.templates,
                "accounting": instrumentation.ledger.report(elapsed),
                "counters": cache_counts(tree_cache, structural_cache)}
        # With no explicit tree cache, each actual planner call was a miss.
        if tree_cache is None:
            seed["counters"].update(tree_calls=instrumentation.ledger.calls["tree_search"],
                                    tree_cache_misses=instrumentation.ledger.calls["tree_search"])
        memo_counts = clear_transient_planner_memos()
        atomic_json(directory / f"seed-preparation-{time.time_ns()}.json",
                    {"accounting": seed["accounting"], "counters": seed["counters"],
                     "planner_memo_entries_cleared": memo_counts,
                     "operational_resume_preparation": domains[0] in completed})
        if domains[0] in completed:
            seed["runtime"] = seed["compiled"] = seed["templates"] = None
            runtime = compiled = instrumentation = None
            gc.collect()
    for index, (case, instance) in enumerate(zip(cases, instances)):
        if case.domain_size in completed:
            continue
        first = index == 0 and seed is not None
        atomic_json(control, {"phase": "child", "domain_size": case.domain_size, "started": time.monotonic(), "session": args.session})
        call_dir = directory / f"n{case.domain_size}-{time.time_ns()}"
        row = run_child(args, diagnostics, instance, case, tree_cache, structural_cache, first, seed, call_dir)
        row.update(family=args.family, protocol=args.protocol, repetition=args.repetition,
                   domain_size=case.domain_size, case_key=case.key,
                   current_problem_key_sha256=diagnostics.digest(repr(instance.problem.cache_key_parts())),
                   current_cardinality_constraints_sha256=diagnostics.digest(instance.problem.cardinality_constraints.cache_key_parts()),
                   reuse_seed_available=bool(seed is not None and (
                       (tree_cache is not None and any(tree_cache.buckets.values())) or
                       (structural_cache is not None and any(structural_cache.buckets.values())))),
                   seed_preparation_succeeded=seed is not None,
                   unseeded_fallback=args.no_seed,
                   seed_first_domain_size=domains[0] if seed is not None else None)
        append_row(rows_path, row)
        atomic_json(control, {"phase": "idle", "domain_size": case.domain_size, "started": time.monotonic(), "session": args.session})
        if index == 0 and seed is not None:
            # Later children inherit intended scalar caches, never a concrete
            # execution/decoder or any same-domain result.
            seed["runtime"] = seed["compiled"] = seed["templates"] = None
            runtime = compiled = instrumentation = None
            gc.collect()
    atomic_json(directory / "done.json", {"status": "complete", "samples": len(read_rows(rows_path))})
    return 0


def runner_main(args):
    sys.path[:0] = [str(args.repo_root), str(args.repo_root / "src")]
    from benchmarks.run_paper import PAPER_DOMAIN_GRIDS
    cpus = [int(cpu) for cpu in args.cpus.split(",")]
    if len(set(cpus)) != len(cpus):
        raise ValueError("distinct physical CPU identifiers required")
    families = args.families or [family for family, _ in PAPER_DOMAIN_GRIDS]
    protocols = args.protocols.split(",")
    if set(protocols) - set(PROTOCOLS):
        raise ValueError("unknown protocol")
    if set(families) - {family for family, _ in PAPER_DOMAIN_GRIDS}:
        raise ValueError("unknown family")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    provenance = load_diagnostics().source_provenance(args.repo_root)
    if provenance["external_solver"].get("version_returncode") != 0:
        raise ValueError("working pinned Ganak environment required before full-grid launch")
    actual_grids = {family: list(map(int, args.domains.split(","))) if args.domains else list(domains)
                    for family, domains in PAPER_DOMAIN_GRIDS if family in families}
    priorities = {family: 0 for family in families}
    priority_path = Path(__file__).resolve().parent.parent / "selection.json"
    if priority_path.exists():
        catalog = json.loads(priority_path.read_text())
        for item in catalog["families"]:
            if item["family"] in priorities:
                priorities[item["family"]] = sum(min(args.timeout, row["historical_median_s"])
                    for row in item["historical_successful_candidates"]) + args.timeout * len(item["historical_rejected_domains"])
    families = sorted(families, key=lambda family: (-priorities[family], family))
    manifest = {"schema_version": 3, "full_grid_script_sha256": sha(Path(__file__)),
                "source_provenance": provenance,
                "frozen_v2_sha256": FROZEN_SHA, "families": families, "protocols": protocols,
                "repetitions": args.repetitions, "cpus": cpus, "timeout_s": args.timeout,
                "memory_gib": args.memory_gib,
                "domains_override_smoke_test_only": args.domains,
                "actual_domain_grids": actual_grids,
                "expected_numeric_calls": sum(map(len, actual_grids.values())) * args.repetitions * len(protocols),
                "scheduling": "descending historical full-family cost proxy, never used to filter any domain",
                "family_cost_proxy_s": priorities,
                "priority_catalog_sha256": sha(priority_path) if priority_path.exists() else None}
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("output directory belongs to a different full-grid run")
    atomic_json(manifest_path, manifest)
    jobs, lock, records = queue.Queue(), threading.Lock(), []
    for family in families:
        for protocol in protocols:
            for repetition in range(args.repetitions):
                jobs.put((family, protocol, repetition))
    env = dict(os.environ, PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")

    def worker(cpu):
        while True:
            try:
                family, protocol, repetition = jobs.get_nowait()
            except queue.Empty:
                return
            directory = args.output_dir / family / protocol / f"r{repetition}"
            directory.mkdir(parents=True, exist_ok=True)
            if (directory / "done.json").exists():
                rows = read_rows(directory / "samples.jsonl")
                expected_domains = set(actual_grids[family])
                if len(rows) != len(expected_domains) or {row["domain_size"] for row in rows} != expected_domains:
                    raise ValueError(f"invalid completed-job domain census: {directory}")
                metadata = json.loads((directory / "metadata.json").read_text())
                if (metadata["full_grid_script_sha256"] != sha(Path(__file__)) or
                    metadata["provenance"]["harness_sha256"] != FROZEN_SHA or
                    metadata["domains"] != actual_grids[family]):
                    raise ValueError(f"completed-job metadata mismatch: {directory}")
                record = {"family": family, "protocol": protocol, "repetition": repetition, "status": "preserved-complete"}
            else:
                session = str(time.time_ns())
                command = ["taskset", "-c", str(cpu), sys.executable, str(Path(__file__).resolve()),
                           "--worker", "--repo-root", str(args.repo_root), "--output-dir", str(args.output_dir),
                           "--family", family, "--protocol", protocol, "--repetition", str(repetition),
                           "--timeout", str(args.timeout), "--memory-gib", str(args.memory_gib), "--session", session]
                if args.domains:
                    command.extend(("--domains", args.domains))
                log = directory / f"worker-{time.time_ns()}.log"
                with log.open("x") as handle:
                    process = subprocess.Popen(command, cwd=args.repo_root, env=env,
                                               stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
                    failed_preparation = None
                    while process.poll() is None:
                        control_path = directory / "control.json"
                        control = json.loads(control_path.read_text()) if control_path.exists() else {}
                        if control.get("session") == session and control.get("phase") == "seed_preparation":
                            if rss_tree(process.pid) > args.memory_gib * 1024**3:
                                failed_preparation = "memory"
                            elif time.monotonic() - control["started"] > args.timeout:
                                failed_preparation = "timeout"
                            if failed_preparation:
                                kill_group(process.pid)
                                break
                        time.sleep(0.1)
                    process.wait()
                control_path = directory / "control.json"
                control = json.loads(control_path.read_text()) if control_path.exists() else {}
                if (process.returncode and control.get("session") == session and
                    control.get("phase") == "seed_preparation" and not failed_preparation):
                    failed_preparation = control.get("failure_kind", "error")
                if failed_preparation:
                    metadata = json.loads((directory / "metadata.json").read_text())
                    n = metadata["domains"][0]
                    if n not in {row["domain_size"] for row in read_rows(directory / "samples.jsonl")}:
                        append_row(directory / "samples.jsonl", {"family": family, "protocol": protocol,
                            "repetition": repetition, "domain_size": n, "case_key": metadata["case_keys"][0],
                            "current_problem_key_sha256": metadata["problem_key_sha256"][0],
                            "current_cardinality_constraints_sha256": metadata["cardinality_constraint_key_sha256"][0],
                            "reuse_seed_available": False, "seed_preparation_succeeded": False,
                            "status": failed_preparation, "failed_phase": "seed_preparation",
                            "wall_total_s": None, "result_sha256": None, "components": [],
                            "stage_calls": None, "exclusive_stages_s": None, "actual_dp_stats": None})
                    atomic_json(directory / f"seed-failure-{time.time_ns()}.json", {"status": failed_preparation,
                                "fallback": "remaining domains attempted unseeded, cache benefits not claimed"})
                    with (directory / f"fallback-{time.time_ns()}.log").open("x") as handle:
                        process = subprocess.Popen(command + ["--no-seed"], cwd=args.repo_root, env=env,
                                                   stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
                        process.wait()
                record = {"family": family, "protocol": protocol, "repetition": repetition,
                          "status": "complete" if process.returncode == 0 else "worker-error",
                          "cpu": cpu, "returncode": process.returncode, "log": str(log)}
            with lock:
                records.append(record)
                append_row(args.output_dir / "jobs.jsonl", record)
                print(json.dumps({"jobs_finished_this_session": len(records), **record}), flush=True)

    with ThreadPoolExecutor(max_workers=len(cpus)) as executor:
        list(executor.map(worker, cpus))
    return int(any(row["status"] == "worker-error" for row in records))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--cpus", default="8,9")
    parser.add_argument("--families", nargs="+")
    parser.add_argument("--protocols", default=",".join(PROTOCOLS))
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--memory-gib", type=float, default=4)
    parser.add_argument("--domains", help="smoke-test override only; omit for all paper grid points")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--family")
    parser.add_argument("--protocol", choices=PROTOCOLS)
    parser.add_argument("--repetition", type=int)
    parser.add_argument("--no-seed", action="store_true")
    parser.add_argument("--session", default="direct-worker")
    args = parser.parse_args(argv)
    args.repo_root, args.output_dir = args.repo_root.resolve(), args.output_dir.resolve()
    if args.timeout <= 0 or args.memory_gib <= 0 or args.repetitions < 1:
        parser.error("positive timeout, memory limit, and repetitions required")
    if args.domains:
        domains = list(map(int, args.domains.split(",")))
        if not domains or len(set(domains)) != len(domains) or min(domains) < 0:
            parser.error("domain override must contain distinct nonnegative integers")
    if args.worker:
        if args.family is None or args.protocol is None or args.repetition is None:
            parser.error("worker mode requires family, protocol, and repetition")
        return worker_main(args)
    return runner_main(args)


if __name__ == "__main__":
    raise SystemExit(main())
