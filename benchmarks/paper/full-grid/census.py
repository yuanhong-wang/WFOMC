#!/usr/bin/env python3
"""Census every historical paper case without numerical domain instantiation.

The controller gives each family a fresh, CPU-pinned process and bounded RSS.
Within a family, current logical problems are compiled separately while an
equality-checked cache shares only domain-free BP input templates. No local
count tables, concrete plans, numerical DP, or output decoding are executed.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time
import traceback

import psutil


FROZEN_HELPER_SHA256 = "6c909a633128e078150fb444118acd373a81ccb6bd0df872805fd61688c9a290"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, payload: object) -> None:
    """Keep the last complete checkpoint if the process is killed mid-write."""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=str)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def load_helper(path: Path):
    actual = sha256_file(path)
    if actual != FROZEN_HELPER_SHA256:
        raise ValueError(f"v2 helper SHA mismatch: {actual}")
    spec = importlib.util.spec_from_file_location("frozen_odsq_v2_census", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load frozen v2 helper")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def prepare_imports(repo: Path) -> None:
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(repo), str(repo / "src")]
    os.chdir(repo)


def load_and_verify_catalog(path: Path) -> dict:
    from benchmarks.run_paper import PAPER_DOMAIN_GRIDS, build_paper_benchmark_case

    catalog = json.loads(path.read_text())
    expected = {family: tuple(domains) for family, domains in PAPER_DOMAIN_GRIDS}
    observed = {}
    keys = set()
    for case in catalog["cases"]:
        family, n = case["family"], case["domain_size"]
        observed.setdefault(family, []).append(n)
        if case["case_key"] in keys:
            raise ValueError("duplicate catalog case key")
        keys.add(case["case_key"])
        actual = build_paper_benchmark_case(family, n)
        if actual.key != case["case_key"] or actual.variant != case["variant"]:
            raise ValueError(f"catalog/source case mismatch: {case['case_key']}")
        if set(case["original_statuses"]) != {"boundary-profile", "fast", "incremental3"}:
            raise ValueError(f"historical statuses incomplete: {case['case_key']}")
    observed = {family: tuple(sorted(domains)) for family, domains in observed.items()}
    if observed != expected or len(keys) != 336 or len(expected) != 28:
        raise ValueError("catalog is not the exact 28-family / 336-case paper grid")
    return catalog


def complete_source_provenance(repo: Path, helper, catalog_path: Path) -> dict:
    provenance = helper.source_provenance(repo)
    paths = sorted((repo / "src" / "wfomc").rglob("*.py"))
    paths += [repo / name for name in ("benchmarks/cases.py", "benchmarks/run.py",
                                      "benchmarks/run_paper.py", "uv.lock",
                                      "models/friends-smokes.wfomcs")]
    paths += sorted((repo / "models" / "paper").glob("*.mln"))
    source_hashes = {str(path.relative_to(repo)): sha256_file(path)
                     for path in paths if path.is_file()}
    provenance.update(source_file_sha256=source_hashes,
                      source_snapshot_sha256=helper.digest(source_hashes),
                      census_script_sha256=sha256_file(Path(__file__)),
                      catalog_sha256=sha256_file(catalog_path),
                      frozen_v2_helper_sha256=FROZEN_HELPER_SHA256,
                      cpu_affinity=sorted(os.sched_getaffinity(0)),
                      memory_total_bytes=psutil.virtual_memory().total,
                      memory_available_bytes=psutil.virtual_memory().available,
                      loadavg=os.getloadavg())
    external = provenance["external_solver"]
    if external.get("error") or external.get("version_returncode") != 0:
        raise RuntimeError(f"Ganak preflight failed: {external}")
    return provenance


class NoNumericalEvaluation:
    """Fail visibly if metadata collection enters a numerical execution stage."""

    def __init__(self):
        self.restorations = []
        self.calls = Counter()

    def replace(self, owner, name, stage):
        original = getattr(owner, name)

        def forbidden(*args, **kwargs):
            self.calls[stage] += 1
            raise AssertionError(f"structural census entered forbidden stage: {stage}")

        self.restorations.append((owner, name, original))
        setattr(owner, name, forbidden)

    def __enter__(self):
        bp_input = importlib.import_module("wfomc.algo.boundary_profile.input")
        bp_kernel = importlib.import_module("wfomc.algo.boundary_profile.kernel")
        bp_solve = importlib.import_module("wfomc.algo.boundary_profile.solve")
        self.replace(bp_input, "local_weight_tables", "local_weight_tables")
        self.replace(bp_input, "materialize_boundary_profile_plan", "plan_materialization")
        self.replace(bp_input.BoundaryProfileInputTemplate, "instantiate", "input_instantiation")
        self.replace(bp_kernel, "evaluate_boundary_profile", "dp_kernel")
        self.replace(bp_solve, "evaluate_boundary_profile", "dp_solver_alias")
        return self

    def __exit__(self, *exception):
        for owner, name, original in reversed(self.restorations):
            setattr(owner, name, original)


def census_case(case, cache, helper) -> dict:
    from benchmarks.run_paper import build_paper_benchmark_case
    from wfomc import AlgoName, RuntimeContext, compile_problem
    from wfomc.algo.core import algo_spec
    from wfomc.algo.boundary_profile import input as bp_input
    from wfomc.stages import CompiledReducedBranch

    source_case = build_paper_benchmark_case(case["family"], case["domain_size"])
    instance = source_case.build_problem_for("boundary-profile")
    if len(instance.domain) != case["domain_size"]:
        raise AssertionError("constructed domain size disagrees with catalog")
    started = time.perf_counter()
    compiled = compile_problem(instance.problem, algo=AlgoName.BOUNDARY_PROFILE,
                               runtime=RuntimeContext())
    compile_seconds = time.perf_counter() - started
    spec = algo_spec(AlgoName.BOUNDARY_PROFILE)
    options = compiled.algo_options.boundary_profile_options
    components = []
    branches = []
    before = (cache.calls, cache.hits, cache.misses)
    build_seconds = 0.0
    for branch_index, branch in enumerate(compiled.branches):
        if not isinstance(branch, CompiledReducedBranch):
            raise TypeError("BP census expects CompiledReducedBranch")
        input_key = spec.input_template_key(branch, instance.domain)
        profile, cell_formulas = bp_input.select_cell_graph_structure(branch, input_key)
        required = bp_input.required_profile_predicates(profile)
        key = helper.template_structure_key(branch.sentence, branch.weights,
                                            branch.arithmetic, required,
                                            cell_formulas, options)
        branch_before = (cache.calls, cache.hits, cache.misses)
        branch_started = time.perf_counter()
        template = cache.get_or_build(
            key, lambda: bp_input.build_input_template(
                branch, input_variant=input_key, options=options))
        build_seconds += time.perf_counter() - branch_started
        if not isinstance(template, bp_input.BoundaryProfileInputTemplate):
            raise TypeError("unexpected cached template type")
        branches.append({
            "branch_index": branch_index,
            "input_key": helper.key_payload(input_key),
            "structural_key_sha256": helper.digest(helper.key_payload(key)),
            "template_cache_hit": cache.hits > branch_before[1],
            "arithmetic": helper.arithmetic_signature(branch.arithmetic),
            "decoder_spec_sha256": helper.digest(helper.key_payload(branch.reduced_problem.decoder_spec)),
            "degree_limit_spec_sha256": helper.digest(helper.key_payload(branch.reduced_problem.internal_weight_degree_limits)),
            "component_count": len(template.components),
        })
        for component_index, component in enumerate(template.components):
            description = helper.describe_component(component)
            description.update(
                branch_index=branch_index,
                component_index=component_index,
                graph_weight=helper.typed_text(component.graph_weight),
                graph_weight_typed_sha256=helper.digest(helper.typed_text(component.graph_weight)),
                macro_nodes=[{"kind": getattr(node.kind, "value", node.kind),
                              "cell_count": len(node.members)}
                             for node in component.tree.nodes
                             if getattr(node.kind, "value", node.kind) in ("independent", "symmetric")],
            )
            components.append(description)
    memory = psutil.Process().memory_info()
    return {**case, "status": "ok",
            "problem_key_sha256": helper.digest(repr(instance.problem.cache_key_parts())),
            "current_cardinality_constraints_sha256": helper.digest(instance.problem.cardinality_constraints.cache_key_parts()),
            "current_cardinality_constraints_repr": repr(instance.problem.cardinality_constraints),
            "current_correction_divisor": str(source_case.correction_divisor_for("boundary-profile")),
            "planner_options": asdict(options), "branches": branches, "components": components,
            "p_total_over_components": sum(c["p"] for c in components),
            "ordinary_d_max_over_components": max((c["ordinary_binary_widths"]["d"] for c in components), default=0),
            "ordinary_q_max_over_components": max((c["ordinary_binary_widths"]["q"] for c in components), default=0),
            "template_cache_calls": cache.calls - before[0],
            "template_cache_hits": cache.hits - before[1],
            "template_cache_misses": cache.misses - before[2],
            "logical_compile_wall_s": compile_seconds,
            "template_cache_or_build_wall_s": build_seconds,
            "rss_bytes_after_case": memory.rss,
            "vms_bytes_after_case": memory.vms,
            "no_numerical_instantiation": True}


def worker(args, catalog, helper) -> int:
    if not args.family or len(args.family) != 1:
        raise ValueError("worker requires exactly one family")
    selected = selected_cases(catalog, args)
    provenance = complete_source_provenance(args.repo_root, helper, args.catalog)
    cache = helper.TemplateCache()
    rows = []
    payload = {"schema_version": 1, "kind": "structural-census-family",
               "family": args.family[0], "status": "running", "expected_cases": len(selected),
               "records": rows, "provenance": provenance,
               "ordinary_width_convention": "Preserve ordinary joins; expand multi-cell macro nodes by deterministic sorted balanced binary splits, as in frozen v2.",
               "numerical_guard_calls": {}}
    output = args.output_dir / (args.family[0] + ".json")
    with NoNumericalEvaluation() as guard:
        for case in selected:
            try:
                row = census_case(case, cache, helper)
            except Exception as error:
                row = {**case, "status": "error", "error": f"{type(error).__name__}: {error}",
                       "traceback": traceback.format_exc()}
            rows.append(row)
            payload["numerical_guard_calls"] = dict(guard.calls)
            payload["cache_totals"] = {"calls": cache.calls, "hits": cache.hits, "misses": cache.misses}
            write_json(output, payload)
            print(json.dumps({"family": case["family"], "domain_size": case["domain_size"],
                              "status": row["status"], "completed": len(rows),
                              "expected": len(selected)}), flush=True)
            if row["status"] != "ok":
                payload["status"] = "error"
                write_json(output, payload)
                return 1
    payload["status"] = "ok"
    write_json(output, payload)
    return 0


def selected_cases(catalog, args):
    names = set(args.family or ())
    grouped = {}
    for case in catalog["cases"]:
        if not names or case["family"] in names:
            grouped.setdefault(case["family"], []).append(case)
    if names - set(grouped):
        raise ValueError("unknown selected family")
    return [case for family in sorted(grouped)
            for case in (grouped[family][:args.max_domains] if args.max_domains else grouped[family])]


def rss_tree(process):
    try:
        processes = [process, *process.children(recursive=True)]
    except psutil.Error:
        processes = [process]
    total = 0
    for child in processes:
        try:
            total += child.memory_info().rss
        except psutil.Error:
            pass
    return total


def controller(args, catalog, helper) -> int:
    selected = selected_cases(catalog, args)
    families = sorted({case["family"] for case in selected})
    provenance = complete_source_provenance(args.repo_root, helper, args.catalog)
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"preserving existing census run: {manifest_path}")
    manifest = {"schema_version": 1, "kind": "all-paper-structural-census",
                "catalog_id": catalog["catalog_id"], "expected_cases": len(selected),
                "expected_families": len(families), "case_keys": [c["case_key"] for c in selected],
                "scope": "all-336" if len(selected) == 336 else "explicit-smoke-subset",
                "status": "running", "controller_pid": os.getpid(),
                "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "provenance": provenance, "jobs": []}
    write_json(manifest_path, manifest)
    all_records = []
    memory_limit = int(args.memory_gib * 1024**3)
    for family in families:
        command = ["taskset", "-c", str(args.cpu), sys.executable, "-B", str(Path(__file__).resolve()),
                   "--worker", "--repo-root", str(args.repo_root), "--catalog", str(args.catalog),
                   "--helper-file", str(args.helper_file), "--output-dir", str(args.output_dir),
                   "--family", family, "--cpu", str(args.cpu)]
        if args.max_domains:
            command += ["--max-domains", str(args.max_domains)]
        output = args.output_dir / (family + ".json")
        log = args.output_dir / (family + ".log")
        if output.exists() or log.exists():
            raise FileExistsError(f"preserving existing family output: {family}")
        started = time.monotonic()
        peak_rss = 0
        status = "ok"
        with log.open("xb") as handle:
            process = subprocess.Popen(command, cwd=args.repo_root, stdin=subprocess.DEVNULL,
                                       stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
            monitored = psutil.Process(process.pid)
            while process.poll() is None:
                peak_rss = max(peak_rss, rss_tree(monitored))
                if peak_rss > memory_limit:
                    status = "memory"
                elif time.monotonic() - started > args.timeout:
                    status = "timeout"
                if status != "ok":
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    break
                time.sleep(0.1)
            process.wait()
        if status == "ok" and process.returncode != 0:
            status = "error"
        records = json.loads(output.read_text()).get("records", []) if output.exists() else []
        present = {row["case_key"] for row in records}
        records += [{**case, "status": "not-run-after-family-" + status}
                    for case in selected if case["family"] == family and case["case_key"] not in present]
        all_records.extend(records)
        job = {"family": family, "status": status, "returncode": process.returncode,
               "wall_s": time.monotonic() - started, "peak_rss_bytes": peak_rss,
               "output": str(output), "log": str(log), "case_statuses": dict(Counter(r["status"] for r in records))}
        manifest["jobs"].append(job)
        write_json(args.output_dir / "census-progress.json", manifest)
        print(json.dumps(job), flush=True)
    manifest["status"] = "ok" if all(job["status"] == "ok" for job in manifest["jobs"]) else "partial"
    write_json(manifest_path, manifest)
    aggregate = {"schema_version": 1, "kind": "all-paper-structural-census", "status": manifest["status"],
                 "expected_cases": len(selected), "records": all_records,
                 "case_statuses": dict(Counter(r["status"] for r in all_records)),
                 "provenance": provenance, "jobs": manifest["jobs"]}
    write_json(args.output_dir / "census.json", aggregate)
    return int(manifest["status"] != "ok")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--catalog", required=True, type=Path)
    parser.add_argument("--helper-file", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--cpu", type=int, default=24)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--memory-gib", type=float, default=4)
    parser.add_argument("--family", action="append")
    parser.add_argument("--max-domains", type=int)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    for name in ("repo_root", "catalog", "helper_file", "output_dir"):
        setattr(args, name, getattr(args, name).resolve())
    if args.timeout <= 0 or args.memory_gib <= 0 or (args.max_domains is not None and args.max_domains <= 0):
        raise ValueError("resource limits and max-domains must be positive")
    if args.cpu not in os.sched_getaffinity(0):
        raise ValueError("requested CPU is not in the allowed affinity mask")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prepare_imports(args.repo_root)
    helper = load_helper(args.helper_file)
    catalog = load_and_verify_catalog(args.catalog)
    return worker(args, catalog, helper) if args.worker else controller(args, catalog, helper)


if __name__ == "__main__":
    raise SystemExit(main())
