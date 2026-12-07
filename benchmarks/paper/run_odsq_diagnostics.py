#!/usr/bin/env python3
"""External, non-mutating BP-DP timing/width diagnostics for reviewer oDsq.

Run with the target repository's Python environment. Parsing/input construction,
source fingerprinting, width reconstruction, and output serialization are outside
the measured intervals. No solver source or historical result is modified.
Timeouts/RSS limits are deliberately the responsibility of the parent runner.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields, is_dataclass
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from typing import Any


STAGES = ("logical_compile", "cell_compile", "tree_search", "local_tables",
          "plan_materialization", "dp")


def typed_text(value: object) -> tuple[str, str]:
    cls = type(value)
    return (f"{cls.__module__}.{cls.__qualname__}", str(value))


def same(left: object, right: object) -> bool:
    """Conservative equality; native unhashable arithmetic values are supported."""
    if type(left) is not type(right):
        return False
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(same(a, b) for a, b in zip(left, right))
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same(left[k], right[k]) for k in left)
    try:
        return bool(left == right)
    except (TypeError, ValueError):
        return False


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str,
                                     separators=(",", ":")).encode()).hexdigest()


def arithmetic_signature(arithmetic: object) -> tuple[object, ...]:
    config = tuple((field.name, typed_text(getattr(arithmetic, field.name)))
                   for field in fields(arithmetic) if field.init) if is_dataclass(arithmetic) else ()
    try:
        import flint
        backend = str(getattr(arithmetic, "backend", ""))
        precision = int(flint.ctx.prec) if backend in ("arb", "arb_poly") else None
        # Only a domain-free SERIES backend depends on the global series cap.
        # Concrete instantiation may increase cap for otherwise unchanged POLY
        # templates; that must not prevent safe scalar graph reuse.
        cap = int(flint.ctx.cap) if backend == "fmpq_series" else None
    except ImportError:
        precision = cap = None
    return (typed_text(type(arithmetic)), config, precision, cap)


class EqualityCache:
    """Digest-indexed cache with full payload and native-value equality checks."""

    def __init__(self) -> None:
        self.buckets: dict[str, list[tuple[object, object, object]]] = defaultdict(list)
        self.calls = self.hits = self.misses = 0

    def get_or_build(self, weights, matrix, arithmetic, kwargs, builder):
        self.calls += 1
        signature = arithmetic_signature(arithmetic)
        payload = (tuple(map(typed_text, weights)),
                   tuple(tuple(map(typed_text, row)) for row in matrix),
                   signature, tuple(sorted((key, typed_text(val)) for key, val in kwargs.items())))
        values = (weights, matrix, signature, kwargs)
        bucket = self.buckets[digest(payload)]
        for stored_payload, stored_values, tree in bucket:
            if same(payload, stored_payload) and same(values, stored_values):
                self.hits += 1
                return tree
        self.misses += 1
        tree = builder(weights, matrix, arithmetic, **kwargs)
        bucket.append((payload, values, tree))
        return tree


def key_payload(value: object) -> object:
    """Deterministic typed serialization, retaining a separate native-equality key."""
    if isinstance(value, dict):
        items = [(key_payload(key), key_payload(val)) for key, val in value.items()]
        return ("dict", tuple(sorted(items, key=repr)))
    if isinstance(value, (tuple, list, set, frozenset)):
        items = [key_payload(item) for item in value]
        if isinstance(value, (set, frozenset)):
            items.sort(key=repr)
        return (typed_text(type(value)), tuple(items))
    if is_dataclass(value) and not isinstance(value, type):
        return (typed_text(type(value)), tuple((field.name, key_payload(getattr(value, field.name)))
                for field in fields(value) if field.compare))
    return typed_text(value)


def template_structure_key(sentence, weights, arithmetic, required_unary_preds,
                           cell_formulas, options):
    """Exactly the scalar cell-builder inputs plus the complete planner options.

    Cardinality targets and decoders are intentionally absent: they are not
    inputs to build_cell_graphs or build_boundary_profile_tree. They remain in
    the CURRENT compiled problem used for domain instantiation and decoding.
    Explicit defaults below are the unused cell-builder arguments in BP input.py.
    """
    return ("bp-input-template-v2", sentence, dict(weights), arithmetic_signature(arithmetic),
            None, None, frozenset(required_unary_preds), cell_formulas, (), options)


class TemplateCache:
    """Cache only domain-free BPInputTemplate objects, never compiled problems."""

    def __init__(self):
        self.buckets = defaultdict(list)
        self.calls = self.hits = self.misses = 0

    def get_or_build(self, key, builder):
        self.calls += 1
        payload = key_payload(key)
        bucket = self.buckets[digest(payload)]
        for stored_payload, stored_key, template in bucket:
            if same(payload, stored_payload) and same(key, stored_key):
                self.hits += 1
                return template
        self.misses += 1
        template = builder()
        bucket.append((payload, key, template))
        return template


class TimingLedger:
    """Nested exclusive stage accounting; only the outer wall total is inclusive."""

    def __init__(self) -> None:
        self.seconds = {name: 0.0 for name in STAGES}
        self.calls = {name: 0 for name in STAGES}
        self.stack: list[list[Any]] = []

    @contextmanager
    def stage(self, name: str):
        frame = [time.perf_counter(), 0.0]
        self.stack.append(frame)
        self.calls[name] += 1
        try:
            yield
        finally:
            elapsed = time.perf_counter() - frame[0]
            self.stack.pop()
            self.seconds[name] += elapsed - frame[1]
            if self.stack:
                self.stack[-1][1] += elapsed

    def report(self, total: float) -> dict[str, object]:
        if self.stack:
            raise AssertionError("unclosed stage timer")
        accounted = sum(self.seconds.values())
        residual = total - accounted
        if residual < -max(1e-9, total * 1e-9):
            raise AssertionError(f"stage durations exceed wall time: {accounted} > {total}")
        return {"wall_total_s": total, "exclusive_stages_s": dict(self.seconds),
                "stage_calls": dict(self.calls), "residual_s": residual,
                "accounted_plus_residual_s": accounted + residual}


@dataclass(frozen=True)
class BinaryNode:
    members: tuple[int, ...]
    left: "BinaryNode | None" = None
    right: "BinaryNode | None" = None


def expanded_binary_tree(tree: object) -> BinaryNode | None:
    """Preserve ordinary joins; expand each macro block by sorted balanced splits."""
    if tree.root < 0:
        return None

    def balanced(members):
        members = tuple(sorted(members))
        if len(members) == 1:
            return BinaryNode(members)
        midpoint = len(members) // 2
        return BinaryNode(members, balanced(members[:midpoint]), balanced(members[midpoint:]))

    def visit(index):
        node = tree.nodes[index]
        kind = getattr(node.kind, "value", node.kind)
        if kind == "join":
            left, right = visit(node.left), visit(node.right)
            if set(left.members) & set(right.members):
                raise AssertionError("overlapping children")
            members = tuple(sorted(left.members + right.members))
            if members != tuple(sorted(node.members)):
                raise AssertionError("parent/child member mismatch")
            return BinaryNode(members, left, right)
        if not node.members:
            raise AssertionError("empty non-root BP block")
        return balanced(node.members)

    return visit(tree.root)


def ordinary_widths(matrix, root: BinaryNode | None) -> dict[str, int]:
    """Compute d_R(X) directly by exact equality of profiles in scalar R."""
    p = len(matrix)
    if any(len(row) != p for row in matrix):
        raise ValueError("R is not square")
    if root is None:
        if p:
            raise AssertionError("nonempty R has no tree")
        return {"p": 0, "d": 0, "q": 0, "nodes": 0}
    if tuple(sorted(root.members)) != tuple(range(p)):
        raise AssertionError("root does not cover all cells")
    d = q = nodes = 0
    widths = {}

    def boundary_dimension(members):
        key = tuple(sorted(members))
        if key not in widths:
            outside = tuple(i for i in range(p) if i not in set(key))
            representatives = []
            for cell in key:
                profile = tuple(matrix[cell][j] for j in outside)
                if not any(same(profile, previous) for previous in representatives):
                    representatives.append(profile)
            widths[key] = len(representatives)
        return widths[key]

    def visit(node):
        nonlocal d, q, nodes
        nodes += 1
        width = boundary_dimension(node.members)
        d = max(d, width)
        if node.left is not None:
            if node.right is None:
                raise AssertionError("unary expanded node")
            q = max(q, boundary_dimension(node.left.members) + boundary_dimension(node.right.members))
            visit(node.left)
            visit(node.right)
        elif len(node.members) != 1:
            raise AssertionError("unexpanded macro block")

    visit(root)
    return {"p": p, "d": d, "q": q, "nodes": nodes}


def describe_component(component) -> dict[str, object]:
    tree = component.tree
    kinds = Counter(str(getattr(node.kind, "value", node.kind)) for node in tree.nodes)
    scalar_payload = (tuple(map(typed_text, component.cell_weights)),
                      tuple(tuple(map(typed_text, row)) for row in component.r_matrix))
    topology = [(getattr(node.kind, "value", node.kind), node.members,
                 node.classes, node.left, node.right) for node in tree.nodes]
    return {"scalar_graph_sha256": digest(scalar_payload), "tree_sha256": digest(topology),
            "p": len(component.cell_weights), "strategy": tree.strategy,
            "implementation_bp_width": tree.bp_width,
            "implementation_join_width": tree.join_width,
            "node_kind_counts": dict(kinds),
            "ordinary_binary_widths": ordinary_widths(component.r_matrix, expanded_binary_tree(tree))}


class Instrumentation:
    def __init__(self, tree_cache: EqualityCache | None,
                 structural_cache: TemplateCache | None = None):
        self.tree_cache = tree_cache
        self.structural_cache = structural_cache
        self.ledger = TimingLedger()
        self.templates = []
        self.materializations = []
        self.dp_results = []
        self.restorations = []

    def patch(self, module, name, replacement):
        self.restorations.append((module, name, getattr(module, name)))
        setattr(module, name, replacement)

    def __enter__(self):
        bp_input = importlib.import_module("wfomc.algo.boundary_profile.input")
        bp_spec = importlib.import_module("wfomc.algo.boundary_profile.spec")
        bp_solve = importlib.import_module("wfomc.algo.boundary_profile.solve")
        original_tree = bp_input.build_boundary_profile_tree
        original_template = bp_spec.build_input_template
        original_dp = bp_solve.evaluate_boundary_profile

        def tree(*args, **kwargs):
            with self.ledger.stage("tree_search"):
                if self.tree_cache is None:
                    return original_tree(*args, **kwargs)
                return self.tree_cache.get_or_build(*args, kwargs, original_tree)

        def template(*args, **kwargs):
            with self.ledger.stage("cell_compile"):
                if self.structural_cache is None:
                    result = original_template(*args, **kwargs)
                else:
                    compiled = args[0]
                    profile, cell_formulas = bp_input.select_cell_graph_structure(
                        compiled, kwargs["input_variant"])
                    key = template_structure_key(
                        compiled.sentence, compiled.weights, compiled.arithmetic,
                        bp_input.required_profile_predicates(profile), cell_formulas,
                        kwargs["options"])
                    result = self.structural_cache.get_or_build(
                        key, lambda: original_template(*args, **kwargs))
            self.templates.append(result)
            return result

        def dp(*args, **kwargs):
            with self.ledger.stage("dp"):
                value, stats = original_dp(*args, **kwargs)
            self.dp_results.append((args[1], stats))
            return value, stats

        def wrap(name, stage):
            original = getattr(bp_input, name)

            def call(*args, **kwargs):
                with self.ledger.stage(stage):
                    result = original(*args, **kwargs)
                if stage == "plan_materialization":
                    self.materializations.append(result)
                return result

            return call

        self.patch(bp_input, "build_boundary_profile_tree", tree)
        self.patch(bp_spec, "build_input_template", template)
        self.patch(bp_input, "local_weight_tables", wrap("local_weight_tables", "local_tables"))
        self.patch(bp_input, "materialize_boundary_profile_plan",
                   wrap("materialize_boundary_profile_plan", "plan_materialization"))
        self.patch(bp_solve, "evaluate_boundary_profile", dp)
        return self

    def __exit__(self, *exc):
        for module, name, original in reversed(self.restorations):
            setattr(module, name, original)


def source_provenance(repo: Path) -> dict[str, object]:
    def git(*args):
        return subprocess.check_output(("git", *args), cwd=repo, text=True).strip()

    paths = ["benchmarks/cases.py", "benchmarks/run_paper.py", "benchmarks/run.py",
             "src/wfomc/algo/boundary_profile/input.py", "src/wfomc/algo/boundary_profile/plan.py",
             "src/wfomc/algo/boundary_profile/kernel.py", "src/wfomc/algo/boundary_profile/solve.py",
             "src/wfomc/algo/boundary_profile/spec.py", "src/wfomc/engine/orchestration.py",
             "src/wfomc/arithmetic.py", "uv.lock", "models/friends-smokes.wfomcs"]
    paths += [str(path.relative_to(repo)) for path in sorted((repo / "models/paper").glob("*.mln"))]
    versions = {}
    for name in ("python-flint", "sympy", "numpy", "psutil", "lark", "logzero", "networkx"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    external_solver = {key: os.environ.get(key) for key in
                       ("GANAK", "LD_LIBRARY_PATH", "PATH", "PYTHONHASHSEED")}
    external_solver.update(resolved_binary=None, binary_sha256=None,
                           version=None, version_returncode=None)
    try:
        from wfomc.ganak import find_ganak
        binary = Path(find_ganak()).resolve()
        external_solver["resolved_binary"] = str(binary)
        external_solver["binary_sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
        version = subprocess.run((str(binary), "--version"), capture_output=True,
                                 text=True, timeout=10, check=False)
        external_solver["version"] = (version.stdout + version.stderr)[:8192]
        external_solver["version_returncode"] = version.returncode
    except Exception as error:
        external_solver["error"] = f"{type(error).__name__}: {error}"
    return {"repo_root": str(repo), "git_sha": git("rev-parse", "HEAD"),
            "git_status_porcelain": git("status", "--porcelain"),
            "git_diff_sha256": hashlib.sha256(git("diff", "HEAD").encode()).hexdigest(),
            "file_sha256": {name: hashlib.sha256((repo / name).read_bytes()).hexdigest()
                            for name in paths if (repo / name).is_file()},
            "harness_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "dependency_versions": versions, "external_solver": external_solver}


def run_protocol(instances, protocol, repetitions, width_only, case_keys=None):
    from wfomc import AlgoName, RuntimeContext, compile_problem, instantiate_problem, solve

    keys = [instance.problem.cache_key_parts() for instance in instances]
    if protocol == "template-reuse" and not all(same(keys[0], key) for key in keys[1:]):
        return {"status": "not-applicable", "reason": "Problem.cache_key_parts differ across domains", "samples": []}
    records = []
    for repetition in range(repetitions):
        tree_cache = EqualityCache() if protocol == "tree-reuse" else None
        structural_cache = TemplateCache() if protocol == "cell-graph-reuse" else None
        shared_runtime = RuntimeContext() if protocol == "template-reuse" else None
        shared_compiled = None
        known_templates = []
        for index, instance in enumerate(instances):
            runtime = shared_runtime if shared_runtime is not None else RuntimeContext()
            before = (tree_cache.calls, tree_cache.hits, tree_cache.misses) if tree_cache else (0, 0, 0)
            structural_before = ((structural_cache.calls, structural_cache.hits,
                                  structural_cache.misses) if structural_cache else (0, 0, 0))
            with Instrumentation(tree_cache, structural_cache) as instrumentation:
                started = time.perf_counter()
                if shared_compiled is None:
                    with instrumentation.ledger.stage("logical_compile"):
                        compiled = compile_problem(instance.problem, algo=AlgoName.BOUNDARY_PROFILE,
                                                   runtime=runtime)
                    if shared_runtime is not None:
                        shared_compiled = compiled
                else:
                    compiled = shared_compiled
                if width_only:
                    execution = instantiate_problem(compiled, instance.domain, runtime=runtime)
                    value = None
                else:
                    value = solve(compiled, instance.domain, algo=AlgoName.BOUNDARY_PROFILE, runtime=runtime)
                elapsed = time.perf_counter() - started
            # Everything below is intentionally outside the timed interval.
            known_templates.extend(instrumentation.templates)
            templates = instrumentation.templates if shared_runtime is None else known_templates
            components = [describe_component(component) for template in templates for component in template.components]
            # In shared-template mode only the currently used trees are reported,
            # not unrelated templates cached for earlier evidence/input variants.
            used_trees = {id(plan.tree) for plan in instrumentation.materializations}
            if used_trees:
                components = [describe_component(component) for template in templates
                              for component in template.components if id(component.tree) in used_trees]
            stats = [{"strategy": plan.strategy,
                      "implementation_bp_width": plan.bp_width,
                      "implementation_join_width": plan.join_width,
                      "estimated_states": plan.estimated_states,
                      "estimated_join_pairs": plan.estimated_join_pairs,
                      **asdict(run_stats)} for plan, run_stats in instrumentation.dp_results]
            after = (tree_cache.calls, tree_cache.hits, tree_cache.misses) if tree_cache else (
                instrumentation.ledger.calls["tree_search"], 0, instrumentation.ledger.calls["tree_search"])
            structural_after = ((structural_cache.calls, structural_cache.hits,
                                 structural_cache.misses) if structural_cache else (0, 0, 0))
            raw_result = None if value is None else str(value)
            cache_stats = runtime.cache.stats()
            records.append({"protocol": protocol, "repetition": repetition,
                            "domain_size": len(instance.domain), "status": "ok",
                            "case_key": case_keys[index] if case_keys is not None else None,
                            "current_problem_key_sha256": digest(repr(instance.problem.cache_key_parts())),
                            "current_cardinality_constraints_sha256": digest(
                                instance.problem.cardinality_constraints.cache_key_parts()),
                            **instrumentation.ledger.report(elapsed),
                            "tree_calls": after[0] - before[0],
                            "tree_cache_hits": after[1] - before[1],
                            "tree_cache_misses": after[2] - before[2],
                            "template_structural_cache_calls": structural_after[0] - structural_before[0],
                            "template_structural_cache_hits": structural_after[1] - structural_before[1],
                            "template_structural_cache_misses": structural_after[2] - structural_before[2],
                            "template_cache_hits_cumulative": cache_stats.hits["algo_input_templates"],
                            "template_cache_misses_cumulative": cache_stats.misses["algo_input_templates"],
                            "components": components, "actual_dp_stats": stats,
                            "result_sha256": None if value is None else digest(raw_result),
                            "result_type": None if value is None else typed_text(value.raw)[0],
                            "result_string_length": None if value is None else len(raw_result)})
    totals = [sum(row["wall_total_s"] for row in records if row["repetition"] == rep)
              for rep in range(repetitions)]
    return {"status": "ok", "samples": records, "series_total_samples_s": totals,
            "series_total_median_s": statistics.median(totals),
            "amortized_per_domain_median_s": statistics.median(totals) / len(instances)}


def validate_results(protocols, domains, width_only):
    checks = {}
    for n in domains:
        samples = [row for protocol in protocols.values() for row in protocol["samples"]
                   if row["domain_size"] == n]
        hashes = {row["result_sha256"] for row in samples}
        if not width_only and len(hashes) != 1:
            raise AssertionError(f"different exact answers for n={n}: {hashes}")
        component_sets = {digest(sorted((component["scalar_graph_sha256"], component["tree_sha256"])
                                       for component in row["components"])) for row in samples}
        if len(component_sets) != 1:
            raise AssertionError(f"different selected decomposition/components for n={n}")
        checks[str(n)] = {"matching_answer_hash": width_only or len(hashes) == 1,
                          "matching_component_tree_hashes": len(component_sets) == 1,
                          "compared_samples": len(samples)}
    return checks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True, type=Path)
    parser.add_argument("--family", required=True)
    parser.add_argument("--domains", required=True, help="comma-separated distinct domain sizes")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width-only", action="store_true")
    parser.add_argument("--protocols", default="cold,tree-reuse,cell-graph-reuse,template-reuse")
    args = parser.parse_args(argv)
    repo = args.repo_root.resolve()
    domains = tuple(int(part) for part in args.domains.split(","))
    if not domains or len(set(domains)) != len(domains) or min(domains) < 0 or args.repetitions < 1:
        parser.error("domains must be distinct nonnegative integers; repetitions must be positive")
    protocols = args.protocols.split(",")
    if set(protocols) - {"cold", "tree-reuse", "cell-graph-reuse", "template-reuse"}:
        parser.error("unknown protocol")
    sys.path[:0] = [str(repo), str(repo / "src")]
    from benchmarks.run_paper import build_paper_benchmark_case

    cases = [build_paper_benchmark_case(args.family, n) for n in domains]
    instances = [case.build_problem_for("boundary-profile") for case in cases]
    payload = {"schema_version": 2, "family": args.family, "domains": domains,
               "repetitions": args.repetitions, "width_only": args.width_only,
               "case_keys": [case.key for case in cases],
               "problem_key_sha256": [digest(repr(instance.problem.cache_key_parts())) for instance in instances],
               "provenance": source_provenance(repo),
               "definitions": {"one_shot": "cold wall_total_s; input construction and serialization excluded",
                   "cell_compile": "build_input_template exclusive of nested decomposition search",
                   "tree_search": "build_boundary_profile_tree including equality-cache lookup when enabled",
                   "dp": "evaluate_boundary_profile, including its reported execution counters",
                   "residual": "wall total minus all nonoverlapping instrumented stages",
                   "amortized": "series wall total divided by number of domains; initial preparation included",
                   "ordinary_binary_widths": "d,q recomputed from scalar R after sorted balanced expansion of each macro block; not implementation-node diagnostics",
                   "tree_reuse": "new RuntimeContext and logical compilation each domain; scalar-graph/equality-checked tree cache only within repetition",
                   "cell_graph_reuse": "new RuntimeContext and compilation of CURRENT source problem each domain; equality-checked cache of only domain-free BPInputTemplate including scalar cells/R/graph weights/tree; current cardinality decoding preserved; cache cleared each repetition",
                   "template_reuse": "same compiled problem and RuntimeContext only for exactly equal Problem.cache_key_parts; domain sizes never repeated"},
               "protocols": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for protocol in protocols:
        payload["protocols"][protocol] = run_protocol(instances, protocol, args.repetitions,
            args.width_only, case_keys=[case.key for case in cases])
        # A completed protocol survives a later externally enforced resource kill.
        args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    payload["validation"] = validate_results(payload["protocols"], domains, args.width_only)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"family": args.family, "output": str(args.output), "validation": payload["validation"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
