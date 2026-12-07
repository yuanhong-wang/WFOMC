"""Collect the historical diagnostics checks without running any inference.

The imported experiment sources deliberately keep their original bytes and
relative layout. Run their adjacent unittest suites in isolated interpreters so
their file-loaded module names cannot interfere with the project test session.
Private-hook checks parse source rather than importing or invoking the solver.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "benchmarks" / "paper"
FULL_GRID = EXPERIMENTS / "full-grid"
BP_SOURCE = ROOT / "src" / "wfomc" / "algo" / "boundary_profile"
FROZEN_HELPER_SHA256 = (
    "6c909a633128e078150fb444118acd373a81ccb6bd0df872805fd61688c9a290"
)


def source_tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def definition(tree: ast.Module | ast.ClassDef, name: str):
    return next(
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name
    )


def bound_names(tree: ast.Module) -> set[str]:
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
    return names


def calls(node: ast.AST) -> set[str]:
    return {
        child.func.id
        for child in ast.walk(node)
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
    }


def literal_constant(tree: ast.Module, name: str):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name
            for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"Missing literal constant: {name}")


@pytest.mark.parametrize(
    ("directory", "pattern", "expected_count"),
    (
        (EXPERIMENTS, "test_odsq_diagnostics.py", 8),
        (FULL_GRID, "test_*.py", 37),
    ),
    ids=("diagnostics", "full-grid"),
)
def test_adjacent_solver_free_suites(
    directory: Path, pattern: str, expected_count: int, tmp_path: Path
) -> None:
    bootstrap = """
import importlib.abc
import os
import subprocess
import sys
import unittest

class NoSolverImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "wfomc" or fullname.startswith("wfomc."):
            raise AssertionError("The diagnostics unit suites must not import the solver")

def no_external_command(*args, **kwargs):
    raise AssertionError("The diagnostics unit suites must not run external commands")

sys.meta_path.insert(0, NoSolverImports())
subprocess.Popen = no_external_command
os.system = no_external_command
suite = unittest.defaultTestLoader.discover(sys.argv[1], pattern=sys.argv[2])
assert suite.countTestCases() == int(sys.argv[3]), suite.countTestCases()
result = unittest.TextTestRunner(verbosity=2).run(suite)
raise SystemExit(not result.wasSuccessful())
"""
    completed = subprocess.run(
        [sys.executable, "-B", "-c", bootstrap, str(directory), pattern, str(expected_count)],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert f"Ran {expected_count} tests" in completed.stderr


def test_frozen_helper_identity_and_consumer_contracts() -> None:
    helper = EXPERIMENTS / "run_odsq_diagnostics.py"
    assert hashlib.sha256(helper.read_bytes()).hexdigest() == FROZEN_HELPER_SHA256
    assert literal_constant(source_tree(FULL_GRID / "run_full_grid.py"), "FROZEN_SHA") == (
        FROZEN_HELPER_SHA256
    )
    assert literal_constant(source_tree(FULL_GRID / "census.py"), "FROZEN_HELPER_SHA256") == (
        FROZEN_HELPER_SHA256
    )


def test_instrumentation_hooks_still_bind_to_current_solver_sources() -> None:
    inputs = source_tree(BP_SOURCE / "input.py")
    spec = source_tree(BP_SOURCE / "spec.py")
    solve = source_tree(BP_SOURCE / "solve.py")
    kernel = source_tree(BP_SOURCE / "kernel.py")
    plan = source_tree(BP_SOURCE / "plan.py")

    assert {
        "BoundaryProfileInputTemplate",
        "build_boundary_profile_tree",
        "build_input_template",
        "local_weight_tables",
        "materialize_boundary_profile_plan",
        "required_profile_predicates",
        "select_cell_graph_structure",
    } <= bound_names(inputs)
    assert "build_input_template" in bound_names(spec)
    assert "build_input_template" in calls(
        definition(spec, "build_boundary_profile_input_template")
    )
    assert "build_boundary_profile_tree" in calls(definition(inputs, "build_input_template"))
    assert "local_weight_tables" in calls(
        definition(definition(inputs, "BoundaryProfileTemplateComponent"), "instantiate")
    )
    assert "materialize_boundary_profile_plan" in calls(
        definition(definition(inputs, "BoundaryProfileTemplateComponent"), "instantiate")
    )
    definition(definition(inputs, "BoundaryProfileInputTemplate"), "instantiate")
    assert "evaluate_boundary_profile" in bound_names(solve)
    assert "evaluate_boundary_profile" in calls(definition(solve, "solve"))
    assert [
        argument.arg
        for argument in definition(kernel, "evaluate_boundary_profile").args.args
    ] == ["component", "plan", "domain_size", "arithmetic"]
    assert [
        argument.arg
        for argument in definition(inputs, "build_input_template").args.kwonlyargs
    ] == ["input_variant", "options"]
    assert {
        argument.arg
        for argument in definition(plan, "build_boundary_profile_tree").args.kwonlyargs
    } >= {"reference_domain_size", "planner_strategy"}


def test_planner_memo_cleanup_whitelist_matches_current_private_api() -> None:
    context = definition(source_tree(BP_SOURCE / "plan.py"), "_PlanningContext")
    cached_methods = {
        node.name
        for node in context.body
        if isinstance(node, ast.FunctionDef)
        and any(
            isinstance(decorator, ast.Call)
            and isinstance(decorator.func, ast.Name)
            and decorator.func.id in {"cache", "lru_cache"}
            for decorator in node.decorator_list
        )
    }
    expected = literal_constant(source_tree(FULL_GRID / "run_full_grid.py"), "PLANNER_MEMOS")
    assert cached_methods == set(expected)


def test_required_inputs_preserve_the_declared_experiment_scopes() -> None:
    selection = json.loads((EXPERIMENTS / "selection.json").read_text(encoding="utf-8"))
    catalog = json.loads((FULL_GRID / "catalog.json").read_text(encoding="utf-8"))
    assert selection["family_count"] == len(selection["families"]) == 28
    assert selection["timing_domain_count"] == sum(
        len(family["selected_domains"]) for family in selection["families"]
    ) == 84
    assert catalog["expected_case_count"] == len(catalog["cases"]) == 336
    assert catalog["expected_family_count"] == len(catalog["families"]) == 28
    assert len({case["case_key"] for case in catalog["cases"]}) == 336
    assert {family["family"] for family in selection["families"]} == {
        family["family"] for family in catalog["families"]
    }
