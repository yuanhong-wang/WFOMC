"""Independent checks for the small pilot's mathematical input generator."""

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

import itertools

import pytest

from run_pilot import EDGES, blog_text, exact_histogram_count, exact_label_count


@pytest.mark.parametrize("family,expected", [("path", (78, 926)),
                                            ("tree", (78, 938)),
                                            ("cycle", (80, 992))])
def test_known_counts(family, expected):
    assert exact_histogram_count(family, 1) == 8
    assert exact_histogram_count(family, 2) == expected[0]
    assert exact_histogram_count(family, 3) == expected[1]


@pytest.mark.parametrize("family", EDGES)
def test_histogram_matches_label_sum(family):
    for n in (2, 3, 4):
        assert exact_histogram_count(family, n) == exact_label_count(family, n)


@pytest.mark.parametrize("family", EDGES)
def test_oriented_pair_identity(family):
    edges = set(EDGES[family])
    for i, j in itertools.product(range(1, 9), repeat=2):
        ij = 2 if (i, j) in edges else 1
        ji = 2 if (j, i) in edges else 1
        desired = 2 if tuple(sorted((i, j))) in edges else 1
        assert ij * ji == desired
        if i == j:
            assert ij == ji == 1


def test_model_has_single_global_probe_query():
    text = blog_text("path", 4)
    assert text.count("query Probe;") == 1
    assert "random Boolean Probe;" in text
    values = text.split("MultiArrayPotential[[", 1)[1].split("]]", 1)[0]
    numbers = list(map(int, values.split(",")))
    assert len(numbers) == 128
    assert numbers[64:] == [1] * 64
    assert sum(x == 2 for x in numbers[:64]) == 7
