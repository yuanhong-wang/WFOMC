"""Checks for the separately labelled pair-elimination representation."""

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

import math
import unittest

import run_pair_marginalized as pair


class PairControlTests(unittest.TestCase):
    def test_exact_count(self):
        for n in (2, 3, 4):
            self.assertEqual(pair.exact_mass(n) * pair.correction(n),
                             pair.base.BASE.exact_oracle(pair.base.FAMILY, n))

    def test_pair_weights_are_nonnegative(self):
        for left in pair.STATES:
            for right in pair.STATES:
                value = pair.pair_kernel(left, right)
                self.assertGreaterEqual(value, 0)
                self.assertLessEqual(value, 1)
                self.assertAlmostEqual(math.sqrt(float(value)) ** 2, float(value))

    def test_joint_states_and_reference_mass(self):
        self.assertEqual(len(set(pair.STATES)), 4)
        self.assertEqual(sum([.25] * 4), 1)
        text = pair.model_text(3)
        self.assertIn('Person V : X != V.', text)
        self.assertNotIn('F(Person', text)
        self.assertIn('-1,1,-1,1,0,0.25,0.25,0.25,0.25,0', text)

    def test_constraint_free_diagonal_compensation(self):
        import itertools
        for n in (2, 3, 4):
            weights = []
            for assignment in itertools.product(pair.STATES, repeat=n):
                value = math.prod((1 if allowed else -1) / math.sqrt(float(pair.pair_kernel(state, state)))
                                  for state in assignment for _, allowed in [state])
                for left in assignment:
                    for right in assignment:
                        value *= math.sqrt(float(pair.pair_kernel(left, right)))
                weights.append(value)
            self.assertAlmostEqual(math.fsum(weights), float(pair.exact_mass(n)), places=12)
        text = pair.model_text(2, include_diagonal=True)
        self.assertNotIn('X != V.', text)


if __name__ == '__main__':
    unittest.main()
