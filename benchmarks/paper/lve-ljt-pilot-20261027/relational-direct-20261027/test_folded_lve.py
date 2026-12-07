"""Native-only sensitivity-controller tests; no inference engines are run."""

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


from copy import deepcopy
import unittest

import run_folded_lve as runner


class FoldedControllerTests(unittest.TestCase):
    def test_only_native_slots_and_independent_phase_gates(self):
        grid = {'friends-smokers': {'preflight': [2, 3], 'domains': [4, 8]}}
        slots = runner.planned_slots(grid, 3)
        self.assertEqual(len(slots), 8)
        self.assertEqual({row['engine'] for row in slots}, {'lve'})
        rows = []
        stopped = False
        for slot in slots:
            if slot['phase'] == 'preflight':
                rows.append({**slot, 'status': 'timeout'})
            elif not stopped:
                rows.append({**slot, 'status': 'answer_mismatch'})
                stopped = True
            else:
                rows.append({**slot, 'status': 'not_attempted', 'measurement': None, 'reason': 'formal mismatch'})
        runner.audit_coverage(rows, grid, 3)
        rows[-1]['status'] = 'ok'
        with self.assertRaises(AssertionError):
            runner.audit_coverage(rows, grid, 3)

    def test_ratios_only_for_complete_paired_cohorts(self):
        common = {'phase': 'formal', 'family': 'imdb-worked-under-fo2', 'n': 4,
                  'complete_successful_cohort': True, 'statuses': ['ok'] * 3}
        native = {**common, 'engine': 'lve', 'median_charged_total_s': 2., 'median_charged_process_wall_s': 3.}
        bp = {**common, 'engine': 'bp', 'median_charged_total_s': 1., 'median_charged_process_wall_s': 2.}
        result = runner.comparisons({'cohorts': [native]}, {'cohorts': [bp]})[0]
        self.assertEqual(result['lve_over_bp_charged_total_ratio'], 2.)
        self.assertEqual(result['lve_over_bp_process_wall_ratio'], 1.5)
        censored = deepcopy(native)
        censored.update(complete_successful_cohort=False, statuses=['ok', 'timeout', 'not_attempted'],
                        median_charged_total_s=None, median_charged_process_wall_s=None)
        result = runner.comparisons({'cohorts': [censored]}, {'cohorts': [bp]})[0]
        self.assertIsNone(result['lve_over_bp_charged_total_ratio'])
        self.assertIsNone(result['lve_over_bp_process_wall_ratio'])
        self.assertFalse(result['both_complete_successful'])

    def test_frozen_paper_grid_has91_native_slots(self):
        import json
        grid = json.loads((runner.ROOT / 'grid.json').read_text())
        slots = runner.planned_slots(grid, 3)
        self.assertEqual(len(slots), 91)
        self.assertEqual(sum(row['phase'] == 'preflight' for row in slots), 10)
        self.assertEqual(sum(row['phase'] == 'formal' for row in slots), 81)
        self.assertEqual(len({runner.base.slot_key(row) for row in slots}), 91)


if __name__ == '__main__':
    unittest.main()
