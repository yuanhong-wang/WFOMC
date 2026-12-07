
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

from collections import Counter
import importlib.util
import json
from pathlib import Path
import unittest

from run_controls import PARENT, ROOT, SPECS, load_rows, sha


@unittest.skip("Historical artifact audit: run the original frozen suite against its archive; migrated runner hashes intentionally differ.")
class HeapControlAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.output = ROOT / 'results'
        cls.manifest = json.loads((cls.output / 'manifest.json').read_text())
        cls.rows = load_rows(cls.output / 'results.jsonl')

    def test_complete_single_trial_coverage(self):
        expected = set(SPECS)
        actual = [(r['original_cohort'], r['family'], r['n'], r['engine']) for r in self.rows]
        self.assertEqual(len(actual), 7)
        self.assertEqual(len(actual), len(set(actual)))
        self.assertEqual(set(actual), expected)
        self.assertEqual(self.manifest['planned_attempts'], 7)
        self.assertTrue(all(r['rep'] == 0 for r in self.rows))

    def test_source_and_binary_provenance(self):
        source = self.output / 'source-snapshot'
        self.assertEqual(sha(ROOT / 'run_controls.py'), self.manifest['runner_sha256'])
        self.assertEqual(sha(source / 'run_controls.py'), self.manifest['runner_sha256'])
        self.assertEqual(sha(source / 'run_cardinality.py'), self.manifest['parent_helper_sha256'])
        self.assertEqual(sha(source / 'CountAdapter.java'), self.manifest['adapter_sha256'])
        self.assertEqual(sha(self.manifest['jar']), self.manifest['jar_sha256'])
        for entry in self.manifest['inputs']:
            self.assertEqual(sha(entry['original_results_file']), entry['original_results_sha256'])
            self.assertEqual(sha(entry['original_manifest_file']), entry['original_manifest_sha256'])
            self.assertEqual(sha(entry['original_record']['log']), entry['original_log_sha256'])
            self.assertEqual(sha(entry['model']), entry['model_sha256'])
            self.assertEqual(sha(entry['original_record']['model']), entry['model_sha256'])

    def test_original_failures_are_preserved_and_eligible(self):
        for row in self.rows:
            original = row['original_record']
            self.assertEqual(original['status'], 'java_heap_space')
            self.assertEqual(row['original_status'], 'java_heap_space')
            self.assertIn('Java heap space', Path(original['log']).read_text())
            self.assertNotIn('Requested array size exceeds VM limit', Path(original['log']).read_text())
            cohort = load_rows(PARENT / row['original_cohort'] / 'results.jsonl')
            source = [r for r in cohort if (r['family'], r['n'], r['engine']) == (row['family'], row['n'], row['engine'])]
            self.assertEqual(source, [original])
            # The extension's earlier numerical trials are in the initial scout.
            earlier = cohort + load_rows(PARENT / 'results-scout' / 'results.jsonl')
            self.assertTrue(all(r['status'] == 'ok' for r in earlier
                if r['family'] == row['family'] and r['engine'] == row['engine'] and r['n'] < row['n']))

    def test_heap_is_the_only_substantive_native_setting_change(self):
        self.assertFalse(self.manifest['bp_rerun'])
        self.assertEqual(self.manifest['java_heap_gib'], 3)
        self.assertEqual(self.manifest['timeout_s'], 30)
        self.assertEqual(self.manifest['rss_limit_gib'], 4)
        for row in self.rows:
            command, original = row['command'], row['original_record']['command']
            self.assertEqual(command[0], original[0])
            self.assertEqual(command[1], '-Xmx3g')
            self.assertEqual(original[1], '-Xmx1g')
            self.assertEqual(command[2], original[2])
            self.assertEqual(command[4:6], original[4:6])
            self.assertEqual(sha(command[6]), sha(original[6]))
            self.assertEqual(command[3].split(':')[-1], original[3].split(':')[-1])
            self.assertEqual(row['timeout_s'], 30)
            self.assertEqual(row['rss_limit_gib'], 4)
            self.assertGreaterEqual(row['lock_wait_s'], 0)

    def test_raw_statuses_answers_and_logs(self):
        spec = importlib.util.spec_from_file_location('audit_helper', self.output / 'source-snapshot/run_cardinality.py')
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        for row in self.rows:
            log = Path(row['log'])
            self.assertEqual(sha(log), row['log_sha256'])
            self.assertGreater(row['process_wall_s'], 0)
            if row['raw_process_status'] == 'process_ok':
                self.assertEqual(helper.validate(row, int(row['oracle_exact']), row['correction_log'])['status'], row['status'])
            elif row['status'] == 'java_heap_space':
                self.assertIn('Java heap space', log.read_text())
            elif row['status'] == 'java_array_size_limit':
                self.assertIn('Requested array size exceeds VM limit', log.read_text())
            else:
                self.assertIn(row['status'], ['timeout', 'rss_limit', 'error'])
        summary = json.loads((self.output / 'summary.json').read_text())
        self.assertEqual(summary['statuses'], dict(Counter(r['status'] for r in self.rows)))
        self.assertEqual(summary['attempts'], 7)


if __name__ == '__main__':
    unittest.main()
