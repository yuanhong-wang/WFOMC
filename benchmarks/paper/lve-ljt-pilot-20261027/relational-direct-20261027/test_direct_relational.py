"""Controller invariants; no inference engines are started by these tests."""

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


from decimal import Decimal
from fractions import Fraction
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from contextlib import redirect_stdout
import io

import run_direct_relational as runner


class ControllerTests(unittest.TestCase):
    def oracle(self, value=Fraction(7, 3)):
        return {**runner.rational_summary(value), "expected_log_odds_decimal": str(Decimal("-2.5"))}

    def native(self, log_odds=-2.5):
        odds = math.exp(log_odds)
        return {"status": "ok", "total_s": .1, "prob_true": odds / (1 + odds),
                "prob_false": 1 / (1 + odds), "domain_n": -1, "z": None}

    def test_positive_probe_bins_and_independent_log_odds(self):
        row = {"engine": "lve", "measurement": self.native()}
        self.assertEqual(runner.validate(row, self.oracle())["status"], "ok")
        row["measurement"]["prob_true"] *= 2
        self.assertEqual(runner.validate(row, self.oracle())["status"], "invalid_posterior")

    def test_wrong_answers_are_never_timing_successes(self):
        row = {"engine": "lve", "measurement": self.native(-2.4)}
        self.assertEqual(runner.validate(row, self.oracle())["status"], "answer_mismatch")
        for pt, pf in ((0, 1), (-.1, 1.1), (float("nan"), 1), (.5, 0), (.2, float("inf"))):
            row["measurement"] = {**self.native(), "prob_true": pt, "prob_false": pf}
            self.assertEqual(runner.validate(row, self.oracle())["status"], "invalid_posterior")

    def test_zero_count_requires_zero_bin_and_valid_reference(self):
        oracle = {**runner.rational_summary(Fraction(0)), "expected_log_odds_decimal": None}
        row = {"engine": "lve", "measurement": {**self.native(), "prob_true": 0., "prob_false": 1.}}
        self.assertEqual(runner.validate(row, oracle)["status"], "ok")
        row["measurement"]["prob_true"] = 1e-10
        row["measurement"]["prob_false"] = 1. - 1e-10
        self.assertEqual(runner.validate(row, oracle)["status"], "answer_mismatch")

    def test_exact_bp_hash_required_when_reference_is_exact(self):
        oracle = self.oracle()
        row = {"engine": "bp", "measurement": {**oracle, "total_s": .2, "status": "ok"}}
        self.assertEqual(runner.validate(row, oracle)["status"], "ok")
        row["measurement"]["value_sha256"] = "wrong"
        self.assertEqual(runner.validate(row, oracle)["status"], "answer_mismatch")

    def test_nonfinite_or_negative_time_rejected(self):
        for elapsed in (-1, float("nan"), None):
            row = {"engine": "lve", "measurement": {**self.native(), "total_s": elapsed}}
            self.assertEqual(runner.validate(row, self.oracle())["status"], "invalid_answer")

    def test_no_partial_cohort_median(self):
        rows = [{"phase": "formal", "family": "imdb", "n": 4, "engine": "lve", "rep": i,
                 "status": status, "charged_total_s": .1, "process_wall_s": .2,
                 "charged_process_wall_s": .21, "external_preprocessing_s": .01, "engine_cold_total_s": .09}
                for i, status in enumerate(("ok", "timeout", "not_attempted"))]
        cohort = runner.make_summary(rows, 3)["cohorts"][0]
        self.assertFalse(cohort["complete_successful_cohort"])
        self.assertIsNone(cohort["median_charged_total_s"])
        for row in rows:
            row["status"] = "ok"
        self.assertEqual(runner.make_summary(rows, 3)["cohorts"][0]["median_charged_total_s"], .1)

    def test_grid_has_unambiguous_slots_and_terminal_gate(self):
        grid = {"fs": {"preflight": [2, 3], "domains": [4, 8]}}
        slots = runner.planned_slots(grid, 3)
        self.assertEqual(len(slots), 16)
        self.assertEqual(len({runner.slot_key(row) for row in slots}), 16)
        rows = []
        stopped = {}
        for slot in slots:
            key = (slot["family"], slot["engine"])
            if slot['phase'] == 'formal' and key in stopped:
                rows.append({**slot, "status": "not_attempted", "reason": stopped[key], "measurement": None})
            else:
                status = "timeout" if slot["engine"] == "lve" else "ok"
                rows.append({**slot, "status": status})
                if slot['phase'] == 'formal' and status != "ok":
                    stopped[key] = "first timeout"
        runner.audit_coverage(rows, grid, 3)
        self.assertEqual([r['status'] for r in rows if r['phase'] == 'preflight' and r['engine'] == 'lve'], ['timeout', 'timeout'])
        self.assertEqual(next(r for r in rows if r['phase'] == 'formal' and r['engine'] == 'lve')['status'], 'timeout')
        next(row for row in reversed(rows) if row['engine'] == 'lve')["status"] = "ok"
        with self.assertRaises(AssertionError):
            runner.audit_coverage(rows, grid, 3)

    def test_bounded_process_preserves_error_and_timeout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            failed = runner.bounded([sys.executable, "-c", "raise RuntimeError('retained')"],
                                    root / "error.out", root / "error.err", 5., 4., None)
            self.assertEqual(failed["status"], "error")
            self.assertIn("retained", (root / "error.err").read_text())
            timed = runner.bounded([sys.executable, "-c", "import time; time.sleep(2)"],
                                   root / "timeout.out", root / "timeout.err", .04, 4., None)
            self.assertEqual(timed["status"], "timeout")
            self.assertIsNone(timed["measurement"])

    def test_safe_json_has_no_nonstandard_nan(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json"
            runner.write_json(path, {"zero": runner.rational_summary(Fraction(0))})
            self.assertNotIn("Infinity", path.read_text())
            self.assertNotIn("NaN", path.read_text())
            self.assertTrue(json.loads(path.read_text())["zero"]["zero"])

    def test_provider_metadata_correction_and_complete_mock_controller(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_module = root / 'models.py'
            reference_module = root / 'reference.py'
            model_module.write_text("FAMILIES=('imdb-worked-under-fo2','friends-smokers')\n"
                                    "def build_text(family,n): return 'test-model'\n"
                                    "def metadata(family,n): return {'log_c_decimal':'2.5'}\n")
            oracle = runner.rational_summary(Fraction(1))
            reference_module.write_text(f"def summary(family,n): return {oracle!r}\n")
            jar = root / 'fake.jar'
            jar.write_bytes(b'fake jar; no engine runs')
            args = SimpleNamespace(models_module=model_module, reference_module=reference_module,
                output=root / 'results', repo=runner.REPO, case_grid=None, families=None,
                preflight_domains=[1], domains=[2], repetitions=3, timeout=30., memory_gib=4.,
                java=runner.JAVA, jar=jar, bp_python=Path(sys.executable), log_tolerance=1e-8)
            calls = []
            def fake_bounded(command, out, err, timeout, memory_gib, env):
                calls.append(command)
                measurement = {**oracle, 'status': 'ok', 'total_s': .1}
                if 'CountAdapter' in command:
                    measurement.update(self.native())
                else:
                    family = command[command.index('--family') + 1]
                    measurement.update(worker_sha256=runner.sha(runner.__file__),
                        diagnostics_sha256=runner.sha(runner.DIAGNOSTICS),
                        source_sha256=runner.sha(runner.REPO / runner.SOURCES[runner.PAPER_FAMILIES[family]]))
                return {'status': 'process_ok', 'process_status': 'process_ok', 'pid': len(calls),
                        'command': command, 'measurement': measurement, 'process_wall_s': .2,
                        'peak_rss_bytes': 100, 'returncode': 0}
            with patch.object(runner, 'bounded', side_effect=fake_bounded), \
                 patch.object(runner.subprocess, 'run', return_value=SimpleNamespace(stderr='fake Java')), \
                 patch.object(runner.subprocess, 'check_output', return_value=''), \
                 redirect_stdout(io.StringIO()):
                runner.controller(args)
                runner.audit_results(args.output)
            self.assertEqual(len(calls), 16)
            manifest = json.loads((args.output / 'manifest.json').read_text())
            self.assertEqual(list(manifest['grid']), sorted(manifest['grid']))
            self.assertEqual(manifest['oracles']['friends-smokers/n1']['expected_log_odds_decimal'], '-2.5')

    def test_provider_exception_is_retained_terminal_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'stderr').mkdir()
            def bad_reference(family, n):
                raise RuntimeError('independent reference failed')
            row = runner.execute_slot(SimpleNamespace(), SimpleNamespace(),
                SimpleNamespace(summary=bad_reference),
                {'oracles': {}, 'oracle_cost_s': {}, 'case_metadata': {}}, root,
                {'phase': 'formal', 'family': 'friends-smokers', 'n': 4, 'engine': 'lve', 'rep': 0}, {})
            self.assertEqual(row['status'], 'reference_error')
            self.assertIsNone(row['measurement'])
            self.assertIn('independent reference failed', Path(row['controller_error_log']).read_text())
            self.assertNotIn('charged_total_s', row)

    def test_completed_call_past_deadline_is_retrospective_timeout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            process = SimpleNamespace(pid=1234, returncode=0, poll=lambda: 0, wait=lambda: 0)
            with patch.object(runner.subprocess, 'Popen', return_value=process), \
                 patch('psutil.Process', return_value=SimpleNamespace()), \
                 patch.object(runner.time, 'perf_counter', side_effect=[0., .06]):
                row = runner.bounded(['never-run'], root / 'out', root / 'err', .04, 4., None)
            self.assertEqual(row['returncode'], 0)
            self.assertEqual(row['status'], 'timeout')

    def test_only_canonical_names_are_accepted_in_grid(self):
        args = SimpleNamespace(case_grid=None, families=['fs'], preflight_domains=[2], domains=[4])
        models = SimpleNamespace(FAMILIES=('friends-smokers',))
        with self.assertRaisesRegex(ValueError, 'Canonical'):
            runner.prepare_grid(args, models)


if __name__ == "__main__":
    unittest.main()
