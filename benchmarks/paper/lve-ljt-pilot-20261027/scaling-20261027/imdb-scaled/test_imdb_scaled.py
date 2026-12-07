"""Independent model, correction, and residual tests; no inference calls."""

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


from decimal import Decimal, localcontext
import json
import math
from pathlib import Path
import re
import unittest

from run_imdb_scaled import (
    analytic_values, blog_text, brute_original_z, brute_scaled_z,
    original_z, scaled_tables, validate_measurement,
    sha,
)


class ScaledModelTests(unittest.TestCase):
    def test_reference_branch_is_one_for_full_ground_worlds(self):
        for n in (1, 2):
            self.assertEqual(brute_scaled_z(n, False), 1)

    def test_true_branch_matches_original_and_residual(self):
        for n in (1, 2):
            with localcontext() as context:
                context.prec = 120
                self.assertLess(abs(brute_original_z(n) / original_z(n) - 1), Decimal("1e-110"))
                expected = analytic_values(n)
                scaled = brute_scaled_z(n, True)
                self.assertLess(abs(float(scaled.ln()) - float(expected["expected_log_odds_decimal"])), 1e-12)
                recovered = scaled.ln() + Decimal(expected["log_c_decimal"])
                self.assertLess(abs(float(recovered - original_z(n).ln())), 1e-12)

    def test_potential_ranges_and_diagonals(self):
        model = blog_text(16)
        self.assertNotIn("!=", model)
        self.assertEqual(len(re.findall(r"MultiArrayPotential\[\[", model)), 3)
        self.assertIn("MovieMember(Y,X)", model)
        self.assertIn("WorkedUnder(X,Y)", model)
        for table in scaled_tables().values():
            self.assertEqual(len(table), 8)
            self.assertTrue(all(0 < value <= 1 for value in table))

    def test_large_domain_oracle_avoids_overflow(self):
        for n in (16, 32, 64, 128, 256):
            oracle = analytic_values(n)
            self.assertTrue(math.isfinite(float(oracle["expected_log_z_decimal"])))
            self.assertLess(float(oracle["expected_log_odds_decimal"]), 1.21)
            self.assertGreaterEqual(float(oracle["expected_log_odds_decimal"]), 0)

    def test_validation_checks_residual_not_just_large_log_z(self):
        case = {"n": 16, **analytic_values(16)}
        wrong = {"z": None, "domain_n": -1, "prob_true": .5, "prob_false": .5, "status": "ok"}
        self.assertEqual(validate_measurement(wrong, case)["status"], "answer_mismatch")
        residual = float(case["expected_log_odds_decimal"])
        odds = math.exp(residual)
        correct = {**wrong, "prob_true": odds / (1 + odds), "prob_false": 1 / (1 + odds)}
        self.assertEqual(validate_measurement(correct, case)["status"], "ok")


@unittest.skip("Historical artifact audit: run the original frozen suite against its archive; migrated runner hashes intentionally differ.")
class CompletedGridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parent
        cls.output = cls.root / "results-r3"
        cls.manifest = json.loads((cls.output / "manifest.json").read_text())
        cls.summary = json.loads((cls.output / "summary.json").read_text())
        cls.rows = [json.loads(line) for line in (cls.output / "results.jsonl").read_text().splitlines()]

    def test_full_unique_grid_and_all_statuses(self):
        expected = {(n, engine, rep) for n in (2, 4, 8, 16, 32, 64, 128, 256)
                    for engine in ("lve", "ljt")
                    for rep in range(1 if n <= 8 else 3)}
        self.assertEqual(len(self.rows), 36)
        self.assertEqual({(row["n"], row["engine"], row["rep"]) for row in self.rows}, expected)
        self.assertTrue(all(row["status"] == "ok" and row["returncode"] == 0 for row in self.rows))
        self.assertTrue(self.summary["all_passed"])

    def test_posteriors_residuals_and_native_count_adapter_options(self):
        for row in self.rows:
            with self.subTest(key=row["key"]):
                measured = row["measurement"]
                self.assertIsNone(measured["z"])
                self.assertEqual(measured["domain_n"], -1)
                self.assertEqual(measured["alpha"], 0)
                self.assertGreater(measured["prob_true"], 0)
                self.assertGreater(measured["prob_false"], 0)
                self.assertLessEqual(row["residual_abs_error"], 1e-9)
                self.assertLessEqual(row["posterior_sum_error"], 1e-12)
                self.assertEqual(row["command"][-3], "CountAdapter")
                self.assertEqual(row["command"][-2], row["engine"])
                self.assertIn("-Xmx1g", row["command"])

    def test_frozen_provenance_and_model_integrity(self):
        manifest = self.manifest
        self.assertEqual(sha(manifest["adapter_source_snapshot"]), manifest["adapter_sha256"])
        self.assertEqual(sha(manifest["jar"]), manifest["jar_sha256"])
        self.assertEqual(sha(manifest["source_mln"]), manifest["source_mln_sha256"])
        self.assertEqual(sha(self.root / "run_imdb_scaled.py"), manifest["runner_sha256"])
        self.assertEqual(sha(self.output / "source-snapshot/run_imdb_scaled.py"), manifest["runner_sha256"])
        self.assertEqual(manifest["timeout_s"], 30)
        for case in manifest["cases"]:
            self.assertEqual(sha(case["model"]), case["model_sha256"])
            self.assertEqual(Path(case["model"]).read_text(), blog_text(case["n"]))

    def test_cold_timing_partition(self):
        for row in self.rows:
            measured = row["measurement"]
            self.assertAlmostEqual(measured["parse_s"] + measured["construct_s"]
                                   + measured["inference_s"], measured["total_s"], places=12)
            self.assertLess(measured["total_s"], row["process_wall_s"])


if __name__ == "__main__":
    unittest.main()
