"""Model/oracle and completed-pilot integrity checks; no solver calls."""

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
import json
import math
from pathlib import Path
import re
import unittest

from run_imdb_pilot import WEIGHTS, analytic_z, blog_text, brute_z, sha


ROOT = Path(__file__).resolve().parent


class EncodingTests(unittest.TestCase):
    def test_analytic_oracle_agrees_with_full_ground_worlds(self):
        for n in (1, 2):
            with self.subTest(n=n):
                self.assertLess(abs(brute_z(n) / analytic_z(n) - 1), Decimal("1e-90"))

    def test_original_source_n2_sanity_value(self):
        self.assertTrue(math.isclose(float(analytic_z(2)), 5328589.760464873, rel_tol=1e-14))

    def test_ordered_boolean_potential_tables(self):
        a, b, c = WEIGHTS
        arrays = re.findall(r"MultiArrayPotential\[\[([^]]+)\]\]", blog_text(2))
        self.assertEqual(len(arrays), 3)
        rows = [[value.strip() for value in array.split(",")] for array in arrays]
        self.assertEqual(rows[0], [a, a, a, "1"] + ["1"] * 4)
        self.assertEqual(rows[1], [b, b, "1", b] + ["1"] * 4)
        self.assertEqual(rows[2], ["1", c, c, c] + ["1"] * 4)

    def test_loops_are_not_excluded(self):
        model = blog_text(4)
        self.assertNotIn("!=", model)
        self.assertIn("MovieMember(Y,X)", model)
        self.assertIn("WorkedUnder(X,Y)", model)
        self.assertEqual(model.count("parfactor Person X, Person Y."), 2)


@unittest.skip("Historical artifact audit: run the original frozen suite against its archive; migrated runner hashes intentionally differ.")
class CompletedPilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.output = ROOT / "results-r3"
        cls.manifest = json.loads((cls.output / "manifest.json").read_text())
        cls.rows = [json.loads(line) for line in (cls.output / "results.jsonl").read_text().splitlines()]

    def test_complete_fresh_process_grid(self):
        expected = {(n, engine, rep) for n in (2, 4, 8)
                    for engine in ("lve", "ljt", "bp") for rep in range(3)}
        self.assertEqual(len(self.rows), 27)
        self.assertEqual({(row["n"], row["engine"], row["rep"]) for row in self.rows}, expected)
        self.assertTrue(all(row["returncode"] == 0 and row["status"] == "ok" for row in self.rows))

    def test_all_relative_errors_and_native_posterior_bins(self):
        for row in self.rows:
            with self.subTest(key=row["key"]):
                measurement = row["measurement"]
                self.assertEqual(measurement["status"], "ok")
                self.assertLessEqual(row["relative_error"], 1e-9)
                self.assertTrue(math.isfinite(row["recovered_z"]))
                if row["engine"] != "bp":
                    self.assertIsNone(measurement["z"])
                    self.assertGreater(measurement["prob_false"], 0)
                    self.assertGreaterEqual(measurement["prob_true"], 0)
                    self.assertTrue(math.isclose(measurement["posterior_sum"], 1, rel_tol=1e-12))
                    self.assertEqual(row["command"][-3], "CountAdapter")
                    self.assertEqual(row["command"][-2], row["engine"])

    def test_models_adapter_runner_and_mln_provenance(self):
        for case in self.manifest["cases"]:
            self.assertEqual(sha(case["model"]), case["model_sha256"])
            n = case["n"]
            self.assertEqual(int(case["reference_z0_exact"]), 2 ** (2 * n + 2 * n * n))
        self.assertEqual(sha(self.manifest["adapter_source_snapshot"]), self.manifest["adapter_sha256"])
        self.assertEqual(sha(ROOT / "run_imdb_pilot.py"), self.manifest["runner_sha256"])
        self.assertEqual(sha(self.manifest["source_mln"]), self.manifest["source_mln_sha256"])


if __name__ == "__main__":
    unittest.main()
