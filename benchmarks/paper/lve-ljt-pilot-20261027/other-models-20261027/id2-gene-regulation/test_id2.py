"""Independent model/oracle tests; no solver execution."""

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


from fractions import Fraction
import itertools
import json
import math
from pathlib import Path
import unittest

from run_id2 import EXACT_WEIGHT, WEIGHT, blog_text, brute_original, exact_oracle, oracle_case, table_values, sha


class ID2Tests(unittest.TestCase):
    def test_n1_closed_form(self):
        e = EXACT_WEIGHT
        self.assertEqual(exact_oracle(1), 16 * e * e + (3 * e + 1) ** 2)
        self.assertTrue(math.isclose(float(exact_oracle(1)), 202.03609344402054, rel_tol=1e-15))

    def test_original_worlds_equal_conditioned_oracle(self):
        for n in (1, 2):
            self.assertEqual(brute_original(n), exact_oracle(n))

    def test_truth_tables(self):
        for kind, bits_count in (("rule1", 5), ("rule2", 4)):
            rows = table_values(kind)
            for bits, value in zip(itertools.product((True, False), repeat=bits_count), rows):
                probe, *args = bits
                antecedent, r = all(args[:-1]), args[-1]
                expected = 1 / WEIGHT if probe and antecedent and not r else 1
                self.assertEqual(value, expected)

    def test_bijective_reduction_and_diagonals(self):
        model = blog_text(2)
        self.assertNotIn("random Boolean SiID2Other", model)
        self.assertNotIn("!=", model)
        self.assertEqual(model.count("MultiArrayPotential[[0.5,0.5]]"), 5)
        self.assertIn("SiID2Level3(Y), SiID2Level3(X), Regulates(X,Y)", model)
        self.assertIn("CellProliferation(Y), NegativeRegulationCellProliferation(X), Regulates(X,Y)", model)

    def test_false_reference_and_true_bound(self):
        # False factors are 1. Common uniform priors normalize all 4n+n^2 bits.
        for n in (1, 2, 4):
            self.assertEqual(Fraction(1, 2) ** (4 * n + n * n) * 2 ** (4 * n + n * n), 1)
            case = oracle_case(n)
            log_t = float(case["expected_log_odds_decimal"])
            self.assertLessEqual(log_t, 0)
            self.assertGreaterEqual(log_t, -n * math.log(4) - 1e-12)


@unittest.skip("Historical artifact audit: run the original frozen suite against its archive; migrated runner hashes intentionally differ.")
class CompletedPilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parent
        cls.manifest = json.loads((cls.root / "results-r3/manifest.json").read_text())
        cls.rows = [json.loads(line) for line in (cls.root / "results-r3/results.jsonl").read_text().splitlines()]
        cls.heap_manifest = json.loads((cls.root / "heap-sensitivity-3g/manifest.json").read_text())
        cls.heap_rows = [json.loads(line) for line in (cls.root / "heap-sensitivity-3g/results.jsonl").read_text().splitlines()]

    def test_complete_explicit_coverage(self):
        expected = {(n, engine, rep) for n in (1, 2, 4, 8, 16)
                    for engine in ("lve", "ljt", "bp") for rep in range(1 if n <= 2 else 3)}
        self.assertEqual(len(self.rows), 33)
        self.assertEqual({(row["n"], row["engine"], row["rep"]) for row in self.rows}, expected)
        self.assertEqual(sum(row["status"] == "ok" for row in self.rows), 15)
        self.assertEqual(sum(row["status"] == "not_attempted" for row in self.rows), 15)

    def test_each_backend_stops_after_first_failure(self):
        for engine in ("lve", "ljt", "bp"):
            stopped = False
            for row in (row for row in self.rows if row["engine"] == engine):
                if stopped:
                    self.assertEqual(row["status"], "not_attempted")
                elif row["status"] != "ok":
                    stopped = True

    def test_all_successful_answers_revalidate(self):
        from run_id2 import validate
        for row in self.rows + self.heap_rows:
            if row["status"] == "ok":
                with self.subTest(key=row["key"]):
                    self.assertEqual(validate(row["measurement"], row, row["engine"])["status"], "ok")
                    if row["engine"] == "bp":
                        self.assertEqual(row["measurement"]["value_sha256"], row["oracle_exact_hash"])

    def test_frozen_sources_and_models(self):
        manifest = self.manifest
        self.assertEqual(sha(manifest["jar"]), manifest["jar_sha256"])
        self.assertEqual(sha(manifest["adapter_source_snapshot"]), manifest["adapter_sha256"])
        self.assertEqual(sha(self.root / "run_id2.py"), manifest["runner_sha256"])
        self.assertEqual(sha(self.root / "results-r3/source-snapshot/run_id2.py"), manifest["runner_sha256"])
        self.assertEqual(sha(manifest["original_source_mln"]), manifest["source_mln_sha256"])
        for case in manifest["cases"]:
            self.assertEqual(sha(case["model"]), case["model_sha256"])
            self.assertEqual(Path(case["model"]).read_text(), blog_text(case["n"]))
        self.assertEqual(sha(self.root / "run_heap_sensitivity.py"), self.heap_manifest["runner_sha256"])
        self.assertEqual(sha(self.root / "heap-sensitivity-3g/source-snapshot/run_heap_sensitivity.py"), self.heap_manifest["runner_sha256"])
        self.assertEqual(sha(self.root / "heap-sensitivity-3g/source-snapshot/CountAdapter.java"), manifest["adapter_sha256"])
        self.assertEqual(self.heap_manifest["adapter_sha256"], manifest["adapter_sha256"])
        self.assertEqual(self.heap_manifest["jar_sha256"], manifest["jar_sha256"])
        self.assertEqual(self.heap_manifest["base_runner_sha256"], manifest["runner_sha256"])
        for relative, expected_sha in manifest["source_sha256"].items():
            self.assertEqual(sha(Path(manifest["repo"]) / relative), expected_sha)

    def test_heap_control_uses_identical_inputs_and_retains_vm_limit(self):
        self.assertEqual(len(self.heap_rows), 4)
        original_cases = {case["n"]: case for case in self.manifest["cases"]}
        for row in self.heap_rows:
            self.assertIn("-Xmx3g", row["command"])
            self.assertEqual(row["model_sha256"], original_cases[row["n"]]["model_sha256"])
            self.assertEqual(sha(row["model"]), row["model_sha256"])
        self.assertTrue(all(row["status"] == "ok" for row in self.heap_rows[:3]))
        self.assertIn("Requested array size exceeds VM limit", Path(self.heap_rows[-1]["log"]).read_text())

    def test_bp_n16_is_explicitly_censored(self):
        cohort = [row for row in self.rows if row["n"] == 16 and row["engine"] == "bp"]
        self.assertEqual([row["status"] for row in cohort], ["ok", "timeout", "not_attempted"])


if __name__ == "__main__":
    unittest.main()
