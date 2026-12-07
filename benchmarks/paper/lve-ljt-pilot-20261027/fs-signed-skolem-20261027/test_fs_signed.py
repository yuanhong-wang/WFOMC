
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
from collections import Counter
import json
import math
from pathlib import Path
import re
import unittest

from run_fs_signed import BASE, FAMILY, WEIGHT, exact_signed_mass, log_c, serialized_mass, signed_text, validate, sha


ROOT = Path(__file__).resolve().parent


class SignedEncodingTests(unittest.TestCase):
    def test_signed_elimination_exactly_matches_original_at_n2_n3(self):
        for n in (2, 3):
            original = BASE.exact_oracle(FAMILY, n)
            self.assertEqual(original, BASE.brute_original(FAMILY, n))
            target, absolute = exact_signed_mass(n, True)
            reference, _ = exact_signed_mass(n, False)
            self.assertEqual(reference, 1)
            self.assertEqual(target * 2 ** (n * n + n) * WEIGHT ** (n * n), original)
            self.assertGreaterEqual(absolute, target)

    def test_actual_serialized_tables_count_and_unit_reference(self):
        for n in (2, 3):
            target, _ = exact_signed_mass(n, True)
            self.assertTrue(math.isclose(serialized_mass(n, True), float(target), rel_tol=1e-12, abs_tol=1e-15))
            self.assertTrue(math.isclose(serialized_mass(n, False), 1, rel_tol=1e-12))

    def test_parametric_two_logvar_input_not_grounded(self):
        text = signed_text(3)
        self.assertIn("[[1.0,-1.0,0.5,0.5]] (Probe,A(X))", text)
        self.assertIn("(Probe,F(X,Y),A(X))", text)
        self.assertNotIn("#(", text)
        self.assertNotIn("p0", text)
        self.assertNotIn("p1", text)
        self.assertNotIn("<", "\n".join(line for line in text.splitlines() if line.startswith("parfactor")))
        self.assertEqual(text.count("parfactor"), 7)
        for line in text.splitlines():
            if line.startswith("parfactor"):
                self.assertLessEqual(line.split(".")[0].count("Person"), 2)

    def test_correction_and_stable_logodds(self):
        n = 2
        value = BASE.exact_oracle(FAMILY, n)
        c = Fraction(2 ** (n * n + n)) * WEIGHT ** (n * n)
        ratio = float(value / c)
        pt = ratio / (1 + ratio)
        pf = 1 / (1 + ratio)
        measurement = {"status": "ok", "total_s": .1, "prob_true": pt, "prob_false": pf,
                       "domain_n": -1, "z": None}
        row = {"engine": "lve", "n": n, "measurement": measurement}
        result = validate(row, BASE.rational_summary(value))
        self.assertEqual(result["status"], "ok")
        self.assertLess(result["log_odds_absolute_error"], 1e-12)
        self.assertAlmostEqual(float(log_c(n)), math.log(float(c)), places=12)

    def test_nonpositive_signed_aggregate_is_not_accepted(self):
        oracle = BASE.rational_summary(BASE.exact_oracle(FAMILY, 2))
        for pt, pf in ((0, 1), (-.1, 1.1), (float("nan"), 1), (.5, 0)):
            row = {"engine": "lve", "n": 2, "measurement": {"total_s": .1, "prob_true": pt, "prob_false": pf}}
            self.assertEqual(validate(row, oracle)["status"], "invalid_posterior")


@unittest.skip("Historical artifact audit: run the original frozen suite against its archive; migrated runner hashes intentionally differ.")
class CompletedScoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.output = ROOT / "small-scout-n2-n3"
        cls.manifest = json.loads((cls.output / "manifest.json").read_text())
        cls.rows = [json.loads(line) for line in (cls.output / "results.jsonl").read_text().splitlines()]

    def test_complete_coverage_and_failure_gate_without_fallback(self):
        expected = {(n, engine, 0) for n in (2, 3) for engine in ("lve", "ljt", "bp")}
        self.assertEqual(len(self.rows), 6)
        self.assertEqual({(r["n"], r["engine"], r["rep"]) for r in self.rows}, expected)
        self.assertEqual(Counter(r["status"] for r in self.rows), {"ok": 2, "timeout": 1, "error": 1, "not_attempted": 2})
        for row in self.rows:
            if row["engine"] != "bp" and row["n"] == 3:
                self.assertEqual(row["status"], "not_attempted")
                self.assertTrue(row["reason"])
                self.assertIsNone(row["measurement"])
                self.assertNotIn("process_wall_s", row)
        ljt = next(row for row in self.rows if row["n"] == 2 and row["engine"] == "ljt")
        self.assertIn("no lifted inference operators can be applied", Path(ljt["stderr_log"]).read_text())
        lve = next(row for row in self.rows if row["n"] == 2 and row["engine"] == "lve")
        self.assertGreaterEqual(lve["process_wall_s"], 30)
        self.assertLess(lve["process_wall_s"], 35)
        self.assertIsNone(lve["measurement"])

    def test_original_paper_bp_exact_hashes_and_no_false_successful_native_time(self):
        summary = json.loads((self.output / "summary.json").read_text())
        for row in self.rows:
            if row["status"] != "not_attempted":
                self.assertLess(row["peak_rss_bytes"], 4 * 1024 ** 3)
            if row["engine"] != "bp":
                continue
            self.assertEqual(row["status"], "ok")
            self.assertTrue(row["exact_hash_matches"])
            oracle = BASE.rational_summary(BASE.exact_oracle(FAMILY, row["n"]))
            self.assertEqual(row["measurement"]["value_sha256"], oracle["value_sha256"])
            self.assertEqual(row["measurement"]["precision"], "exact FMPQ/Fraction")
            self.assertTrue(math.isfinite(row["measurement"]["total_s"]))
        for cohort in summary["cohorts"]:
            self.assertEqual(cohort["timing_kind"], "single_trial")
            if cohort["engine"] != "bp":
                self.assertFalse(cohort["complete_successful_cohort"])
                self.assertIsNone(cohort["total_s"])
                self.assertIsNone(cohort["process_wall_s"])

    def test_frozen_source_model_and_quiet_original_adapter(self):
        manifest = self.manifest
        self.assertEqual(manifest["repo_status_porcelain"], "")
        self.assertFalse(manifest["native_engine_options"]["verbose"])
        self.assertEqual(manifest["native_engine_options"]["alpha"], 0)
        self.assertIn("separate diagnostic", manifest["lifting_confirmation"])
        for file, field in (("run_fs_signed.py", "runner_sha256"), ("run_existential.py", "helper_sha256"),
                            ("CountAdapter.java", "adapter_sha256"), ("friends-smokes.wfomcs", "source_mln_sha256")):
            self.assertEqual(sha(self.output / "source-snapshot" / file), manifest[field])
        self.assertEqual(sha(ROOT / "run_fs_signed.py"), manifest["runner_sha256"])
        self.assertEqual(sha(manifest["jar"]), manifest["jar_sha256"])
        adapter = (self.output / "source-snapshot/CountAdapter.java").read_text()
        self.assertIn("Util.setVerbose(false)", adapter)
        for case in manifest["cases"]:
            self.assertEqual(sha(case["model"]), case["model_sha256"])
            self.assertEqual(Path(case["model"]).read_text(), signed_text(case["n"]))
        for row in self.rows:
            if row["engine"] != "bp" and row["status"] != "not_attempted":
                self.assertIn("-Xmx1g", row["command"])
                self.assertEqual(row["command"][-3], "CountAdapter")


if __name__ == "__main__":
    unittest.main()
