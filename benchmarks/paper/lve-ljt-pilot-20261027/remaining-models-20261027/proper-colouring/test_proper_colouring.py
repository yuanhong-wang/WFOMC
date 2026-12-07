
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
from collections import Counter
import itertools
import json
import math
from pathlib import Path
import re
import unittest

from run_proper_colouring import blog_text, exact_oracle, exact_summary, ground_oracle, label_index, sha, validate_record


ROOT = Path(__file__).resolve().parent


def serialized_native_sum(c, n, probe):
    """Evaluate emitted tables independently on all bit worlds for n1/2."""
    bits = (c - 1).bit_length()
    arrays = re.findall(r"MultiArrayPotential\[\[([^]]+)\]\]", blog_text(c, n))
    unary, pair = ([float(value) for value in text.split(", ")] for text in arrays)
    terms = []
    for assignments in itertools.product(range(2 ** bits), repeat=n):
        value = math.prod(unary[i] for i in assignments)
        for i in assignments:
            for j in assignments:
                index = ((0 if probe else 1) * 2 ** bits + i) * 2 ** bits + j
                value *= pair[index]
        terms.append(value)
    return math.fsum(terms)


class OracleTests(unittest.TestCase):
    def test_histogram_equals_independent_original_ground_worlds(self):
        for c in (2, 3, 4, 5):
            for n in (1, 2, 3):
                self.assertEqual(exact_oracle(c, n), ground_oracle(c, n))
            self.assertEqual(exact_oracle(c, 1), c)
            self.assertEqual(exact_oracle(c, 2), 2 * c * c - c)

    def test_guarded_bit_labels_are_bijective(self):
        for c in (2, 3, 4, 5):
            bits = (c - 1).bit_length()
            labels = [label_index(values) for values in itertools.product((True, False), repeat=bits)]
            self.assertEqual(labels, list(range(2 ** bits)))
            self.assertEqual(len([value for value in labels if value < c]), c)

    def test_serialized_table_reference_and_original_count(self):
        for c in (2, 3, 4, 5):
            for n in (1, 2):
                false = serialized_native_sum(c, n, False)
                true = serialized_native_sum(c, n, True)
                self.assertTrue(math.isclose(false * 2 ** (n * n), c ** n, rel_tol=1e-14))
                self.assertTrue(math.isclose(true * 2 ** (n * n), exact_oracle(c, n), rel_tol=1e-14))

    def test_exact_hash_and_huge_integer_log(self):
        value = Fraction(exact_oracle(5, 32))
        self.assertTrue(math.isfinite(exact_summary(value)["logZ"]))
        self.assertEqual(len(exact_summary(value)["value_sha256"]), 64)

    def test_native_validation_rejects_bad_bins_and_normalization(self):
        case = {"c": 2, "n": 2, "expected_logZ": math.log(6)}
        for true, false, total in ((float("nan"), .4, 1), (.6, 0, 1), (.6, .4, .8)):
            row = {"status": "ok", "engine": "lve", "measurement": {
                "total_s": .1, "prob_true": true, "prob_false": false,
                "posterior_sum": total, "z": None}}
            validate_record(row, case)
            self.assertEqual(row["status"], "invalid_answer")


@unittest.skip("Historical artifact audit: run the original frozen suite against its archive; migrated runner hashes intentionally differ.")
class CompletedPilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.output = ROOT / "results-r3"
        cls.manifest = json.loads((cls.output / "manifest.json").read_text())
        cls.rows = [json.loads(line) for line in (cls.output / "results.jsonl").read_text().splitlines()]

    def test_complete_terminal_coverage_and_first_failure_stop(self):
        expected = {(c, n, engine, rep) for c in (2, 3, 4, 5) for n in (1, 2, 4, 8, 16, 32)
                    for engine in ("lve", "ljt", "bp") for rep in range(1 if n < 4 else 3)}
        self.assertEqual(len(self.rows), 168)
        self.assertEqual({(r["c"], r["n"], r["engine"], r["rep"]) for r in self.rows}, expected)
        self.assertEqual(Counter(r["status"] for r in self.rows), {"ok": 78, "answer_mismatch": 1, "error": 7, "not_attempted": 82})
        for c in (2, 3, 4, 5):
            for engine in ("lve", "ljt", "bp"):
                stopped = False
                for row in (r for r in self.rows if r["c"] == c and r["engine"] == engine):
                    if stopped:
                        self.assertEqual(row["status"], "not_attempted")
                        self.assertTrue(row["reason"])
                    elif row["status"] != "ok":
                        self.assertNotEqual(row["status"], "not_attempted")
                        stopped = True
                    if row["status"] == "ok" and row["n"] > 2:
                        self.assertTrue(all(any(s["c"] == c and s["engine"] == engine and s["n"] == n and s["status"] == "ok" for s in self.rows) for n in (1, 2)))

    def test_original_bp_exact_answers_timing_and_widths(self):
        graphs = {c: set() for c in (2, 3, 4, 5)}
        rows = [r for r in self.rows if r["engine"] == "bp"]
        self.assertEqual(len(rows), 56)
        self.assertTrue(all(r["status"] == "ok" for r in rows))
        for row in rows:
            measure = row["measurement"]
            self.assertEqual(measure["value_sha256"], exact_summary(Fraction(exact_oracle(row["c"], row["n"])))["value_sha256"])
            self.assertEqual(measure["correction_divisor"], 1)
            self.assertEqual(measure["value_type"], "fractions.Fraction")
            component = measure["components"][0]
            widths = component["ordinary_binary_widths"]
            self.assertEqual((widths["p"], widths["d"], widths["q"]), (row["c"], 1, 2))
            self.assertEqual(component["strategy"], "components-symmetric")
            graphs[row["c"]].add((component["scalar_graph_sha256"], component["tree_sha256"]))
            self.assertGreaterEqual(measure["residual_s"], 0)
            self.assertAlmostEqual(sum(measure["exclusive_stages_s"].values()) + measure["residual_s"], measure["solve_s"], places=9)
            self.assertAlmostEqual(measure["input_construction_s"] + measure["solve_s"], measure["total_s"], places=9)
        self.assertTrue(all(len(values) == 1 for values in graphs.values()))

    def test_native_bins_answers_limits_and_shared_lock(self):
        for row in self.rows:
            if row["status"] == "not_attempted":
                self.assertIsNone(row["measurement"])
                self.assertNotIn("process_wall_s", row)
                continue
            self.assertLess(row["process_wall_s"], 30)
            self.assertLess(row["peak_rss_bytes"], 4 * 1024 ** 3)
            if row["engine"] != "bp":
                self.assertIn("-Xmx3g", row["command"])
                self.assertGreaterEqual(row["native_lock_wait_s"], 0)
            if row["status"] != "ok":
                continue
            self.assertTrue(row["answer_matches"])
            self.assertTrue(math.isfinite(row["recovered_logZ"]))
            self.assertLessEqual(row["logZ_absolute_error"], 1e-8)
            if row["engine"] != "bp":
                measure = row["measurement"]
                for key in ("prob_true", "prob_false"):
                    self.assertTrue(math.isfinite(measure[key]))
                    self.assertGreater(measure[key], 0)
                self.assertTrue(math.isclose(measure["posterior_sum"], 1, rel_tol=1e-10, abs_tol=1e-12))

    def test_mismatch_and_array_limits_are_preserved(self):
        mismatch = next(r for r in self.rows if r["status"] == "answer_mismatch")
        self.assertEqual((mismatch["c"], mismatch["n"], mismatch["engine"]), (2, 2, "ljt"))
        self.assertFalse(mismatch["answer_matches"])
        self.assertAlmostEqual(math.exp(mismatch["recovered_logZ"]), 6.5)
        self.assertEqual(exact_oracle(2, 2), 6)
        for c in (2, 5):
            row = next(r for r in self.rows if r["c"] == c and r["n"] == 16 and r["engine"] == "lve" and r["rep"] == 0)
            self.assertEqual(row["status"], "error")
            self.assertIn("Requested array size exceeds VM limit", Path(row["log"]).read_text())

    def test_frozen_source_model_and_runtime_provenance(self):
        manifest = self.manifest
        self.assertEqual(manifest["repo_status_porcelain"], "")
        self.assertEqual(sha(ROOT / "run_proper_colouring.py"), manifest["runner_sha256"])
        for name, key in (("run_proper_colouring.py", "runner_sha256"), ("cases.py", "generator_sha256"),
                          ("CountAdapter.java", "adapter_sha256"), ("run_odsq_diagnostics.py", "diagnostics_sha256")):
            self.assertEqual(sha(self.output / "source-snapshot" / name), manifest[key])
        self.assertEqual(sha(manifest["jar"]), manifest["jar_sha256"])
        for case in manifest["cases"]:
            self.assertEqual(sha(case["model"]), case["model_sha256"])
            self.assertEqual(case["expected_exact"], str(exact_oracle(case["c"], case["n"])))


if __name__ == "__main__":
    unittest.main()
