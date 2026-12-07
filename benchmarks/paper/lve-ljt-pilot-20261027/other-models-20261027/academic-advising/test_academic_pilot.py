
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

from run_academic_pilot import area_index, blog_text, brute_z, correction_log, histogram_log_z, rational_summary, reference_z, sha
import run_collapsed_pilot as collapsed


ROOT = Path(__file__).resolve().parent


def serialized_blog_sum(n, probe):
    """Independent evaluator of emitted tables and Boolean indexing at n1/2."""
    pattern = r"parfactor ([^.]*)\. MultiArrayPotential\[\[([^]]+)\]\] \(([^;]+)\);"
    factors = [(scope, list(map(float, values.split(", "))), arguments.split(", "))
               for scope, values, arguments in re.findall(pattern, blog_text(n))]
    assert len(factors) == 7
    terms = []
    for labels in itertools.product(range(8), repeat=n):
        for edges in itertools.product((False, True), repeat=n * n):
            value = 1.0
            for scope, table, arguments in factors:
                assignments = itertools.product(range(n), repeat=2) if "Person Y" in scope else ((x, 0) for x in range(n))
                for x, y in assignments:
                    substitution = {"X": x, "Y": y}
                    index = 0
                    for argument in arguments:
                        if argument == "Probe":
                            truth = probe
                        else:
                            function, argument_list = argument[:-1].split("(")
                            grounded = [substitution[name] for name in argument_list.split(",")]
                            label = labels[grounded[0]]
                            if function == "Advises":
                                truth = edges[grounded[0] * n + grounded[1]]
                            elif function == "Faculty":
                                truth = label < 4
                            elif function == "AreaHigh":
                                truth = label % 4 < 2
                            elif function == "AreaLow":
                                truth = label % 2 == 0
                            else:
                                raise AssertionError(function)
                        index = 2 * index + (0 if truth else 1)
                    value *= table[index]
            terms.append(value)
    return math.fsum(terms)


class OracleTests(unittest.TestCase):
    def test_bijective_roles_and_one_hot_areas(self):
        self.assertEqual({area_index(high, low) for high in (True, False) for low in (True, False)}, {0, 1, 2, 3})
        for n in (1, 2):
            self.assertEqual(brute_z(n, neutral=True), reference_z(n))
            self.assertLess(abs(rational_summary(brute_z(n))["logZ"] - histogram_log_z(n)), 1e-10)
        self.assertEqual(reference_z(1), 8)
        self.assertEqual(reference_z(2), 96)

    def test_binary_atoms_and_hard_constraints_retained(self):
        text = blog_text(2)
        self.assertIn("random Boolean Advises(Person, Person);", text)
        self.assertIn("MultiArrayPotential[[0.0, 1.0]] (Advises(X,X))", text)
        self.assertIn("(Advises(X,Y), Faculty(X))", text)
        self.assertIn("(Advises(X,Y), Faculty(Y))", text)
        self.assertNotIn("!=", text)
        self.assertEqual(text.count("parfactor"), 7)

    def test_large_rational_log_no_float_overflow(self):
        value = Fraction(2 ** 100000, 3 ** 20000)
        self.assertTrue(math.isfinite(rational_summary(value)["logZ"]))

    def test_serialized_tables_match_original_world_weights(self):
        for n in (1, 2):
            self.assertTrue(math.isclose(serialized_blog_sum(n, False), reference_z(n), rel_tol=1e-14))
            recovered = math.log(serialized_blog_sum(n, True)) + correction_log(n)
            self.assertLess(abs(recovered - rational_summary(brute_z(n))["logZ"]), 1e-10)
        self.assertAlmostEqual(histogram_log_z(1), 6.195986553646412, places=12)

    def test_collapsed_edge_elimination_matches_independent_worlds(self):
        for n in (1, 2):
            self.assertTrue(math.isclose(collapsed.collapsed_label_sum(n, False) * 2 ** (n * n), reference_z(n), rel_tol=1e-14))
            recovered = math.log(collapsed.collapsed_label_sum(n, True)) + n * n * math.log(2) + correction_log(n)
            self.assertLess(abs(recovered - rational_summary(brute_z(n))["logZ"]), 1e-10)
        text = collapsed.blog_text(2)
        self.assertNotIn("random Boolean Advises", text)
        self.assertEqual(text.count("parfactor"), 3)


@unittest.skip("Historical artifact audit: run the original frozen suite against its archive; migrated runner hashes intentionally differ.")
class CompletedPilotTests(unittest.TestCase):
    def load(self, directory):
        path = ROOT / directory
        manifest = json.loads((path / "manifest.json").read_text())
        rows = [json.loads(line) for line in (path / "results.jsonl").read_text().splitlines()]
        return path, manifest, rows

    def test_original_complete_coverage_including_failures_and_skips(self):
        path, manifest, rows = self.load("results-r3")
        expected = {(n, engine, rep) for n in (1, 2, 4, 8, 16) for engine in ("lve", "ljt", "bp")
                    for rep in range(1 if n < 4 else 3)}
        self.assertEqual(len(rows), 33)
        self.assertEqual({(r["n"], r["engine"], r["rep"]) for r in rows}, expected)
        self.assertEqual(Counter(r["status"] for r in rows), {"ok": 13, "timeout": 1, "error": 1, "not_attempted": 18})
        self.assertEqual(next(r for r in rows if r["n"] == 2 and r["engine"] == "lve")["status"], "timeout")
        self.assertIn("no lifted inference operators", (path / "logs/academic-n2-ljt-r0.log").read_text())
        self.assertTrue(all(r["status"] == "not_attempted" for r in rows if r["n"] >= 4 and r["engine"] != "bp"))
        for n in (1, 2, 4, 8, 16):
            cohort = [r for r in rows if r["n"] == n and r["engine"] == "bp"]
            self.assertEqual({r["status"] for r in cohort}, {"ok"})
            self.assertEqual(len({r["measurement"]["value_sha256"] for r in cohort}), 1)
            for row in cohort:
                measure = row["measurement"]
                self.assertEqual(measure["value_type"], "fractions.Fraction")
                widths = measure["components"][0]["ordinary_binary_widths"]
                self.assertEqual((widths["p"], widths["d"], widths["q"]), (8, 4, 5))
                self.assertEqual(measure["components"][0]["strategy"], "exact-subset-cost")
                self.assertGreaterEqual(measure["residual_s"], 0)
                self.assertAlmostEqual(sum(measure["exclusive_stages_s"].values()) + measure["residual_s"], measure["solve_s"], places=9)

    def test_collapsed_complete_coverage_and_array_limit_not_fabricated_memory_time(self):
        path, manifest, rows = self.load("collapsed-results-r3")
        expected = {(n, engine, rep) for n in (1, 2, 4, 8, 16) for engine in ("lve", "ljt")
                    for rep in range(1 if n < 4 else 3)}
        self.assertEqual(len(rows), 22)
        self.assertEqual({(r["n"], r["engine"], r["rep"]) for r in rows}, expected)
        self.assertEqual(Counter(r["status"] for r in rows), {"ok": 9, "timeout": 1, "error": 1, "not_attempted": 11})
        self.assertIn("Requested array size exceeds VM limit", (path / "logs/academic-collapsed-n16-lve-r0.log").read_text())
        self.assertTrue(manifest["not_original_relational_encoding"])
        self.assertTrue(manifest["no_bp_reruns"])
        for row in rows:
            if row["status"] != "ok":
                self.assertIsNone(row["measurement"])

    def test_frozen_provenance_finite_posteriors_and_all_returned_answers(self):
        for directory, runner in (("results-r3", "run_academic_pilot.py"), ("collapsed-results-r3", "run_collapsed_pilot.py")):
            path, manifest, rows = self.load(directory)
            self.assertEqual(manifest["repo_status_porcelain"], "")
            self.assertEqual(sha(manifest["source_mln"]), manifest["source_mln_sha256"])
            self.assertEqual(sha(manifest["jar"]), manifest["jar_sha256"])
            self.assertEqual(sha(path / "source-snapshot/CountAdapter.java"), manifest["adapter_sha256"])
            self.assertEqual(sha(path / "source-snapshot" / runner), manifest["runner_sha256"])
            self.assertEqual(sha(ROOT / runner), manifest["runner_sha256"])
            for case in manifest["cases"]:
                self.assertEqual(sha(case["model"]), case["model_sha256"])
            for row in rows:
                if row["status"] != "ok":
                    continue
                self.assertTrue(row["answer_matches"])
                self.assertTrue(math.isfinite(row["recovered_logZ"]))
                self.assertLessEqual(row["logZ_absolute_error"], 1e-7)
                self.assertLess(row["process_wall_s"], 30)
                self.assertLess(row["peak_rss_bytes"], 4 * 1024 ** 3)
                measurement = row["measurement"]
                self.assertTrue(math.isfinite(measurement["total_s"]))
                self.assertGreaterEqual(measurement["total_s"], 0)
                if row["engine"] != "bp":
                    for key in ("prob_true", "prob_false"):
                        self.assertTrue(math.isfinite(measurement[key]))
                        self.assertGreater(measurement[key], 0)
                    self.assertTrue(math.isclose(measurement["posterior_sum"], 1, rel_tol=1e-10, abs_tol=1e-12))
                    self.assertIsNone(measurement["z"])


if __name__ == "__main__":
    unittest.main()
