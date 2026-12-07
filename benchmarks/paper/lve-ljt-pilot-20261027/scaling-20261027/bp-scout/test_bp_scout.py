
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
import json
import math
from pathlib import Path
import unittest

from run_bp_scout import expected_log_z, rational_summary, sha


class AnswerTests(unittest.TestCase):
    def test_log_does_not_convert_huge_fraction_to_double(self):
        value = Fraction(2 ** 100000, 3 ** 50000)
        summary = rational_summary(value)
        self.assertAlmostEqual(summary["logZ"], 100000 * math.log(2) - 50000 * math.log(3), places=9)
        self.assertEqual(len(summary["value_sha256"]), 64)

    def test_closed_form_at_small_domains_exact_binary_weights(self):
        a, b, c = (Fraction(math.exp(theta)) for theta in (1.5, .1, 1.3))
        for n in (1, 2, 4, 16):
            expected = ((1 + a) * (4 * b * c) ** n + 2 * a * ((1 + b) * (1 + c)) ** n) ** n
            self.assertAlmostEqual(rational_summary(expected)["logZ"], float(expected_log_z(n)), places=9)

    def test_hash_is_canonical(self):
        self.assertEqual(rational_summary(Fraction(2, 4))["value_sha256"], rational_summary(Fraction(1, 2))["value_sha256"])


@unittest.skip("Historical artifact audit: run the original frozen suite against its archive; migrated runner hashes intentionally differ.")
class CompletedScoutTests(unittest.TestCase):
    def test_complete_validated_bounded_scout(self):
        root = Path(__file__).resolve().parent / "results-scout-v2"
        rows = [json.loads(line) for line in (root / "results.jsonl").read_text().splitlines()]
        self.assertEqual([row["n"] for row in rows], [16, 32, 64])
        for row in rows:
            self.assertEqual(row["status"], "ok")
            self.assertEqual(row["returncode"], 0)
            self.assertLess(row["process_wall_s"], 30)
            self.assertLess(row["peak_rss_bytes"], 4 * 1024 ** 3)
            measurement = row["measurement"]
            self.assertTrue(measurement["answer_matches"])
            self.assertLessEqual(measurement["logZ_absolute_error"], measurement["logZ_absolute_tolerance"])
            self.assertEqual(measurement["repo_status_porcelain"], "")
            self.assertEqual(measurement["components"][0]["ordinary_binary_widths"]["q"], 2)
            self.assertAlmostEqual(sum(measurement["exclusive_stages_s"].values()) + measurement["residual_s"], measurement["solve_s"], places=9)


@unittest.skip("Historical artifact audit: run the original frozen suite against its archive; migrated runner hashes intentionally differ.")
class RepeatedScoutTests(unittest.TestCase):
    def test_three_fresh_repetitions_and_identical_exact_answers(self):
        root = Path(__file__).resolve().parent / "results-r3"
        manifest = json.loads((root / "manifest.json").read_text())
        rows = [json.loads(line) for line in (root / "results.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 9)
        self.assertEqual({(row["n"], row["rep"]) for row in rows}, {(n, r) for n in (16, 32, 64) for r in range(3)})
        self.assertTrue(manifest["sequential_calls"])
        self.assertTrue(manifest["fresh_process_per_call"])
        self.assertEqual(manifest["worker_sha256"], sha(root / "source-snapshot/run_bp_scout.py"))
        self.assertEqual(manifest["runner_sha256"], sha(root / "source-snapshot/run_bp_repetitions.py"))
        graphs = set()
        for n in (16, 32, 64):
            cohort = [row for row in rows if row["n"] == n]
            self.assertEqual({row["status"] for row in cohort}, {"ok"})
            self.assertEqual(len({row["measurement"]["value_sha256"] for row in cohort}), 1)
            for row in cohort:
                measurement = row["measurement"]
                self.assertTrue(measurement["answer_matches"])
                self.assertEqual(measurement["repo_status_porcelain"], "")
                self.assertEqual(measurement["worker_sha256"], manifest["worker_sha256"])
                component = measurement["components"][0]
                widths = component["ordinary_binary_widths"]
                self.assertEqual((widths["p"], widths["d"], widths["q"]), (16, 1, 2))
                graphs.add((component["scalar_graph_sha256"], component["tree_sha256"]))
        self.assertEqual(len(graphs), 1)

    def test_n128_timeout_retains_status_without_inventing_an_answer(self):
        root = Path(__file__).resolve().parent / "n128-scout"
        rows = [json.loads(line) for line in (root / "results.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row["n"], row["rep"], row["status"]), (128, 0, "timeout"))
        self.assertEqual(row["returncode"], -9)
        self.assertIsNone(row["measurement"])
        self.assertGreaterEqual(row["process_wall_s"], 30)
        self.assertLess(row["process_wall_s"], 31)
        self.assertLess(row["peak_rss_bytes"], 4 * 1024 ** 3)
        summary = json.loads((root / "summary.json").read_text())["summaries"][0]
        self.assertEqual(summary["successful_repetitions"], 0)
        self.assertIsNone(summary["median_solve_s"])


if __name__ == "__main__":
    unittest.main()
