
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

import math
from collections import Counter
import json
from pathlib import Path
import re
import unittest

from run_counted import BASE, FAMILIES, blog_text, count_factor, serialized_mass, sha


ROOT = Path(__file__).resolve().parent


class RepresentationTests(unittest.TestCase):
    def test_histogram_order_and_false_neutral_bins(self):
        text = count_factor(2, 1, "#(Node Y)[E0(X,Y)]")
        self.assertIn("[[0.0,1.0,0.0,1.0,1.0,1.0]]", text)
        for n in (2, 4, 6):
            for degree in (1, 2, 3, 4):
                values = list(map(float, re.search(r"\[\[(.*?)\]\]", count_factor(n, degree, "TERM")).group(1).split(",")))
                self.assertEqual(values[:n + 1], [float(i == degree) for i in range(n, -1, -1)])
                self.assertEqual(values[n + 1:], [1.] * (n + 1))

    def test_no_named_constant_degree_rows(self):
        for family in FAMILIES:
            text, _ = blog_text(family, 2)
            self.assertIn("#(Node Y)[E0(X,Y)]", text)
            self.assertNotIn("p0", text)
            self.assertNotIn("p1", text)
            if BASE.config(family)["incoming"]:
                self.assertIn("#(Node X)[E0(X,Y)]", text)

    def test_all_serialized_histogram_semantics_against_original_n2_counts(self):
        for family in FAMILIES:
            with self.subTest(family=family):
                false = serialized_mass(family, 2, False)
                true = serialized_mass(family, 2, True)
                _, correction = blog_text(family, 2)
                self.assertTrue(math.isclose(false, 1, rel_tol=1e-12, abs_tol=1e-12))
                self.assertTrue(math.isclose(true * math.exp(correction), BASE.oracle(family, 2), rel_tol=1e-12, abs_tol=1e-12))


@unittest.skip("Historical artifact audit: run the original frozen suite against its archive; migrated runner hashes intentionally differ.")
class CompletedDataTests(unittest.TestCase):
    def check_batch(self, name, families, domains):
        output = ROOT / name
        manifest = json.loads((output / "manifest.json").read_text())
        rows = [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]
        expected = {(family, n, engine) for family in families for n in domains for engine in ("lve", "ljt")}
        self.assertEqual(len(rows), len(expected))
        self.assertEqual({(r["family"], r["n"], r["engine"]) for r in rows}, expected)
        self.assertEqual(manifest["families"], list(families))
        self.assertTrue(manifest["no_bp_reruns"])
        self.assertEqual(manifest["repo_status_porcelain"], "")
        for file, field in (("run_counted.py", "runner_sha256"), ("run_cardinality.py", "helper_sha256"), ("CountAdapter.java", "adapter_sha256")):
            self.assertEqual(sha(output / "source-snapshot" / file), manifest[field])
        self.assertEqual(sha(ROOT / "run_counted.py"), manifest["runner_sha256"])
        self.assertEqual(sha(manifest["jar"]), manifest["jar_sha256"])
        if manifest["bp_comparator_records_sha256"]:
            self.assertEqual(sha(manifest["bp_comparator_existing_records"]), manifest["bp_comparator_records_sha256"])
        for case in manifest["cases"]:
            self.assertEqual(sha(case["model"]), case["model_sha256"])
            self.assertEqual(int(case["oracle_exact"]), BASE.oracle(case["family"], case["n"]))
            self.assertNotIn("p0", Path(case["model"]).read_text())
        for family in families:
            for engine in ("lve", "ljt"):
                stopped = False
                for row in (r for r in rows if r["family"] == family and r["engine"] == engine):
                    if stopped:
                        self.assertEqual(row["status"], "not_attempted")
                        self.assertTrue(row["reason"])
                        self.assertIsNone(row["measurement"])
                        self.assertNotIn("process_wall_s", row)
                    elif row["status"] != "ok":
                        self.assertNotEqual(row["status"], "not_attempted")
                        stopped = True
                    if row["status"] == "not_attempted":
                        continue
                    self.assertIn("-Xmx1g", row["command"])
                    self.assertLess(row["peak_rss_bytes"], 4 * 1024 ** 3)
                    if row["status"] == "timeout":
                        self.assertGreaterEqual(row["process_wall_s"], 30)
                        self.assertLess(row["process_wall_s"], 35)
                    if row["status"] != "ok":
                        continue
                    self.assertTrue(row["answer_matches"])
                    measure = row["measurement"]
                    self.assertTrue(math.isfinite(measure["total_s"]))
                    self.assertGreaterEqual(measure["total_s"], 0)
                    pt, pf = measure["prob_true"], measure["prob_false"]
                    self.assertTrue(math.isfinite(pt) and math.isfinite(pf))
                    self.assertGreater(pf, 0)
                    self.assertTrue(math.isclose(pt + pf, 1, abs_tol=1e-12))
                    if int(row["oracle_exact"]) == 0:
                        self.assertEqual(pt, 0)
                    else:
                        self.assertGreater(pt, 0)
                        recovered = math.log(pt) - math.log(pf) + row["correction_log"]
                        self.assertLess(abs(recovered - math.log(int(row["oracle_exact"]))), 1e-8)
        return rows

    def test_smoke_preserved_counted_lve_success_ljt_construction_failure(self):
        rows = self.check_batch("smoke-counted-n2", ("endofunctions", "permutations"), (2,))
        self.assertEqual(Counter(row["status"] for row in rows), {"ok": 2, "error": 2})
        for row in rows:
            if row["engine"] == "ljt":
                self.assertIn("CountingTerm cannot be cast", Path(row["log"]).read_text())

    def test_main_complete_coverage_and_validated_successes(self):
        rows = self.check_batch("results-scout", FAMILIES, (2, 4, 6))
        summary = json.loads((ROOT / "results-scout/summary.json").read_text())
        self.assertEqual(summary["slots"], 84)
        self.assertEqual(summary["statuses"], dict(Counter(row["status"] for row in rows)))
        self.assertTrue(summary["single_trial_not_medians"])


if __name__ == "__main__":
    unittest.main()
