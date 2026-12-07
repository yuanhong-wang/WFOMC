"""Input, independent oracle, raw coverage, and frozen-provenance tests."""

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


import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import unittest

from input_spec import EDGES, validate_supplement
from run_asymmetric import ROOT, load_helper


@unittest.skip("Historical artifact audit: run the original frozen suite against its archive; migrated runner hashes intentionally differ.")
class AsymmetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.output = ROOT / "results-r3"
        cls.manifest = json.loads((cls.output / "manifest.json").read_text())
        cls.helper = load_helper(cls.output / "source-snapshot/run_pilot.py")
        cls.rows = [json.loads(line) for line in (cls.output / "results.jsonl").read_text().splitlines()]

    def test_edges_equal_actual_supplement(self):
        validate_supplement(Path(self.manifest["source_supplement"]))
        self.assertEqual(len(EDGES), 17)

    def test_small_independent_ground_and_histogram_oracles(self):
        for n in (1, 2, 4):
            self.assertEqual(self.helper.exact_label_count("asymmetric", n),
                             self.helper.exact_histogram_count("asymmetric", n))
        self.assertEqual(self.helper.exact_histogram_count("asymmetric", 1), 8)
        self.assertEqual(self.helper.exact_histogram_count("asymmetric", 2), 98)
        degree = [sum(i in edge for edge in EDGES) for i in range(1, 9)]
        edges = set(EDGES)
        triangles = sum(all(pair in edges for pair in itertools.combinations(triple, 2))
                        for triple in itertools.combinations(range(1, 9), 3))
        independent_n3 = 8 ** 3 + 6 * 17 * 8 + 3 * sum(d * d for d in degree) + 6 * triangles
        self.assertEqual(independent_n3, 1862)
        self.assertEqual(self.helper.exact_histogram_count("asymmetric", 3), independent_n3)

    def test_serialized_ordered_pair_model(self):
        text = Path(self.manifest["cases"][0]["model"]).read_text()
        values = [int(value) for value in re.search(r"MultiArrayPotential\[\[([^]]+)\]\]", text).group(1).split(",")]
        self.assertEqual(len(values), 128)
        self.assertEqual(values[64:], [1] * 64)
        for i in range(8):
            self.assertEqual(values[8 * i + i], 1)
            for j in range(8):
                product = values[8 * i + j] * values[8 * j + i]
                self.assertEqual(product, 2 if tuple(sorted((i + 1, j + 1))) in EDGES else 1)

    def test_all_planned_slots_and_outcome_counts(self):
        expected = {(n, engine, rep) for n in (1, 2, 4, 8, 12, 16)
                    for engine in ("lve", "ljt", "bp") for rep in range(3)}
        self.assertEqual(len(self.rows), 54)
        self.assertEqual({(row["n"], row["engine"], row["rep"]) for row in self.rows}, expected)
        self.assertEqual(sum(row["status"] == "ok" for row in self.rows), 33)
        self.assertEqual(sum(row["status"] == "error" for row in self.rows), 2)
        self.assertEqual(sum(row["status"] == "not_attempted" for row in self.rows), 19)
        for row in self.rows:
            if row["status"] == "not_attempted":
                self.assertIsNone(row["process_wall_s"])
                self.assertIn("stopped_by", row)
            elif row["status"] == "ok":
                self.assertLessEqual(row["relative_error"], 1e-9)

    def test_bp_exact_integer_width_and_repetition_consistency(self):
        hashes = {}
        for row in self.rows:
            if row["engine"] != "bp":
                continue
            self.assertEqual(row["status"], "ok")
            self.assertEqual(row["measurement"]["value_exact"], row["exact_count"])
            self.assertEqual((row["measurement"]["p"], row["measurement"]["q"]), (8, 4))
            hashes.setdefault(row["n"], set()).add(row["measurement"]["value_sha256"])
        self.assertTrue(all(len(values) == 1 for values in hashes.values()))

    def test_frozen_hashes_and_all_generated_models(self):
        def sha(path):
            return hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for filename, field in (("run_asymmetric.py", "runner_sha256"),
                                ("bp_asymmetric_worker.py", "wrapper_sha256"),
                                ("input_spec.py", "input_spec_sha256")):
            self.assertEqual(sha(ROOT / filename), self.manifest[field])
        self.assertEqual(sha(self.manifest["jar"]), self.manifest["jar_sha256"])
        self.assertEqual(sha(self.manifest["source_supplement"]), self.manifest["source_supplement_sha256"])
        for snapshot in self.manifest["source_snapshots"].values():
            self.assertEqual(sha(snapshot["path"]), snapshot["sha256"])
        for case in self.manifest["cases"]:
            self.assertEqual(sha(case["model"]), case["model_sha256"])


if __name__ == "__main__":
    unittest.main()
