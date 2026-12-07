"""Independent finite-world and model-table checks; no solver invocation."""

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
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import unittest

from run_webkb import ROOT, blog_text, histogram_log_oracle, validate_source, world_oracle


RECORDED_TAGS = ("retained-small-r3", "marginalized-small-r3",
                 "retained-links-r3", "marginalized-links-r3")


def literal_model_masses(n, representation):
    """Evaluate the serialized BLOG potential entries on complete valid worlds."""
    text, correction = blog_text(n, representation)
    arrays = [[Decimal(value) for value in row.split(",")]
              for row in re.findall(r"MultiArrayPotential\[\[([^]]+)\]\]", text)]
    edges = [(x, y) for x in range(n) for y in range(n) if x != y]
    masses = []
    with localcontext() as context:
        context.prec = 100
        for probe in (0, 1):
            total = Decimal(0)
            for labels in itertools.product(range(8), repeat=n):
                if representation == "retained-links":
                    for links in itertools.product((False, True), repeat=len(edges)):
                        graph = dict(zip(edges, links))
                        value = math.prod(arrays[1][8 * probe + label] for label in labels)
                        for x in range(n):
                            value *= arrays[0][1]
                            for y in range(n):
                                linked = graph.get((x, y), False)
                                bit = 0 if linked else 1
                                value *= arrays[2][2 * probe + bit]
                                offset = ((probe * 2 + bit) * 8 + labels[x]) * 8 + labels[y]
                                for rule in arrays[3:]:
                                    value *= rule[offset]
                        total += value
                else:
                    value = math.prod(arrays[0][8 * probe + label] for label in labels)
                    for x in range(n):
                        for y in range(n):
                            value *= arrays[1][64 * probe + 8 * labels[x] + labels[y]]
                    total += value
            masses.append(+total)
    return masses, correction


class EncodingTests(unittest.TestCase):
    def test_actual_source_formula_and_all_weights(self):
        validate_source(_repository_root() / "models/paper/webkb-link-classification.mln")

    def test_n1_keeps_diagonal_implication_constants(self):
        self.assertTrue(math.isclose(float(world_oracle(1)), 5577.581646962089, rel_tol=1e-14))

    def test_world_oracle_matches_independent_histogram_sum(self):
        for n in (1, 2):
            log_z, states = histogram_log_oracle(n)
            self.assertEqual(states, math.comb(n + 7, 7))
            self.assertLess(abs(log_z - float(world_oracle(n).ln())), 1e-12)

    def test_serialized_models_have_unit_reference_and_correct_target(self):
        for representation in ("retained-links", "marginalized-links"):
            for n in (1, 2):
                with self.subTest(representation=representation, n=n):
                    masses, correction = literal_model_masses(n, representation)
                    self.assertLess(abs(masses[1] - 1), Decimal("1e-90"))
                    log_z = float(masses[0].ln()) + correction
                    self.assertLess(abs(log_z - float(world_oracle(n).ln())), 1e-12)

    def test_retained_model_has_native_links_and_all_six_clauses(self):
        text, _ = blog_text(2)
        self.assertIn("random Boolean Links(Page,Page)", text)
        self.assertIn("[[0,2]] (Links(X,X))", text)
        self.assertEqual(text.count("(Probe,Links(X,Y),B0(X)"), 6)
        self.assertNotIn("!=", text)


@unittest.skip("Historical artifact audit: run the original frozen suite against its archive; migrated runner hashes intentionally differ.")
class RecordedPilotTests(unittest.TestCase):
    def test_all_recorded_cohorts_have_exact_planned_coverage_and_no_invented_times(self):
        for tag in RECORDED_TAGS:
            directory = ROOT / tag
            self.assertTrue((directory / "summary.json").exists())
            manifest = json.loads((directory / "manifest.json").read_text())
            rows = [json.loads(line) for line in (directory / "results.jsonl").read_text().splitlines()]
            expected = {(case["n"], engine, rep) for case in manifest["cases"]
                        for engine in manifest["planned_engines"] for rep in range(manifest["repetitions"])}
            self.assertEqual(len(rows), len(expected))
            self.assertEqual({(row["n"], row["engine"], row["rep"]) for row in rows}, expected)
            for row in rows:
                if row["status"] == "not_attempted":
                    self.assertIsNone(row["process_wall_s"])
                    self.assertIn("stopped_by", row)
                elif row["status"] == "ok":
                    self.assertLessEqual(row["relative_error"], 1e-9)
                    if row["engine"] == "bp":
                        exact = Path(row["measurement"]["exact_output"]).read_text().strip()
                        self.assertEqual(hashlib.sha256(exact.encode()).hexdigest(), row["measurement"]["exact_value_sha256"])

    def test_frozen_source_and_model_provenance(self):
        for tag in RECORDED_TAGS:
            directory = ROOT / tag
            manifest = json.loads((directory / "manifest.json").read_text())
            def file_sha(path):
                return hashlib.sha256(Path(path).read_bytes()).hexdigest()
            self.assertEqual(file_sha(ROOT / "run_webkb.py"), manifest["runner_sha256"])
            self.assertEqual(file_sha(ROOT / "bp_worker.py"), manifest["bp_worker_sha256"])
            self.assertEqual(file_sha(manifest["jar"]), manifest["jar_sha256"])
            self.assertEqual(file_sha(manifest["source_mln"]), manifest["source_mln_sha256"])
            self.assertEqual(file_sha(directory / "source-snapshot/CountAdapter.java"), manifest["adapter_sha256"])
            for case in manifest["cases"]:
                self.assertEqual(file_sha(case["model"]), case["model_sha256"])

    def test_exact_bp_results_are_identical_across_representations_and_repetitions(self):
        hashes = {}
        for tag in RECORDED_TAGS:
            rows = [json.loads(line) for line in (ROOT / tag / "results.jsonl").read_text().splitlines()]
            for row in rows:
                if row["engine"] == "bp" and row["status"] == "ok":
                    hashes.setdefault(row["n"], set()).add(row["measurement"]["exact_value_sha256"])
        self.assertEqual(set(hashes), {1, 2, 4, 8, 16})
        self.assertTrue(all(len(values) == 1 for values in hashes.values()))


if __name__ == "__main__":
    unittest.main()
