"""Independent logical/counting checks; no solver calls."""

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

from run_existential import A,FAMILIES,DOMAINS,brute_original,exact_oracle,ground_text,native_count_text,log_c,sha,validate


class ExistentialTests(unittest.TestCase):
    def test_original_ground_enumeration_matches_oracles(self):
        for family in FAMILIES:
            for n in (2,3):
                self.assertEqual(brute_original(family,n),exact_oracle(family,n))

    def test_small_sanity_values(self):
        self.assertEqual(exact_oracle(FAMILIES[0],2),2*A**4+2*A**3)
        self.assertEqual(exact_oracle(FAMILIES[1],2),3)
        self.assertEqual(exact_oracle(FAMILIES[1],3),54)

    def test_native_count_rows_and_incident_definition(self):
        fs=native_count_text(FAMILIES[0],3)
        self.assertIn("#(Person Y)[F(X,Y)]",fs)
        self.assertIn("1, 1, 1, 0, 1, 1, 1, 1",fs)
        directed=native_count_text(FAMILIES[1],3)
        self.assertIn("#(Person Y)[Incident(X,Y)]",directed)
        self.assertIn("Incident(X,Y), E(X,Y), E(Y,X)",directed)
        self.assertNotIn("#(Person Y)[E(X,Y), E(Y,X)]",directed)

    def test_grounding_is_explicit_and_has_all_row_constraints(self):
        fs=ground_text(FAMILIES[0],3)
        self.assertEqual(fs.count("random Boolean Arc"),3)
        self.assertEqual(fs.count("random Boolean Smoke"),3)
        directed=ground_text(FAMILIES[1],3)
        self.assertEqual(directed.count("random Boolean Arc"),6)
        self.assertNotIn("parfactor",directed)
        self.assertNotIn("Arc0_0",directed)

    def test_normalization_c_is_positive_and_representation_specific(self):
        self.assertGreater(log_c(FAMILIES[0],3,"native-count"),log_c(FAMILIES[0],3,"finite-ground"))
        self.assertGreater(log_c(FAMILIES[1],3,"native-count"),log_c(FAMILIES[1],3,"finite-ground"))


@unittest.skip("Historical artifact audit: run the original frozen suite against its archive; migrated runner hashes intentionally differ.")
class CompletedPilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root=Path(__file__).resolve().parent
        cls.output=cls.root/"results-r1"
        cls.manifest=json.loads((cls.output/"manifest.json").read_text())
        cls.rows=[json.loads(line) for line in (cls.output/"results.jsonl").read_text().splitlines()]

    def test_complete_unique_explicit_coverage(self):
        expected={(f,r,e,n) for f in FAMILIES for r in ("native-count","finite-ground") for e in ("lve","ljt") for n in DOMAINS}
        expected|={(f,"paper-bp-input","bp",n) for f in FAMILIES for n in DOMAINS}
        self.assertEqual(len(self.rows),50)
        self.assertEqual({(r["family"],r["representation"],r["engine"],r["n"]) for r in self.rows},expected)
        self.assertEqual(sum(r["status"]=="ok" for r in self.rows),26)
        self.assertEqual(sum(r["status"]=="not_attempted" for r in self.rows),16)

    def test_successful_answers_revalidate_against_independent_oracles(self):
        for row in self.rows:
            if row["status"]=="ok":
                oracle=self.manifest["oracles"][f"{row['family']}/n{row['n']}"]
                self.assertEqual(validate(row,oracle)["status"],"ok")
                if row["engine"]!="bp":
                    self.assertTrue(math.isfinite(row["measurement"]["prob_true"]))
                    self.assertTrue(math.isfinite(row["measurement"]["prob_false"]))
                    self.assertGreater(row["measurement"]["prob_true"],0)
                    self.assertGreater(row["measurement"]["prob_false"],0)

    def test_failure_stops_only_its_protocol_backend(self):
        for family in FAMILIES:
            for representation,engines in (("native-count",("lve","ljt")),("finite-ground",("lve","ljt")),("paper-bp-input",("bp",))):
                for engine in engines:
                    stopped=False
                    cohort=[r for r in self.rows if (r["family"],r["representation"],r["engine"])==(family,representation,engine)]
                    for row in cohort:
                        if stopped:
                            self.assertEqual(row["status"],"not_attempted")
                        elif row["status"]!="ok":
                            stopped=True

    def test_native_count_failures_are_not_reported_as_validated(self):
        native=[r for r in self.rows if r["representation"]=="native-count"]
        self.assertFalse(any(r["status"]=="ok" for r in native))
        mismatch=[r for r in native if r["status"]=="answer_mismatch"]
        self.assertEqual(len(mismatch),1)
        self.assertEqual(mismatch[0]["n"],2)
        ljt_error=[r for r in native if r["status"]=="error"]
        self.assertIn("ClassCastException",Path(ljt_error[0]["log"]).read_text())

    def test_frozen_sources_inputs_and_current_production_hashes(self):
        manifest=self.manifest
        self.assertEqual(sha(self.root/"run_existential.py"),manifest["runner_sha256"])
        self.assertEqual(sha(self.output/"source-snapshot/run_existential.py"),manifest["runner_sha256"])
        self.assertEqual(sha(self.output/"source-snapshot/CountAdapter.java"),manifest["adapter_sha256"])
        self.assertEqual(sha(manifest["jar"]),manifest["jar_sha256"])
        for relative,expected in (manifest["source_hashes"]|manifest["bp_code_hashes"]).items():
            self.assertEqual(sha(Path(manifest["repo"])/relative),expected)
        for row in self.rows:
            if row.get("model"):
                self.assertEqual(sha(row["model"]),row["model_sha256"])


if __name__=="__main__":
    unittest.main()
