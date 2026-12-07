"""Audit the completed four-point control; no solver execution."""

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


from datetime import datetime
import json
import math
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from run_existential import FAMILIES,sha,validate


@unittest.skip("Historical artifact audit: run the original frozen suite against its archive; migrated runner hashes intentionally differ.")
class HeapControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest=json.loads((ROOT/"results/manifest.json").read_text())
        cls.summary=json.loads((ROOT/"results/summary.json").read_text())
        cls.rows=[json.loads(line) for line in (ROOT/"results/results.jsonl").read_text().splitlines()]

    def test_exactly_four_fixed_native_ground_trials(self):
        self.assertEqual(len(self.rows),4)
        expected={(family,engine,8) for family in FAMILIES for engine in ("lve","ljt")}
        self.assertEqual({(r["family"],r["engine"],r["n"]) for r in self.rows},expected)
        self.assertTrue(all(r["representation"]=="finite-ground" and r["rep"]==0 for r in self.rows))
        self.assertTrue(all("-Xmx3g" in r["command"] and r["command"][-3]=="CountAdapter" for r in self.rows))
        self.assertEqual(self.summary["repetitions_per_point"],1)

    def test_successful_bins_and_original_oracle(self):
        ok=[r for r in self.rows if r["status"]=="ok"]
        self.assertEqual(len(ok),2)
        for row in ok:
            self.assertEqual(row["family"],FAMILIES[0])
            measured=row["measurement"]
            self.assertTrue(all(math.isfinite(measured[k]) and measured[k]>0 for k in ("prob_true","prob_false")))
            self.assertEqual(validate(row,self.manifest["oracles"][f"{row['family']}/n8"])["status"],"ok")
            self.assertLessEqual(row["residual_abs_error"],1e-8)

    def test_array_limit_is_precise_not_generic_heap_status(self):
        failed=[r for r in self.rows if r["status"]!="ok"]
        self.assertEqual(len(failed),2)
        for row in failed:
            self.assertEqual(row["family"],FAMILIES[1])
            self.assertEqual(row["status"],"java_array_size_limit")
            self.assertIn("Requested array size exceeds VM limit",Path(row["log"]).read_text())
            self.assertIsNone(row["measurement"])

    def test_shared_lock_intervals_and_wait_exclusion(self):
        self.assertEqual(self.manifest["lock_path"],"/tmp/wfomc-native-3g-20261027.lock")
        previous_end=None
        for row in self.rows:
            requested=datetime.fromisoformat(row["lock_requested_utc"])
            acquired=datetime.fromisoformat(row["lock_acquired_utc"])
            released=datetime.fromisoformat(row["lock_released_utc"])
            self.assertLessEqual(requested,acquired)
            self.assertLess(acquired,released)
            self.assertGreaterEqual(row["lock_wait_s"],0)
            self.assertAlmostEqual((acquired-requested).total_seconds(),row["lock_wait_s"],delta=.02)
            # The lock also covers wrapper overhead (including the first cold
            # psutil import), while process_wall_s starts immediately before
            # worker launch. It must cover the process, not equal that timer.
            held=(released-acquired).total_seconds()
            self.assertGreaterEqual(held+.001,row["process_wall_s"])
            self.assertLess(held-row["process_wall_s"],.5)
            self.assertLess(row["process_wall_s"],30.1)
            self.assertLess(row["peak_rss_bytes"],4*1024**3)
            if previous_end:
                self.assertLessEqual(previous_end,acquired)
            previous_end=released

    def test_byte_identical_inputs_and_frozen_provenance(self):
        m=self.manifest
        self.assertEqual(sha(m["base_manifest"]),m["base_manifest_sha256"])
        base=Path(m["base_manifest"]).parent
        self.assertEqual(sha(base/"results.jsonl"),m["base_results_sha256"])
        self.assertEqual(sha(ROOT/"run_control.py"),m["runner_sha256"])
        self.assertEqual(sha(ROOT/"results/source-snapshot/run_control.py"),m["runner_sha256"])
        self.assertEqual(sha(ROOT/"results/source-snapshot/run_existential.py"),m["base_runner_sha256"])
        self.assertEqual(sha(ROOT/"results/source-snapshot/CountAdapter.java"),m["adapter_sha256"])
        self.assertEqual(sha(m["jar"]),m["jar_sha256"])
        for row in self.rows:
            self.assertEqual(sha(row["model"]),row["model_sha256"])
            self.assertEqual(sha(row["base_model"]),row["model_sha256"])
        for relative,expected in self.summary["frozen_artifact_hashes"].items():
            self.assertEqual(sha(ROOT/relative),expected)


if __name__=="__main__":
    unittest.main()
