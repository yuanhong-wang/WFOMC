"""Small diagnostic-adapter contract tests, not benchmark measurements."""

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
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import sys


ROOT = Path(__file__).resolve().parent
JAR = _lifted_jar()
EXPECTED_JAR = "1651dc05d96c74a50c74f5b0e69386e521725afb0dcec07b8b8aa44ed1341d14"
SPEC = importlib.util.spec_from_file_location("fs_observer_under_test", ROOT / "run_fs_diagnostics.py")
OBSERVER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(OBSERVER)


@unittest.skipUnless(__import__("os").environ.get("WFOMC_PAPER_RUN_ENGINE_TESTS") == "1", "Native engine contract tests require explicit opt-in.")
class DiagnosticContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="fs-diagnostic-test-")
        cls.work = Path(cls.temp.name)
        subprocess.run([str(_javac_executable()), "-cp", str(JAR), "-d", str(cls.work),
                        str(ROOT / "FsDiagnosticAdapter.java")],
                       check=True, capture_output=True, text=True, timeout=30)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def run_adapter(self, engine):
        # One nullary variable: a tiny contract fixture, not signed-FS data.
        model = self.work / "diagnostic-contract.blog"
        model.write_text("random Boolean Probe;\nfactor MultiArrayPotential[[3,1]] (Probe);\nquery Probe;\n")
        run = subprocess.run([str(_java_executable()), "-Xmx128m", "-cp", f"{self.work}:{JAR}",
                              "FsDiagnosticAdapter", engine, str(model)],
                             capture_output=True, text=True, timeout=10)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        lines = run.stdout.splitlines()
        payloads = [line.split(" ", 1)[1] for line in lines
                    if line.startswith("FS_DIAGNOSTIC_RESULT ")]
        self.assertEqual(len(payloads), 1)
        return json.loads(payloads[0]), lines

    def test_official_binary_pin(self):
        self.assertEqual(hashlib.sha256(JAR.read_bytes()).hexdigest(), EXPECTED_JAR)

    def test_lve_native_query_and_counter_contract(self):
        value, lines = self.run_adapter("lve")
        self.assertEqual(value["status"], "ok")
        self.assertAlmostEqual(value["prob_true"], .75)
        self.assertAlmostEqual(value["prob_false"], .25)
        self.assertFalse(value["timing_eligible"])
        self.assertFalse(value["complete_intermediate_arity_trace"])
        self.assertIsNone(value["max_intermediate_factor_arity"])
        self.assertEqual(set(value["counters"]),
                         {"ops", "opsSO", "opsCC", "opsCE", "opsPr", "opsAb", "opsSp"})
        self.assertEqual(value["counters"]["opsPr"], 0)
        inputs = [json.loads(line.split(" ", 1)[1]) for line in lines
                  if line.startswith("FS_DIAGNOSTIC_INPUT ")]
        self.assertEqual(len(inputs), 1)
        self.assertEqual(inputs[0][0]["dimension_count"], 1)
        self.assertEqual(inputs[0][0]["declared_logvar_count"], 0)

    def test_ljt_uses_same_native_query(self):
        value, _ = self.run_adapter("ljt")
        self.assertEqual(value["status"], "ok")
        self.assertAlmostEqual(value["prob_true"], .75)
        self.assertAlmostEqual(value["prob_false"], .25)

    def test_cli_rejects_unknown_engine(self):
        result = subprocess.run([str(_java_executable()), "-cp", f"{self.work}:{JAR}",
                                 "FsDiagnosticAdapter", "not-an-engine", "unused.blog"],
                                capture_output=True, text=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Usage:", result.stderr)

    def test_supervisor_log_limit_is_not_an_inference_timeout(self):
        with tempfile.TemporaryDirectory() as directory:
            code = ('import time; '
                    'print(\'FS_DIAGNOSTIC_RESULT {"counters":{"opsPr":1}}\', flush=True); '
                    'print("Applying op: Propositionalization(X)", flush=True); '
                    'print("x"*20000, flush=True); time.sleep(5)')
            result = OBSERVER.observe([sys.executable, "-c", code],
                                      Path(directory) / "prefix.log", 2, 1024, 4*1024**3)
            self.assertEqual(result["stop_reason"], "diagnostic_log_limit")
            self.assertEqual(result["native_counters"]["opsPr"], 1)
            self.assertTrue(result["explicit_propositionalization_observed"])
            self.assertLessEqual(result["stdout_retained_prefix_bytes"], 1024)

    def test_supervisor_timeout_is_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            result = OBSERVER.observe([sys.executable, "-c", "import time; time.sleep(5)"],
                                      Path(directory) / "prefix.log", .05, 1024, 4*1024**3)
            self.assertEqual(result["stop_reason"], "diagnostic_timeout")
            self.assertFalse(result["full_lifted_execution_established"])

    def test_supervisor_preserves_operator_trace_on_normal_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            code = ('print("Applying op: CountConversion(X in S(X))"); '
                    'print(\'FS_DIAGNOSTIC_RESULT {"counters":{"opsPr":0,"opsCC":1}}\')')
            result = OBSERVER.observe([sys.executable, "-c", code],
                                      Path(directory) / "prefix.log", 2, 4096, 4*1024**3)
            self.assertIsNone(result["stop_reason"])
            self.assertEqual(result["selected_operator_counts"], {"CountConversion": 1})
            self.assertFalse(result["explicit_propositionalization_observed"])

    def test_selected_is_separate_from_entered_when_counter_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            result = OBSERVER.observe([sys.executable, "-c",
                                      'print("Applying op: Propositionalization(X)")'],
                                      Path(directory)/"prefix.log", 2, 4096, 4*1024**3)
            self.assertTrue(result["propositionalization_selected_log_observed"])
            self.assertFalse(result["propositionalization_counter_available"])
            self.assertFalse(result["explicit_propositionalization_observed"])

    def test_nested_exponentiation_is_not_a_top_level_choice(self):
        with tempfile.TemporaryDirectory() as directory:
            code = ('print("Applying op: SummingOut(S(X))"); '
                    'print("\\tApplying op: Exponentiation on logvar X")')
            result = OBSERVER.observe([sys.executable, "-c", code],
                                      Path(directory)/"prefix.log", 2, 4096, 4*1024**3)
            self.assertEqual(result["selected_operator_counts"], {"SummingOut": 1})
            self.assertEqual(result["observed_operation_line_counts_including_nested"],
                             {"SummingOut": 1, "Exponentiation": 1})




if __name__ == "__main__":
    unittest.main()
