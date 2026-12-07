"""Dependency-light accounting/checkpoint tests; actual fork tests run on Linux."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

PATH = Path(__file__).with_name("run_full_grid.py")
SPEC = importlib.util.spec_from_file_location("odsq_full_grid_test", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class FullGridTests(unittest.TestCase):
    def test_segmented_first_call_accounting(self):
        def report(a, b):
            return {"wall_total_s": a + b + .1, "exclusive_stages_s": {"compile": a, "dp": b},
                    "stage_calls": {"compile": int(a > 0), "dp": int(b > 0)}, "residual_s": .1}
        merged = MODULE.merge_accounting(report(2, 0), report(0, 3))
        self.assertAlmostEqual(merged["wall_total_s"], 5.2)
        self.assertEqual(merged["exclusive_stages_s"], {"compile": 2, "dp": 3})
        self.assertEqual(merged["stage_calls"], {"compile": 1, "dp": 1})

    def test_checkpoints_preserve_success_before_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "samples.jsonl"
            MODULE.append_row(path, {"domain_size": 2, "status": "ok"})
            MODULE.append_row(path, {"domain_size": 4, "status": "memory"})
            self.assertEqual([row["status"] for row in MODULE.read_rows(path)], ["ok", "memory"])
            with path.open("a") as handle:
                handle.write('{"incomplete":')
            with self.assertRaises(ValueError):
                MODULE.read_rows(path)

    def test_frozen_harness_import(self):
        module = MODULE.load_diagnostics()
        self.assertEqual(MODULE.sha(Path(module.__file__)), MODULE.FROZEN_SHA)

    def test_atomic_json(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "state.json"
            MODULE.atomic_json(path, {"phase": "first"})
            MODULE.atomic_json(path, {"phase": "second"})
            self.assertEqual(json.loads(path.read_text())["phase"], "second")
            self.assertFalse(path.with_suffix(".json.tmp").exists())

    @unittest.skipUnless(hasattr(__import__("os"), "fork"), "fork required")
    def test_error_and_timeout_do_not_destroy_seed(self):
        def fake_measure(args, diagnostics, instance, case, tree_cache,
                         structural_cache, first, seed, directory):
            MODULE.atomic_json(directory / "phase.json", {"phase": "timed", "started": time.monotonic()})
            if instance == "error":
                raise RuntimeError("forced child failure")
            if instance == "timeout":
                time.sleep(2)
            if instance == "memory":
                allocation = bytearray(128 * 1024**2)
                time.sleep(2)
            MODULE.atomic_json(directory / "sample.json", {"status": "ok", "wall_total_s": .001,
                               "seed_token": tree_cache["token"], "result_sha256": "unchanged"})

        args = SimpleNamespace(timeout=.05, memory_gib=4)
        seed = {"accounting": {"wall_total_s": .03}}
        cache = {"token": "retained"}
        with tempfile.TemporaryDirectory() as folder, patch.object(MODULE, "child_measure", fake_measure):
            root = Path(folder)
            error = MODULE.run_child(args, None, "error", None, cache, None, False, seed, root / "error")
            timeout = MODULE.run_child(args, None, "timeout", None, cache, None, True, seed, root / "timeout")
            args.timeout, args.memory_gib = 1, .1
            memory = MODULE.run_child(args, None, "memory", None, cache, None, False, seed, root / "memory")
            success = MODULE.run_child(args, None, "success", None, cache, None, False, seed, root / "success")
            self.assertEqual(error["status"], "error")
            self.assertEqual(timeout["status"], "timeout")
            self.assertEqual(timeout["charged_seed_preparation_s"], .03)
            self.assertLess(timeout["supervised_child_wall_s"], .5)
            self.assertEqual(memory["status"], "memory")
            self.assertEqual(success["status"], "ok")
            self.assertEqual(success["seed_token"], "retained")
            self.assertEqual(cache, {"token": "retained"})


if __name__ == "__main__":
    unittest.main()
