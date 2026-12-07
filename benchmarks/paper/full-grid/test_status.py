"""Synthetic, solver-free tests for the live full-grid status collector."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


SPEC = importlib.util.spec_from_file_location("fullgrid_status", Path(__file__).with_name("status.py"))
STATUS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(STATUS)


class StatusTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.case = {"case_key": "core/f/n1", "family": "f", "domain_size": 1}
        self.component = {"scalar_graph_sha256": "graph", "tree_sha256": "tree"}
        self.source = {"git_sha": "commit", "git_diff_sha256": "dirty", "harness_sha256": "helper", "file_sha256": {}}
        self.write("full-grid/catalog.json", {"expected_case_count": 1, "expected_family_count": 1,
                   "cases": [self.case], "families": [{"family": "f", "domains": [1]}]})
        self.write("profile-results/manifest.json", {"actual_domain_grids": {"f": [1]},
                   "protocols": list(STATUS.PROTOCOLS), "repetitions": 3, "expected_numeric_calls": 9,
                   "domains_override_smoke_test_only": None, "source_provenance": self.source,
                   "full_grid_script_sha256": "runner"})
        self.write("launch.json", {"controller_pid": 42, "expected_numeric_calls": 9, "git_commit": "commit"})
        self.write("census-results/census.json", {"status": "ok", "provenance": self.source,
                   "records": [{**self.case, "problem_key_sha256": "problem",
                   "current_cardinality_constraints_sha256": "cardinality", "components": [self.component]}]})

    def write(self, relative, value):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value) + "\n")
        return path

    def row(self, protocol="cold", repetition=0, status="ok"):
        return {**self.case, "protocol": protocol, "repetition": repetition, "status": status,
                "result_sha256": "result" if status == "ok" else None,
                "current_problem_key_sha256": "problem", "current_cardinality_constraints_sha256": "cardinality",
                "components": [self.component] if status == "ok" else []}

    def append(self, row):
        path = self.root / "profile-results" / row["family"] / row["protocol"] / f"r{row['repetition']}" / "samples.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        return path

    def collect(self, state="alive"):
        return STATUS.collect(self.root, probe=lambda launch, root: {"state": state, "pid": 42}, now=1000, monotonic=100)

    def test_healthy_pending_and_active_phase(self):
        self.append(self.row())
        self.write("profile-results/f/cold/r0/control.json", {"phase": "child", "domain_size": 1, "started": 90})
        self.write("profile-results/f/cold/r0/n1-123/phase.json", {"phase": "timed", "started": 95})
        result = self.collect()
        self.assertFalse(result["actionable"])
        self.assertEqual((result["expected_slots"], result["observed_unique_slots"], result["pending_slots"]), (9, 1, 8))
        self.assertEqual(result["jobs"]["expected"], 9)
        self.assertEqual(result["incomplete_jobs"][0]["phase_age_s"], 10)
        self.assertEqual(result["incomplete_jobs"][0]["child_phase_age_s"], 5)

    def test_expected_timeout_memory_are_terminal(self):
        self.append(self.row(status="timeout"))
        self.append(self.row(repetition=1, status="memory"))
        result = self.collect()
        self.assertFalse(result["actionable"])
        self.assertEqual(result["terminal_slots"], 2)
        self.assertEqual(result["pending_slots"], 7)

    def test_unterminated_tail_is_inflight_even_if_valid_json(self):
        path = self.append(self.row())
        with path.open("ab") as handle:
            handle.write(json.dumps(self.row(repetition=1)).encode())
        result = self.collect()
        self.assertEqual(result["observed_unique_slots"], 1)
        self.assertEqual(len(result["inflight_jsonl_tails"]), 1)
        self.assertEqual(result["corrupt_completed_jsonl_lines"]["count"], 0)
        self.assertFalse(result["actionable"])

    def test_corrupt_newline_complete_record_is_actionable(self):
        path = self.append(self.row())
        with path.open("ab") as handle:
            handle.write(b'{"incomplete":\n')
        result = self.collect()
        self.assertEqual(result["corrupt_completed_jsonl_lines"]["count"], 1)
        self.assertTrue(result["actionable"])

    def test_duplicates_unexpected_and_worker_error(self):
        self.append(self.row())
        self.append(self.row())
        self.append({**self.row(), "case_key": "not-in-catalog"})
        path = self.root / "profile-results/jobs.jsonl"
        path.write_text(json.dumps({"family": "f", "protocol": "cold", "repetition": 0,
                                   "status": "worker-error", "returncode": 1}) + "\n")
        result = self.collect()
        self.assertEqual(result["duplicates"]["count"], 1)
        self.assertEqual(result["unexpected_slots"]["count"], 1)
        self.assertIn("worker-error", {issue["kind"] for issue in result["issues"]["examples"]})
        self.assertTrue(result["actionable"])

    def test_hash_disagreements(self):
        self.append(self.row())
        self.append({**self.row("tree-reuse"), "result_sha256": "different-result",
                     "current_cardinality_constraints_sha256": "stale-cardinality",
                     "components": [{**self.component, "tree_sha256": "different-tree"}]})
        self.write("profile-results/f/tree-reuse/r0/metadata.json", {"provenance": {**self.source, "git_sha": "wrong-source"},
                   "full_grid_script_sha256": "runner", "domains": [1]})
        result = self.collect()
        kinds = {item["kind"] for item in result["hash_or_grid_disagreements"]["examples"]}
        self.assertTrue({"exact-result", "sample-current-input", "sample-graph-tree", "worker-source"} <= kinds)
        self.assertTrue(result["actionable"])

    def test_pending_without_controller_is_actionable(self):
        result = self.collect("dead")
        self.assertTrue(result["actionable"])
        self.assertIn("pending-without-live-controller", {item["kind"] for item in result["issues"]["examples"]})

    def test_complete_with_dead_controller_is_normal(self):
        for protocol in STATUS.PROTOCOLS:
            for repetition in range(3):
                self.append(self.row(protocol, repetition, "timeout"))
                self.write(f"profile-results/f/{protocol}/r{repetition}/done.json", {"status": "complete", "samples": 1})
                self.write(f"profile-results/f/{protocol}/r{repetition}/metadata.json", {"provenance": self.source,
                           "full_grid_script_sha256": "runner", "domains": [1]})
        result = self.collect("dead")
        self.assertTrue(result["complete"])
        self.assertEqual(result["jobs"]["complete"], 9)
        self.assertEqual(result["pending_slots"], 0)
        self.assertFalse(result["actionable"])

    def test_done_marker_cannot_hide_missing_samples(self):
        self.write("profile-results/f/cold/r0/done.json", {"status": "complete", "samples": 1})
        result = self.collect()
        self.assertEqual(result["jobs"]["complete"], 0)
        self.assertTrue(result["actionable"])

    def test_malformed_slot_is_reported_without_crashing(self):
        self.append({**self.row(), "case_key": ["not-hashable"]})
        result = self.collect()
        self.assertEqual(result["unexpected_slots"]["count"], 1)
        self.assertTrue(result["actionable"])

    def test_all_samples_without_done_markers_still_need_controller(self):
        for protocol in STATUS.PROTOCOLS:
            for repetition in range(3):
                self.append(self.row(protocol, repetition))
        result = self.collect("dead")
        self.assertEqual(result["pending_slots"], 0)
        self.assertFalse(result["complete"])
        self.assertTrue(result["actionable"])

    def test_real_catalog_derives_3024_slots_and_252_jobs(self):
        real = json.loads(Path(__file__).with_name("catalog.json").read_text())
        self.write("full-grid/catalog.json", real)
        result = self.collect()
        self.assertEqual(result["expected_slots"], 3024)
        self.assertEqual(result["jobs"]["expected"], 252)
        self.assertEqual(result["expected_cases"], 336)


if __name__ == "__main__":
    unittest.main()
