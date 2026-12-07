"""Stdlib tests for full-grid coverage and successful-cohort accounting."""

import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


SPEC = importlib.util.spec_from_file_location("fullgrid_analysis", Path(__file__).with_name("analyze.py"))
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def catalog():
    return {"catalog_id": "test-only", "expected_case_count": 3,
            "expected_family_count": 1, "families": [{"family": "f", "domains": [2, 4, 8]}],
            "cases": [{"case_key": f"f/n{n}", "family": "f", "domain_size": n} for n in (2, 4, 8)]}


def component():
    return {"p": 2, "ordinary_binary_widths": {"p": 2, "d": 1, "q": 2, "nodes": 3},
            "scalar_graph_sha256": "a" * 64, "tree_sha256": "b" * 64}


def row(n, protocol="cold", repetition=0, total=2.0):
    return {"case_key": f"f/n{n}", "family": "f", "domain_size": n,
            "protocol": protocol, "repetition": repetition, "status": "ok",
            "current_problem_key_sha256": "c" * 64,
            "current_cardinality_constraints_sha256": "d" * 64,
            "result_sha256": "e" * 64, "components": [component()],
            "effective_total_s": total, "effective_residual_s": 0.1,
            "effective_stages_s": {stage: (total - 0.1 if stage == "dp" else 0.0) for stage in analysis.STAGES}}


def rows():
    return [row(n, protocol, repetition, 4.0 if protocol == "cold" else 2.0)
            for n in (2, 4, 8) for protocol in analysis.PROTOCOLS for repetition in range(3)]


def census():
    result = []
    for n in (2, 4, 8):
        value = row(n)
        value.pop("result_sha256")
        result.append(value)
    return result


class CoverageTests(unittest.TestCase):
    def test_missing_slots_remain_pending(self):
        result = analysis.analyze_records(catalog(), [], [])
        self.assertEqual(result["coverage"]["expected_numeric_slots"], 27)
        self.assertEqual(result["coverage"]["pending_slots"], 27)
        self.assertFalse(result["coverage"]["all_slots_terminal"])
        self.assertEqual(result["structural_census"]["valid_successful_cases"], 0)

    def test_full_success_and_complete_series(self):
        result = analysis.analyze_records(catalog(), rows(), census())
        self.assertTrue(result["validation"]["ok"], result["validation"])
        self.assertTrue(result["coverage"]["all_numeric_calls_attempted"])
        comparison = result["families"]["f"]["reuse_comparisons"]["tree-reuse"]["complete_series"]
        self.assertEqual(comparison["median_series_total_s"], {"cold": 12.0, "tree-reuse": 6.0})
        self.assertEqual(comparison["amortized_mean_cost_s"], {"cold": 4.0, "tree-reuse": 2.0})
        self.assertEqual(comparison["cold_over_reuse_ratio_of_median_series_totals"], 2.0)

    def test_failure_is_not_silently_dropped_from_full_series(self):
        measured = rows()
        for value in measured:
            if value["domain_size"] == 4 and value["protocol"] == "tree-reuse":
                value["status"] = "timeout"
        result = analysis.analyze_records(catalog(), measured, census())
        self.assertTrue(result["coverage"]["all_numeric_calls_attempted"])
        self.assertEqual(result["coverage"]["status_counts"]["timeout"], 3)
        comparison = result["families"]["f"]["reuse_comparisons"]["tree-reuse"]
        self.assertIsNone(comparison["complete_series"])
        self.assertEqual(comparison["paired_success_case_count"], 2)
        self.assertEqual(comparison["common_successful_prefix"]["case_keys"], ["f/n2"])

    def test_seed_cost_in_first_effective_call_is_not_removed(self):
        measured = rows()
        for value in measured:
            if value["domain_size"] == 2 and value["protocol"] == "tree-reuse":
                value["effective_total_s"] += 6
                value["effective_stages_s"]["tree_search"] += 6
        result = analysis.analyze_records(catalog(), measured, census())
        comparison = result["families"]["f"]["reuse_comparisons"]["tree-reuse"]["complete_series"]
        self.assertEqual(comparison["median_series_total_s"]["tree-reuse"], 12)
        self.assertEqual(comparison["amortized_mean_cost_s"]["tree-reuse"], 4)

    def test_bad_stage_sum_and_answer_disagreement_are_invalid(self):
        measured = rows()
        measured[0]["effective_total_s"] += 1
        measured[4]["result_sha256"] = "f" * 64
        result = analysis.analyze_records(catalog(), measured, census())
        self.assertFalse(result["validation"]["ok"])
        self.assertIsNone(result["families"]["f"]["reuse_comparisons"]["tree-reuse"]["complete_series"])

    def test_duplicate_does_not_fake_extra_repetition(self):
        measured = rows()
        measured.append(copy.deepcopy(measured[0]))
        result = analysis.analyze_records(catalog(), measured, census())
        self.assertEqual(result["coverage"]["observed_terminal_slots"], 27)
        self.assertFalse(result["validation"]["ok"])

    def test_na_is_terminal_but_not_a_numerical_attempt(self):
        measured = rows()
        measured[0]["status"] = "not-applicable"
        result = analysis.analyze_records(catalog(), measured, census())
        self.assertTrue(result["coverage"]["all_slots_terminal"])
        self.assertFalse(result["coverage"]["all_numeric_calls_attempted"])

    def test_only_all_three_successes_enter_stage_fraction(self):
        measured = rows()
        measured[0]["status"] = "memory"
        result = analysis.analyze_records(catalog(), measured, census())
        cohort = result["stage_fractions_by_successful_cohort"]["cold"]
        self.assertEqual(cohort["case_count"], 2)
        self.assertEqual(cohort["catalog_case_count"], 3)

    def test_width_invariance_requires_every_census_case(self):
        result = analysis.analyze_records(catalog(), rows(), census()[:2])
        widths = result["families"]["f"]["width_census"]
        self.assertTrue(widths["all_observed_widths_identical"])
        self.assertIsNone(widths["widths_invariant_across_entire_grid"])

    def test_catalog_count_mismatch_is_rejected(self):
        bad = catalog()
        bad["expected_case_count"] = 4
        with self.assertRaises(ValueError):
            analysis.analyze_records(bad, [], [])

    def test_seed_failure_is_not_a_numerical_child_attempt(self):
        measured = rows()
        measured[0].update(status="timeout", failed_phase="seed_preparation")
        result = analysis.analyze_records(catalog(), measured, census())
        self.assertEqual(result["coverage"]["seed_preparation_failures"], 1)
        self.assertEqual(result["coverage"]["numeric_calls_attempted"], 26)
        self.assertTrue(result["coverage"]["all_slots_terminal"])
        self.assertFalse(result["coverage"]["all_numeric_calls_attempted"])

    def test_census_mismatch_excludes_successful_timing_cohort(self):
        widths = census()
        widths[0]["components"][0]["tree_sha256"] = "f" * 64
        result = analysis.analyze_records(catalog(), rows(), widths)
        self.assertFalse(result["validation"]["ok"])
        self.assertEqual(result["stage_fractions_by_successful_cohort"]["cold"]["case_count"], 2)
        self.assertFalse(result["cases"][0]["paired_success"]["tree-reuse"])


def provenance():
    return {"git_sha": "f" * 40, "git_diff_sha256": "1" * 64,
            "file_sha256": {"source.py": "2" * 64},
            "harness_sha256": analysis.FROZEN_HELPER_SHA256,
            "python": "test-only", "dependency_versions": {},
            "external_solver": {"GANAK": "/test/ganak", "resolved_binary": "/test/ganak",
                                "binary_sha256": "3" * 64, "version": "test", "version_returncode": 0,
                                "LD_LIBRARY_PATH": "/test/lib", "PATH": "/test", "PYTHONHASHSEED": "0"}}


def raw_row(n, protocol="cold", total=4.0, charge=0.0):
    value = row(n, protocol, 0, total)
    value.update(wall_total_s=value.pop("effective_total_s"), exclusive_stages_s=value.pop("effective_stages_s"),
                 residual_s=value.pop("effective_residual_s"), accounted_plus_residual_s=total,
                 stage_calls={stage: int(stage == "dp") for stage in analysis.STAGES},
                 child_solver_wall_s=total - charge, charged_seed_preparation_s=charge,
                 tree_calls=1, tree_cache_hits=0, tree_cache_misses=1,
                 template_structural_cache_calls=0, template_structural_cache_hits=0,
                 template_structural_cache_misses=0, actual_dp_stats=[],
                 reuse_seed_available=protocol != "cold", unexpected_first_seed_cache_miss=False)
    return value


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.expected_sha = "9" * 64
        manifest = {"schema_version": 3, "repetitions": 3, "families": ["f"],
                    "protocols": list(analysis.PROTOCOLS), "actual_domain_grids": {"f": [2, 4, 8]},
                    "expected_numeric_calls": 27, "source_provenance": provenance(),
                    "domains_override_smoke_test_only": None,
                    "full_grid_script_sha256": self.expected_sha,
                    "frozen_v2_sha256": analysis.FROZEN_HELPER_SHA256,
                    "timeout_s": 300, "memory_gib": 4}
        self.write(self.root / "manifest.json", manifest)

    def tearDown(self):
        self.temporary.cleanup()

    def write(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def job(self, protocol="cold"):
        path = self.root / "f" / protocol / "r0"
        metadata = {"schema_version": 3, "family": "f", "protocol": protocol, "repetition": 0,
                    "domains": [2, 4, 8], "case_keys": [f"f/n{n}" for n in (2, 4, 8)],
                    "problem_key_sha256": ["c" * 64] * 3, "provenance": provenance(),
                    "cardinality_constraint_key_sha256": ["d" * 64] * 3,
                    "full_grid_script_sha256": self.expected_sha,
                    "timeout_s_per_call": 300, "memory_gib_per_call": 4}
        self.write(path / "metadata.json", metadata)
        return path

    def test_real_schema_normalizes_first_charge_without_adding_it_twice(self):
        path = self.job("tree-reuse")
        sample = raw_row(2, "tree-reuse", total=6, charge=2)
        (path / "samples.jsonl").write_text(json.dumps(sample) + "\n")
        accounting = {"wall_total_s": 2, "exclusive_stages_s": {stage: 2 if stage == "tree_search" else 0 for stage in analysis.STAGES},
                      "residual_s": 0, "accounted_plus_residual_s": 2,
                      "stage_calls": {stage: int(stage == "tree_search") for stage in analysis.STAGES}}
        self.write(path / "seed-preparation-1.json", {"accounting": accounting, "operational_resume_preparation": False})
        measured, audit, errors, warnings = analysis.load_timing_results(self.root, catalog(), self.expected_sha)
        self.assertFalse(errors, errors)
        self.assertFalse(warnings)
        self.assertEqual(measured[0]["effective_total_s"], 6)
        self.assertFalse(measured[0]["loader_validation_errors"], measured[0])
        self.assertEqual(len(audit["seed_preparations"]), 1)

    def test_pilot_override_is_rejected_as_full_scope(self):
        manifest = analysis.read_json(self.root / "manifest.json")
        manifest["domains_override_smoke_test_only"] = "2,4"
        self.write(self.root / "manifest.json", manifest)
        _, _, errors, _ = analysis.load_timing_results(self.root, catalog(), self.expected_sha)
        self.assertTrue(any("not the exact full" in message for message in errors))

    def test_incomplete_final_line_is_pending_warning_not_success(self):
        path = self.job()
        (path / "samples.jsonl").write_text(json.dumps(raw_row(2)) + '\n{"incomplete":')
        measured, _, errors, warnings = analysis.load_timing_results(self.root, catalog(), self.expected_sha)
        self.assertFalse(errors, errors)
        self.assertEqual(len(measured), 1)
        self.assertEqual(len(warnings), 1)

    def test_malformed_interior_checkpoint_is_validation_error(self):
        path = self.job()
        (path / "samples.jsonl").write_text('{"bad":\n' + json.dumps(raw_row(2)) + "\n")
        _, _, errors, _ = analysis.load_timing_results(self.root, catalog(), self.expected_sha)
        self.assertTrue(any("invalid JSONL" in message for message in errors))

    def test_cache_counters_required_and_never_inferred_from_graph(self):
        path = self.job()
        sample = raw_row(2)
        sample.pop("tree_cache_hits")
        (path / "samples.jsonl").write_text(json.dumps(sample) + "\n")
        measured, _, _, _ = analysis.load_timing_results(self.root, catalog(), self.expected_sha)
        result = analysis.analyze_records(catalog(), measured, [])
        self.assertFalse(result["validation"]["ok"])

    def test_failure_bad_metadata_is_not_exempt_from_validation(self):
        path = self.job()
        sample = raw_row(2)
        sample.update(status="timeout", wall_total_s=1.0)
        (path / "samples.jsonl").write_text(json.dumps(sample) + "\n")
        measured, _, _, _ = analysis.load_timing_results(self.root, catalog(), self.expected_sha)
        result = analysis.analyze_records(catalog(), measured, [])
        self.assertFalse(result["validation"]["ok"])

    def test_resume_preparation_remains_separate_operational_cost(self):
        path = self.job("tree-reuse")
        accounting = {"wall_total_s": 2, "exclusive_stages_s": {stage: 2 if stage == "tree_search" else 0 for stage in analysis.STAGES},
                      "residual_s": 0, "accounted_plus_residual_s": 2,
                      "stage_calls": {stage: int(stage == "tree_search") for stage in analysis.STAGES}}
        self.write(path / "seed-preparation-1.json", {"accounting": accounting, "operational_resume_preparation": True})
        _, audit, errors, _ = analysis.load_timing_results(self.root, catalog(), self.expected_sha)
        self.assertFalse(errors, errors)
        self.assertEqual(audit["operational_resume_preparation_s"]["sum"], 2)

    def test_corrupt_metadata_is_reported_not_uncaught(self):
        path = self.job()
        (path / "metadata.json").write_text("{")
        _, _, errors, _ = analysis.load_timing_results(self.root, catalog(), self.expected_sha)
        self.assertTrue(any("invalid JSON document" in message for message in errors))


if __name__ == "__main__":
    unittest.main()
