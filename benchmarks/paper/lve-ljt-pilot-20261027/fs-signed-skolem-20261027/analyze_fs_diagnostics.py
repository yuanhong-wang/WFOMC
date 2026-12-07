#!/usr/bin/env python3
"""Read-only interpretation of saved traces; writes only a new audit report."""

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
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def split_top_level(text):
    pieces, start, depth = [], 0, 0
    for index, char in enumerate(text):
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "," and depth == 0:
            pieces.append(text[start:index].strip())
            start = index+1
    if text[start:].strip():
        pieces.append(text[start:].strip())
    return pieces


def printed_scopes(path):
    scopes = []
    declared = None
    for line in path.read_text().splitlines():
        if line.startswith("logical vars: [") and line.endswith("]"):
            declared = len(split_top_level(line[len("logical vars: ["):-1]))
        elif line.startswith("dimTerms: [") and line.endswith("]"):
            terms = split_top_level(line[len("dimTerms: ["):-1])
            scopes.append({"declared_logvar_count": declared, "dimension_count": len(terms),
                           "counting_dimension_count": sum(term.startswith("#(") for term in terms),
                           "terms": terms})
            declared = None
    return scopes


def main():
    a = Fraction(27, 10)
    z = 2*a**4 + 2*a**3
    correction = 2**6 * a**4
    odds = z/correction
    expected_pt = odds/(1+odds)
    quiet_rows = [json.loads(line) for line in
                  (ROOT/"pair-marginalized-no-constraint-scout/results.jsonl").read_text().splitlines()]
    reports = []
    cases = [("retained-f-lve", "lve", 2, "diagnostic-lve-n2-bounded"),
             ("retained-f-ljt", "ljt", 2, "diagnostic-ljt-n2-bounded"),
             ("offdiagonal-lve", "lve", 2, "diagnostic-offdiagonal-lve-n2-bounded")]
    cases += [("pair-no-constraint", "lve", n, f"diagnostic-pair-no-constraint-lve-n{n}")
              for n in (2, 3, 32)]
    for tag, engine, n, dirname in cases:
        folder = ROOT / dirname
        result = json.loads((folder/"result.json").read_text())
        scopes = printed_scopes(folder/"native-prefix.log")
        native = result["markers"].get("FS_DIAGNOSTIC_RESULT")
        snapshot_hashes_match = {}
        for stem, field in (("run_fs_diagnostics.snapshot.py", "runner_sha256"),
                            ("FsDiagnosticAdapter.snapshot.java", "adapter_sha256")):
            snapshot_hashes_match[stem] = hashlib.sha256((folder/stem).read_bytes()).hexdigest() == result[field]
        pair = tag == "pair-no-constraint"
        match = next((row for row in quiet_rows if pair and row["engine"] == engine
                      and row["n"] == n and row["model_sha256"] == result["model_sha256"]), None)
        target_log_odds = match["expected_log_odds"] if pair else math.log(float(odds))
        positive = bool(native and native["prob_true"] is not None and native["prob_false"] is not None
                        and native["prob_true"] > 0 and native["prob_false"] > 0)
        error = abs(math.log(native["prob_true"])-math.log(native["prob_false"])-target_log_odds) if positive else None
        validated = bool(positive and error <= 1e-10)
        stats = result["native_counters"]
        lifted = bool(validated and stats["opsPr"] == 0 and stats["opsSp"] == 0
                      and stats["opsCC"] > 0 and stats["opsSO"] == 1
                      and any("SummingOut(#(" in row["text"] for row in result["selected_operator_lines"]))
        reports.append({"engine": engine, "variant": tag, "n": n,
                        "native_counters": result["native_counters"],
                        "diagnostic_stop_reason": result["stop_reason"],
                        "native_api_result": native,
                        "correct_count_validated": validated,
                        "correct_count_rejected": bool(native and native["status"] == "ok" and not validated),
                        "native_failed_before_answer": bool(native and native["status"] == "error"),
                        "expected_original_z_exact": str(z) if not pair else None,
                        "expected_probe_true_exact": str(expected_pt) if not pair else "37/64" if n == 2 else None,
                        "expected_log_odds": target_log_odds, "log_odds_error": error,
                        "matching_quiet_model_hash_and_oracle": bool(match) if pair else None,
                        "explicit_grounding_observed": result["explicit_propositionalization_observed"],
                        "count_based_lifted_execution_observed": lifted,
                        "domain_liftability_theorem_established": False,
                        "printed_scope_observation_count": len(scopes),
                        "max_printed_factor_dimensions": max((s["dimension_count"] for s in scopes), default=None),
                        "max_printed_declared_logvars": max((s["declared_logvar_count"] for s in scopes), default=None),
                        "printed_scopes": scopes,
                        "complete_intermediate_arity_coverage": False,
                        "max_transient_factor_dimensions": None,
                        "source_snapshot_hashes_match_record": snapshot_hashes_match,
                        "timing_eligible": False})
    report = {"scope": "Observation-only diagnostics of the unchanged official binary, not runtime experiments",
              "analysis_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "current_owned_artifact_sha256": {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                  for name in ("FsDiagnosticAdapter.java", "GroundVerificationAdapter.java",
                               "run_fs_diagnostics.py", "test_fs_diagnostics.py", "analyze_fs_diagnostics.py",
                               "verify_ground_ve.py", "verify_signed_toy.py", "verify_ljt_alpha.py",
                               "signed-toy.blog", "DIAGNOSTICS.md", "DIAGNOSTIC-PLAN.md")},
              "runs": reports,
              "larger_retained_f_diagnostics": "Not attempted after n2 non-completion/rejected answer",
              "basic_signed_toy": json.loads((ROOT/"signed-toy-control/result.json").read_text()),
              "official_ground_ve_controls": json.loads((ROOT/"ground-ve-control/result.json").read_text()),
              "ljt_alpha1_control": json.loads((ROOT/"pair-no-constraint-ljt-alpha1-control/result.json").read_text()),
              "caveats": ["Native counters increment on operation entry, not successful completion.",
                          "A zero Propositionalization count is not proof of domain-liftability.",
                          "Verbose diagnostics and extra read-only observations may change identity-hash/tie-order choices; their statuses do not replace the separate silent timing runs.",
                          "Printed factor scopes are partial observations, not peak transient factor sizes.",
                          "LVE was stopped by a diagnostic log-size cap, not classified as a 30-second inference timeout."]}
    output = ROOT / "diagnostic-observed-scopes.json"
    output.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({"output": str(output), "runs": [{key: row[key] for key in
          ("engine", "explicit_grounding_observed", "correct_count_rejected", "max_printed_factor_dimensions",
           "count_based_lifted_execution_observed", "log_odds_error", "source_snapshot_hashes_match_record")} for row in reports]}))


if __name__ == "__main__":
    _migration.historical_only()
