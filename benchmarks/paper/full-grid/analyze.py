#!/usr/bin/env python3
"""Validate complete-grid BP diagnostics; never import the numerical solver.

All reported timings describe explicitly named successful cohorts.  Missing and
failed slots remain in the coverage census and never receive fabricated times.
The earlier 84-case pilot is neither an input nor a fallback for this program.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
from typing import Any


PROTOCOLS = ("cold", "tree-reuse", "cell-graph-reuse")
STAGES = ("logical_compile", "cell_compile", "tree_search", "local_tables",
          "plan_materialization", "dp")
TERMINAL_STATUSES = frozenset(("ok", "timeout", "memory", "error",
                               "not-applicable", "unsupported", "seed-error",
                               "seed-timeout", "seed-memory"))
NUMERIC_ATTEMPT_STATUSES = frozenset(("ok", "timeout", "memory", "error", "postprocessing-timeout"))
REPETITIONS = 3
FROZEN_HELPER_SHA256 = "6c909a633128e078150fb444118acd373a81ccb6bd0df872805fd61688c9a290"
CACHE_COUNTERS = ("tree_calls", "tree_cache_hits", "tree_cache_misses",
                  "template_structural_cache_calls", "template_structural_cache_hits",
                  "template_structural_cache_misses")
DP_COUNTERS = ("evaluated_nodes", "materialized_states", "join_state_pairs",
               "zero_kernel_pairs", "independent_root_states", "estimated_states",
               "estimated_join_pairs")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def is_sha(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-7, abs_tol=1e-8)


def distribution(values: list[float]) -> dict[str, Any]:
    return {"count": len(values),
            "median": statistics.median(values) if values else None,
            "min": min(values) if values else None,
            "max": max(values) if values else None}


def catalog_index(catalog: dict[str, Any]) -> dict[str, dict[str, Any]]:
    cases = catalog.get("cases")
    if not isinstance(cases, list):
        raise ValueError("catalog.cases must be a list")
    index: dict[str, dict[str, Any]] = {}
    for case in cases:
        key = case.get("case_key")
        if not isinstance(key, str) or not key or key in index:
            raise ValueError("catalog case keys must be nonempty and unique")
        if (not isinstance(case.get("family"), str)
                or type(case.get("domain_size")) is not int
                or case["domain_size"] < 0):
            raise ValueError(f"invalid catalog case: {key}")
        index[key] = case
    if len(index) != catalog.get("expected_case_count"):
        raise ValueError("catalog expected_case_count differs from actual cases")
    actual: dict[str, list[int]] = defaultdict(list)
    for case in cases:
        actual[case["family"]].append(case["domain_size"])
    expected = {row["family"]: row["domains"] for row in catalog.get("families", [])}
    if len(expected) != catalog.get("expected_family_count") or set(actual) != set(expected):
        raise ValueError("catalog family counts/names do not match")
    for name, domains in actual.items():
        if len(domains) != len(set(domains)) or sorted(domains) != expected[name]:
            raise ValueError(f"catalog grid mismatch for {name}")
    return index


def expected_slots(index: dict[str, dict[str, Any]]) -> set[tuple[str, str, int]]:
    return {(key, protocol, repetition) for key in index
            for protocol in PROTOCOLS for repetition in range(REPETITIONS)}


def slot_key(row: dict[str, Any]) -> tuple[str, str, int]:
    return (row.get("case_key"), row.get("protocol"), row.get("repetition"))


def component_signature(row: dict[str, Any], kind: str) -> tuple:
    components = row.get("components", [])
    if kind == "widths":
        return tuple(sorted((item["ordinary_binary_widths"]["p"],
                             item["ordinary_binary_widths"]["d"],
                             item["ordinary_binary_widths"]["q"]) for item in components))
    if kind == "graphs":
        return tuple(sorted(item["scalar_graph_sha256"] for item in components))
    return tuple(sorted((item["scalar_graph_sha256"], item["tree_sha256"])
                        for item in components))


def validate_components(row: dict[str, Any]) -> list[str]:
    errors = []
    if not isinstance(row.get("components"), list):
        return ["missing components list"]
    for number, component in enumerate(row["components"]):
        try:
            width = component["ordinary_binary_widths"]
            p, d, q, nodes = (width[key] for key in ("p", "d", "q", "nodes"))
            if any(type(value) is not int or value < 0 for value in (p, d, q, nodes)):
                raise ValueError("noninteger/negative width")
            if p != component["p"] or nodes != max(0, 2 * p - 1):
                raise ValueError("inconsistent p or binary node count")
            if ((p == 0 and (d or q)) or (p == 1 and (d != 1 or q != 0))
                    or (p >= 2 and not (1 <= d <= q <= min(2 * d, p)))):
                raise ValueError("ordinary binary width bounds fail")
            if any(not is_sha(component.get(key))
                   for key in ("scalar_graph_sha256", "tree_sha256")):
                raise ValueError("missing/invalid graph or tree SHA-256")
        except (KeyError, TypeError, ValueError) as error:
            errors.append(f"component {number}: {error}")
    return errors


def validate_success(row: dict[str, Any], *, census: bool = False) -> list[str]:
    """Validate effective times, including the one charged seed preparation."""
    errors = validate_components(row)
    for name in ("current_problem_key_sha256", "current_cardinality_constraints_sha256"):
        if not is_sha(row.get(name)):
            errors.append(f"missing/invalid {name}")
    if census:
        if row.get("result_sha256") is not None or row.get("actual_dp_stats"):
            errors.append("structural census contains a numerical result or DP statistics")
        return errors
    total = row.get("effective_total_s")
    residual = row.get("effective_residual_s")
    stages = row.get("effective_stages_s")
    if not is_number(total) or total < 0 or not is_number(residual):
        errors.append("effective total/residual must be finite and nonnegative")
    elif (not isinstance(stages, dict)
          or any(not is_number(stages.get(stage)) or stages[stage] < -1e-9 for stage in STAGES)):
        errors.append("effective exclusive stages are missing/invalid")
    elif set(stages) != set(STAGES) or residual < -max(1e-8, total * 1e-7) or not close(total, sum(stages.values()) + residual):
        errors.append("effective exclusive stages plus residual do not equal effective total")
    if not is_sha(row.get("result_sha256")):
        errors.append("missing/invalid exact-result SHA-256")
    return errors


def case_protocol_summary(rows: list[dict[str, Any]], errors: list[str]) -> dict[str, Any]:
    statuses = Counter(row.get("status", "invalid") for row in rows)
    successes = [row for row in rows if row.get("status") == "ok" and not row.get("validation_errors")]
    all_success = len(rows) == REPETITIONS and len(successes) == REPETITIONS
    if all_success and len({row["result_sha256"] for row in successes}) != 1:
        errors.append("exact result differs across repetitions")
        all_success = False
    if all_success and len({row["current_problem_key_sha256"] for row in successes}) != 1:
        errors.append("current problem differs across repetitions")
        all_success = False
    if all_success and len({row["current_cardinality_constraints_sha256"] for row in successes}) != 1:
        errors.append("current cardinality constraints differ across repetitions")
        all_success = False
    if all_success and len({component_signature(row, "trees") for row in successes}) != 1:
        errors.append("graph/tree differs across repetitions")
        all_success = False
    return {
        "statuses": dict(sorted(statuses.items())),
        "observed_slots": len(rows), "pending_slots": REPETITIONS - len(rows),
        "valid_successful_repetitions": len(successes), "all_three_successful": all_success,
        "median_effective_total_s": statistics.median(row["effective_total_s"] for row in successes) if all_success else None,
        "median_effective_stages_s": {stage: statistics.median(row["effective_stages_s"][stage] for row in successes) for stage in STAGES} if all_success else None,
        "result_sha256": successes[0]["result_sha256"] if all_success else None,
        "current_problem_key_sha256": successes[0]["current_problem_key_sha256"] if all_success else None,
        "current_cardinality_constraints_sha256": successes[0]["current_cardinality_constraints_sha256"] if all_success else None,
        "median_actual_dp_work": {counter: statistics.median(sum(stat[counter] for stat in row["actual_dp_stats"]) for row in successes)
                                  for counter in DP_COUNTERS
                                  if all_success and all(isinstance(row.get("actual_dp_stats"), list)
                                                        and all(counter in stat for stat in row["actual_dp_stats"]) for row in successes)},
    }


def aggregate_stages(cases: list[dict[str, Any]], protocol: str) -> dict[str, Any]:
    """Only medians of three valid successes; no resource-limit imputation."""
    selected = [case["protocols"][protocol] for case in cases
                if case["protocols"][protocol]["all_three_successful"]]
    wall = sum(item["median_effective_total_s"] for item in selected)
    result = {"cohort": "cases with three valid successful repetitions in this protocol",
              "case_count": len(selected), "catalog_case_count": len(cases),
              "sum_per_case_median_effective_total_s": wall, "stages": {}}
    for stage in STAGES:
        values = [item["median_effective_stages_s"][stage] for item in selected]
        fractions = [value / item["median_effective_total_s"]
                     for value, item in zip(values, selected) if item["median_effective_total_s"] > 0]
        result["stages"][stage] = {"per_case_fraction": distribution(fractions),
                                   "sum_per_case_median_s": sum(values),
                                   "totals_weighted_fraction": sum(values) / wall if wall else None}
    return result


def series_comparison(keys: list[str], protocol: str,
                      grouped: dict[tuple[str, str], list[dict[str, Any]]],
                      cases: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """An ascending prefix includes the first domain and hence its seed cost."""
    successful = [key for key in keys if cases[key]["paired_success"].get(protocol, False)]
    prefix = []
    for key in keys:
        if key not in successful:
            break
        prefix.append(key)

    def cohort(selected: list[str], label: str) -> dict[str, Any]:
        totals = {name: [sum(next(row["effective_total_s"]
                                     for row in grouped[(key, name)] if row["repetition"] == repetition)
                               for key in selected) for repetition in range(REPETITIONS)]
                  for name in ("cold", protocol)} if selected else {"cold": [], protocol: []}
        medians = {name: statistics.median(value) if value else None for name, value in totals.items()}
        denominator = medians[protocol]
        return {"cohort": label, "case_count": len(selected), "case_keys": selected,
                "series_totals_by_repetition_s": totals, "median_series_total_s": medians,
                "amortized_mean_cost_s": {name: value / len(selected) if selected else None for name, value in medians.items()},
                "cold_over_reuse_ratio_of_median_series_totals": medians["cold"] / denominator if denominator and medians["cold"] is not None else None,
                "setup_policy": "reuse seed preparation is included once in the first effective call"}

    return {"complete_series": cohort(keys, "complete historical family grid") if len(successful) == len(keys) else None,
            "common_successful_prefix": cohort(prefix, "ascending common-success prefix, stopping at the first nonpaired-success case"),
            "paired_success_case_count": len(successful), "catalog_case_count": len(keys)}


def width_census(keys: list[str], widths: dict[str, dict[str, Any]]) -> dict[str, Any]:
    good = [widths[key] for key in keys if key in widths and widths[key].get("status") == "ok"
            and not widths[key].get("validation_errors")]
    complete = len(good) == len(keys)
    components = [item for row in good for item in row["components"]]
    return {"catalog_case_count": len(keys), "valid_successful_cases": len(good), "complete": complete,
            "status_counts": dict(Counter(widths[key].get("status", "invalid") if key in widths else "pending" for key in keys)),
            "components_per_case": distribution([len(row["components"]) for row in good]),
            "ordinary_binary_widths": {name: distribution([item["ordinary_binary_widths"][name] for item in components]) for name in ("p", "d", "q")},
            "max_per_component": {name: max((item["ordinary_binary_widths"][name] for item in components), default=None) for name in ("p", "d", "q")},
            "implementation_macro_diagnostics": {name: distribution([item[name] for item in components if type(item.get(name)) is int]) for name in ("implementation_bp_width", "implementation_join_width")},
            "current_problem_key_count": len({row["current_problem_key_sha256"] for row in good}),
            "current_cardinality_constraint_key_count": len({row["current_cardinality_constraints_sha256"] for row in good}),
            "all_observed_widths_identical": len({component_signature(row, "widths") for row in good}) == 1 if good else None,
            "widths_invariant_across_entire_grid": len({component_signature(row, "widths") for row in good}) == 1 if complete else None,
            "graphs_invariant_across_entire_grid": len({component_signature(row, "graphs") for row in good}) == 1 if complete else None,
            "trees_invariant_across_entire_grid": len({component_signature(row, "trees") for row in good}) == 1 if complete else None}


def observed_scaling(keys: list[str], protocol: str, cases: dict[str, dict[str, Any]]) -> dict[str, Any]:
    selected = [cases[key] for key in keys if cases[key]["protocols"][protocol]["all_three_successful"]]
    result = {"cohort": "observed all-three-successful cases, not censored/failed tails",
              "successful_domains": [item["domain_size"] for item in selected],
              "endpoint_dp_log_log_slope": None,
              "interpretation": "descriptive endpoint slope only; neither a fitted complexity exponent nor a causal effect of q, especially for macro execution"}
    if len(selected) >= 2:
        first, last = selected[0], selected[-1]
        left, right = (item["protocols"][protocol]["median_effective_stages_s"]["dp"] for item in (first, last))
        if left > 0 and right > 0 and last["domain_size"] > first["domain_size"] > 0:
            result["endpoint_dp_log_log_slope"] = math.log(right / left) / math.log(last["domain_size"] / first["domain_size"])
    return result


def analyze_records(catalog: dict[str, Any], timing_rows: list[dict[str, Any]],
                    census_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Analyze normalized records. Loader errors are added by the command line."""
    index = catalog_index(catalog)
    expected = expected_slots(index)
    observed: dict[tuple[str, str, int], dict[str, Any]] = {}
    widths: dict[str, dict[str, Any]] = {}
    issues: list[str] = []
    for original in timing_rows:
        row = dict(original)
        if (not isinstance(row.get("case_key"), str) or not isinstance(row.get("protocol"), str)
                or type(row.get("repetition")) is not int):
            issues.append("timing slot has invalid case/protocol/repetition types")
            continue
        key = slot_key(row)
        if key not in expected:
            issues.append(f"unexpected timing slot {key!r}")
            continue
        if key in observed:
            issues.append(f"duplicate timing slot {key!r}")
            continue
        case = index[key[0]]
        row_errors = list(row.get("loader_validation_errors", []))
        if row.get("family") != case["family"] or row.get("domain_size") != case["domain_size"]:
            row_errors.append("timing family/domain differs from catalog")
        if row.get("status") not in TERMINAL_STATUSES | {"postprocessing-timeout", "startup-timeout"}:
            row_errors.append("unknown/nonterminal timing status")
        if row.get("status") == "ok":
            row_errors += validate_success(row)
        row["validation_errors"] = row_errors
        issues.extend(f"{key}: {error}" for error in row_errors)
        observed[key] = row
    for original in census_rows:
        row = dict(original)
        key = row.get("case_key")
        if not isinstance(key, str) or key not in index or key in widths:
            issues.append(f"unexpected/duplicate structural census case {key!r}")
            continue
        row_errors = []
        if row.get("family") != index[key]["family"] or row.get("domain_size") != index[key]["domain_size"]:
            row_errors.append("census family/domain differs from catalog")
        if row.get("status") == "ok":
            row_errors += validate_success(row, census=True)
        elif (row.get("status") not in TERMINAL_STATUSES
              and not str(row.get("status", "")).startswith("not-run-after-family-")):
            row_errors.append("unknown/nonterminal census status")
        row["validation_errors"] = row_errors
        issues.extend(f"census {key}: {error}" for error in row_errors)
        widths[key] = row
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for (key, protocol, _), row in observed.items():
        grouped[(key, protocol)].append(row)
    cases: dict[str, dict[str, Any]] = {}
    for key, metadata in index.items():
        item = {"case_key": key, "family": metadata["family"], "domain_size": metadata["domain_size"],
                "protocols": {}, "paired_success": {}, "cold_over_reuse_ratio": {}, "issues": []}
        if key in widths and widths[key].get("status") == "ok" and not widths[key].get("validation_errors"):
            for protocol in PROTOCOLS:
                for row in grouped[(key, protocol)]:
                    if row.get("status") == "ok" and not row.get("validation_errors"):
                        if (component_signature(row, "trees") != component_signature(widths[key], "trees")
                                or row["current_problem_key_sha256"] != widths[key]["current_problem_key_sha256"]
                                or row["current_cardinality_constraints_sha256"] != widths[key]["current_cardinality_constraints_sha256"]):
                            error = f"{protocol}: graph/tree/current problem/constraints differ from structural census"
                            item["issues"].append(error)
                            row["validation_errors"].append(error)
        for protocol in PROTOCOLS:
            errors: list[str] = []
            item["protocols"][protocol] = case_protocol_summary(grouped[(key, protocol)], errors)
            item["issues"].extend(f"{protocol}: {error}" for error in errors)
        for protocol in PROTOCOLS[1:]:
            left, right = item["protocols"]["cold"], item["protocols"][protocol]
            pair = left["all_three_successful"] and right["all_three_successful"]
            if pair and (left["result_sha256"] != right["result_sha256"]
                         or left["current_problem_key_sha256"] != right["current_problem_key_sha256"]
                         or left["current_cardinality_constraints_sha256"] != right["current_cardinality_constraints_sha256"]
                         or component_signature(grouped[(key, "cold")][0], "trees") != component_signature(grouped[(key, protocol)][0], "trees")):
                item["issues"].append(f"{protocol}: current problem/answer differs from cold")
                pair = False
            item["paired_success"][protocol] = pair
            item["cold_over_reuse_ratio"][protocol] = left["median_effective_total_s"] / right["median_effective_total_s"] if pair and right["median_effective_total_s"] else None
        item["structural_census"] = ({"status": widths[key]["status"],
                                       "validation_errors": widths[key].get("validation_errors", []),
                                       "components": widths[key].get("components", []),
                                       "current_problem_key_sha256": widths[key].get("current_problem_key_sha256"),
                                       "current_cardinality_constraints_sha256": widths[key].get("current_cardinality_constraints_sha256")}
                                      if key in widths else {"status": "pending", "components": []})
        issues.extend(f"{key}: {error}" for error in item["issues"])
        cases[key] = item
    families = {}
    for family in catalog["families"]:
        keys = sorted((key for key in index if index[key]["family"] == family["family"]), key=lambda key: index[key]["domain_size"])
        families[family["family"]] = {
            "domains": family["domains"], "case_count": len(keys),
            "coverage_by_protocol": {protocol: dict(Counter(observed[(key, protocol, rep)].get("status", "invalid") if (key, protocol, rep) in observed else "pending" for key in keys for rep in range(REPETITIONS))) for protocol in PROTOCOLS},
            "width_census": width_census(keys, widths),
            "successful_stage_cohorts": {protocol: aggregate_stages([cases[key] for key in keys], protocol) for protocol in PROTOCOLS},
            "observed_dp_scaling": {protocol: observed_scaling(keys, protocol, cases) for protocol in PROTOCOLS},
            "reuse_comparisons": {protocol: series_comparison(keys, protocol, grouped, cases) for protocol in PROTOCOLS[1:]}}
    status_counts = Counter(row["status"] for row in observed.values())
    status_counts["pending"] = len(expected) - len(observed)
    known_statuses = TERMINAL_STATUSES | {"postprocessing-timeout", "startup-timeout"}
    terminal_count = sum(row["status"] in known_statuses for row in observed.values())
    cache_audit = {}
    for protocol in PROTOCOLS:
        good = [row for row in observed.values() if row["protocol"] == protocol and row["status"] == "ok" and not row.get("validation_errors")]
        groups = {"all_successful_records": good,
                  "later_successful_records": [row for row in good if row["domain_size"] != min(catalog_family["domains"][0] for catalog_family in catalog["families"] if catalog_family["family"] == row["family"])]}
        cache_audit[protocol] = {name: {"record_count": len(values),
                                      "explicit_counter_sums": {counter: sum(row[counter] for row in values) if all(counter in row for row in values) else None for counter in CACHE_COUNTERS},
                                      "explicit_seed_available_count": sum(row.get("reuse_seed_available") is True for row in values),
                                      "explicit_unseeded_fallback_count": sum(row.get("unseeded_fallback") is True for row in values),
                                      "explicit_unexpected_first_seed_cache_miss_count": sum(row.get("unexpected_first_seed_cache_miss") is True for row in values)}
                                 for name, values in groups.items()}
    return {"schema_version": 1, "scope": "complete historical paper grid, BP-DP only",
            "catalog_id": catalog.get("catalog_id"), "protocols": list(PROTOCOLS), "repetitions": REPETITIONS,
            "validation": {"ok": not issues, "issues": issues},
            "coverage": {"families": len(families), "cases": len(index), "expected_numeric_slots": len(expected),
                         "observed_record_slots": len(observed), "observed_terminal_slots": terminal_count, "pending_slots": len(expected) - len(observed),
                         "status_counts": dict(sorted(status_counts.items())),
                         "all_slots_terminal": terminal_count == len(expected),
                         "numeric_calls_attempted": sum(row["status"] in NUMERIC_ATTEMPT_STATUSES and row.get("failed_phase") != "seed_preparation" for row in observed.values()),
                         "seed_preparation_failures": sum(row.get("failed_phase") == "seed_preparation" for row in observed.values()),
                         "all_numeric_calls_attempted": len(observed) == len(expected) and all(row["status"] in NUMERIC_ATTEMPT_STATUSES and row.get("failed_phase") != "seed_preparation" for row in observed.values()),
                         "by_protocol": {protocol: dict(Counter(observed[(key, protocol, rep)].get("status", "invalid") if (key, protocol, rep) in observed else "pending" for key in index for rep in range(REPETITIONS))) for protocol in PROTOCOLS}},
            "structural_census": width_census(list(index), widths),
            "cache_observations": cache_audit,
            "stage_fractions_by_successful_cohort": {protocol: aggregate_stages(list(cases.values()), protocol) for protocol in PROTOCOLS},
            "paired_success_per_case_ratios": {protocol: {"cohort": "same case/source/result, three successful repetitions in both protocols", "ratio_of_per_case_medians": distribution([case["cold_over_reuse_ratio"][protocol] for case in cases.values() if case["cold_over_reuse_ratio"][protocol] is not None])} for protocol in PROTOCOLS[1:]},
            "families": families, "cases": list(cases.values()),
            "caveats": ["Failures and pending slots remain in coverage; no duration is imputed for them.",
                        "Stage fractions and speed ratios describe explicitly successful cohorts, not the entire grid when failures/pending exist.",
                        "Complete-family amortization requires every domain to succeed three times in both compared protocols.",
                        "Common-success prefixes stop at the first unmatched domain and include first-domain preparation exactly once.",
                        "First-domain-seeded reuse has no adaptive child-to-parent cache transfer; hit claims require observed counters.",
                        "Ordinary binary widths are distinct from implementation macro diagnostics.",
                        "Observed DP endpoint slopes/counters are descriptive, not proofs that q causes measured runtime scaling.",
                        "The earlier 84-case pilot is not pooled with these full-grid diagnostics.",
                        "Retained FastWFOMC/Incremental3 data use the historical cold-stop policy and are not newly rerun."]}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_document(path: Path, issues: list[str]) -> dict[str, Any] | None:
    try:
        value = read_json(path)
        if not isinstance(value, dict):
            raise ValueError("document is not an object")
        return value
    except (OSError, ValueError) as error:
        issues.append(f"invalid JSON document {path}: {error}")
        return None


def read_jsonl(path: Path, issues: list[str], warnings: list[str]) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    data = path.read_text(encoding="utf-8")
    lines = data.splitlines()
    rows = []
    for number, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("record is not an object")
            rows.append(row)
        except (ValueError, json.JSONDecodeError) as error:
            # A running append-only job may be observed between write/fsync.
            message = f"{path}:{number}: {error}"
            if number == len(lines) and not data.endswith("\n"):
                warnings.append("unfinished final checkpoint: " + message)
            else:
                issues.append("invalid JSONL checkpoint: " + message)
    return rows


def provenance_errors(provenance: Any) -> list[str]:
    if not isinstance(provenance, dict):
        return ["missing provenance"]
    errors = []
    if provenance.get("harness_sha256") != FROZEN_HELPER_SHA256:
        errors.append("frozen v2 instrumentation hash differs")
    if not is_sha(provenance.get("git_sha")) and not (isinstance(provenance.get("git_sha"), str) and len(provenance["git_sha"]) == 40):
        errors.append("missing git commit")
    if not isinstance(provenance.get("file_sha256"), dict) or not provenance["file_sha256"]:
        errors.append("missing measured source hashes")
    elif any(not is_sha(value) for value in provenance["file_sha256"].values()):
        errors.append("invalid measured source hash")
    external = provenance.get("external_solver")
    keys = ("GANAK", "resolved_binary", "binary_sha256", "version", "version_returncode",
            "LD_LIBRARY_PATH", "PATH", "PYTHONHASHSEED")
    if not isinstance(external, dict) or any(key not in external for key in keys):
        errors.append("missing corrected GANAK environment provenance")
    elif (external.get("error") or not external["resolved_binary"]
          or not is_sha(external["binary_sha256"]) or external["version_returncode"] != 0):
        errors.append("GANAK binary preflight failed or binary hash is missing")
    return errors


def semantic_provenance(provenance: dict[str, Any]) -> dict[str, Any]:
    return {key: provenance.get(key) for key in ("git_sha", "git_diff_sha256", "file_sha256",
                                                "harness_sha256", "python", "dependency_versions",
                                                "external_solver")}


def normalize_timing(row: dict[str, Any]) -> dict[str, Any]:
    result = dict(row)
    # schema3 already merges first preparation into these measured fields.
    result["effective_total_s"] = row.get("wall_total_s")
    result["effective_stages_s"] = row.get("exclusive_stages_s")
    result["effective_residual_s"] = row.get("residual_s")
    return result


def accounting_errors(value: Any) -> list[str]:
    if not isinstance(value, dict):
        return ["missing accounting object"]
    wall, stages, residual = value.get("wall_total_s"), value.get("exclusive_stages_s"), value.get("residual_s")
    if (not is_number(wall) or wall < 0 or not is_number(residual)
            or not isinstance(stages, dict) or set(stages) != set(STAGES)
            or any(not is_number(stages[stage]) or stages[stage] < -1e-9 for stage in STAGES)):
        return ["invalid accounting total/stages/residual"]
    if residual < -max(1e-8, wall * 1e-7) or not close(wall, sum(stages.values()) + residual):
        return ["accounting stages plus residual do not equal wall"]
    if not is_number(value.get("accounted_plus_residual_s")) or not close(wall, value["accounted_plus_residual_s"]):
        return ["accounted_plus_residual_s differs from wall"]
    calls = value.get("stage_calls")
    if not isinstance(calls, dict) or set(calls) != set(STAGES) or any(type(calls[stage]) is not int or calls[stage] < 0 for stage in STAGES):
        return ["invalid stage call counts"]
    return []


def cache_errors(row: dict[str, Any]) -> list[str]:
    if any(type(row.get(key)) is not int or row[key] < 0 for key in CACHE_COUNTERS):
        return ["missing/noninteger/negative cache counters"]
    errors = []
    if row["tree_calls"] != row["tree_cache_hits"] + row["tree_cache_misses"]:
        errors.append("tree cache calls != hits + misses")
    if row["template_structural_cache_calls"] != row["template_structural_cache_hits"] + row["template_structural_cache_misses"]:
        errors.append("structural cache calls != hits + misses")
    if row.get("protocol") == "cold" and (row["tree_cache_hits"] or row["template_structural_cache_calls"]):
        errors.append("cold record contains inherited cache hits/calls")
    return errors


def load_timing_results(directory: Path, catalog: dict[str, Any], expected_runner_sha: str) -> tuple[list[dict], dict, list[str], list[str]]:
    index = catalog_index(catalog)
    issues: list[str] = []
    warnings: list[str] = []
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        return [], {"manifest": None, "jobs": [], "seed_preparations": []}, ["missing numerical-run manifest"], []
    manifest = read_document(manifest_path, issues)
    if manifest is None:
        return [], {"manifest": None, "jobs": [], "seed_preparations": []}, issues, warnings
    grid = {item["family"]: item["domains"] for item in catalog["families"]}
    if (manifest.get("schema_version") != 3 or manifest.get("repetitions") != REPETITIONS
            or len(manifest.get("protocols", [])) != len(PROTOCOLS)
            or set(manifest.get("protocols", [])) != set(PROTOCOLS)
            or len(manifest.get("families", [])) != len(grid)
            or set(manifest.get("families", [])) != set(grid)
            or manifest.get("actual_domain_grids") != grid
            or manifest.get("expected_numeric_calls") != len(index) * REPETITIONS * len(PROTOCOLS)
            or manifest.get("domains_override_smoke_test_only") is not None):
        issues.append("numerical manifest is not the exact full paper grid / three protocols / three repetitions")
    if manifest.get("full_grid_script_sha256") != expected_runner_sha:
        issues.append("numerical manifest runner hash differs from audited runner source")
    if manifest.get("frozen_v2_sha256") != FROZEN_HELPER_SHA256:
        issues.append("numerical manifest frozen instrumentation hash differs")
    if manifest.get("timeout_s") != 300 or manifest.get("memory_gib") != 4:
        issues.append("numerical manifest limits differ from 300 seconds / 4 GiB")
    issues += ["numerical manifest: " + message for message in provenance_errors(manifest.get("source_provenance"))]
    rows: list[dict] = []
    jobs: list[dict] = []
    preparations: list[dict] = []
    provenances: list[dict] = [manifest["source_provenance"]] if isinstance(manifest.get("source_provenance"), dict) else []
    known_paths = set()
    for family, domains in grid.items():
        keys = [key for key in index if index[key]["family"] == family]
        keys.sort(key=lambda key: index[key]["domain_size"])
        for protocol in PROTOCOLS:
            for repetition in range(REPETITIONS):
                jobdir = directory / family / protocol / f"r{repetition}"
                sample_path, meta_path = jobdir / "samples.jsonl", jobdir / "metadata.json"
                known_paths.add(sample_path.resolve())
                raw = read_jsonl(sample_path, issues, warnings)
                metadata = read_document(meta_path, issues) if meta_path.exists() else None
                if metadata is None:
                    if raw:
                        issues.append(f"{jobdir}: numerical samples have no metadata")
                    jobs.append({"family": family, "protocol": protocol, "repetition": repetition,
                                 "state": "pending" if not raw else "invalid", "observed_slots": len(raw)})
                    continue
                label = f"{family}/{protocol}/r{repetition}"
                errors = []
                if (metadata.get("schema_version") != 3 or metadata.get("family") != family
                        or metadata.get("protocol") != protocol or metadata.get("repetition") != repetition
                        or metadata.get("domains") != domains or metadata.get("case_keys") != keys):
                    errors.append("metadata identity/grid differs from catalog/path")
                problem_keys = metadata.get("problem_key_sha256", [])
                constraint_keys = metadata.get("cardinality_constraint_key_sha256", [])
                if len(problem_keys) != len(keys) or any(not is_sha(value) for value in problem_keys):
                    errors.append("metadata current problem hashes are invalid")
                if len(constraint_keys) != len(keys) or any(not is_sha(value) for value in constraint_keys):
                    errors.append("metadata current cardinality constraint hashes are invalid")
                if metadata.get("full_grid_script_sha256") != expected_runner_sha:
                    errors.append("metadata runner hash differs")
                if metadata.get("timeout_s_per_call") != 300 or metadata.get("memory_gib_per_call") != 4:
                    errors.append("metadata per-call resource limits differ")
                errors += provenance_errors(metadata.get("provenance"))
                if isinstance(metadata.get("provenance"), dict):
                    provenances.append(metadata["provenance"])
                job_preps = []
                for prep_path in sorted(jobdir.glob("seed-preparation-*.json")):
                    prep = read_document(prep_path, issues)
                    if prep is None:
                        continue
                    prep_errors = accounting_errors(prep.get("accounting"))
                    if type(prep.get("operational_resume_preparation")) is not bool:
                        prep_errors.append("missing operational resume flag")
                    errors.extend(f"{prep_path.name}: {error}" for error in prep_errors)
                    entry = {"family": family, "protocol": protocol, "repetition": repetition,
                             "path": str(prep_path.resolve()), "sha256": sha256(prep_path),
                             "operational_resume_preparation": prep.get("operational_resume_preparation"),
                             "wall_total_s": prep.get("accounting", {}).get("wall_total_s"),
                             "validation_errors": prep_errors}
                    preparations.append(entry)
                    job_preps.append(prep)
                charged_preps = [prep for prep in job_preps if prep.get("operational_resume_preparation") is False]
                if len(charged_preps) > 1:
                    errors.append("more than one non-resume seed preparation")
                for value in raw:
                    row = normalize_timing(value)
                    row_errors = list(errors)
                    if (row.get("family") != family or row.get("protocol") != protocol
                            or row.get("repetition") != repetition):
                        row_errors.append("sample identity differs from directory")
                    n = row.get("domain_size")
                    if n in domains and len(problem_keys) == len(keys) and row.get("failed_phase") != "seed_preparation":
                        if row.get("current_problem_key_sha256") != problem_keys[domains.index(n)]:
                            row_errors.append("sample current problem differs from metadata")
                    if n in domains and len(constraint_keys) == len(keys):
                        if row.get("current_cardinality_constraints_sha256") != constraint_keys[domains.index(n)]:
                            row_errors.append("sample current cardinality constraints differ from metadata")
                    charge = row.get("charged_seed_preparation_s", 0)
                    if not is_number(charge) or charge < 0:
                        row_errors.append("invalid charged seed preparation time")
                    elif (protocol == "cold" or n != domains[0]) and charge != 0:
                        row_errors.append("seed preparation charged outside first reused domain")
                    if row.get("status") == "ok":
                        row_errors += accounting_errors(row)
                        row_errors += cache_errors(row)
                        if not isinstance(row.get("actual_dp_stats"), list):
                            row_errors.append("successful record lacks explicit actual DP statistics list")
                        elif any(not isinstance(stat, dict) or any(type(stat[key]) is not int or stat[key] < 0 for key in DP_COUNTERS if key in stat) for stat in row["actual_dp_stats"]):
                            row_errors.append("invalid actual DP counters")
                        child = row.get("child_solver_wall_s")
                        if not is_number(child) or child < 0 or not is_number(charge) or not close(row["wall_total_s"], child + charge):
                            row_errors.append("effective wall != child solve + once-charged seed preparation")
                        if protocol != "cold" and (row.get("seed_preparation_succeeded") is True or charge > 0) and n == domains[0]:
                            if not charged_preps or not close(charge, charged_preps[0]["accounting"]["wall_total_s"]):
                                row_errors.append("first warm call does not match its saved seed accounting")
                        if protocol != "cold" and n != domains[0] and row.get("reuse_seed_available") is True:
                            miss = bool(row.get("tree_cache_misses") or row.get("template_structural_cache_misses"))
                            if row.get("unexpected_first_seed_cache_miss") != miss:
                                row_errors.append("later first-seed cache-miss flag disagrees with counters")
                    else:
                        if row.get("wall_total_s") is not None or row.get("result_sha256") is not None:
                            row_errors.append("failed call reports a completed solve time or answer")
                    row["loader_validation_errors"] = row_errors
                    rows.append(row)
                issues.extend(f"{label}: {error}" for error in errors)
                done_path = jobdir / "done.json"
                done = read_document(done_path, issues) if done_path.exists() else None
                if done is not None and (done.get("status") != "complete" or done.get("samples") != len(raw)
                                         or len(raw) != len(domains)):
                    issues.append(f"{label}: done checkpoint disagrees with domain/sample count")
                jobs.append({"family": family, "protocol": protocol, "repetition": repetition,
                             "state": "complete" if done is not None else "running-or-stopped",
                             "observed_slots": len(raw), "expected_slots": len(domains),
                             "metadata_sha256": sha256(meta_path), "samples_sha256": sha256(sample_path) if sample_path.exists() else None,
                             "provenance_fingerprint": fingerprint(semantic_provenance(metadata.get("provenance", {})))})
    extra = [str(path) for path in directory.glob("*/*/r*/samples.jsonl") if path.resolve() not in known_paths]
    if extra:
        issues.append("unexpected sample files outside catalog jobs: " + ", ".join(extra))
    unique_provenance = {fingerprint(semantic_provenance(value)): semantic_provenance(value) for value in provenances}
    if len(unique_provenance) > 1:
        issues.append("numerical jobs do not share one measured source/environment provenance")
    operational = [item["wall_total_s"] for item in preparations if item["operational_resume_preparation"] is True and is_number(item["wall_total_s"])]
    return rows, {"manifest": manifest, "manifest_sha256": sha256(manifest_path), "jobs": jobs,
                  "seed_preparations": preparations, "semantic_provenances": list(unique_provenance.values()),
                  "operational_resume_preparation_s": {"sum": sum(operational), **distribution(operational)},
                  "restart_cost_policy": "first seed is charged in the first effective row; operational resume preparation is separately recorded, not silently included in row totals"}, issues, warnings


def load_census(path: Path, catalog_path: Path) -> tuple[list[dict], dict, list[str]]:
    directory = path if path.is_dir() else path.parent
    aggregate_path = directory / "census.json" if path.is_dir() else path
    issues: list[str] = []
    provenance = None
    if aggregate_path.exists():
        payload = read_document(aggregate_path, issues) or {}
        if payload.get("kind") != "all-paper-structural-census" or payload.get("expected_cases") != 336:
            issues.append("census aggregate is not the complete 336-case structural scope")
        raw = payload.get("records", [])
        provenance = payload.get("provenance")
    else:
        payload = {"status": "pending-or-running"}
        raw = []
        for family_file in sorted(directory.glob("*.json")):
            candidate = read_document(family_file, issues) or {}
            if candidate.get("kind") == "structural-census-family":
                raw.extend(candidate.get("records", []))
                if provenance is None:
                    provenance = candidate.get("provenance")
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        manifest = read_document(manifest_path, issues) or {}
        if (manifest.get("scope") != "all-336" or manifest.get("expected_cases") != 336
                or manifest.get("expected_families") != 28):
            issues.append("structural census manifest is not all 336 cases / 28 families")
        if provenance is None:
            provenance = manifest.get("provenance")
    elif not aggregate_path.exists():
        issues.append("missing structural census manifest")
    if provenance is not None:
        issues += ["census: " + value for value in provenance_errors(provenance)]
        if provenance.get("catalog_sha256") != sha256(catalog_path):
            issues.append("census catalog hash differs from the supplied catalog")
        if (not isinstance(provenance.get("source_file_sha256"), dict)
                or fingerprint(provenance["source_file_sha256"]) != provenance.get("source_snapshot_sha256")):
            issues.append("census full source snapshot hash is missing/inconsistent")
    elif raw:
        issues.append("census records have no provenance")
    family_files = []
    for family_file in sorted(directory.glob("*.json")):
        candidate = read_document(family_file, issues) or {}
        if candidate.get("kind") != "structural-census-family":
            continue
        if any(candidate.get("numerical_guard_calls", {}).values()):
            issues.append(f"{family_file}: structural census entered a forbidden numerical stage")
        if provenance is not None and semantic_provenance(candidate.get("provenance", {})) != semantic_provenance(provenance):
            issues.append(f"{family_file}: source/environment differs from census aggregate")
        family_files.append({"path": str(family_file.resolve()), "sha256": sha256(family_file), "status": candidate.get("status")})
    rows = []
    for original in raw:
        row = dict(original)
        row["current_problem_key_sha256"] = row.get("problem_key_sha256")
        if row.get("status") == "ok" and row.get("no_numerical_instantiation") is not True:
            issues.append(f"{row.get('case_key')}: missing census no-numerical-instantiation guard")
        rows.append(row)
    return rows, {"status": payload.get("status"), "aggregate_sha256": sha256(aggregate_path) if aggregate_path.exists() else None,
                  "provenance": provenance, "family_files": family_files}, issues


def csv_text(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return ""
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def per_instance_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for case in summary["cases"]:
        components = case["structural_census"]["components"]
        row = {key: case[key] for key in ("case_key", "family", "domain_size")}
        row.update(width_census_status=case["structural_census"]["status"], components=len(components),
                   p_max=max((item["ordinary_binary_widths"]["p"] for item in components), default=None),
                   d_max=max((item["ordinary_binary_widths"]["d"] for item in components), default=None),
                   q_max=max((item["ordinary_binary_widths"]["q"] for item in components), default=None),
                   implementation_bp_width_max=max((item.get("implementation_bp_width", 0) for item in components), default=None),
                   implementation_join_width_max=max((item.get("implementation_join_width", 0) for item in components), default=None))
        for protocol in PROTOCOLS:
            data = case["protocols"][protocol]
            for field in ("statuses", "pending_slots", "valid_successful_repetitions", "all_three_successful", "median_effective_total_s"):
                value = data[field]
                row[f"{protocol}_{field}"] = json.dumps(value, sort_keys=True) if isinstance(value, dict) else value
            for stage in STAGES:
                row[f"{protocol}_{stage}_median_s"] = (data["median_effective_stages_s"] or {}).get(stage)
            for counter in DP_COUNTERS:
                row[f"{protocol}_actual_{counter}_median"] = data["median_actual_dp_work"].get(counter)
        for protocol in PROTOCOLS[1:]:
            row[f"{protocol}_paired_success"] = case["paired_success"][protocol]
            row[f"cold_over_{protocol}_ratio"] = case["cold_over_reuse_ratio"][protocol]
        row["issues"] = json.dumps(case["issues"])
        rows.append(row)
    return rows


def family_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for name, family in summary["families"].items():
        widths = family["width_census"]
        row = {"family": name, "case_count": family["case_count"], "domains": json.dumps(family["domains"]),
               "valid_width_cases": widths["valid_successful_cases"], "width_census_complete": widths["complete"],
               "p_max": widths["max_per_component"]["p"], "d_max": widths["max_per_component"]["d"], "q_max": widths["max_per_component"]["q"],
               "widths_invariant_entire_grid": widths["widths_invariant_across_entire_grid"],
               "graphs_invariant_entire_grid": widths["graphs_invariant_across_entire_grid"]}
        for name, values in widths["implementation_macro_diagnostics"].items():
            row[name + "_max"] = values["max"]
        row["current_problem_key_count"] = widths["current_problem_key_count"]
        row["current_cardinality_constraint_key_count"] = widths["current_cardinality_constraint_key_count"]
        for protocol in PROTOCOLS:
            row[f"{protocol}_status_counts"] = json.dumps(family["coverage_by_protocol"][protocol], sort_keys=True)
            row[f"{protocol}_stage_cohort_cases"] = family["successful_stage_cohorts"][protocol]["case_count"]
        for protocol in PROTOCOLS[1:]:
            data = family["reuse_comparisons"][protocol]
            complete, prefix = data["complete_series"], data["common_successful_prefix"]
            row[f"{protocol}_complete_series"] = complete is not None
            row[f"{protocol}_prefix_cases"] = prefix["case_count"]
            for label, cohort in (("complete", complete), ("prefix", prefix)):
                row[f"{protocol}_{label}_cold_mean_s"] = cohort["amortized_mean_cost_s"]["cold"] if cohort else None
                row[f"{protocol}_{label}_reuse_mean_s"] = cohort["amortized_mean_cost_s"][protocol] if cohort else None
                row[f"{protocol}_{label}_ratio"] = cohort["cold_over_reuse_ratio_of_median_series_totals"] if cohort else None
        rows.append(row)
    return rows


def report_markdown(summary: dict[str, Any]) -> str:
    coverage = summary["coverage"]
    lines = ["# Complete paper-grid BP-DP diagnostics", "",
             "This report covers the immutable 28-family, 336-instance catalog, not the earlier 84-instance pilot. FastWFOMC and Incremental3 have not been rerun.", "",
             f"Validation: {'PASS' if summary['validation']['ok'] else 'FAILED'}. Observed terminal slots: {coverage['observed_terminal_slots']}/{coverage['expected_numeric_slots']}; pending: {coverage['pending_slots']}. Actual numerical child attempts: {coverage['numeric_calls_attempted']}; seed-preparation failures: {coverage['seed_preparation_failures']}.", "",
             "Terminal coverage is not successful completion: timeout, memory, error, and seed-only failures remain separate from successful measurements. No missing or failed duration is imputed.", "",
             "| Protocol | Status counts | Three-success case cohort |", "|---|---|---:|"]
    for protocol in PROTOCOLS:
        cohort = summary["stage_fractions_by_successful_cohort"][protocol]
        lines.append(f"| {protocol} | {json.dumps(coverage['by_protocol'][protocol], sort_keys=True)} | {cohort['case_count']}/336 |")
    widths = summary["structural_census"]
    lines += ["", f"Structural census: {widths['valid_successful_cases']}/{widths['catalog_case_count']} validated cases. Ordinary per-component maxima: p={widths['max_per_component']['p']}, d={widths['max_per_component']['d']}, q={widths['max_per_component']['q']}. These are reconstructed ordinary binary widths, not macro execution exponents.", "",
              "## Successful-cohort stage accounting", "",
              "Fractions below use each case's three-repetition median stage divided by its three-repetition median effective wall time. The weighted fraction is the sum of those stage medians divided by the sum of wall medians; it is not the median case fraction. These cohorts exclude failed/pending cases explicitly, so they are not unconditional full-grid time fractions.", "",
              "| Protocol | Cases | Search median fraction | Search totals-weighted fraction |", "|---|---:|---:|---:|"]
    for protocol in PROTOCOLS:
        cohort = summary["stage_fractions_by_successful_cohort"][protocol]
        search = cohort["stages"]["tree_search"]
        median, weighted = search["per_case_fraction"]["median"], search["totals_weighted_fraction"]
        lines.append(f"| {protocol} | {cohort['case_count']} | {median:.2%} | {weighted:.2%} |" if median is not None and weighted is not None else f"| {protocol} | 0 | NA | NA |")
    lines += ["", "## Reuse comparisons", "",
              "Per-case ratios require three successful repetitions in both protocols, matching current problem and exact answer. A family is a complete-series comparison only if every domain meets that condition. Otherwise only its ascending common-success prefix is amortized; a later successful point never bridges a failure. First-domain preparation is already charged once in the first effective row.", "",
              "| Reuse protocol | Paired cases | Complete families | Nonempty prefix families |", "|---|---:|---:|---:|"]
    for protocol in PROTOCOLS[1:]:
        comparisons = [family["reuse_comparisons"][protocol] for family in summary["families"].values()]
        lines.append(f"| {protocol} | {summary['paired_success_per_case_ratios'][protocol]['ratio_of_per_case_medians']['count']} | {sum(item['complete_series'] is not None for item in comparisons)} | {sum(item['common_successful_prefix']['case_count'] > 0 for item in comparisons)} |")
    restart = summary.get("raw_input_audit", {}).get("operational_resume_preparation_s", {})
    lines += ["", f"Operational resume seed preparations: {restart.get('count', 0)}; separately recorded solver preparation time: {restart.get('sum', 0):.6g} s. They are not hidden inside the primary first-seed-once row totals. Fork/supervision, input construction, checkpointing, diagnostic postprocessing, and transient memo cleanup are excluded by the declared measurement protocol.", "",
              "## Historical baselines", "",
              "Any retained baseline summary is historical cold-stop evidence: larger domains after a timeout/memory limit may be unattempted, and repetitions metadata do not establish three completed calls. It is not a new matched full-attempt rerun and is not pooled into stage or reuse statistics.", "",
              "## Validation and scope notes", ""]
    lines.extend("- " + text for text in summary["caveats"])
    lines.extend("- Validation error: " + text for text in summary["validation"]["issues"])
    lines.extend("- Input warning: " + text for text in summary.get("input_warnings", []))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=Path(__file__).with_name("catalog.json"))
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--census", type=Path, required=True, help="census directory or census.json")
    parser.add_argument("--historical-summary", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-runner-sha256", help="defaults to the local audited run_full_grid.py SHA-256")
    parser.add_argument("--require-complete", action="store_true", help="exit 1 if any numerical slot is pending or the width census is incomplete")
    args = parser.parse_args(argv)
    catalog = read_json(args.catalog)
    if catalog.get("expected_case_count") != 336 or catalog.get("expected_family_count") != 28:
        parser.error("CLI analysis requires the exact 28-family / 336-case catalog")
    expected_sha = args.expected_runner_sha256 or sha256(Path(__file__).with_name("run_full_grid.py"))
    if not is_sha(expected_sha):
        parser.error("invalid expected runner SHA-256")
    timing, raw_audit, errors, warnings = load_timing_results(args.results, catalog, expected_sha)
    census, census_audit, census_errors = load_census(args.census, args.catalog)
    summary = analyze_records(catalog, timing, census)
    errors += census_errors
    provenance = census_audit.get("provenance")
    if provenance is not None:
        for source in raw_audit.get("semantic_provenances", []):
            if source != semantic_provenance(provenance):
                errors.append("structural census and numerical run source/environment differ")
    summary["validation"]["issues"] = errors + summary["validation"]["issues"]
    summary["validation"]["ok"] = not summary["validation"]["issues"]
    summary["input_warnings"] = warnings
    summary["raw_input_audit"] = raw_audit
    summary["structural_input_audit"] = census_audit
    summary["input_provenance"] = {"catalog": str(args.catalog.resolve()), "catalog_sha256": sha256(args.catalog),
                                    "results": str(args.results.resolve()), "census": str(args.census.resolve()),
                                    "analysis_script_sha256": sha256(Path(__file__)), "expected_runner_sha256": expected_sha}
    if args.historical_summary:
        historical = read_json(args.historical_summary)
        if historical.get("cases") != 336:
            summary["validation"]["issues"].append("historical summary is not 336 cases")
            summary["validation"]["ok"] = False
        summary["retained_historical_baselines"] = {"path": str(args.historical_summary.resolve()),
                                                     "sha256": sha256(args.historical_summary),
                                                     "provenance_policy": "historical cold-stop; not newly rerun or pooled with full-attempt diagnostics",
                                                     "aggregation": historical.get("aggregation"),
                                                     "algorithms": historical.get("algorithms"),
                                                     "families": historical.get("families")}
    output = args.output_dir.resolve()
    if (output == args.results.resolve() or output == args.census.resolve()
            or output in (args.catalog.resolve(), args.historical_summary.resolve() if args.historical_summary else None)):
        parser.error("output directory must be separate from all raw input roots/files")
    output.mkdir(parents=True, exist_ok=True)
    (output / "analysis.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output / "per-instance.csv").write_text(csv_text(per_instance_rows(summary)), encoding="utf-8")
    (output / "families.csv").write_text(csv_text(family_rows(summary)), encoding="utf-8")
    (output / "scope-coverage.md").write_text(report_markdown(summary), encoding="utf-8")
    print(json.dumps({"validation_ok": summary["validation"]["ok"], "coverage": summary["coverage"],
                      "valid_width_cases": summary["structural_census"]["valid_successful_cases"],
                      "output_dir": str(output)}, sort_keys=True))
    if not summary["validation"]["ok"]:
        return 2
    if args.require_complete and (not summary["coverage"]["all_slots_terminal"] or not summary["structural_census"]["complete"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
