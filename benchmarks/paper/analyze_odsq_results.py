#!/usr/bin/env python3
"""Validate and summarize the frozen oDsq diagnostics without importing the solver.

Only derived files in --output-dir are written. Raw diagnostics, selection data,
and historical results are never modified. Missing/failed jobs remain visible.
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


STAGES = ("logical_compile", "cell_compile", "tree_search", "local_tables",
          "plan_materialization", "dp")
PROTOCOLS = ("cold", "tree-reuse", "cell-graph-reuse", "template-reuse")
REUSE_PROTOCOLS = PROTOCOLS[1:]
COMPLETE_STATUSES = ("ok", "ok-recovered")
COUNTERS = ("evaluated_nodes", "materialized_states", "join_state_pairs",
            "zero_kernel_pairs", "independent_root_states", "estimated_states",
            "estimated_join_pairs")
EXTERNAL_SOLVER_KEYS = ("GANAK", "resolved_binary", "binary_sha256", "version",
                        "version_returncode", "LD_LIBRARY_PATH", "PATH", "PYTHONHASHSEED")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def numeric(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def external_solver_errors(provenance: Any) -> list[str]:
    """The corrected batch must explicitly identify the working external solver."""
    if not isinstance(provenance, dict) or not isinstance(provenance.get("external_solver"), dict):
        return ["missing corrected-environment external_solver provenance (v1 results cannot be pooled)"]
    external = provenance["external_solver"]
    errors = []
    missing = [k for k in EXTERNAL_SOLVER_KEYS if k not in external]
    if missing:
        errors.append("external_solver provenance missing fields: " + ", ".join(missing))
    if external.get("error"):
        errors.append("external_solver provenance reports an error: " + str(external["error"]))
    if not external.get("resolved_binary") or not is_sha256(external.get("binary_sha256")):
        errors.append("resolved GANAK binary and a valid binary SHA-256 are required (an unset GANAK may resolve through PATH)")
    return errors


def close(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-7, abs_tol=1e-8)


def distribution(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "median": None, "min": None, "max": None}
    return {"count": len(values), "median": statistics.median(values),
            "min": min(values), "max": max(values)}


def ratio(left: float | None, right: float | None) -> float | None:
    return left / right if left is not None and right is not None and right > 0 else None


def payload_protocols(payload: dict) -> dict:
    value = payload.get("protocols", {})
    return value if isinstance(value, dict) else {}


def components_signature(row: dict[str, Any], kind: str = "trees") -> tuple:
    components = row.get("components", [])
    if kind == "trees":
        return tuple(sorted((c["scalar_graph_sha256"], c["tree_sha256"]) for c in components))
    if kind == "graphs":
        return tuple(sorted(c["scalar_graph_sha256"] for c in components))
    return tuple(sorted((c["ordinary_binary_widths"]["p"],
                         c["ordinary_binary_widths"]["d"],
                         c["ordinary_binary_widths"]["q"]) for c in components))


def validate_row(row: Any, protocol: str, width_only: bool) -> list[str]:
    errors = []
    if not isinstance(row, dict):
        return ["sample is not an object"]
    if row.get("protocol") != protocol or row.get("status") != "ok":
        errors.append("sample protocol/status does not match the completed protocol")
    if not isinstance(row.get("case_key"), str) or not row["case_key"]:
        errors.append("missing current case key")
    for name in ("current_problem_key_sha256", "current_cardinality_constraints_sha256"):
        if not is_sha256(row.get(name)):
            errors.append(f"missing/invalid {name}")
    total = row.get("wall_total_s")
    stages = row.get("exclusive_stages_s", {})
    residual = row.get("residual_s")
    if not numeric(total) or total < 0 or not numeric(residual):
        errors.append("missing/nonfinite/negative wall or residual timing")
    elif not isinstance(stages, dict) or any(not numeric(stages.get(s)) or stages[s] < -1e-9 for s in STAGES):
        errors.append("missing/nonfinite/negative exclusive stage timing")
    else:
        accounted = sum(stages[s] for s in STAGES) + residual
        if residual < -max(1e-8, total * 1e-7) or not close(total, accounted):
            errors.append("exclusive stages plus residual do not equal measured wall time")
        reported = row.get("accounted_plus_residual_s")
        if not numeric(reported) or not close(total, reported):
            errors.append("reported accounted_plus_residual_s does not equal wall time")
    calls = row.get("stage_calls", {})
    if not isinstance(calls, dict) or any(not isinstance(calls.get(s), int) or calls[s] < 0 for s in STAGES):
        errors.append("missing/invalid stage call counts")
    components = row.get("components")
    if not isinstance(components, list):
        errors.append("missing component descriptions")
        components = []
    for index, component in enumerate(components):
        try:
            p = component["p"]
            w = component["ordinary_binary_widths"]
            d, q, nodes = w["d"], w["q"], w["nodes"]
            if any(not isinstance(x, int) or x < 0 for x in (p, d, q, nodes)) or w["p"] != p:
                raise ValueError("invalid ordinary widths")
            if nodes != max(0, 2 * p - 1) or (p >= 2 and not (1 <= d <= q <= 2 * d and q <= p)):
                raise ValueError("ordinary widths/nodes violate full binary tree bounds")
            if (p == 0 and (d or q)) or (p == 1 and (d != 1 or q != 0)):
                raise ValueError("ordinary empty/single-cell convention is inconsistent")
            for name in ("scalar_graph_sha256", "tree_sha256"):
                if not isinstance(component[name], str) or len(component[name]) != 64:
                    raise ValueError("missing graph/tree hash")
            for name in ("implementation_bp_width", "implementation_join_width"):
                if not isinstance(component[name], int) or component[name] < 0:
                    raise ValueError("invalid implementation width")
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"component {index}: {exc}")
    if width_only:
        if row.get("result_sha256") is not None or row.get("actual_dp_stats"):
            errors.append("width-only record unexpectedly contains an answer or DP execution")
        if isinstance(stages, dict) and stages.get("dp", 0) != 0:
            errors.append("width-only record contains nonzero DP time")
    else:
        answer = row.get("result_sha256")
        if not isinstance(answer, str) or len(answer) != 64:
            errors.append("missing exact-answer string hash")
        dp_stats = row.get("actual_dp_stats")
        if not isinstance(dp_stats, list) or len(dp_stats) != len(components):
            errors.append("DP-stat component count does not match structural descriptions")
        else:
            for stats in dp_stats:
                if any(not isinstance(stats.get(k), int) or stats[k] < 0 for k in COUNTERS):
                    errors.append("missing/invalid actual or estimated DP counters")
                    break
    if protocol == "tree-reuse":
        cache = [row.get(k) for k in ("tree_calls", "tree_cache_hits", "tree_cache_misses")]
        if any(not isinstance(x, int) or x < 0 for x in cache) or cache[0] != cache[1] + cache[2]:
            errors.append("tree-cache counters are missing or inconsistent")
    if protocol == "cell-graph-reuse":
        cache = [row.get(k) for k in ("template_structural_cache_calls",
                                     "template_structural_cache_hits", "template_structural_cache_misses")]
        if any(not isinstance(x, int) or x < 0 for x in cache) or cache[0] != cache[1] + cache[2]:
            errors.append("cell-graph structural-cache counters are missing or inconsistent")
        if isinstance(calls, dict) and not calls.get("logical_compile", 0):
            errors.append("cell-graph-reuse record has no fresh logical compilation")
        if all(isinstance(x, int) and x >= 0 for x in cache) and cache[0] > 0 and cache[1] == cache[0] and cache[2] == 0:
            if isinstance(calls, dict) and calls.get("tree_search", 0) != 0:
                errors.append("a full structural-template cache hit unexpectedly reran decomposition search")
    return errors


def summarize_protocol(data: Any, protocol: str, domains: list[int], repetitions: int,
                       width_only: bool) -> dict[str, Any]:
    result: dict[str, Any] = {"status": "missing", "valid": False, "errors": [], "warnings": []}
    if not isinstance(data, dict):
        return result
    result["status"] = data.get("status", "missing-status")
    if result["status"] == "not-applicable":
        result["reason"] = data.get("reason", "reason not recorded")
        if data.get("samples"):
            result["errors"].append("not-applicable protocol contains samples")
        return result
    rows = data.get("samples", [])
    if not isinstance(rows, list):
        result["errors"].append("samples is not a list")
        return result
    result["sample_count"] = len(rows)
    if result["status"] != "ok":
        result["errors"].append("protocol is not completed with status ok")
    expected = Counter((rep, n) for rep in range(repetitions) for n in domains)
    observed = Counter((r.get("repetition"), r.get("domain_size")) for r in rows if isinstance(r, dict))
    if observed != expected:
        result["errors"].append("sample grid does not contain exactly every expected repetition/domain pair")
    for index, row in enumerate(rows):
        result["errors"].extend(f"sample {index}: {e}" for e in validate_row(row, protocol, width_only))
    if result["errors"]:
        return result
    totals = [sum(r["wall_total_s"] for r in rows if r["repetition"] == rep) for rep in range(repetitions)]
    reported = data.get("series_total_samples_s")
    if not isinstance(reported, list) or len(reported) != repetitions or any(
            not numeric(b) or not close(a, b) for a, b in zip(totals, reported)):
        result["errors"].append("reported series totals do not match the sum of all timed domains")
    if not numeric(data.get("series_total_median_s")) or not close(statistics.median(totals), data["series_total_median_s"]):
        result["errors"].append("reported median series total is inconsistent")
    amortized = statistics.median(totals) / len(domains)
    if not numeric(data.get("amortized_per_domain_median_s")) or not close(amortized, data["amortized_per_domain_median_s"]):
        result["errors"].append("reported amortized cost is inconsistent")
    result.update({"series_total_samples_s": totals, "series_total_s": distribution(totals),
                   "amortized_mean_cost_samples_s": [t / len(domains) for t in totals],
                   "amortized_mean_cost_median_s": amortized, "initial_preparation_included": True,
                   "per_domain": []})
    for n in domains:
        group = [r for r in rows if r["domain_size"] == n]
        wall = distribution([r["wall_total_s"] for r in group])
        medians = {s: statistics.median(r["exclusive_stages_s"][s] for r in group) for s in STAGES}
        stats = {k: distribution([sum(d[k] for d in r["actual_dp_stats"]) for r in group])
                 for k in COUNTERS} if not width_only else {}
        max_q = max((c["ordinary_binary_widths"]["q"] for c in group[0]["components"]), default=0)
        result["per_domain"].append({"domain_size": n, "wall_total_s": wall,
            "stage_medians_s": medians,
            "stage_distributions_s": {s: distribution([r["exclusive_stages_s"][s] for r in group]) for s in STAGES},
            "stage_fraction_of_median_wall": {s: ratio(t, wall["median"]) for s, t in medians.items()},
            "residual_s": distribution([r["residual_s"] for r in group]),
            "actual_dp_stats": stats, "ordinary_q_max": max_q,
            "component_count": len(group[0]["components"])})
    if protocol in REUSE_PROTOCOLS:
        later = [r for r in rows if r["domain_size"] != domains[0]]
        if protocol == "tree-reuse":
            observed_hits = all(r["tree_cache_hits"] > 0 for r in later)
            all_hit = all(r["tree_calls"] > 0 and r["tree_cache_misses"] == 0
                          and r["tree_cache_hits"] == r["tree_calls"] for r in later)
            result["cache_evidence"] = {"source": "explicit tree_cache_hits/misses in each sample",
                "later_domain_samples": len(later), "every_later_sample_has_observed_hit": observed_hits,
                "every_later_call_hits": all_hit,
                "total_hits": sum(r["tree_cache_hits"] for r in rows),
                "later_misses": sum(r["tree_cache_misses"] for r in later)}
        elif protocol == "cell-graph-reuse":
            observed_hits = all(r["template_structural_cache_hits"] > 0 for r in later)
            all_hit = all(r["template_structural_cache_calls"] > 0
                          and r["template_structural_cache_misses"] == 0
                          and r["template_structural_cache_hits"] == r["template_structural_cache_calls"] for r in later)
            result["cache_evidence"] = {
                "source": "explicit template_structural_cache_calls/hits/misses in each sample",
                "later_domain_samples": len(later),
                "every_later_sample_has_observed_hit": observed_hits,
                "every_later_call_hits": all_hit,
                "total_hits": sum(r["template_structural_cache_hits"] for r in rows),
                "later_misses": sum(r["template_structural_cache_misses"] for r in later),
                "logical_compilation_repeated_each_domain": all(r["stage_calls"]["logical_compile"] > 0 for r in rows)}
        else:
            deltas = []
            for rep in range(repetitions):
                previous = None
                for n in domains:
                    row = next(r for r in rows if r["repetition"] == rep and r["domain_size"] == n)
                    current = row.get("template_cache_hits_cumulative")
                    if not isinstance(current, int) or current < 0 or (previous is not None and current < previous):
                        result["errors"].append("template cache-hit cumulative counters missing or decreasing")
                        break
                    if previous is not None:
                        deltas.append(current - previous)
                    previous = current
            result["cache_evidence"] = {"source": "differences of explicit cumulative template-hit counters",
                "later_domain_hit_deltas": deltas,
                "every_later_sample_has_observed_hit": bool(deltas) and all(d > 0 for d in deltas)}
        if not result["cache_evidence"]["every_later_sample_has_observed_hit"]:
            result["warnings"].append("reuse was not observed in every later-domain sample; do not infer hits")
    result["valid"] = not result["errors"]
    return result


def load_payload(path: Path, family: str, domains: list[int], repetitions: int,
                 width_only: bool, job_status: str | None,
                 *, wanted_protocols: tuple[str, ...] | None = None) -> tuple[dict, dict | None]:
    audit: dict[str, Any] = {"path": str(path), "status": "missing", "errors": [], "warnings": [],
                             "batch_job_status": job_status, "protocols": {}}
    if not path.is_file():
        return audit, None
    audit["sha256"] = sha256(path)
    try:
        payload = read_json(path)
        if not isinstance(payload, dict):
            raise ValueError("payload is not an object")
    except (ValueError, OSError) as exc:
        audit.update(status="unreadable", errors=[str(exc)])
        return audit, None
    if payload.get("schema_version") != 2:
        audit["errors"].append("corrected-environment analysis requires harness schema_version 2")
    audit["errors"].extend(external_solver_errors(payload.get("provenance")))
    if payload.get("family") != family or payload.get("width_only") is not width_only:
        audit["errors"].append("payload family/mode does not match filename/selection")
    if payload.get("domains") != domains or payload.get("repetitions") != repetitions:
        audit["errors"].append("payload domain grid/repetitions does not match selection")
    if job_status not in (None, "ok", "preserved-existing"):
        audit["errors"].append(f"batch wrapper reported {job_status}; completed protocol checkpoints may remain")
    wanted = wanted_protocols if wanted_protocols is not None else (("cold",) if width_only else PROTOCOLS)
    if not isinstance(payload.get("protocols"), dict):
        audit["errors"].append("protocol collection is missing or is not an object")
    for protocol in wanted:
        audit["protocols"][protocol] = summarize_protocol(
            payload_protocols(payload).get(protocol), protocol, domains, repetitions, width_only)
    keys = payload.get("problem_key_sha256")
    case_keys = payload.get("case_keys")
    if not isinstance(keys, list) or len(keys) != len(domains) or not all(is_sha256(k) for k in keys):
        audit["errors"].append("missing/invalid domain-indexed source Problem cache-key fingerprints")
    if not isinstance(case_keys, list) or len(case_keys) != len(domains):
        audit["errors"].append("missing/invalid domain-indexed source case keys")
    audit["source_problem_key_sha256_by_domain"] = dict(zip(map(str, domains), keys)) if isinstance(keys, list) else {}
    audit["source_problem_key_invariant_across_domains"] = (
        len(set(keys)) == 1 if isinstance(keys, list) and len(keys) == len(domains)
        and all(is_sha256(k) for k in keys) else None)
    constraints_by_domain: dict[str, set[str]] = defaultdict(set)
    for protocol, result in audit["protocols"].items():
        protocol_data = payload_protocols(payload).get(protocol)
        rows = protocol_data.get("samples", []) if isinstance(protocol_data, dict) else []
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict) or row.get("domain_size") not in domains:
                continue
            index = domains.index(row["domain_size"])
            constraint_hash = row.get("current_cardinality_constraints_sha256")
            if is_sha256(constraint_hash):
                constraints_by_domain[str(row["domain_size"])].add(constraint_hash)
            if isinstance(keys, list) and index < len(keys) and row.get("current_problem_key_sha256") != keys[index]:
                result["errors"].append("sample does not identify the current domain's source Problem")
                result["valid"] = False
            if isinstance(case_keys, list) and index < len(case_keys) and row.get("case_key") != case_keys[index]:
                result["errors"].append("sample case key does not match the current domain")
                result["valid"] = False
    audit["current_cardinality_constraints_sha256_by_domain"] = {
        n: sorted(values) for n, values in constraints_by_domain.items()}
    audit["current_cardinality_constraints_invariant_across_domains"] = (
        len({next(iter(v)) for v in constraints_by_domain.values()}) == 1
        if len(constraints_by_domain) == len(domains) and all(len(v) == 1 for v in constraints_by_domain.values()) else None)
    if not width_only and audit["protocols"].get("template-reuse", {}).get("valid"):
        if not isinstance(keys, list) or len(keys) != len(domains) or not all(is_sha256(k) for k in keys) or len(set(keys)) != 1:
            audit["protocols"]["template-reuse"]["errors"].append(
                "native template reuse requires recorded equal Problem.cache_key_parts hashes across all domains")
            audit["protocols"]["template-reuse"]["valid"] = False
    complete = all(s["valid"] or (name == "template-reuse" and s["status"] == "not-applicable"
                                  and not s["errors"]) for name, s in audit["protocols"].items())
    audit["harness_validation_present"] = "validation" in payload
    if not audit["harness_validation_present"]:
        audit["warnings"].append("harness final validation absent; independent checks performed on saved protocols")
    audit["status"] = "ok" if complete and not audit["errors"] else "incomplete-or-invalid"
    return audit, payload


def recovery_overlay(original_path: Path, directory: Path, family: str, domains: list[int],
                     original_audit: dict, original: dict | None,
                     original_job: dict | None) -> tuple[dict, dict | None]:
    """Accept a merged copy only after tracing it back to the unchanged raw files."""
    merged_path = directory / f"{family}.timing.json"
    if not merged_path.is_file():
        return original_audit, original
    audit, merged = load_payload(merged_path, family, domains, 3, False, None)
    audit["original_batch_job_status"] = original_audit.get("batch_job_status")
    audit["batch_job_status"] = original_audit.get("batch_job_status")
    audit["effective_job_status"] = "recovery-unverified"
    errors = []
    metadata = merged.get("recovery") if merged else None
    evidence: dict[str, Any] = {"merged_path": str(merged_path), "validation_errors": errors,
                                "protocol_raw_files": {}, "native_template_validation_bug_exceptions": []}
    audit["recovery"] = {"recorded_metadata": metadata, "independent_evidence": evidence}
    if not original or not original_path.is_file() or not isinstance(metadata, dict):
        errors.append("recovery requires the local original partial file and embedded recovery metadata")
    else:
        evidence["original_partial_local_path"] = str(original_path)
        evidence["original_partial_local_sha256"] = sha256(original_path)
        if metadata.get("family") != family:
            errors.append("recovery metadata identifies a different family")
        if metadata.get("original_partial_sha256") != evidence["original_partial_local_sha256"]:
            errors.append("recovery original-partial SHA-256 does not match the unchanged local original")
        if Path(str(metadata.get("original_partial_file", ""))).name != original_path.name:
            errors.append("recovery original-partial basename does not identify the local original")
        if metadata.get("cold_samples_preserved_exactly") is not True or payload_protocols(merged).get("cold") != payload_protocols(original).get("cold"):
            errors.append("original cold protocol/samples were not preserved exactly")
        match_keys = ("schema_version", "family", "domains", "repetitions", "width_only",
                      "case_keys", "problem_key_sha256", "provenance")
        for key in match_keys:
            if original.get(key) != merged.get(key):
                errors.append(f"merged recovery metadata differs from the original: {key}")
        frozen_hash = original.get("provenance", {}).get("harness_sha256")
        if not is_sha256(frozen_hash) or metadata.get("frozen_harness_sha256") != frozen_hash:
            errors.append("recovery frozen-harness fingerprint does not match the original")
        failures = metadata.get("original_failure_records")
        if not isinstance(failures, list) or not failures or any(
                not isinstance(record, dict) or record.get("family") != family
                or record.get("mode") != "timing" or record.get("status") not in ("memory", "timeout", "error")
                for record in failures):
            errors.append("recovery does not retain valid original timing-failure records")
        elif not original_job or original_job not in failures:
            errors.append("recovery failure evidence does not match the local original batch record")
        if original_audit.get("batch_job_status") not in ("memory", "timeout", "error"):
            errors.append("recovery overlay requires a recorded original failed timing job")
        workers = metadata.get("protocol_workers")
        if not isinstance(workers, list) or any(not isinstance(w, dict) for w in workers):
            errors.append("missing recovery protocol-worker records")
            workers = []
        if Counter(w.get("protocol") for w in workers) != Counter(REUSE_PROTOCOLS):
            errors.append("recovery must identify exactly one worker for each reuse protocol")
        for worker in workers:
            protocol = worker.get("protocol")
            if protocol not in REUSE_PROTOCOLS:
                continue
            if worker.get("family") != family or worker.get("status") not in ("ok", "preserved-existing"):
                errors.append(f"{protocol}: recovery worker did not complete or identify this family")
            raw_path = directory / Path(str(worker.get("output", ""))).name
            detail: dict[str, Any] = {"worker_record": worker, "local_path": str(raw_path)}
            evidence["protocol_raw_files"][protocol] = detail
            if not raw_path.is_file() or raw_path.resolve() == merged_path.resolve():
                errors.append(f"{protocol}: corresponding local raw recovery protocol file is missing")
                continue
            raw_audit, raw = load_payload(raw_path, family, domains, 3, False, None,
                                          wanted_protocols=(protocol,))
            detail["sha256"] = sha256(raw_path)
            detail["independent_audit"] = raw_audit
            if not raw or raw_audit["status"] != "ok":
                errors.append(f"{protocol}: raw recovery protocol failed independent validation")
                continue
            if set(payload_protocols(raw)) != {protocol}:
                errors.append(f"{protocol}: raw worker output does not isolate this protocol")
            for key in match_keys:
                if raw.get(key) != original.get(key):
                    errors.append(f"{protocol}: raw recovery source/provenance mismatch: {key}")
            raw_protocol = payload_protocols(raw).get(protocol)
            if raw_protocol != payload_protocols(merged).get(protocol):
                errors.append(f"{protocol}: merged samples differ from the preserved raw worker output")
            native_na = (protocol == "template-reuse" and isinstance(raw_protocol, dict)
                         and raw_protocol.get("status") == "not-applicable" and raw_protocol.get("samples") == []
                         and raw_protocol.get("reason") == "Problem.cache_key_parts differ across domains"
                         and isinstance(raw.get("problem_key_sha256"), list)
                         and len(set(raw["problem_key_sha256"])) > 1)
            if worker.get("returncode") not in (None, 0):
                if native_na and worker.get("returncode") == 1:
                    evidence["native_template_validation_bug_exceptions"].append({
                        "protocol": protocol, "returncode": 1, "samples": 0,
                        "reason": "frozen harness final validation rejects an all-not-applicable standalone run; no inference samples were produced"})
                else:
                    errors.append(f"{protocol}: nonzero worker return code without the documented native-N/A exception")
            if not native_na:
                raw_checks = cross_checks(raw, False)
                detail["independent_cross_checks"] = raw_checks
                if raw_checks["errors"]:
                    errors.append(f"{protocol}: raw worker answer/tree consistency checks failed")
            log = worker.get("log")
            if log:
                local_log = directory / Path(str(log)).name
                detail["local_log"] = str(local_log)
                if not local_log.is_file():
                    errors.append(f"{protocol}: preserved worker log is missing locally")
        sidecar = directory / f"{family}.recovery.json"
        if sidecar.is_file():
            evidence["metadata_sidecar_sha256"] = sha256(sidecar)
            try:
                if read_json(sidecar) != metadata:
                    errors.append("recovery metadata sidecar differs from merged metadata")
            except (ValueError, OSError) as exc:
                errors.append(f"cannot read recovery metadata sidecar: {exc}")
    audit["errors"].extend(errors)
    if not errors and audit["status"] == "ok":
        audit["status"] = "ok-recovered"
        audit["effective_job_status"] = "ok-recovered"
    else:
        audit["status"] = "incomplete-or-invalid"
    return audit, merged


def cross_checks(payload: dict | None, width_only: bool) -> dict[str, Any]:
    checks = {"answer_hashes_match": None if width_only else True,
              "component_tree_hashes_match_at_each_domain": True, "errors": [], "domains": {}}
    if not payload:
        checks["component_tree_hashes_match_at_each_domain"] = None
        checks["answer_hashes_match"] = None
        return checks
    rows = [r for p in payload_protocols(payload).values() if isinstance(p, dict)
            and isinstance(p.get("samples", []), list) for r in p.get("samples", []) if isinstance(r, dict)]
    for n in payload.get("domains", []):
        group = [r for r in rows if r.get("domain_size") == n]
        if not group:
            checks["errors"].append(f"n={n}: no samples available for cross-protocol validation")
            continue
        try:
            tree_match = len({components_signature(r) for r in group}) == 1
        except (KeyError, TypeError):
            tree_match = False
        answer_match = None if width_only else len({r.get("result_sha256") for r in group}) == 1 and bool(group[0].get("result_sha256"))
        current_problem_match = len({r.get("current_problem_key_sha256") for r in group}) == 1
        current_constraints_match = len({r.get("current_cardinality_constraints_sha256") for r in group}) == 1
        checks["domains"][str(n)] = {"samples_compared": len(group), "matching_answer_hash": answer_match,
                                     "matching_component_tree_hashes": tree_match,
                                     "matching_current_problem_hashes": current_problem_match,
                                     "matching_current_cardinality_constraint_hashes": current_constraints_match}
        if not tree_match:
            checks["component_tree_hashes_match_at_each_domain"] = False
            checks["errors"].append(f"n={n}: component/tree fingerprints disagree across repetitions or protocols")
        if answer_match is False:
            checks["answer_hashes_match"] = False
            checks["errors"].append(f"n={n}: exact-answer string hashes disagree or are missing")
        if not current_problem_match or not current_constraints_match:
            checks["errors"].append(f"n={n}: current problem/cardinality fingerprints disagree across protocols or repetitions")
    return checks


def width_summary(payloads: list[dict | None], expected_endpoints: list[int]) -> dict[str, Any]:
    rows = [r for payload in payloads if payload for p in payload_protocols(payload).values()
            if isinstance(p, dict) and isinstance(p.get("samples", []), list)
            for r in p.get("samples", []) if isinstance(r, dict)]
    rows = [r for r in rows if not validate_row(r, r.get("protocol", ""), r.get("result_sha256") is None)]
    if not rows:
        return {"status": "unavailable", "observed_domains": [], "endpoint_coverage_complete": False}
    components = [c for r in rows for c in r["components"]]
    by_domain = defaultdict(list)
    for r in rows:
        by_domain[r["domain_size"]].append(r)
    per_domain = {}
    for n, group in sorted(by_domain.items()):
        c = group[0]["components"]
        per_domain[str(n)] = {"component_count": len(c), "component_p": [x["p"] for x in c],
            "ordinary_widths": [x["ordinary_binary_widths"] for x in c],
            "strategies": [x["strategy"] for x in c],
            "within_domain_tree_fingerprints_consistent": len({components_signature(r) for r in group}) == 1}
    representatives = [group[0] for n, group in sorted(by_domain.items())]
    invariant = len({components_signature(r, "widths") for r in representatives}) == 1
    endpoint_rows = [by_domain[n][0] for n in expected_endpoints if n in by_domain]
    endpoint_complete = len(endpoint_rows) == len(expected_endpoints)
    macro_counts = [sum(c.get("node_kind_counts", {}).get(k, 0) for k in ("independent", "symmetric")) for c in components]
    return {"status": "ok", "observed_domains": sorted(by_domain),
        "endpoint_coverage_complete": endpoint_complete,
        "widths_invariant_at_observed_domains": invariant,
        "widths_invariant_between_historical_endpoints": (len({components_signature(r, "widths") for r in endpoint_rows}) == 1) if endpoint_complete else None,
        "scalar_graphs_invariant_at_observed_domains": len({components_signature(r, "graphs") for r in representatives}) == 1,
        "selected_trees_invariant_at_observed_domains": len({components_signature(r) for r in representatives}) == 1,
        "component_count_min": min(len(r["components"]) for r in rows),
        "component_count_max": max(len(r["components"]) for r in rows),
        "p_per_component_min": min((c["p"] for c in components), default=0),
        "p_per_component_max": max((c["p"] for c in components), default=0),
        "p_summed_over_components_min": min(sum(c["p"] for c in r["components"]) for r in rows),
        "p_summed_over_components_max": max(sum(c["p"] for c in r["components"]) for r in rows),
        "ordinary_d_max": max((c["ordinary_binary_widths"]["d"] for c in components), default=0),
        "ordinary_q_max": max((c["ordinary_binary_widths"]["q"] for c in components), default=0),
        "implementation_d_max": max((c["implementation_bp_width"] for c in components), default=0),
        "implementation_q_max": max((c["implementation_join_width"] for c in components), default=0),
        "macro_nodes_present": any(macro_counts), "max_macro_nodes_per_component": max(macro_counts, default=0),
        "per_domain": per_domain}


def stage_aggregate(cases: list[dict]) -> dict[str, Any]:
    wall_sum = sum(c["wall_total_s"]["median"] for c in cases)
    return {"case_count": len(cases), "sum_of_case_median_wall_s": wall_sum,
        "stages": {s: {"case_fraction": distribution([c["stage_fraction_of_median_wall"][s] for c in cases
                                                      if c["stage_fraction_of_median_wall"][s] is not None]),
                        "sum_of_case_median_stage_s": sum(c["stage_medians_s"][s] for c in cases),
                        "totals_weighted_fraction": ratio(sum(c["stage_medians_s"][s] for c in cases), wall_sum)}
                   for s in STAGES}}


def observed_scaling(cases: list[dict]) -> dict[str, Any]:
    points = [{"domain_size": c["domain_size"], "ordinary_q_max": c["ordinary_q_max"],
               "median_dp_s": c["stage_medians_s"]["dp"],
               "median_wall_s": c["wall_total_s"]["median"],
               **{"median_" + k: c["actual_dp_stats"][k]["median"] for k in COUNTERS}}
              for c in sorted(cases, key=lambda c: c["domain_size"])]
    slope = None
    if len(points) >= 2:
        a, b = points[0], points[-1]
        if a["domain_size"] > 0 and b["domain_size"] > a["domain_size"] and a["median_dp_s"] > 0 and b["median_dp_s"] > 0:
            slope = math.log(b["median_dp_s"] / a["median_dp_s"]) / math.log(b["domain_size"] / a["domain_size"])
    return {"points": points, "endpoint_empirical_log_slope_dp_time": slope,
            "interpretation": "Descriptive slope over the selected small domain range, not a fitted asymptotic exponent or a causal test of q."}


def csv_text(rows: list[dict], fieldnames: list[str]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else v for k, v in row.items()})
    return buffer.getvalue()


def format_number(value: Any, percent: bool = False) -> str:
    if value is None:
        return "unavailable"
    return f"{100 * value:.2f}%" if percent else f"{value:.6g}"


def make_report(summary: dict) -> str:
    coverage = summary["coverage"]
    lines = ["# oDsq diagnostic data report", "", f"Validated complete timing families: {coverage['complete_timing_families']}/{coverage['expected_families']}; complete endpoint-width jobs: {coverage['complete_width_families']}/{coverage['expected_families']}.",
        "", "The measured set uses three historically successful small domains per family, usually with historical cold medians at most two seconds; recorded exceptions remain in selection.json. These measurements do not represent all historical domains or establish behavior near the largest solvable domain.",
        "", "Stage accounting is exclusive. Cold wall time includes logical preprocessing, cell construction, search, local tables, plan materialization, DP, and residual work. Input construction, structural-width reconstruction, and serialization are outside the interval. Search includes equality-cache lookup in reuse mode. The residual includes remaining orchestration/decoding and instrumentation overhead.",
        "", "## Cold stage fractions", "", "Fractions divide each case's median exclusive stage time by its median wall time. The weighted fraction divides the sum of case-median stage times by the sum of case-median wall times; it is not an average over raw samples.", ""]
    if summary["global_issues"]:
        lines[4:4] = ["Global validation issues: " + "; ".join(summary["global_issues"]), ""]
    cold = summary["stage_fractions_by_protocol"]["cold"]
    for stage in ("cell_compile", "tree_search", "dp"):
        stats = cold["stages"][stage]
        f = stats["case_fraction"]
        lines.append(f"- {stage}: {f['count']} cases; median {format_number(f['median'], True)}, range {format_number(f['min'], True)}–{format_number(f['max'], True)}; totals-weighted {format_number(stats['totals_weighted_fraction'], True)}.")
    lines += ["", "## Matched series including preparation", "", "Each family series contains the same three distinct domains. Series totals are computed separately in each repetition, then summarized by their median; amortized mean cost is that median divided by three. Ratios below divide the cold-series median by the reuse-series median. Initial preparation is included. Marginal later-domain costs are not substituted for amortized costs.", "",
              "| Family | Timing status | Cold series (s) | Tree-reuse (s) | Cold/tree | Cell-graph-reuse (s) | Cold/graph | Native template-reuse (s) | Cold/template |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, family in summary["families"].items():
        protocols = family["timing"]["protocols"]
        def total(p):
            return protocols[p].get("series_total_s", {}).get("median") if protocols[p].get("valid") else None
        comparisons = family["matched_series_ratios"]
        lines.append(f"| {name} | {family['timing']['status']} | {format_number(total('cold'))} | {format_number(total('tree-reuse'))} | {format_number(comparisons.get('cold_over_tree_reuse'))} | {format_number(total('cell-graph-reuse'))} | {format_number(comparisons.get('cold_over_cell_graph_reuse'))} | {format_number(total('template-reuse'))} | {format_number(comparisons.get('cold_over_template_reuse'))} |")
    lines += ["", "Tree reuse rebuilds the logical problem and cell graph while reusing only the selected tree. Cell-graph reuse performs fresh logical compilation and uses the current domain-specific decoder, but reuses the cached domain-free cell graph and tree when explicitly verified structural-cache hits occur. Native template reuse additionally retains the compiled Problem and is applicable only when its complete cache key remains identical; changes to domain-dependent cardinality right-hand sides need not prevent the more selective cell-graph reuse."]
    lines += ["", f"Cell-graph reuse has valid records for {coverage['cell_graph_reuse_applicable_and_valid_families']} families; explicit hits occur in every later-domain sample for {coverage['cell_graph_reuse_hits_observed_every_later_sample_families']}. Of those, {coverage['cell_graph_reuse_hit_families_with_changing_problem_key']} have source Problem keys that change across n. Native template reuse is valid for {coverage['template_reuse_applicable_and_valid_families']} families and explicitly not applicable for {coverage['template_reuse_not_applicable_families']}."]
    lines += ["", "## Widths and observed evaluation work", "", "family-widths.csv reports ordinary binary widths reconstructed by deterministic balanced expansion of specialized multi-cell nodes, separately from implementation-node diagnostics. A reconstructed ordinary width is not necessarily the exponent governing execution through a specialized macro. Reported invariance concerns only observed domains and the historical endpoints when available; no intervening unmeasured domains are certified.",
        "", "summary.json pairs ordinary q with actual DP time and execution counters at the selected sizes. Endpoint log slopes are descriptive over this short selected range. Width is an arithmetic-operation upper-bound parameter; zero pruning, per-join widths, p, macro evaluation, coefficient bit lengths, and setup also affect observed time. No causal relationship or fitted asymptotic law is inferred.",
        "", "## Validation and exclusions", ""]
    for name, family in summary["families"].items():
        issues = family["issues"]
        recovered = family["timing"].get("recovery")
        if recovered:
            accepted = family["timing"]["status"] == "ok-recovered"
            explanation = ("The original cold samples are preserved exactly; reuse protocols run in separate recovery workers to avoid accumulated process-global planner-cache retention."
                           if accepted else "Recovery verification failed; this overlay is excluded from matched and pooled timing summaries.")
            lines.append(f"- {name}: effective status {family['timing']['status']}; original batch timing status remains {family['timing'].get('original_batch_job_status')}. {explanation} Raw recovery files, worker resource/exit records, source fingerprints, and independent checks are retained in summary.json.")
            for exception in recovered["independent_evidence"]["native_template_validation_bug_exceptions"]:
                lines.append(f"- {name}: standalone native-template N/A worker exit {exception['returncode']} is retained as a frozen-harness final-validation bug exception, with zero inference samples and independently verified changing Problem keys.")
        template = family["timing"]["protocols"]["template-reuse"]
        if template["status"] == "not-applicable":
            lines.append(f"- {name}: template reuse not applicable: {template.get('reason')}.")
        for issue in issues:
            lines.append(f"- {name}: {issue}")
    if not any(f["issues"] for f in summary["families"].values()):
        lines.append("All available required records passed the independent checks; applicability exclusions are listed above.")
    lines += ["", "Matching answer hashes mean agreement of the recorded exact-result strings across repetitions/protocols at the same n, not comparison across different n. Missing cache counters never count as evidence of a hit. Historical reach/speedups are copied with provenance from the supplied historical summary and are not re-estimated using this selected timing sample.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--recovery-dir", type=Path, help="optional validated recovery overlay; original raw failures remain unchanged")
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--historical-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    selection = read_json(args.selection)
    historical = read_json(args.historical_summary)
    entries = selection["families"]
    expected_repetitions = selection.get("requested_repetitions_per_protocol", 3)
    if expected_repetitions != 3:
        parser.error("timing analysis requires exactly three repetitions")
    names = [item["family"] for item in entries]
    if len(names) != len(set(names)):
        parser.error("selection contains duplicate families")
    batch = None
    batch_path = None
    for name in ("batch-manifest.json", "batch-progress.json"):
        path = args.results / name
        if path.is_file():
            batch = read_json(path)
            batch_path = path
            break
    jobs = batch.get("jobs", []) if isinstance(batch, dict) else batch or []
    job_status = {(j["family"], j["mode"]): j.get("status") for j in jobs}
    job_records = {(j["family"], j["mode"]): j for j in jobs}
    families = {}
    width_csv = []
    timing_csv = []
    stage_cases = {p: [] for p in PROTOCOLS}
    provenance = {}
    global_issues = []
    claimed_summary_hash = selection.get("historical_aggregation_summary", {}).get("sha256")
    if claimed_summary_hash and claimed_summary_hash != sha256(args.historical_summary):
        global_issues.append("historical summary hash differs from the selection provenance")
    if isinstance(batch, dict) and batch.get("selection_sha256") and batch["selection_sha256"] != sha256(args.selection):
        global_issues.append("batch selection hash differs from the supplied selection")
    ratio_values = defaultdict(list)
    for item in entries:
        name = item["family"]
        timing, tp = load_payload(args.results / f"{name}.timing.json", name,
                                  item["selected_domains"], 3, False, job_status.get((name, "timing")))
        if args.recovery_dir is not None:
            timing, tp = recovery_overlay(args.results / f"{name}.timing.json", args.recovery_dir,
                name, item["selected_domains"], timing, tp, job_records.get((name, "timing")))
        width, wp = load_payload(args.results / f"{name}.width.json", name,
                                item["width_check_domains"], 1, True, job_status.get((name, "width")))
        timing_checks, width_checks = cross_checks(tp, False), cross_checks(wp, True)
        timing["independent_cross_checks"] = timing_checks
        width["independent_cross_checks"] = width_checks
        if timing_checks["errors"]:
            timing["status"] = "incomplete-or-invalid"
        if width_checks["errors"]:
            width["status"] = "incomplete-or-invalid"
        for payload in (tp, wp):
            if payload and payload.get("provenance"):
                prov = payload["provenance"]
                key = fingerprint({k: prov.get(k) for k in ("git_sha", "git_diff_sha256", "file_sha256", "harness_sha256", "dependency_versions", "python", "platform", "external_solver")})
                provenance[key] = prov
        # Keep missing protocol entries explicit even for missing/unreadable files.
        for p in PROTOCOLS:
            timing["protocols"].setdefault(p, {"status": "missing", "valid": False, "errors": [], "warnings": []})
        valid_timing = timing["status"] in COMPLETE_STATUSES
        comparisons = {}
        cold = timing["protocols"]["cold"]
        for protocol in REUSE_PROTOCOLS:
            reused = timing["protocols"][protocol]
            if valid_timing and cold["valid"] and reused["valid"]:
                key = "cold_over_" + protocol.replace("-", "_")
                comparisons[key] = ratio(cold["series_total_s"]["median"], reused["series_total_s"]["median"])
                if comparisons[key] is not None and reused.get("cache_evidence", {}).get("every_later_sample_has_observed_hit"):
                    ratio_values[protocol].append(comparisons[key])
        widths = width_summary([tp if timing["status"] in COMPLETE_STATUSES else None,
                                wp if width["status"] == "ok" else None], item["width_check_domains"])
        issues = list(timing["errors"]) + list(width["errors"]) + timing_checks["errors"] + width_checks["errors"]
        for mode, audit in (("timing", timing), ("width", width)):
            if audit["status"] not in COMPLETE_STATUSES:
                issues.append(f"{mode} job {audit['status']}")
            issues.extend(f"{mode}: {w}" for w in audit["warnings"])
            for protocol, result in audit["protocols"].items():
                issues.extend(f"{mode}/{protocol}: {e}" for e in result.get("errors", []))
                issues.extend(f"{mode}/{protocol}: {w}" for w in result.get("warnings", []))
        for protocol, result in timing["protocols"].items():
            if not result.get("valid"):
                continue
            for case in result["per_domain"]:
                if valid_timing:
                    stage_cases[protocol].append(case)
                row = {"family": name, "protocol": protocol, "domain_size": case["domain_size"],
                    "family_timing_valid": valid_timing, "raw_repetitions": 3,
                    "timing_job_status": timing["status"],
                    "original_batch_job_status": timing.get("original_batch_job_status", timing.get("batch_job_status")),
                    "wall_median_s": case["wall_total_s"]["median"], "wall_min_s": case["wall_total_s"]["min"],
                    "wall_max_s": case["wall_total_s"]["max"], "residual_median_s": case["residual_s"]["median"],
                    "series_total_median_s": result["series_total_s"]["median"],
                    "amortized_mean_cost_median_s": result["amortized_mean_cost_median_s"],
                    "initial_preparation_included": True, "ordinary_q_max": case["ordinary_q_max"],
                    "component_count": case["component_count"],
                    "cache_reuse_observed_every_later_sample": result.get("cache_evidence", {}).get("every_later_sample_has_observed_hit"),
                    "cache_evidence": result.get("cache_evidence"),
                    "current_problem_key_sha256": timing.get("source_problem_key_sha256_by_domain", {}).get(str(case["domain_size"])),
                    "current_cardinality_constraints_sha256": timing.get("current_cardinality_constraints_sha256_by_domain", {}).get(str(case["domain_size"])),
                    **{s + "_median_s": value for s, value in case["stage_medians_s"].items()},
                    **{s + "_fraction": value for s, value in case["stage_fraction_of_median_wall"].items()},
                    **{"median_" + k: value["median"] for k, value in case["actual_dp_stats"].items()}}
                timing_csv.append(row)
        historical_family = historical.get("families", {}).get(name)
        families[name] = {"selection": {k: item.get(k) for k in ("selected_domains", "selected_historical_medians_s", "width_check_domains", "exception")},
            "timing": timing, "width_job": width, "widths": widths,
            "matched_series_ratios": comparisons,
            "observed_scaling_cold": observed_scaling(cold.get("per_domain", [])) if valid_timing and cold.get("valid") else None,
            "historical_full_grid_results": historical_family, "issues": list(dict.fromkeys(issues))}
        width_csv.append({"family": name, "timing_status": timing["status"], "width_job_status": width["status"],
            "original_batch_timing_status": timing.get("original_batch_job_status", timing.get("batch_job_status")),
            **{k: v for k, v in widths.items() if k != "per_domain"},
            "historical_maximum_successful_domain": (historical_family or {}).get("maximum_successful_domain"),
            "historical_fast_over_bp_geomean": (historical_family or {}).get("fast_vs_bp_dp", {}).get("geometric_mean_competitor_over_bp_dp"),
            "historical_incremental3_over_bp_geomean": (historical_family or {}).get("incremental3_vs_bp_dp", {}).get("geometric_mean_competitor_over_bp_dp"),
            "issues": families[name]["issues"]})
    coverage = {"expected_families": len(entries),
        "complete_timing_families": sum(f["timing"]["status"] in COMPLETE_STATUSES for f in families.values()),
        "recovered_timing_families": sum(f["timing"]["status"] == "ok-recovered" for f in families.values()),
        "complete_width_families": sum(f["width_job"]["status"] == "ok" for f in families.values()),
        "cell_graph_reuse_applicable_and_valid_families": sum(f["timing"]["protocols"]["cell-graph-reuse"]["valid"] for f in families.values()),
        "cell_graph_reuse_hits_observed_every_later_sample_families": sum(
            f["timing"]["protocols"]["cell-graph-reuse"]["valid"] and f["timing"]["protocols"]["cell-graph-reuse"].get("cache_evidence", {}).get("every_later_sample_has_observed_hit", False)
            for f in families.values()),
        "cell_graph_reuse_hit_families_with_changing_problem_key": sum(
            f["timing"]["protocols"]["cell-graph-reuse"]["valid"]
            and f["timing"].get("source_problem_key_invariant_across_domains") is False
            and f["timing"]["protocols"]["cell-graph-reuse"].get("cache_evidence", {}).get("every_later_sample_has_observed_hit", False)
            for f in families.values()),
        "template_reuse_applicable_and_valid_families": sum(f["timing"]["protocols"]["template-reuse"]["valid"] for f in families.values()),
        "template_reuse_not_applicable_families": sum(f["timing"]["protocols"]["template-reuse"]["status"] == "not-applicable" for f in families.values())}
    if len(provenance) > 1:
        global_issues.append("multiple solver/harness/environment provenance groups; pooled summaries suppressed")
    if isinstance(batch, dict) and batch.get("harness_sha256"):
        if any(p.get("harness_sha256") != batch["harness_sha256"] for p in provenance.values()):
            global_issues.append("payload harness hash does not match the batch manifest")
    if global_issues:
        stage_cases = {p: [] for p in PROTOCOLS}
        ratio_values.clear()
    complete = coverage["complete_timing_families"] == len(entries) == coverage["complete_width_families"] and not global_issues
    summary = {"schema_version": 2, "validation_status": "complete" if complete else "incomplete-or-invalid",
        "inputs": {"results_directory": str(args.results.resolve()), "selection": str(args.selection.resolve()),
                   "recovery_directory": str(args.recovery_dir.resolve()) if args.recovery_dir is not None else None,
                   "selection_sha256": sha256(args.selection), "historical_summary": str(args.historical_summary.resolve()),
                   "historical_summary_sha256": sha256(args.historical_summary),
                   "batch_metadata": str(batch_path) if batch_path else None,
                   "analyzer_sha256": sha256(Path(__file__))},
        "coverage": coverage, "global_issues": global_issues, "source_provenance_groups": provenance,
        "source_provenance_uniform": len(provenance) == 1,
        "stage_fractions_by_protocol": {p: stage_aggregate(cases) for p, cases in stage_cases.items()},
        "matched_series_speedup_with_observed_reuse": {p: distribution(v) for p, v in ratio_values.items()},
        "families": families,
        "caveats": ["Three selected historically successful domains per family do not represent the full historical solve grid.",
                    "Only harness-v2 records with explicit corrected GANAK binary and library/environment provenance are eligible; the first missing-GANAK batch is excluded.",
                    "Ordinary binary widths expand macros deterministically; implementation-node widths are separate diagnostics.",
                    "Invariance is checked only at observed sizes and available endpoints.",
                    "Per-case fractions use separately computed stage and wall medians and need not sum to one.",
                    "Historical result strings are not in the supplied historical summary; new answers are compared within the new protocols, not to historical answers.",
                    "Exact result-string SHA-256 agreement is a reproducibility check, not an independent correctness proof."]}
    output_dir = args.output_dir.resolve()
    input_paths = {args.selection.resolve(), args.historical_summary.resolve()}
    input_paths.update(p.resolve() for p in args.results.glob("*.json"))
    if args.recovery_dir is not None:
        input_paths.update(p.resolve() for p in args.recovery_dir.glob("*.json"))
    files = {"summary.json": json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        "family-widths.csv": csv_text(width_csv, list(dict.fromkeys(k for row in width_csv for k in row))),
        "timing-summary.csv": csv_text(timing_csv, list(dict.fromkeys(k for row in timing_csv for k in row)) or ["family", "protocol", "domain_size"]),
        "data-report.md": make_report(summary)}
    if any((output_dir / name).resolve() in input_paths for name in files):
        parser.error("derived output would overwrite an input JSON file; select another --output-dir")
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (output_dir / name).write_text(text, encoding="utf-8")
    print(json.dumps({"validation_status": summary["validation_status"], "coverage": coverage,
                      "output_dir": str(output_dir), "files": list(files)}, sort_keys=True))
    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
