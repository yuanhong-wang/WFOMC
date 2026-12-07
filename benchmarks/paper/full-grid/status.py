#!/usr/bin/env python3
"""Read-only, solver-free status for the immutable full-paper BP experiment."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import time


PROTOCOLS = ("cold", "tree-reuse", "cell-graph-reuse")
REPETITIONS = 3
TERMINAL = frozenset(("ok", "timeout", "memory", "error", "startup-timeout",
                      "postprocessing-timeout", "seed-error", "seed-timeout",
                      "seed-memory", "unsupported", "not-applicable"))
ORDINARY = frozenset(("ok", "timeout", "memory"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path, issues, *, required=False):
    try:
        value = json.loads(path.read_text())
        if not isinstance(value, dict):
            raise ValueError("expected a JSON object")
        return value
    except FileNotFoundError:
        if required:
            issues.append({"kind": "missing-json", "path": str(path)})
    except (OSError, UnicodeError, ValueError) as error:
        issues.append({"kind": "invalid-json", "path": str(path), "error": str(error)})
    return None


def read_jsonl(path):
    """Only newline-committed records count; corrupt complete lines are errors."""
    rows, errors, tail = [], [], None
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return rows, errors, tail
    except OSError as error:
        return rows, [{"path": str(path), "error": str(error)}], tail
    lines = raw.split(b"\n")
    incomplete = lines.pop()
    if incomplete:
        tail = {"path": str(path), "line": len(lines) + 1, "bytes": len(incomplete)}
    for number, line in enumerate(lines, 1):
        try:
            row = json.loads(line.decode("utf-8"))
            if not isinstance(row, dict):
                raise ValueError("record is not a JSON object")
            rows.append((number, row))
        except (UnicodeError, json.JSONDecodeError, ValueError) as error:
            errors.append({"path": str(path), "line": number, "error": str(error)})
    return rows, errors, tail


def controller_status(launch, root):
    pid = (launch or {}).get("controller_pid")
    if type(pid) is not int or pid <= 0:
        return {"state": "missing", "pid": pid}
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return {"state": "dead", "pid": pid}
    except PermissionError:
        return {"state": "unknown-permission", "pid": pid}
    proc = Path("/proc") / str(pid)
    try:
        if proc.exists():
            fields = (proc / "stat").read_text().rsplit(")", 1)[1].split()
            if fields[0] == "Z":
                return {"state": "dead-zombie", "pid": pid}
            command = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
            expected = str(root / "full-grid/run_full_grid.py")
            if expected not in command:
                return {"state": "pid-reused", "pid": pid, "command": command}
    except (OSError, IndexError):
        return {"state": "unknown-race", "pid": pid}
    return {"state": "alive", "pid": pid}


def signatures(row):
    components = row.get("components")
    if not isinstance(components, list) or any(not isinstance(c, dict) for c in components):
        return ("invalid-components",)
    return tuple(sorted(((c.get("scalar_graph_sha256"), c.get("tree_sha256"))
                         for c in components), key=repr))


def valid_slot(slot):
    return isinstance(slot[0], str) and isinstance(slot[1], str) and type(slot[2]) is int


def age(path, now):
    try:
        return round(max(0.0, now - path.stat().st_mtime), 1)
    except OSError:
        return None


def collect(root, *, probe=controller_status, now=None, monotonic=None):
    root = Path(root).resolve()
    now = time.time() if now is None else now
    monotonic = time.monotonic() if monotonic is None else monotonic
    issues, disagreements, inflight, corrupt = [], [], [], []
    catalog_path = root / "full-grid/catalog.json"
    catalog = read_json(catalog_path, issues, required=True)
    if not isinstance(catalog, dict) or not isinstance(catalog.get("cases"), list):
        return {"root": str(root), "actionable": True, "issues": issues or [{"kind": "invalid-catalog"}]}
    index, grids = {}, defaultdict(list)
    for case in catalog["cases"]:
        key = case["case_key"]
        if key in index:
            issues.append({"kind": "duplicate-catalog-case", "case_key": key})
        index[key] = case
        grids[case["family"]].append(case["domain_size"])
    if (len(index) != catalog.get("expected_case_count") or
            len(grids) != catalog.get("expected_family_count")):
        issues.append({"kind": "catalog-count-mismatch"})
    grids = {family: sorted(domains) for family, domains in grids.items()}
    declared = {entry["family"]: entry["domains"] for entry in catalog.get("families", [])}
    if declared != grids:
        issues.append({"kind": "catalog-grid-mismatch"})
    expected = {(key, protocol, repetition) for key in index for protocol in PROTOCOLS
                for repetition in range(REPETITIONS)}
    jobs_expected = {(family, protocol, repetition) for family in grids for protocol in PROTOCOLS
                     for repetition in range(REPETITIONS)}
    profile = root / "profile-results"
    launch = read_json(root / "launch.json", issues)
    manifest = read_json(profile / "manifest.json", issues)
    if manifest:
        checks = {"actual_domain_grids": grids, "protocols": list(PROTOCOLS),
                  "repetitions": REPETITIONS, "expected_numeric_calls": len(expected),
                  "domains_override_smoke_test_only": None}
        for name, value in checks.items():
            if manifest.get(name) != value:
                disagreements.append({"kind": "manifest-grid-or-protocol", "field": name})
    census_path = root / "census-results/census.json"
    if not census_path.exists():
        census_path = root / "full-grid/census-results.json"
    census = read_json(census_path, issues, required=True)
    census_records = (census or {}).get("records", [])
    census_index = {row.get("case_key"): row for row in census_records if isinstance(row, dict)}
    if (set(census_index) != set(index) or len(census_records) != len(index) or
            (census or {}).get("status") != "ok" or any(row.get("status", "ok") != "ok" for row in census_index.values())):
        issues.append({"kind": "incomplete-or-invalid-census"})
    source = (manifest or {}).get("source_provenance", {})

    def mismatch(kind, field, observed, reference, **context):
        if observed != reference:
            disagreements.append({"kind": kind, "field": field, **context})

    def compare_source(observed, reference, kind, **context):
        for field in ("git_sha", "git_diff_sha256", "harness_sha256"):
            if field in reference:
                mismatch(kind, field, observed.get(field), reference[field], **context)
        for name, digest in reference.get("file_sha256", {}).items():
            mismatch(kind, name, observed.get("file_sha256", {}).get(name), digest, **context)

    if source and census:
        compare_source(census.get("provenance", {}), source, "census-source")
    if launch:
        for name, digest in launch.get("script_sha256", {}).items():
            path = root / name
            if not path.is_file() or sha(path) != digest:
                disagreements.append({"kind": "launch-script-sha256", "field": name})
        if source:
            mismatch("launch-source", "git_sha", launch.get("git_commit"), source.get("git_sha"))
        if manifest:
            for name in ("expected_numeric_calls",):
                mismatch("launch-manifest", name, launch.get(name), manifest.get(name))
    observed, unexpected, duplicates = {}, [], []
    statuses, per_protocol, per_job = Counter(), {}, defaultdict(set)
    result_hashes, jobs_latest = defaultdict(set), {}
    job_rows, errors, tail = read_jsonl(profile / "jobs.jsonl")
    corrupt.extend(errors)
    if tail:
        inflight.append(tail)
    for _, row in job_rows:
        job = (row.get("family"), row.get("protocol"), row.get("repetition"))
        if not valid_slot(job) or job not in jobs_expected:
            issues.append({"kind": "unexpected-job", "job": list(job)})
        else:
            jobs_latest[job] = row
    sample_paths = sorted(profile.glob("*/*/r*/samples.jsonl")) if profile.exists() else []
    for path in sample_paths:
        rows, errors, tail = read_jsonl(path)
        corrupt.extend(errors)
        if tail:
            inflight.append(tail)
        for number, row in rows:
            slot = (row.get("case_key"), row.get("protocol"), row.get("repetition"))
            if not valid_slot(slot) or slot not in expected:
                unexpected.append({"path": str(path), "line": number, "slot": list(slot)})
                continue
            case = index[slot[0]]
            job = (case["family"], slot[1], slot[2])
            if (row.get("family") != case["family"] or row.get("domain_size") != case["domain_size"] or
                    path.parent != profile / job[0] / job[1] / f"r{job[2]}"):
                issues.append({"kind": "slot-location-or-identity", "slot": list(slot)})
            if slot in observed:
                duplicates.append({"slot": list(slot), "path": str(path), "line": number})
                continue
            observed[slot] = row
            status = row.get("status", "missing-status")
            if not isinstance(status, str):
                status = "invalid-status"
                row = {**row, "status": status}
                observed[slot] = row
            statuses[status] += 1
            if status in TERMINAL:
                per_job[job].add(slot)
            if status not in ORDINARY:
                issues.append({"kind": "nonordinary-sample-status", "slot": list(slot), "status": status})
            reference = census_index.get(slot[0], {})
            for field, census_field in (("current_problem_key_sha256", "problem_key_sha256"),
                                        ("current_cardinality_constraints_sha256", "current_cardinality_constraints_sha256")):
                if census_field in reference:
                    mismatch("sample-current-input", field, row.get(field), reference[census_field], slot=list(slot))
            if status == "ok":
                digest = row.get("result_sha256")
                if not digest:
                    issues.append({"kind": "missing-success-result-hash", "slot": list(slot)})
                else:
                    result_hashes[slot[0]].add(digest)
                if reference:
                    mismatch("sample-graph-tree", "components", signatures(row), signatures(reference), slot=list(slot))
    for key, hashes in result_hashes.items():
        if len(hashes) > 1:
            disagreements.append({"kind": "exact-result", "case_key": key, "distinct_hashes": len(hashes)})
    complete_jobs, started_incomplete, queued = 0, [], 0
    for job in sorted(jobs_expected):
        directory = profile / job[0] / job[1] / f"r{job[2]}"
        metadata = read_json(directory / "metadata.json", issues)
        if metadata and manifest:
            compare_source(metadata.get("provenance", {}), source, "worker-source", job=list(job))
            mismatch("worker-script", "full_grid_script_sha256", metadata.get("full_grid_script_sha256"),
                     manifest.get("full_grid_script_sha256"), job=list(job))
            mismatch("worker-grid", "domains", metadata.get("domains"), grids[job[0]], job=list(job))
        done = read_json(directory / "done.json", issues)
        count = len(per_job[job])
        valid_done = done and done.get("status") == "complete" and count == len(grids[job[0]])
        if valid_done:
            complete_jobs += 1
            if not metadata:
                issues.append({"kind": "missing-completed-job-metadata", "job": list(job)})
        elif done:
            issues.append({"kind": "incomplete-done-job", "job": list(job), "terminal_slots": count})
        record = jobs_latest.get(job, {})
        if record.get("status") == "worker-error":
            issues.append({"kind": "worker-error", "job": list(job), "returncode": record.get("returncode")})
        if valid_done:
            continue
        control_path = directory / "control.json"
        control = read_json(control_path, issues)
        if not control:
            queued += 1
            continue
        phase = {"job": list(job), "phase": control.get("phase"), "domain_size": control.get("domain_size"),
                 "phase_age_s": round(max(0, monotonic - control["started"]), 1) if isinstance(control.get("started"), (int, float)) else None,
                 "control_file_age_s": age(control_path, now), "terminal_slots": count,
                 "expected_slots": len(grids[job[0]])}
        if control.get("phase") == "child":
            children = list(directory.glob(f"n{control.get('domain_size')}-*/phase.json"))
            if children:
                child_path = max(children, key=lambda item: item.stat().st_mtime)
                child = read_json(child_path, issues)
                if child:
                    phase["child_phase"] = child.get("phase")
                    phase["child_phase_age_s"] = round(max(0, monotonic - child["started"]), 1) if isinstance(child.get("started"), (int, float)) else None
                    phase["child_phase_file_age_s"] = age(child_path, now)
        started_incomplete.append(phase)
    terminal = {slot for slot, row in observed.items() if row.get("status") in TERMINAL}
    pending = expected - terminal
    for protocol in PROTOCOLS:
        rows = [row for slot, row in observed.items() if slot[1] == protocol]
        per_protocol[protocol] = {"expected_slots": len(index) * REPETITIONS,
                                  "observed_unique_slots": len(rows),
                                  "terminal_slots": sum(row.get("status") in TERMINAL for row in rows),
                                  "pending_slots": sum(slot[1] == protocol for slot in pending),
                                  "statuses": dict(sorted(Counter(row.get("status", "missing-status") for row in rows).items()))}
    controller = probe(launch, root)
    if (pending or complete_jobs < len(jobs_expected)) and controller.get("state") not in ("alive", "unknown-permission", "unknown-race"):
        issues.append({"kind": "pending-without-live-controller", "controller_state": controller.get("state")})
    if pending and not manifest:
        issues.append({"kind": "missing-profile-manifest-while-pending"})
    return {"schema_version": 1, "root": str(root),
            "expected_cases": len(index), "expected_families": len(grids), "expected_slots": len(expected),
            "observed_unique_slots": len(observed), "terminal_slots": len(terminal), "pending_slots": len(pending),
            "statuses": dict(sorted(statuses.items())), "protocols": per_protocol,
            "jobs": {"expected": len(jobs_expected), "complete": complete_jobs,
                     "queued": queued, "started_incomplete": len(started_incomplete),
                     "latest_record_statuses": dict(sorted(Counter(row.get("status", "missing-status") for row in jobs_latest.values()).items()))},
            "controller": controller, "incomplete_jobs": started_incomplete,
            "inflight_jsonl_tails": inflight, "duplicates": {"count": len(duplicates), "examples": duplicates[:10]},
            "unexpected_slots": {"count": len(unexpected), "examples": unexpected[:10]},
            "corrupt_completed_jsonl_lines": {"count": len(corrupt), "examples": corrupt[:10]},
            "hash_or_grid_disagreements": {"count": len(disagreements), "examples": disagreements[:20]},
            "census": {"status": (census or {}).get("status"), "observed_cases": len(census_index)},
            "issues": {"count": len(issues), "examples": issues[:20]},
            "actionable": bool(issues or disagreements or duplicates or unexpected or corrupt),
            "complete": not pending and complete_jobs == len(jobs_expected)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args(argv)
    result = collect(args.root)
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 2 if result["actionable"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
