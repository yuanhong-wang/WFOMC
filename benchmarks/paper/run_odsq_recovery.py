#!/usr/bin/env python3
"""Recover post-cold protocols in separate, RSS-bounded worker processes.

Original partial data and batch failure records are never edited. Pass --merge
to create validated complete .timing.json copies in the new output directory.
Use the same complete Ganak environment and interpreter as the formal batch.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import sys
import threading
import time

import psutil

DEFAULT_FAMILIES = ("properly-3-coloured-undirected-3-regular",
                    "properly-4-coloured-undirected-2-regular")
PROTOCOLS = ("tree-reuse", "cell-graph-reuse", "template-reuse")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_original(results, family):
    path = results / f"{family}.timing.json"
    value = json.loads(path.read_text())
    if value["width_only"] or value["repetitions"] != 3 or len(value["domains"]) != 3:
        raise ValueError(f"unexpected original measurement grid: {family}")
    cold = value["protocols"]["cold"]
    samples = cold["samples"]
    if cold["status"] != "ok" or len(samples) != 9:
        raise ValueError(f"incomplete original cold protocol: {family}")
    expected = {(n, rep) for n in value["domains"] for rep in range(3)}
    actual = {(row["domain_size"], row["repetition"]) for row in samples if row["status"] == "ok"}
    if expected != actual:
        raise ValueError(f"missing/duplicate cold samples: {family}")
    return path, value


def match_metadata(original, recovered):
    for key in ("schema_version", "family", "domains", "repetitions", "width_only",
                "case_keys", "problem_key_sha256", "provenance"):
        if original[key] != recovered[key]:
            raise ValueError(f"recovery metadata mismatch: {key}")


def validate_protocol_checkpoint(original, recovered, protocol):
    match_metadata(original, recovered)
    value = recovered["protocols"][protocol]
    if value["status"] == "not-applicable":
        if protocol != "template-reuse" or value["samples"]:
            raise ValueError("unexpected not-applicable protocol")
        if len(set(original["problem_key_sha256"])) < 2:
            raise ValueError("template reuse incorrectly marked not-applicable")
        return "not-applicable"
    if value["status"] != "ok" or len(value["samples"]) != 9 or "validation" not in recovered:
        raise ValueError("incomplete recovery protocol")
    return "complete"


def rss(process):
    try:
        processes = (process, *process.children(recursive=True))
    except psutil.Error:
        return 0
    total = 0
    for item in processes:
        try:
            total += item.memory_info().rss
        except psutil.Error:
            pass
    return total


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True, help="original complete-environment results")
    parser.add_argument("--output-dir", type=Path, required=True, help="new recovery directory")
    parser.add_argument("--cpus", default="10,11")
    parser.add_argument("--families", nargs="+", default=list(DEFAULT_FAMILIES))
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--memory-gib", type=float, default=4)
    parser.add_argument("--merge", action="store_true", help="also create validated complete timing copies")
    args = parser.parse_args(argv)
    script = Path(__file__).with_name("run_odsq_diagnostics.py")
    cpus = [int(cpu) for cpu in args.cpus.split(",")]
    if not cpus or len(set(cpus)) != len(cpus):
        parser.error("CPU identifiers must be distinct")
    if args.results.resolve() == args.output_dir.resolve():
        parser.error("output directory must differ from original results")
    originals = {family: read_original(args.results, family) for family in args.families}
    progress = json.loads((args.results / "batch-progress.json").read_text())
    failures = {family: [row for row in progress if row["family"] == family
                        and row["mode"] == "timing" and row["status"] != "ok"]
                for family in args.families}
    if any(not rows for rows in failures.values()):
        raise ValueError("original failure record not found")
    if any(value["provenance"]["harness_sha256"] != sha(script) for _, value in originals.values()):
        raise ValueError("frozen diagnostic harness hash differs from original")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jobs = queue.Queue()
    for family in args.families:
        for protocol in PROTOCOLS:
            jobs.put((family, protocol))
    records = []
    lock = threading.Lock()
    env = dict(os.environ, PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")

    def worker(cpu):
        while True:
            try:
                family, protocol = jobs.get_nowait()
            except queue.Empty:
                return
            original = originals[family][1]
            output = args.output_dir / f"{family}.{protocol}.recovery.json"
            log = args.output_dir / f"{family}.{protocol}.recovery.log"
            record = {"family": family, "protocol": protocol, "cpu": cpu,
                      "output": str(output), "log": str(log)}
            if output.exists():
                recovered = json.loads(output.read_text())
                checkpoint = validate_protocol_checkpoint(original, recovered, protocol)
                record.update(status="preserved-existing", peak_rss_mib=None, worker_wall_s=None)
                previous = args.output_dir / f"{family}.recovery.json"
                if previous.exists():
                    for prior in json.loads(previous.read_text())["protocol_workers"]:
                        if prior["protocol"] == protocol:
                            record.update(prior)
                            record["status"] = "preserved-existing"
                            break
                record["checkpoint_validation"] = checkpoint
                if checkpoint == "not-applicable" and record.get("returncode"):
                    record["raw_exit_explanation"] = (
                        "Frozen harness rejects an all-not-applicable standalone run during final "
                        "cross-protocol validation; its saved explicit N/A checkpoint is independently valid."
                    )
            else:
                command = ["taskset", "-c", str(cpu), sys.executable, str(script),
                           "--repo-root", str(args.repo_root), "--family", family,
                           "--domains", ",".join(map(str, original["domains"])),
                           "--repetitions", "3", "--protocols", protocol, "--output", str(output)]
                started, peak, status = time.monotonic(), 0, "ok"
                with log.open("xb") as handle:
                    process = subprocess.Popen(command, cwd=args.repo_root, env=env,
                                               stdout=handle, stderr=subprocess.STDOUT,
                                               start_new_session=True)
                    monitored = psutil.Process(process.pid)
                    while process.poll() is None:
                        peak = max(peak, rss(monitored))
                        if peak > args.memory_gib * 1024**3:
                            status = "memory"
                        elif time.monotonic() - started > args.timeout:
                            status = "timeout"
                        if status != "ok":
                            try:
                                os.killpg(process.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                            break
                        time.sleep(0.1)
                    process.wait()
                if status == "ok" and process.returncode:
                    status = "error"
                record.update(status=status, returncode=process.returncode,
                              peak_rss_mib=peak / 1024**2,
                              worker_wall_s=time.monotonic() - started, command=command)
                if output.exists() and status in ("ok", "error"):
                    checkpoint = validate_protocol_checkpoint(
                        original, json.loads(output.read_text()), protocol)
                    record["checkpoint_validation"] = checkpoint
                    if checkpoint == "not-applicable":
                        record["status"] = "preserved-existing"
                        record["raw_exit_explanation"] = (
                            "Explicit N/A checkpoint: no inference was performed; standalone empty-sample "
                            "final-validation exit is retained in returncode and log."
                        )
            with lock:
                records.append(record)
                print(json.dumps(record), flush=True)

    with ThreadPoolExecutor(max_workers=len(cpus)) as executor:
        list(executor.map(worker, cpus))
    spec = importlib.util.spec_from_file_location("odsq_recovery_diagnostics", script)
    diagnostics = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = diagnostics
    spec.loader.exec_module(diagnostics)
    for family, (source, original) in originals.items():
        selected = [record for record in records if record["family"] == family]
        metadata = {"family": family, "recovery_script_sha256": sha(Path(__file__)),
                    "frozen_harness_sha256": sha(script),
                    "original_partial_file": str(source), "original_partial_sha256": sha(source),
                    "original_failure_records": failures[family], "protocol_workers": selected,
                    "reason": "isolate protocols to avoid cumulative process-global planner cache retention",
                    "cold_samples_preserved_exactly": True}
        (args.output_dir / f"{family}.recovery.json").write_text(json.dumps(metadata, indent=2) + "\n")
        (args.output_dir / f"{family}.recovery.log").write_text(
            "\n".join(json.dumps(record, sort_keys=True) for record in selected) + "\n")
        if args.merge and all(row["status"] in ("ok", "preserved-existing") for row in selected):
            merged = copy.deepcopy(original)
            merged["protocols"] = {"cold": original["protocols"]["cold"]}
            for record in selected:
                recovered = json.loads(Path(record["output"]).read_text())
                match_metadata(original, recovered)
                merged["protocols"][record["protocol"]] = recovered["protocols"][record["protocol"]]
            merged["validation"] = diagnostics.validate_results(merged["protocols"], merged["domains"], False)
            merged["recovery"] = metadata
            destination = args.output_dir / f"{family}.timing.json"
            with destination.open("x") as handle:
                json.dump(merged, handle, indent=2, sort_keys=True)
                handle.write("\n")
    return int(any(row["status"] not in ("ok", "preserved-existing") for row in records))


if __name__ == "__main__":
    raise SystemExit(main())
