#!/usr/bin/env python3
"""Run isolated oDsq diagnostic workers on separate physical CPU cores."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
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


def rss_tree(process: psutil.Process) -> int:
    total = 0
    try:
        processes = [process, *process.children(recursive=True)]
    except psutil.Error:
        processes = [process]
    for child in processes:
        try:
            total += child.memory_info().rss
        except psutil.Error:
            pass
    return total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cpus", default="8,9")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--worker-timeout", type=float, default=1800)
    parser.add_argument("--memory-gib", type=float, default=4)
    parser.add_argument("--mode", choices=("timing", "width", "both"), default="both")
    parser.add_argument("--family", action="append")
    args = parser.parse_args()
    script = Path(__file__).with_name("run_odsq_diagnostics.py")
    selection = json.loads(args.selection.read_text())
    cpus = [int(value) for value in args.cpus.split(",")]
    if len(cpus) != len(set(cpus)):
        raise ValueError("each worker must use a distinct CPU")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jobs: queue.Queue[tuple[str, dict]] = queue.Queue()
    for item in selection["families"]:
        if args.family and item["family"] not in args.family:
            continue
        if args.mode in ("timing", "both"):
            jobs.put(("timing", item))
        if args.mode in ("width", "both"):
            jobs.put(("width", item))
    job_count = jobs.qsize()
    summary: list[dict] = []
    lock = threading.Lock()
    memory_limit = int(args.memory_gib * 1024**3)
    env = dict(os.environ, PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")

    def worker(cpu: int) -> None:
        while True:
            try:
                mode, item = jobs.get_nowait()
            except queue.Empty:
                return
            family = item["family"]
            key = f"{family}.{mode}"
            output = args.output_dir / f"{key}.json"
            log = args.output_dir / f"{key}.log"
            if output.exists():
                with lock:
                    summary.append({"family": family, "mode": mode, "status": "preserved-existing", "output": str(output)})
                continue
            domains = item["selected_domains"] if mode == "timing" else item["width_check_domains"]
            command = [
                "taskset", "-c", str(cpu), sys.executable, str(script),
                "--repo-root", str(args.repo_root), "--family", family,
                "--domains", ",".join(map(str, domains)),
                "--repetitions", str(args.repetitions if mode == "timing" else 1),
                "--output", str(output),
            ]
            if mode == "width":
                command.extend(("--width-only", "--protocols", "cold"))
            started = time.monotonic()
            peak_rss = 0
            status = "ok"
            with log.open("xb") as handle:
                process = subprocess.Popen(command, cwd=args.repo_root, env=env,
                                           stdout=handle, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                monitored = psutil.Process(process.pid)
                while process.poll() is None:
                    peak_rss = max(peak_rss, rss_tree(monitored))
                    if peak_rss > memory_limit:
                        status = "memory"
                    elif time.monotonic() - started > args.worker_timeout:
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
            record = {
                "family": family, "mode": mode, "status": status,
                "cpu": cpu, "domains": domains, "returncode": process.returncode,
                "worker_wall_s": time.monotonic() - started,
                "peak_rss_mib": peak_rss / 1024**2,
                "output": str(output), "log": str(log),
            }
            with lock:
                summary.append(record)
                (args.output_dir / "batch-progress.json").write_text(json.dumps(summary, indent=2) + "\n")
                print(json.dumps({"completed": len(summary), "jobs": job_count, **record}), flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(cpus)) as executor:
        list(executor.map(worker, cpus))
    manifest = {
        "selection_sha256": hashlib.sha256(args.selection.read_bytes()).hexdigest(),
        "harness_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "batch_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "jobs": sorted(summary, key=lambda row: (row["family"], row["mode"])),
    }
    (args.output_dir / "batch-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return int(any(row["status"] not in ("ok", "preserved-existing") for row in summary))


if __name__ == "__main__":
    raise SystemExit(main())
