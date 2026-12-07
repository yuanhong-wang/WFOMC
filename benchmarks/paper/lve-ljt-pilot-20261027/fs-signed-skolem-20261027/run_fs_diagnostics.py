#!/usr/bin/env python3
"""Bounded official-verbose execution audit; never a timing benchmark."""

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

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import selectors
import signal
import subprocess
import time

import psutil

ROOT = Path(__file__).resolve().parent
JAR_SHA = "1651dc05d96c74a50c74f5b0e69386e521725afb0dcec07b8b8aa44ed1341d14"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def observe(command, destination, timeout_s, log_limit, rss_limit):
    """Stream a bounded trace, retaining actual operator lines and native counters."""
    started = time.monotonic()
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            start_new_session=True)
    selector = selectors.DefaultSelector()
    selector.register(proc.stdout, selectors.EVENT_READ)
    output_hash = hashlib.sha256()
    total_bytes = 0
    stored_bytes = 0
    peak_rss = 0
    stop_reason = None
    stop_started = None
    pending = b""
    tail = b""
    selected = []
    selected_counts = collections.Counter()
    top_level_counts = collections.Counter()
    messages = collections.Counter()
    markers = {}
    with destination.open("xb") as log:
        while selector.get_map():
            now = time.monotonic()
            if proc.poll() is None:
                try:
                    parent = psutil.Process(proc.pid)
                    rss = sum(child.memory_info().rss
                              for child in [parent] + parent.children(recursive=True)
                              if child.is_running())
                    peak_rss = max(peak_rss, rss)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
                if stop_reason is None:
                    if now - started >= timeout_s:
                        stop_reason = "diagnostic_timeout"
                    elif peak_rss > rss_limit:
                        stop_reason = "diagnostic_rss_limit"
                    elif total_bytes >= log_limit:
                        stop_reason = "diagnostic_log_limit"
                    if stop_reason:
                        stop_started = now
                        try:
                            os.killpg(proc.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                elif now - stop_started > 2:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            for key, _ in selector.select(.02):
                block = os.read(key.fileobj.fileno(), 65536)
                if not block:
                    selector.unregister(key.fileobj)
                    continue
                output_hash.update(block)
                total_bytes += len(block)
                tail = (tail + block)[-65536:]
                portion = block[:max(0, log_limit - stored_bytes)]
                log.write(portion)
                stored_bytes += len(portion)
                pending += block
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    text = line.decode("utf-8", errors="replace")
                    stripped = text.lstrip()
                    if stripped.startswith("Applying op:"):
                        match = re.match(r"Applying op:\s*([^(@ ]+)", stripped)
                        name = match.group(1) if match else "unparsed"
                        selected_counts[name] += 1
                        if len(text) == len(stripped):
                            top_level_counts[name] += 1
                        # Split top-level choices from nested exponentiation logs.
                        if len(selected) < 10000:
                            selected.append({"text": text, "nested_indent": len(text)-len(stripped),
                                             "operator_name": name})
                    if text.startswith("Splitting "):
                        messages["splitting_lines"] += 1
                    if "expanding #(" in text:
                        messages["count_expansion_lines"] += 1
                    for prefix in ("FS_DIAGNOSTIC_INPUT", "FS_DIAGNOSTIC_COUNTERS_BEFORE",
                                   "FS_DIAGNOSTIC_RESULT", "FS_DIAGNOSTIC_SHUTDOWN"):
                        if text.startswith(prefix + " "):
                            markers[prefix] = json.loads(text[len(prefix)+1:])
        proc.wait(timeout=5)
    proc.stdout.close()
    selector.close()
    tail_path = destination.with_suffix(".tail.log")
    tail_path.write_bytes(tail)
    stats = markers.get("FS_DIAGNOSTIC_RESULT", markers.get("FS_DIAGNOSTIC_SHUTDOWN", {})).get("counters")
    return {"schema_version": 2, "returncode": proc.returncode, "stop_reason": stop_reason,
            "wall_s_diagnostic_only": time.monotonic()-started,
            "peak_aggregate_rss_bytes": peak_rss,
            "native_counters": stats, "markers": markers,
            "selected_operator_lines": selected,
            "selected_operator_counts": dict(top_level_counts),
            "observed_operation_line_counts_including_nested": dict(selected_counts),
            "other_observed_messages": dict(messages),
            "stdout_total_bytes": total_bytes, "stdout_retained_prefix_bytes": stored_bytes,
            "stdout_full_observed_sha256": output_hash.hexdigest(),
            "prefix_log": str(destination), "tail_log": str(tail_path),
            "propositionalization_selected_log_observed": top_level_counts["Propositionalization"] > 0,
            "propositionalization_counter_available": stats is not None,
            "explicit_propositionalization_observed": bool(stats and stats["opsPr"] > 0),
            "full_lifted_execution_established": False, "timing_eligible": False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jar", type=Path,
                        default=_lifted_jar())
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--engine", choices=("lve", "ljt"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--max-log-bytes", type=int, default=1048576)
    parser.add_argument("--alpha", type=int, default=0)
    args = parser.parse_args()
    if sha(args.jar) != JAR_SHA:
        raise SystemExit("JAR hash differs from the pinned official binary")
    args.output.mkdir(parents=True, exist_ok=False)
    classes = args.output / "classes"
    classes.mkdir()
    source = ROOT / "FsDiagnosticAdapter.java"
    subprocess.run([str(_javac_executable()), "-cp", str(args.jar), "-d", str(classes), str(source)],
                   check=True, timeout=30, capture_output=True)
    command = [str(_java_executable()), "-Xmx1g", "-cp", f"{classes}:{args.jar}",
               "FsDiagnosticAdapter", args.engine, str(args.model), str(args.alpha)]
    result = {"engine": args.engine, "model": str(args.model), "model_sha256": sha(args.model),
              "jar_sha256": sha(args.jar), "adapter_sha256": sha(source),
              "runner_sha256": sha(__file__), "command": command,
              "timeout_s": args.timeout, "log_limit_bytes": args.max_log_bytes,
              "rss_limit_bytes": 4*1024**3, "java_heap": "1GiB",
              "platform": platform.platform(), "python": platform.python_version(),
              "java_version": subprocess.run([str(_java_executable()), "-version"], capture_output=True,
                                              text=True, timeout=10).stderr}
    result.update(observe(command, args.output / "native-prefix.log", args.timeout,
                          args.max_log_bytes, 4*1024**3))
    (args.output / "result.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({key: result[key] for key in
          ("engine", "returncode", "stop_reason", "native_counters",
           "selected_operator_counts", "other_observed_messages",
           "explicit_propositionalization_observed", "timing_eligible")}))


if __name__ == "__main__":
    main()
