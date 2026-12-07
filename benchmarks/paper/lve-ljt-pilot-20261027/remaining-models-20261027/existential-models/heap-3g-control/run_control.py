#!/usr/bin/env python3
"""Four single-trial heap controls, serialized with other native 3 GiB jobs."""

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


from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


CONTROL=Path(__file__).resolve().parent
sys.path.insert(0,str(CONTROL.parent))
from run_existential import FAMILIES,bounded,sha,validate

LOCK_PATH=_migration.native_lock()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def main():
    began=time.perf_counter()
    base=CONTROL.parent/"results-r1"
    base_manifest=json.loads((base/"manifest.json").read_text())
    base_rows=[json.loads(line) for line in (base/"results.jsonl").read_text().splitlines()]
    output=_output_for(__file__, 'results')
    output.mkdir(parents=True, exist_ok=False)
    for directory in ("logs","models","classes","source-snapshot"):
        (output/directory).mkdir()
    adapter=output/"source-snapshot/CountAdapter.java"
    shutil.copyfile(base/"source-snapshot/CountAdapter.java",adapter)
    shutil.copyfile(__file__,output/"source-snapshot/run_control.py")
    shutil.copyfile(CONTROL.parent/"run_existential.py",output/"source-snapshot/run_existential.py")
    jar=base_manifest["jar"]
    if sha(jar)!=base_manifest["jar_sha256"] or sha(adapter)!=base_manifest["adapter_sha256"]:
        raise RuntimeError("Original JAR or adapter source has changed")
    compile_result=subprocess.run([str(_javac_executable()),"-cp",jar,"-d",str(output/"classes"),str(adapter)],capture_output=True,text=True,timeout=30)
    (output/"logs/javac.log").write_text(compile_result.stdout+compile_result.stderr)
    if compile_result.returncode:
        raise RuntimeError("Unchanged adapter compilation failed")
    cases=[]
    for family in FAMILIES:
        original=next(row for row in base_rows if row["family"]==family and row["n"]==8 and row["representation"]=="finite-ground" and row["engine"]=="lve")
        model=output/"models"/Path(original["model"]).name
        shutil.copyfile(original["model"],model)
        if sha(model)!=original["model_sha256"]:
            raise RuntimeError("Copied finite-ground model is not byte-identical")
        for engine in ("lve","ljt"):
            cases.append({"family":family,"representation":"finite-ground","engine":engine,"n":8,"rep":0,
                          "model":str(model),"model_sha256":sha(model),"base_model":original["model"]})
    manifest={"kind":"separate four-point 3GiB Java heap sensitivity; single trials, no medians",
              "created_utc":utc_now(),"base_manifest":str(base/"manifest.json"),"base_manifest_sha256":sha(base/"manifest.json"),
              "base_results_sha256":sha(base/"results.jsonl"),"base_runner_sha256":sha(CONTROL.parent/"run_existential.py"),
              "runner_sha256":sha(__file__),"jar":jar,"jar_sha256":sha(jar),"adapter_sha256":sha(adapter),
              "java_heap":"3GiB","timeout_s":30,"aggregate_rss_limit_gib":4,"cases":cases,
              "lock_path":str(LOCK_PATH),"locking":"exclusive advisory flock per process; wait excluded from process resource budget and inference timings",
              "options":base_manifest["options"],"oracle_source":"same immutable base manifest exact inclusion-exclusion oracles",
              "oracle_ground_checks":base_manifest["oracle_ground_checks"],"oracles":base_manifest["oracles"],
              "java_version":subprocess.run([str(_java_executable()),"-version"],capture_output=True,text=True).stderr,
              "environment":{key:os.environ.get(key) for key in ("PATH","JAVA_HOME","JAVA_TOOL_OPTIONS")},
              "no_reruns":"No BP or native-count candidate is rerun; each family/engine n8 point attempted once"}
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    records=[]
    with (output/"results.jsonl").open("x") as stream:
        for case in cases:
            key=f"{case['family']}-finite-ground-{case['engine']}-n8-heap3g"
            row={"key":key,**case}
            command=[str(_java_executable()),"-Xmx3g","-cp",str(output/"classes")+os.pathsep+jar,"CountAdapter",case["engine"],case["model"]]
            print(key,"waiting for shared 3GiB lock",flush=True)
            requested=time.perf_counter()
            row["lock_requested_utc"]=utc_now()
            with LOCK_PATH.open("a") as lock:
                fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
                row["lock_wait_s"]=time.perf_counter()-requested
                row["lock_acquired_utc"]=utc_now()
                print(key,"lock acquired",f"wait={row['lock_wait_s']:.3f}s",flush=True)
                try:
                    row.update(bounded(command,output/"logs"/(key+".log"),30,dict(os.environ,PYTHONHASHSEED="0")))
                finally:
                    row["lock_released_utc"]=utc_now()
                    fcntl.flock(lock.fileno(),fcntl.LOCK_UN)
            row["status"]=row["process_status"]
            if row["process_status"]=="process-ok":
                try:
                    row.update(validate(row,manifest["oracles"][f"{case['family']}/n8"]))
                except (KeyError,ValueError,TypeError,OverflowError) as error:
                    row.update(status="invalid_answer",validation_error=str(error))
            records.append(row)
            stream.write(json.dumps(row,sort_keys=True)+"\n");stream.flush()
            print(key,row["status"],f"process={row['process_wall_s']:.3f}s",flush=True)
    summary={"planned_trials":4,"attempted_trials":len(records),"status_counts":dict(Counter(row["status"] for row in records)),
             "all_successful":all(row["status"]=="ok" for row in records),"repetitions_per_point":1,
             "controller_wall_s_including_lock_wait":time.perf_counter()-began,"sum_lock_wait_s":sum(row["lock_wait_s"] for row in records),
             "records":records,"frozen_artifact_hashes":{str(path.relative_to(CONTROL)):sha(path) for directory in ("models","source-snapshot","classes")
                                                           for path in sorted((output/directory).iterdir()) if path.is_file()}}
    (output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps({key:summary[key] for key in ("planned_trials","attempted_trials","status_counts","sum_lock_wait_s")},indent=2),flush=True)


if __name__ == "__main__":
    _migration.historical_only()
