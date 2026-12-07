#!/usr/bin/env python3
"""Separate, single-trial heap controls for pre-existing Java heap failures."""
from __future__ import annotations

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
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
LOCK = _migration.native_lock()
SPECS = (
    ('results-scout', '3-edge-disjoint-perfect-matchings', 6, 'lve'),
    ('results-scout', '3-edge-disjoint-perfect-matchings', 6, 'ljt'),
    ('results-scout', 'properly-5-coloured-undirected-3-regular', 6, 'lve'),
    ('closed-form-extension', 'permutations', 8, 'lve'),
    ('closed-form-extension', 'permutations', 8, 'ljt'),
    ('closed-form-extension', 'derangements', 8, 'lve'),
    ('closed-form-extension', 'derangements', 8, 'ljt'),
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def selected_originals():
    selected = []
    for cohort, family, n, engine in SPECS:
        directory = PARENT / cohort
        rows = load_rows(directory / 'results.jsonl')
        candidates = [r for r in rows if (r['family'], r['n'], r['engine']) == (family, n, engine)]
        if len(candidates) != 1:
            raise ValueError(f'Missing or duplicate original: {cohort}/{family}/{n}/{engine}')
        row = candidates[0]
        if row['status'] != 'java_heap_space' or 'Java heap space' not in Path(row['log']).read_text():
            raise ValueError('Selected original is not an explicit Java heap-space failure')
        if any(r['family'] == family and r['engine'] == engine and r['n'] < n
               and r['status'] != 'ok' for r in rows):
            raise ValueError('Selected original is not the first failure in its cohort')
        manifest = json.loads((directory / 'manifest.json').read_text())
        if sha(row['model']) != row['model_sha256']:
            raise ValueError('Original model hash mismatch')
        for relative, key in [('run_cardinality.py', 'runner_sha256'), ('CountAdapter.java', 'adapter_sha256')]:
            if sha(directory / 'source-snapshot' / relative) != manifest[key]:
                raise ValueError('Original source snapshot hash mismatch')
        if sha(manifest['jar']) != manifest['jar_sha256']:
            raise ValueError('Original JAR hash mismatch')
        selected.append((cohort, row, manifest))
    return selected


def main():
    originals = selected_originals()
    output = _output_for(__file__, 'results')
    output.mkdir(parents=True, exist_ok=False)
    for name in ('models', 'logs', 'classes', 'source-snapshot'):
        (output / name).mkdir()
    first = PARENT / originals[0][0]
    source = output / 'source-snapshot'
    for name in ('run_cardinality.py', 'CountAdapter.java'):
        shutil.copyfile(first / 'source-snapshot' / name, source / name)
    shutil.copyfile(__file__, source / 'run_controls.py')
    helper_sha = sha(source / 'run_cardinality.py')
    adapter_sha = sha(source / 'CountAdapter.java')
    jar = Path(originals[0][2]['jar'])
    jar_sha = sha(jar)
    for _, _, manifest in originals:
        if (manifest['runner_sha256'], manifest['adapter_sha256'], manifest['jar_sha256']) != (helper_sha, adapter_sha, jar_sha):
            raise ValueError('Selected cohorts do not share the identical helper, adapter, and native JAR')
    spec = importlib.util.spec_from_file_location('frozen_cardinality_control', source / 'run_cardinality.py')
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    compile_command = [str(_javac_executable()), '-cp', str(jar), '-d', str(output / 'classes'), str(source / 'CountAdapter.java')]
    compile_result = subprocess.run(compile_command, capture_output=True, text=True, timeout=30)
    (output / 'logs' / 'javac.log').write_text(compile_result.stdout + compile_result.stderr)
    if compile_result.returncode:
        raise RuntimeError('Unchanged adapter did not compile')
    inputs = []
    for cohort, original, original_manifest in originals:
        model = output / 'models' / Path(original['model']).name
        if not model.exists():
            shutil.copyfile(original['model'], model)
        inputs.append({'cohort': cohort, 'original_results_file': str(PARENT / cohort / 'results.jsonl'),
                       'original_results_sha256': sha(PARENT / cohort / 'results.jsonl'),
                       'original_manifest_file': str(PARENT / cohort / 'manifest.json'),
                       'original_manifest_sha256': sha(PARENT / cohort / 'manifest.json'),
                       'original_log_sha256': sha(original['log']), 'original_record': original,
                       'model': str(model), 'model_sha256': sha(model)})
    manifest = {'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
                'scope': 'Separate single-trial heap controls; original 1-GiB results remain unchanged',
                'selection': 'Explicit first Java heap-space failures only; exclude VM-array-size failures',
                'planned_attempts': len(inputs), 'repetitions': 1, 'java_heap_gib': 3,
                'timeout_s': 30, 'rss_limit_gib': 4, 'shared_lock': str(LOCK),
                'runner_sha256': sha(__file__), 'parent_helper_sha256': helper_sha,
                'adapter_sha256': adapter_sha, 'jar': str(jar), 'jar_sha256': jar_sha,
                'compile_command': compile_command,
                'java_version': subprocess.run([str(_java_executable()), '-version'], capture_output=True, text=True).stderr,
                'python': sys.executable, 'inputs': inputs,
                'timing_scope': 'Fresh native process; parser, model construction, and Probe query retained; lock wait excluded',
                'no_production_changes': True, 'bp_rerun': False}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    records = []
    with (output / 'results.jsonl').open('x') as stream:
        for entry in inputs:
            original = entry['original_record']
            command = [str(_java_executable()), '-Xmx3g', '-cp', str(output / 'classes') + os.pathsep + str(jar),
                       'CountAdapter', original['engine'], entry['model']]
            log = output / 'logs' / f"{original['family']}-n{original['n']}-{original['engine']}.log"
            row = {'family': original['family'], 'n': original['n'], 'engine': original['engine'], 'rep': 0,
                   'original_cohort': entry['cohort'], 'original_status': original['status'],
                   'original_record': original, 'model': entry['model'], 'model_sha256': entry['model_sha256'],
                   'oracle_exact': original['oracle_exact'], 'correction_log': original['correction_log'],
                   'java_heap_gib': 3, 'timeout_s': 30, 'rss_limit_gib': 4}
            waiting = time.perf_counter()
            with LOCK.open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                row['lock_wait_s'] = time.perf_counter() - waiting
                row.update(helper.bounded(command, log, 30))
                fcntl.flock(lock, fcntl.LOCK_UN)
            row['raw_process_status'] = row['status']
            if row['status'] == 'process_ok':
                row.update(helper.validate(row, int(row['oracle_exact']), row['correction_log']))
            row['log_sha256'] = sha(log)
            records.append(row)
            stream.write(json.dumps(row, sort_keys=True) + '\n')
            stream.flush()
            print(row['family'], row['n'], row['engine'], row['status'], row['process_wall_s'], flush=True)
    (output / 'summary.json').write_text(json.dumps({'planned_attempts': len(inputs), 'attempts': len(records),
        'statuses': dict(Counter(r['status'] for r in records)), 'single_trials_not_medians': True,
        'original_statuses_unchanged': True, 'rows': [{k: r.get(k) for k in ('family', 'n', 'engine', 'status',
        'original_status', 'process_wall_s', 'peak_rss_bytes', 'log_z_abs_error', 'raw_process_status')} for r in records]}, indent=2) + '\n')


if __name__ == "__main__":
    _migration.historical_only()
