#!/usr/bin/env python3
"""Native-only prior-folding sensitivity; original completed BP is never rerun."""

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


import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import run_direct_relational as base


ROOT = Path(__file__).resolve().parent
ENGINES = ('lve',)


def planned_slots(grid, repetitions):
    return [row for row in base.planned_slots(grid, repetitions) if row['engine'] == 'lve']


def audit_coverage(rows, grid, repetitions):
    assert [base.slot_key(r) for r in rows] == [base.slot_key(r) for r in planned_slots(grid, repetitions)]
    stopped = set()
    for row in rows:
        assert row['engine'] == 'lve', 'This protocol must never rerun BP'
        if row['phase'] == 'preflight':
            assert row['status'] != 'not_attempted'
            continue
        key = row['family'], row['engine']
        if key in stopped:
            assert row['status'] == 'not_attempted' and row['reason'] and row['measurement'] is None
        else:
            assert row['status'] != 'not_attempted'
            if row['status'] != 'ok':
                stopped.add(key)


def comparisons(native_summary, bp_summary):
    """Ratios only for matched complete successful cohorts, never failed counts."""
    output = []
    bp = {(c['family'], c['n']): c for c in bp_summary['cohorts']
          if c['phase'] == 'formal' and c['engine'] == 'bp'}
    for native in native_summary['cohorts']:
        if native['phase'] != 'formal':
            continue
        baseline = bp[native['family'], native['n']]
        complete = native['complete_successful_cohort'] and baseline['complete_successful_cohort']
        result = {'family': native['family'], 'n': native['n'], 'lve_statuses': native['statuses'],
                  'bp_statuses': baseline['statuses'], 'both_complete_successful': complete,
                  'lve_median_charged_total_s': native['median_charged_total_s'],
                  'bp_median_charged_total_s': baseline['median_charged_total_s'],
                  'lve_median_charged_process_wall_s': native['median_charged_process_wall_s'],
                  'bp_median_charged_process_wall_s': baseline['median_charged_process_wall_s'],
                  'lve_over_bp_charged_total_ratio': None, 'lve_over_bp_process_wall_ratio': None,
                  'bp_reused_without_rerun': True}
        if complete:
            result['lve_over_bp_charged_total_ratio'] = native['median_charged_total_s'] / baseline['median_charged_total_s']
            result['lve_over_bp_process_wall_ratio'] = native['median_charged_process_wall_s'] / baseline['median_charged_process_wall_s']
        output.append(result)
    return output


def summary(rows, repetitions, baseline):
    result = base.make_summary(rows, repetitions)
    result['comparison_to_frozen_bp'] = comparisons(result, baseline)
    return result


def controller(args):
    import psutil
    models = base.load_module(args.models_module, 'folded_relational_models')
    reference = base.load_module(args.reference_module, 'folded_relational_reference')
    grid = base.prepare_grid(args, models)
    baseline = args.bp_results.resolve()
    base.audit_results(baseline)
    bp_manifest = json.loads((baseline / 'manifest.json').read_text())
    bp_summary = json.loads((baseline / 'summary.json').read_text())
    assert grid == bp_manifest['grid'], 'Sensitivity grid must match the frozen BP comparison'
    assert args.repetitions == bp_manifest['repetitions']
    for source in (args.reference_module, ROOT / 'direct_models.py'):
        frozen = next(item for item in bp_manifest['source_snapshot'] if item['path'] == str(source.resolve()))
        assert base.sha(source) == frozen['sha256'], 'Original reference/schema source changed since the BP batch'
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for name in ('models', 'stdout', 'stderr', 'classes', 'source-snapshot'):
        (output / name).mkdir()
    adapter = base.PILOT / 'CountAdapter.java'
    sources = [Path(__file__), Path(base.__file__), args.models_module, args.reference_module,
               ROOT / 'direct_models.py', ROOT / 'grid.json', ROOT / 'test_folded_lve.py', adapter]
    sources += [args.repo / base.SOURCES[base.PAPER_FAMILIES[family]] for family in grid]
    for module in (models, reference):
        sources += [Path(path) for path in getattr(module, 'SOURCE_PATHS', ())]
    snapshot = []
    for index, source in enumerate(dict.fromkeys(path.resolve() for path in sources)):
        target = output / 'source-snapshot' / f'{index:02d}-{source.name}'
        shutil.copyfile(source, target)
        snapshot.append({'path': str(source), 'sha256': base.sha(source), 'snapshot': str(target)})
    compile_command = [str(_javac_executable()), '-cp', str(args.jar), '-d', str(output / 'classes'), str(adapter)]
    with (output / 'stdout/javac.log').open('x') as out, (output / 'stderr/javac.log').open('x') as err:
        subprocess.run(compile_command, stdout=out, stderr=err, check=True, timeout=30)
    environment = dict(os.environ)
    environment['PYTHONHASHSEED'] = '0'
    manifest = {'schema_version': 'folded-prior-lve-v1', 'argv': sys.argv, 'grid': grid,
        'repetitions': args.repetitions, 'expected_slots': len(planned_slots(grid, args.repetitions)),
        'engines': list(ENGINES), 'runner_sha256': base.sha(__file__), 'frozen_controller_sha256': base.sha(base.__file__),
        'source_snapshot': snapshot, 'jar': str(args.jar), 'jar_sha256': base.sha(args.jar),
        'adapter_sha256': base.sha(adapter), 'repo': str(args.repo),
        'repo_sha': subprocess.check_output(['git', '-C', str(args.repo), 'rev-parse', 'HEAD'], text=True).strip(),
        'repo_status_porcelain': subprocess.check_output(['git', '-C', str(args.repo), 'status', '--porcelain'], text=True),
        'timeout_s': args.timeout, 'memory_gib': args.memory_gib, 'native_java_heap': '1g',
        'log_tolerance': args.log_tolerance, 'python': sys.version, 'psutil_version': psutil.__version__,
        'platform': platform.platform(), 'java_version': subprocess.run([str(args.java), '-version'], text=True, capture_output=True).stderr,
        'compile_command': compile_command, 'native_options': {'alpha': 0, 'verbose': False, 'ondemand': False, 'parameterised': False},
        'bp_results': str(baseline), 'bp_results_file_sha256': {name: base.sha(baseline / name)
            for name in ('manifest.json', 'results.jsonl', 'summary.json', 'complete.json')},
        'bp_rerun': False, 'oracles': {}, 'oracle_cost_s': {}, 'case_metadata': {},
        'representation': 'Same original predicates and formula schemas; only independent neutral0.5 priors folded into existing factors; no external grounding, bit encoding, relation elimination, or clause merging',
        'failure_gate': 'Every preflight domain independent; formal starts independently; first formal failure stops later repetitions/domains for that family/engine',
        'lifting_confirmation': 'Independent untimed native diagnostic required; parametric input alone is not evidence of fully lifted execution',
        'timing': {'charged_total_s': 'fresh folded model generation+write + native adapter parse/construct/infer',
                   'charged_process_wall_s': 'folded model generation+write + native whole-process elapsed',
                   'excluded': 'oracle evaluation, source snapshots, javac, validation and result serialization; frozen BP not rerun'},
        'environment': {k: environment.get(k) for k in ('PATH', 'LD_LIBRARY_PATH', 'GANAK', 'PYTHONHASHSEED')}}
    base.write_json(output / 'manifest.json', manifest)
    rows, stopped = [], {}
    with (output / 'results.jsonl').open('x') as stream:
        for slot in planned_slots(grid, args.repetitions):
            row = dict(slot)
            key = row['family'], row['engine']
            name = '-'.join(map(str, base.slot_key(row)))
            if row['phase'] == 'formal' and key in stopped:
                row.update(status='not_attempted', reason=stopped[key], measurement=None)
            else:
                row = base.execute_slot(args, models, reference, manifest, output, row, environment)
                oracle_key = f"{row['family']}/n{row['n']}"
                if oracle_key in manifest['oracles'] and oracle_key in bp_manifest['oracles']:
                    if manifest['oracles'][oracle_key] != bp_manifest['oracles'][oracle_key]:
                        row.update(status='reference_disagreement_with_frozen_bp',
                                   validation_error='Folded input must use the identical original count and Probe correction')
                        row.pop('charged_total_s', None)
                        row.pop('engine_cold_total_s', None)
                if row['phase'] == 'formal' and row['status'] != 'ok':
                    stopped[key] = f"{name}: {row['status']}"
            rows.append(row)
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
            stream.flush()
            base.write_json(output / 'summary.json', summary(rows, args.repetitions, bp_summary))
            print(name, row['status'], f"charged_total={row.get('charged_total_s')}", f"wall={row.get('charged_process_wall_s')}", flush=True)
    audit_coverage(rows, grid, args.repetitions)
    base.write_json(output / 'complete.json', {'complete': True, 'slots': len(rows),
        'statuses': dict(Counter(row['status'] for row in rows)), 'bp_rerun': False})


def audit_results(output):
    output = Path(output).resolve()
    manifest = json.loads((output / 'manifest.json').read_text())
    rows = [json.loads(line) for line in (output / 'results.jsonl').read_text().splitlines()]
    audit_coverage(rows, manifest['grid'], manifest['repetitions'])
    assert len(rows) == manifest['expected_slots']
    assert manifest['engines'] == ['lve'] and manifest['bp_rerun'] is False
    assert base.sha(manifest['jar']) == manifest['jar_sha256']
    baseline = Path(manifest['bp_results'])
    bp_manifest = json.loads((baseline / 'manifest.json').read_text())
    for name, digest in manifest['bp_results_file_sha256'].items():
        assert base.sha(baseline / name) == digest, 'Frozen BP data changed'
    for source in manifest['source_snapshot']:
        assert base.sha(source['snapshot']) == source['sha256']
    for key, oracle in manifest['oracles'].items():
        if key in bp_manifest['oracles']:
            assert oracle == bp_manifest['oracles'][key]
    pids = [row['pid'] for row in rows if 'pid' in row]
    assert len(pids) == len(set(pids))
    for row in rows:
        if row['status'] == 'not_attempted':
            assert 'process_wall_s' not in row
            continue
        if 'command' in row:
            assert '-Xmx1g' in row['command'] and 'CountAdapter' in row['command']
            assert '--bp-worker' not in row['command']
        if 'model' in row:
            assert base.sha(row['model']) == row['model_sha256']
        if row['status'] == 'ok':
            oracle = manifest['oracles'][f"{row['family']}/n{row['n']}"]
            assert base.validate(row, oracle, manifest['log_tolerance'])['status'] == 'ok'
            assert row['peak_rss_bytes'] <= manifest['memory_gib'] * 1024 ** 3
            assert math.isclose(row['charged_total_s'], row['external_preprocessing_s'] + row['measurement']['total_s'], rel_tol=1e-12)
            assert math.isclose(row['charged_process_wall_s'], row['external_preprocessing_s'] + row['process_wall_s'], rel_tol=1e-12)
    bp_summary = json.loads((baseline / 'summary.json').read_text())
    assert summary(rows, manifest['repetitions'], bp_summary) == json.loads((output / 'summary.json').read_text())
    print(json.dumps({'audit': 'PASS', 'slots': len(rows), 'fresh_processes': len(pids),
        'statuses': dict(Counter(row['status'] for row in rows)), 'bp_rerun': False}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models-module', type=Path, default=ROOT / 'folded_models.py')
    parser.add_argument('--reference-module', type=Path, default=ROOT / 'direct_reference.py')
    parser.add_argument('--case-grid', type=Path, default=ROOT / 'grid.json')
    parser.add_argument('--bp-results', type=Path, default=_output_for(__file__, 'results-r3'),
                        help='Fresh migrated direct-run output with matching source hashes')
    parser.add_argument('--output', type=Path, default=_output_for(__file__, 'folded-prior-r3'))
    parser.add_argument('--repo', type=Path, default=base.REPO)
    parser.add_argument('--bp-python', type=Path, default=base.PYTHON)
    parser.add_argument('--java', type=Path, default=base.JAVA)
    parser.add_argument('--jar', type=Path, default=base.JAR)
    parser.add_argument('--families', nargs='+')
    parser.add_argument('--preflight-domains', type=int, nargs='+', default=[1, 2])
    parser.add_argument('--domains', type=int, nargs='+', default=[4, 8, 16, 32])
    parser.add_argument('--repetitions', type=int, default=3)
    parser.add_argument('--timeout', type=float, default=30.)
    parser.add_argument('--memory-gib', type=float, default=4.)
    parser.add_argument('--log-tolerance', type=float, default=1e-8)
    parser.add_argument('--audit-results', type=Path)
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    if args.audit_results:
        audit_results(args.audit_results)
    else:
        if args.repetitions < 1 or args.timeout <= 0 or args.memory_gib <= 0:
            parser.error('Positive repetition/resource limits required')
        controller(args)


if __name__ == '__main__':
    main()
