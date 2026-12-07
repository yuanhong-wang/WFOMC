#!/usr/bin/env python3
"""Audit and summarize both direct-input factorizations without running solvers."""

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
import argparse
import csv
import hashlib
import json
from pathlib import Path

import run_direct_relational as base
import run_folded_lve as folded

ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def cohort_range(raw, family, n, engine, field, repetitions=3):
    selected = [r for r in raw if r['phase'] == 'formal' and r['family'] == family
                and r['n'] == n and r['engine'] == engine]
    if len(selected) != repetitions or any(r['status'] != 'ok' for r in selected):
        return None
    return [min(r[field] for r in selected), max(r[field] for r in selected)]


def status_text(statuses):
    return next((s for s in statuses if s != 'not_attempted'), 'not_attempted')


def format_time(value, statuses):
    return f'{value:.5f}' if value is not None else status_text(statuses)


def historical_main():
    first = ROOT / 'results-r3'
    second = ROOT / 'folded-prior-r3'
    base.audit_results(first)
    folded.audit_results(second)
    first_raw, second_raw = rows(first / 'results.jsonl'), rows(second / 'results.jsonl')
    first_summary, second_summary = read_json(first / 'summary.json'), read_json(second / 'summary.json')
    comparison = second_summary['comparison_to_frozen_bp']
    assert len(comparison) == 27
    for item in comparison:
        for engine, raw in [('bp', first_raw), ('lve', second_raw)]:
            for field in ('charged_total_s', 'charged_process_wall_s'):
                item[f'{engine}_{field}_range_s'] = cohort_range(
                    raw, item['family'], item['n'], engine, field)
        if not item['both_complete_successful']:
            assert item['lve_over_bp_charged_total_ratio'] is None
            assert item['lve_over_bp_process_wall_ratio'] is None
    original_native = {(r['family'], r['n']): r for r in first_summary['cohorts']
                       if r['phase'] == 'formal' and r['engine'] == 'lve'}
    for item in comparison:
        item['separate_prior_lve_statuses'] = original_native[item['family'], item['n']]['statuses']
    batches = {}
    for label, directory, raw in [('separate_prior', first, first_raw), ('folded_prior', second, second_raw)]:
        pids = [r['pid'] for r in raw if 'pid' in r]
        batches[label] = {'audit': 'PASS', 'slots': len(raw), 'fresh_processes': len(pids),
            'status_counts': dict(Counter(r['status'] for r in raw)),
            'artifacts_sha256': {name: sha(directory / name) for name in
                                ('manifest.json', 'results.jsonl', 'summary.json', 'complete.json')}}
    frozen_test = first / 'source-snapshot/10-test_direct_reference.py'
    current_test = ROOT / 'test_direct_reference.py'
    qa = {'frozen_first_batch_test_sha256': sha(frozen_test),
          'current_semantic_test_sha256': sha(current_test),
          'qualification': 'A test-only float(fmpq) compatibility error was corrected to '
          'float(as_fraction(fmpq)) after the first snapshot. The frozen snapshot was not '
          'rewritten. Model, oracle, controller and inference sources were unchanged by '
          'this correction. Current semantic tests are checked separately.'}
    audit_path = ROOT / 'operator-audits/execution-audit.json'
    execution = read_json(audit_path)
    assert execution['timing_eligible'] is False
    for run in execution['verbose_diagnostic_runs']:
        assert sha(Path(run['raw_result'])) == run['raw_result_sha256']
    for key in ('quiet_after_only_result', 'original_adapter_repeatability_result'):
        assert sha(Path(execution[key])) == execution[key + '_sha256']
    operator_summary = {'path': str(audit_path), 'sha256': sha(audit_path),
                        'protocol': execution['protocol'], 'findings': execution['findings'],
                        'limitations': execution['limitations']}
    result = {'batches': batches, 'comparison': comparison, 'operator_audit': operator_summary,
              'timing_units': 'seconds', 'ratio_definition': 'LVE median / BP median; >1 favors BP',
              'timing_eligibility': 'Only three individually validated successful fresh processes',
              'numeric_qualification': 'BP uses exact rational arithmetic; native LVE uses binary64. '
              'Native counts are checked in log space to 1e-8, not asserted rationally identical. '
              'AA/WebKB reference counts at n>3 use an independent binary64 positive histogram sum.',
              'test_snapshot_qa': qa}
    (ROOT / 'analysis.json').write_text(json.dumps(result, indent=2) + '\n')
    fields = ['family', 'n', 'bp_median_charged_total_s', 'lve_median_charged_total_s',
              'lve_over_bp_charged_total_ratio', 'bp_median_charged_process_wall_s',
              'lve_median_charged_process_wall_s', 'lve_over_bp_process_wall_ratio',
              'bp_statuses', 'lve_statuses', 'separate_prior_lve_statuses']
    with (ROOT / 'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in comparison:
            writer.writerow({key: json.dumps(item[key]) if key.endswith('statuses') else item[key]
                             for key in fields})
    table = ['# Complete formal grid', '',
             'Times are validated three-process medians in seconds. Cold totals include '
             'fresh input preparation, native parsing/construction/inference or BP source '
             'construction/compilation/search/DP. Process totals additionally include '
             'runtime startup, imports, and child-side result extraction, conversion, '
             'hashing and serialization. A failed answer has no eligible runtime. '
             'LVE uses the folded-prior original-predicate representation. '
             'A ratio greater than one favors BP.', '',
             '| Family | n | BP cold | LVE cold/status | LVE/BP cold | BP process | LVE process |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for item in comparison:
        ratio = item['lve_over_bp_charged_total_ratio']
        values = [item['family'], str(item['n']),
                  format_time(item['bp_median_charged_total_s'], item['bp_statuses']),
                  format_time(item['lve_median_charged_total_s'], item['lve_statuses']),
                  f'{ratio:.4f}' if ratio is not None else '—',
                  format_time(item['bp_median_charged_process_wall_s'], item['bp_statuses']),
                  format_time(item['lve_median_charged_process_wall_s'], item['lve_statuses'])]
        table.append('| ' + ' | '.join(values) + ' |')
    table += ['', '`not_attempted` means the predeclared first-failure gate stopped later '
              'formal repetitions and domain sizes for that family/backend. Preflight '
              'outcomes and the first factorization are retained in the raw artifacts.']
    (ROOT / 'timing-table.md').write_text('\n'.join(table) + '\n')
    print(json.dumps({'analysis': 'PASS', 'formal_settings': len(comparison),
                      'matched_complete_settings': sum(r['both_complete_successful'] for r in comparison),
                      'batches': batches}, indent=2))


def _operator_audit(path):
    """Validate an optional diagnostic artifact without making it timing data."""
    execution = read_json(path)
    assert execution['timing_eligible'] is False
    for run in execution['verbose_diagnostic_runs']:
        assert sha(Path(run['raw_result'])) == run['raw_result_sha256']
    for key in ('quiet_after_only_result', 'original_adapter_repeatability_result'):
        assert sha(Path(execution[key])) == execution[key + '_sha256']
    return {'path': str(path), 'sha256': sha(path), 'protocol': execution['protocol'],
            'findings': execution['findings'], 'limitations': execution['limitations']}


def analyze_fresh(direct_results, folded_results, output_dir, operator_audit=None):
    """Audit fresh migrated runs and write new derived reports, never raw data.

    The two existing audit_results implementations retain their original strict
    source, artifact, posterior, resource and complete-cohort checks. This adds
    no historical hash fallback and does not require old test-snapshot names.
    """
    first, second = Path(direct_results).resolve(), Path(folded_results).resolve()
    destination = Path(output_dir).resolve()
    _migration.validate_output(destination)
    if any(destination == root or destination.is_relative_to(root) for root in (first, second)):
        raise ValueError('Derived reports must be outside both input result trees')
    if destination.exists():
        raise FileExistsError(f'Report output already exists: {destination}')
    base.audit_results(first)
    folded.audit_results(second)
    first_manifest = read_json(first / 'manifest.json')
    second_manifest = read_json(second / 'manifest.json')
    assert Path(second_manifest['bp_results']).resolve() == first, 'Folded run references a different direct baseline'
    assert first_manifest['grid'] == second_manifest['grid'], 'Direct/folded grids differ'
    repetitions = first_manifest['repetitions']
    assert repetitions > 0 and repetitions == second_manifest['repetitions']
    first_raw, second_raw = rows(first / 'results.jsonl'), rows(second / 'results.jsonl')
    first_summary, second_summary = read_json(first / 'summary.json'), read_json(second / 'summary.json')
    comparison = folded.comparisons(second_summary, first_summary)
    expected_settings = {(family, n) for family, spec in first_manifest['grid'].items() for n in spec['domains']}
    assert {(r['family'], r['n']) for r in comparison} == expected_settings
    assert len(comparison) == len(expected_settings), 'Duplicate formal comparison settings'
    original_native = {(r['family'], r['n']): r for r in first_summary['cohorts']
                       if r['phase'] == 'formal' and r['engine'] == 'lve'}
    for item in comparison:
        for engine, raw in [('bp', first_raw), ('lve', second_raw)]:
            for field in ('charged_total_s', 'charged_process_wall_s'):
                item[f'{engine}_{field}_range_s'] = cohort_range(
                    raw, item['family'], item['n'], engine, field, repetitions)
        if not item['both_complete_successful']:
            assert item['lve_over_bp_charged_total_ratio'] is None
            assert item['lve_over_bp_process_wall_ratio'] is None
        item['separate_prior_lve_statuses'] = original_native[item['family'], item['n']]['statuses']
    batches = {}
    for label, directory, raw in [('separate_prior', first, first_raw), ('folded_prior', second, second_raw)]:
        complete = read_json(directory / 'complete.json')
        assert complete['complete'] is True and complete['slots'] == len(raw)
        batches[label] = {'audit': 'PASS', 'path': str(directory), 'slots': len(raw),
                         'repetitions': repetitions, 'fresh_processes': sum('pid' in r for r in raw),
                         'status_counts': dict(Counter(r['status'] for r in raw)),
                         'artifacts_sha256': {name: sha(directory / name) for name in
                             ('manifest.json', 'results.jsonl', 'summary.json', 'complete.json')}}
    result = {'schema_version': 1, 'batches': batches, 'comparison': comparison,
              'operator_audit': _operator_audit(Path(operator_audit).resolve()) if operator_audit else None,
              'timing_units': 'seconds', 'ratio_definition': 'LVE median / BP median; >1 favors BP',
              'timing_eligibility': f'Only complete cohorts of {repetitions} individually validated successful fresh processes',
              'numeric_qualification': 'BP uses exact rational arithmetic; native LVE uses binary64. '
                  'Native counts retain the original per-run validation and log tolerance; '
                  'no failed or incomplete cohort receives a timing ratio.',
              'analysis_script_sha256': sha(Path(__file__))}
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'analysis.json').write_text(json.dumps(result, indent=2) + '\n')
    fields = ['family', 'n', 'bp_median_charged_total_s', 'lve_median_charged_total_s',
              'lve_over_bp_charged_total_ratio', 'bp_median_charged_process_wall_s',
              'lve_median_charged_process_wall_s', 'lve_over_bp_process_wall_ratio',
              'bp_statuses', 'lve_statuses', 'separate_prior_lve_statuses']
    with (destination / 'comparison.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in comparison:
            writer.writerow({key: json.dumps(item[key]) if key.endswith('statuses') else item[key] for key in fields})
    table = ['# Formal comparison grid', '',
             f'Times are complete {repetitions}-process cohort medians in seconds. '
             'Failed or incomplete cohorts have no timing ratio. A ratio greater than one favors BP.', '',
             '| Family | n | BP cold | LVE cold/status | LVE/BP cold | BP process | LVE process |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for item in comparison:
        ratio = item['lve_over_bp_charged_total_ratio']
        values = [item['family'], str(item['n']),
                  format_time(item['bp_median_charged_total_s'], item['bp_statuses']),
                  format_time(item['lve_median_charged_total_s'], item['lve_statuses']),
                  f'{ratio:.4f}' if ratio is not None else '—',
                  format_time(item['bp_median_charged_process_wall_s'], item['bp_statuses']),
                  format_time(item['lve_median_charged_process_wall_s'], item['lve_statuses'])]
        table.append('| ' + ' | '.join(values) + ' |')
    (destination / 'timing-table.md').write_text('\n'.join(table) + '\n')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description='Strictly audit and summarize fresh migrated direct/folded runs; no solvers are run.')
    parser.add_argument('--direct-results', type=Path, default=_output_for(__file__, 'results-r3'))
    parser.add_argument('--folded-results', type=Path, default=_output_for(__file__, 'folded-prior-r3'))
    parser.add_argument('--output-dir', type=Path, default=_output_for(__file__, 'analysis'))
    parser.add_argument('--operator-audit', type=Path, help='Optional separately recorded diagnostic; never timing-eligible')
    args = parser.parse_args(argv)
    result = analyze_fresh(args.direct_results, args.folded_results, args.output_dir, args.operator_audit)
    print(json.dumps({'analysis': 'PASS', 'formal_settings': len(result['comparison']),
                      'matched_complete_settings': sum(r['both_complete_successful'] for r in result['comparison']),
                      'output_dir': str(args.output_dir.resolve())}, indent=2))


if __name__ == '__main__':
    main()
