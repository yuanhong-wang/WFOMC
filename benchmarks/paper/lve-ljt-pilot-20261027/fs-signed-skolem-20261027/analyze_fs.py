#!/usr/bin/env python3
"""Validate the completed campaign and export qualified comparison summaries."""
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


import csv
import json
import math
from pathlib import Path
import re

import run_pair_scaling as campaign

ROOT = Path(__file__).resolve().parent


def main():
    path = ROOT / 'pair-scaling-r3'
    campaign.audit_results(path)
    manifest = json.loads((path / 'manifest.json').read_text())
    rows = [json.loads(line) for line in (path / 'results.jsonl').read_text().splitlines()]
    # Recompute reference counts independently of stored manifest answers.
    oracle = campaign.ExactFSOracle(max(manifest['domains']))
    for n in manifest['domains']:
        reference = campaign.base.BASE.rational_summary(oracle.value(n))
        assert reference == manifest['oracles'][str(n)]
    summary = campaign.make_summary(rows, manifest['domains'], manifest['repetitions'])
    table = []
    for n in manifest['domains']:
        cohorts = {engine: next(item for item in summary['cohorts'] if item['n'] == n and item['engine'] == engine)
                   for engine in ('lve', 'bp')}
        lve, bp = cohorts['lve'], cohorts['bp']
        both_complete = all(item['complete_successful_cohort'] for item in cohorts.values())
        table.append({'n': n, 'lve_statuses': ';'.join(lve['statuses']), 'bp_statuses': ';'.join(bp['statuses']),
                      'lve_charged_total_s': lve['median_charged_total_s'],
                      'bp_charged_total_s': bp['median_charged_total_s'],
                      'lve_over_bp_charged_total': lve['median_charged_total_s'] / bp['median_charged_total_s'] if both_complete else None,
                      'lve_charged_process_wall_s': lve['median_charged_process_wall_s'],
                      'bp_charged_process_wall_s': bp['median_charged_process_wall_s'],
                      'lve_over_bp_charged_process_wall': lve['median_charged_process_wall_s'] / bp['median_charged_process_wall_s'] if both_complete else None})
    native = [row for row in rows if row['engine'] == 'lve' and row['status'] == 'ok']
    bp_rows = [row for row in rows if row['engine'] == 'bp' and row['status'] == 'ok']
    error = max(row['log_odds_absolute_error'] for row in native)
    diagnostics = []
    for directory in sorted(ROOT.glob('diagnostic-pair-no-constraint-lve-n*')):
        result = json.loads((directory / 'result.json').read_text())
        model = Path(result['model'])
        n = int(re.search(r'guaranteed Person p\[(\d+)\]', model.read_text()).group(1))
        assert campaign.sha(model) == result['model_sha256']
        assert result['returncode'] == 0 and result['stop_reason'] is None
        posterior = result['markers']['FS_DIAGNOSTIC_RESULT']
        pt, pf = posterior['prob_true'], posterior['prob_false']
        reference = campaign.base.BASE.rational_summary(oracle.value(n))
        expected = float(campaign.Decimal(reference['log_z_decimal']) - campaign.pair.log_c(n))
        diagnostic_error = abs(math.log(pt) - math.log(pf) - expected)
        assert pt > 0 and pf > 0 and diagnostic_error <= 1e-8
        assert result['native_counters'] == {'ops': 4, 'opsSO': 1, 'opsCC': 3, 'opsCE': 0, 'opsPr': 0, 'opsAb': 0, 'opsSp': 0}
        diagnostics.append({'directory': directory.name, 'model_sha256': result['model_sha256'],
                            'n': n, 'log_odds_absolute_error': diagnostic_error, 'answer_matches': True,
                            'stop_reason': result['stop_reason'], 'returncode': result['returncode'],
                            'counters': result['native_counters'], 'selected_operator_counts': result['selected_operator_counts']})
    analysis = {'complete': True, 'slots': len(rows), 'status_counts': summary['status_counts'],
                'successful_native_counts': len(native), 'successful_exact_bp_counts': len(bp_rows),
                'all_bp_successes_exact_hash_equal': all(row['exact_hash_matches'] for row in bp_rows),
                'max_native_log_odds_absolute_error': error,
                'max_native_relative_count_error_bound': math.expm1(error),
                'native_external_preprocessing_s_range': [min(row['external_preprocessing_s'] for row in native),
                                                         max(row['external_preprocessing_s'] for row in native)],
                'comparison': table, 'actual_operator_diagnostics': diagnostics,
                'qualifications': [
                    'Native LVE input has analytically pair-marginalized friendship and jointly represented unary states; native engine does not perform these preprocessing steps.',
                    'Every native call is charged for fresh constant-sized input generation; validation/oracle generation is outside timing.',
                    'BP uses the original paper FS source including existential quantification and exact arithmetic; LVE uses binary64 signed and square-root potentials.',
                    'Native finite joint type has four valid values plus an extra NULL state with zero unary weight.',
                    'Lifted operator evidence applies to separately audited runs, not an unmeasured peak-arity or arbitrary-domain theorem.',
                    'No LJT count passed the small-case gate; no LJT speed or scaling comparison is accepted.',
                    'Failed and not-attempted cohorts have no median or speedup; timeouts are not exact runtimes.'],
                'source_sha256': campaign.sha(__file__), 'raw_results_sha256': campaign.sha(path / 'results.jsonl'),
                'manifest_sha256': campaign.sha(path / 'manifest.json')}
    (ROOT / 'analysis.json').write_text(json.dumps(analysis, indent=2) + '\n')
    with (ROOT / 'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    print(json.dumps(analysis, indent=2))


if __name__ == "__main__":
    _migration.historical_only()
