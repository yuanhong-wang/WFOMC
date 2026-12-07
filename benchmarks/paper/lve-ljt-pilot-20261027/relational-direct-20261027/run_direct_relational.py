#!/usr/bin/env python3
"""Fresh-process direct-BLOG LVE / original-paper-input BP controller.

Encoding and independent-reference modules are separate, frozen inputs. The
controller performs no grounding, relation elimination, or encoding rewrite.
Provider contract: models.build_text(family,n); reference.summary(family,n)
returns log_z_decimal, zero and (where exact) value_sha256, plus
expected_log_odds_decimal for the native Probe ratio. Optional model metadata
and source paths are recorded, never used to alter native inference.
"""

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
from dataclasses import asdict
from decimal import Decimal, localcontext
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import statistics
import subprocess
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent
JAVA = _java_executable()
JAR = _lifted_jar()
REPO = _repository_root()
PYTHON = _python_executable()
DIAGNOSTICS = _paper_root() / "run_odsq_diagnostics.py"
PAPER_FAMILIES = {
    'fs': 'friends-smokers', 'friends-smokers': 'friends-smokers',
    'imdb': 'imdb-worked-under-fo2', 'imdb-worked-under-fo2': 'imdb-worked-under-fo2',
    'id2': 'id2-gene-regulation', 'id2-gene-regulation': 'id2-gene-regulation',
    'academic-advising': 'academic-advising', 'webkb': 'webkb-link-classification',
    'webkb-link-classification': 'webkb-link-classification',
}
SOURCES = {
    'friends-smokers': 'models/friends-smokes.wfomcs',
    **{name: f'models/paper/{name}.mln' for name in
       ('imdb-worked-under-fo2', 'id2-gene-regulation', 'academic-advising', 'webkb-link-classification')},
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temporary.replace(path)


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, Path(path).resolve())
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def rational_summary(value):
    value = Fraction(value)
    if value < 0:
        raise ValueError('Negative model count')
    digest = hashlib.sha256()
    for integer in (value.numerator, value.denominator):
        payload = integer.to_bytes((integer.bit_length() + 7) // 8, 'big')
        digest.update(len(payload).to_bytes(8, 'big'))
        digest.update(payload)
    with localcontext() as context:
        context.prec = 100
        log_z = str(Decimal(value.numerator).ln() - Decimal(value.denominator).ln()) if value else None
    return {'zero': not bool(value), 'value_sha256': digest.hexdigest(), 'log_z_decimal': log_z,
            'numerator_bits': value.numerator.bit_length(), 'denominator_bits': value.denominator.bit_length()}


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def validate(row, oracle, tolerance=1e-8):
    measurement = row.get('measurement')
    if measurement is None:
        return {'status': 'missing_measurement'}
    if not finite(measurement.get('total_s')) or measurement['total_s'] < 0:
        return {'status': 'invalid_answer', 'validation_error': 'invalid engine total'}
    if measurement.get('status') != 'ok':
        return {'status': 'invalid_answer', 'validation_error': 'engine measurement status not ok'}
    if measurement.get('engine', row['engine']) != row['engine']:
        return {'status': 'invalid_answer', 'validation_error': 'wrong engine measurement'}
    if row['engine'] == 'bp':
        if oracle.get('value_sha256'):
            matched = measurement.get('value_sha256') == oracle['value_sha256']
            return {'status': 'ok' if matched else 'answer_mismatch', 'exact_hash_matches': matched}
        if oracle.get('zero'):
            matched = measurement.get('zero') is True
            return {'status': 'ok' if matched else 'answer_mismatch', 'exact_zero_matches': matched}
        try:
            error = abs(Decimal(measurement['log_z_decimal']) - Decimal(oracle['log_z_decimal']))
        except (KeyError, TypeError, ArithmeticError):
            return {'status': 'invalid_answer', 'validation_error': 'missing/nonfinite count log'}
        return {'status': 'ok' if error.is_finite() and error <= Decimal(str(tolerance)) else 'answer_mismatch',
                'log_z_absolute_error_decimal': str(error), 'exact_hash_matches': None,
                'validation_kind': 'independent logZ reference; BP exact hash retained but not independently hash-validated'}
    pt, pf = measurement.get('prob_true'), measurement.get('prob_false')
    if not (finite(pt) and finite(pf) and pf > 0 and pt >= 0 and
            math.isclose(pt + pf, 1., rel_tol=1e-10, abs_tol=1e-12)):
        return {'status': 'invalid_posterior'}
    if measurement.get('domain_n') != -1 or measurement.get('z') is not None:
        return {'status': 'invalid_answer', 'validation_error': 'native adapter was not in generic count mode'}
    if oracle.get('zero'):
        matched = pt == 0
        return {'status': 'ok' if matched else 'answer_mismatch', 'zero_bin_matches': matched}
    if pt <= 0:
        return {'status': 'invalid_posterior'}
    try:
        expected = float(Decimal(oracle['expected_log_odds_decimal']))
    except (KeyError, TypeError, ArithmeticError):
        return {'status': 'invalid_reference', 'validation_error': 'missing expected native log odds'}
    if not math.isfinite(expected):
        return {'status': 'invalid_reference'}
    observed = math.log(pt) - math.log(pf)
    error = abs(expected - observed)
    return {'status': 'ok' if error <= tolerance else 'answer_mismatch', 'expected_log_odds': expected,
            'observed_log_odds': observed, 'log_odds_absolute_error': error}


def bounded(command, stdout_log, stderr_log, timeout, memory_gib, env):
    import psutil
    started, peak, termination = time.perf_counter(), 0, None
    with Path(stdout_log).open('x') as stdout, Path(stderr_log).open('x') as stderr:
        process = subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr, env=env, start_new_session=True)
        observed = psutil.Process(process.pid)
        while process.poll() is None:
            try:
                peak = max(peak, sum(p.memory_info().rss for p in [observed] + observed.children(recursive=True) if p.is_running()))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            if peak > memory_gib * 1024 ** 3:
                termination = 'rss_limit'
            elif time.perf_counter() - started > timeout:
                termination = 'timeout'
            if termination:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                break
            time.sleep(.02)
        process.wait()
    # Stop the process timer before loading/serializing logs or validating counts.
    wall = time.perf_counter() - started
    if termination is None and wall > timeout:
        termination = 'timeout'
    stdout_text = Path(stdout_log).read_text(errors='replace')
    stderr_text = Path(stderr_log).read_text(errors='replace')
    measurement = None
    for line in stdout_text.splitlines():
        if line.startswith('{') and line.endswith('}'):
            try:
                measurement = json.loads(line)
            except json.JSONDecodeError:
                pass
    status = termination or ('process_ok' if process.returncode == 0 else 'error')
    if termination is None:
        if 'Requested array size exceeds VM limit' in stderr_text:
            status = 'java_array_size_limit'
        elif 'Java heap space' in stderr_text:
            status = 'java_heap_space'
    return {'process_status': status, 'status': status, 'pid': process.pid, 'command': command,
            'returncode': process.returncode, 'process_wall_s': wall, 'peak_rss_bytes': peak,
            'stdout_log': str(stdout_log), 'stderr_log': str(stderr_log), 'measurement': measurement}


def slot_key(row):
    return row['phase'], row['family'], row['n'], row['engine'], row['rep']


def planned_slots(grid, repetitions):
    return [{'phase': phase, 'family': family, 'n': n, 'engine': engine, 'rep': rep}
            for family, case in grid.items()
            for phase in ('preflight', 'formal')
            for n in case['preflight' if phase == 'preflight' else 'domains']
            for engine in ('lve', 'bp')
            for rep in range(1 if phase == 'preflight' else repetitions)]


def audit_coverage(rows, grid, repetitions):
    expected = [slot_key(row) for row in planned_slots(grid, repetitions)]
    assert [slot_key(row) for row in rows] == expected, 'Incomplete/duplicate/reordered terminal slots'
    stopped = set()
    for row in rows:
        if row['phase'] == 'preflight':
            assert row['status'] != 'not_attempted', 'Every preflight domain must be attempted independently'
            continue
        key = row['family'], row['engine']
        if key in stopped:
            assert row['status'] == 'not_attempted' and row['reason'] and row['measurement'] is None
        else:
            assert row['status'] != 'not_attempted'
            if row['status'] != 'ok':
                stopped.add(key)


def make_summary(rows, repetitions):
    cohorts = []
    keys = sorted({(r['phase'], r['family'], r['n'], r['engine']) for r in rows})
    for phase, family, n, engine in keys:
        selected = [r for r in rows if (r['phase'], r['family'], r['n'], r['engine']) == (phase, family, n, engine)]
        required = 1 if phase == 'preflight' else repetitions
        good = [r for r in selected if r['status'] == 'ok']
        complete = len(selected) == required and len(good) == required
        cohort = {'phase': phase, 'family': family, 'n': n, 'engine': engine,
                  'statuses': [r['status'] for r in selected], 'successful_repetitions': len(good),
                  'complete_successful_cohort': complete, 'timing_kind': 'single_preflight' if phase == 'preflight' else 'three_fresh_repetitions' if required == 3 else f'{required}_fresh_repetitions'}
        for field in ('engine_cold_total_s', 'external_preprocessing_s', 'charged_total_s', 'process_wall_s', 'charged_process_wall_s'):
            cohort['median_' + field] = statistics.median(r[field] for r in good) if complete else None
        cohorts.append(cohort)
    return {'slots': len(rows), 'status_counts': dict(Counter(r['status'] for r in rows)),
            'cohorts': cohorts, 'no_successful_only_medians': True}


def bp_worker(args):
    import_started = time.perf_counter()
    sys.path[:0] = [str(args.repo / 'src'), str(args.repo)]
    from benchmarks.run_paper import build_paper_benchmark_case
    from wfomc import AlgoName, AlgoOptions, Domain, RuntimeContext, WeightOptions, compile_problem, solve
    diag = load_module(DIAGNOSTICS, 'direct_relational_bp_diagnostics')
    imported = time.perf_counter()
    family = PAPER_FAMILIES[args.family]
    case = build_paper_benchmark_case(family, args.n)
    instance = case.build_problem_for('boundary-profile')
    parsed = time.perf_counter()
    runtime = RuntimeContext()
    with diag.Instrumentation(None) as instrument:
        with instrument.ledger.stage('logical_compile'):
            compiled = compile_problem(instance.problem, algo=AlgoName.BOUNDARY_PROFILE, runtime=runtime,
                                       options=AlgoOptions(weight_options=WeightOptions(precision='exact')))
        answer = solve(compiled, Domain.of_size(args.n), algo=AlgoName.BOUNDARY_PROFILE, runtime=runtime)
        solved = time.perf_counter()
    value = answer.constant_value() / case.correction_divisor
    source = args.repo / SOURCES[family]
    print(json.dumps({'engine': 'bp', 'status': 'ok', 'family': args.family, 'n': args.n,
        'import_s': imported - import_started, 'parse_s': parsed - imported, 'solve_s': solved - parsed,
        'total_s': solved - imported, **instrument.ledger.report(solved - parsed), **rational_summary(value),
        'components': [diag.describe_component(c) for t in instrument.templates for c in t.components],
        'actual_dp_stats': [{'strategy': p.strategy, **asdict(s)} for p, s in instrument.dp_results],
        'arithmetic': 'exact FMPQ/Fraction', 'paper_case_key': case.key,
        'input_variant': case.input_variant_for('boundary-profile'), 'source_path': str(source),
        'source_sha256': sha(source), 'worker_sha256': sha(__file__), 'diagnostics_sha256': sha(DIAGNOSTICS),
        'scope': 'original paper source construction+logical compile+cell compile+search+DP; imports/result hashing excluded'}, allow_nan=False), flush=True)


def prepare_grid(args, models):
    if args.case_grid:
        grid = json.loads(args.case_grid.read_text())
    else:
        families = args.families or list(models.FAMILIES)
        grid = {family: {'preflight': args.preflight_domains, 'domains': args.domains} for family in families}
    for family, case in grid.items():
        if family not in PAPER_FAMILIES or family not in models.FAMILIES:
            raise ValueError(f'Canonical paper family name required: {family}')
        for key in ('preflight', 'domains'):
            values = case[key]
            if values != sorted(set(values)) or any(not isinstance(n, int) or n < 1 for n in values):
                raise ValueError(f'Grid {family}/{key} must be strictly increasing positive integers')
        if not case['preflight']:
            raise ValueError('At least one correctness preflight is required')
        if case['domains'] and max(case['preflight']) >= min(case['domains']):
            raise ValueError('Formal domains must be larger than every preflight domain')
    return dict(sorted(grid.items()))


def provider_summary(reference, models, family, n):
    summary = dict(reference.summary(family, n))
    summary.setdefault('zero', summary.get('log_z_decimal') is None)
    if not summary['zero'] and 'expected_log_odds_decimal' not in summary:
        if hasattr(reference, 'expected_log_odds'):
            summary['expected_log_odds_decimal'] = str(reference.expected_log_odds(family, n))
        elif hasattr(models, 'log_c'):
            with localcontext() as context:
                context.prec = 100
                summary['expected_log_odds_decimal'] = str(Decimal(summary['log_z_decimal']) - Decimal(models.log_c(family, n)))
        elif hasattr(models, 'metadata'):
            with localcontext() as context:
                context.prec = 100
                summary['expected_log_odds_decimal'] = str(Decimal(summary['log_z_decimal']) - Decimal(models.metadata(family, n)['log_c_decimal']))
        else:
            raise ValueError('Reference must supply expected_log_odds_decimal or models.log_c')
    return summary


def case_metadata(models, family, n):
    if hasattr(models, 'case_metadata'):
        return models.case_metadata(family, n)
    if hasattr(models, 'metadata'):
        return models.metadata(family, n)
    return {}


def execute_slot(args, models, reference, manifest, output, slot, environment):
    """An ordinary provider/launch error is one retained terminal slot, not a lost batch."""
    row = dict(slot)
    name = '-'.join(map(str, slot_key(row)))
    stage = 'reference'
    try:
        oracle_key = f"{row['family']}/n{row['n']}"
        if oracle_key not in manifest['oracles']:
            before = time.perf_counter()
            manifest['oracles'][oracle_key] = provider_summary(reference, models, row['family'], row['n'])
            manifest['oracle_cost_s'][oracle_key] = time.perf_counter() - before
            manifest['case_metadata'][oracle_key] = case_metadata(models, row['family'], row['n'])
            write_json(output / 'manifest.json', manifest)
        oracle = manifest['oracles'][oracle_key]
        preprocessing = 0.
        if row['engine'] == 'lve':
            stage = 'model_generation'
            before = time.perf_counter()
            text = models.build_text(row['family'], row['n'])
            built = time.perf_counter()
            model = output / 'models' / (name + '.blog')
            model.write_text(text)
            written = time.perf_counter()
            preprocessing = written - before
            row.update(model=str(model), model_sha256=sha(model), model_builder_s=built-before, model_write_s=written-built)
            expected_hash = manifest['case_metadata'][oracle_key].get('model_sha256')
            if expected_hash and row['model_sha256'] != expected_hash:
                raise ValueError('Fresh direct model differs from frozen case metadata')
            command = [str(args.java), '-Xmx1g', '-cp', str(output / 'classes') + os.pathsep + str(args.jar), 'CountAdapter', 'lve', str(model)]
        else:
            command = [str(args.bp_python), str(Path(__file__).resolve()), '--bp-worker', '--repo', str(args.repo), '--family', row['family'], '--n', str(row['n'])]
        row['external_preprocessing_s'] = preprocessing
        if preprocessing >= args.timeout:
            row.update(status='preprocessing_timeout', measurement=None)
        else:
            stage = 'process_launch_or_monitor'
            row.update(bounded(command, output / 'stdout' / (name + '.log'), output / 'stderr' / (name + '.log'),
                               args.timeout - preprocessing, args.memory_gib, environment))
            row['charged_process_wall_s'] = preprocessing + row['process_wall_s']
            stage = 'answer_validation'
            if row['process_status'] == 'process_ok':
                row.update(validate(row, oracle, args.log_tolerance))
            if row['status'] == 'ok':
                row['engine_cold_total_s'] = row['measurement']['total_s']
                row['charged_total_s'] = preprocessing + row['engine_cold_total_s']
    except Exception as error:
        log = output / 'stderr' / (name + '.controller-error.log')
        log.write_text(traceback.format_exc())
        row.update(status=stage + '_error', error_type=type(error).__name__, error=str(error),
                   controller_error_log=str(log), measurement=row.get('measurement'))
    return row


def controller(args):
    import psutil
    models = load_module(args.models_module, 'direct_relational_models')
    reference = load_module(args.reference_module, 'direct_relational_reference')
    grid = prepare_grid(args, models)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for name in ('models', 'stdout', 'stderr', 'classes', 'source-snapshot'):
        (output / name).mkdir()
    adapter = PILOT / 'CountAdapter.java'
    sources = [Path(__file__), args.models_module, args.reference_module, adapter, DIAGNOSTICS]
    sources += [args.repo / SOURCES[PAPER_FAMILIES[family]] for family in grid]
    for module in (models, reference):
        sources += [Path(p) for p in getattr(module, 'SOURCE_PATHS', ())]
    sources = list(dict.fromkeys(path.resolve() for path in sources))
    snapshot = []
    for index, source in enumerate(sources):
        target = output / 'source-snapshot' / f'{index:02d}-{source.name}'
        shutil.copyfile(source, target)
        snapshot.append({'path': str(source), 'sha256': sha(source), 'snapshot': str(target)})
    environment = dict(os.environ)
    environment['PYTHONHASHSEED'] = '0'
    compile_command = [str(_javac_executable()), '-cp', str(args.jar), '-d', str(output / 'classes'), str(adapter)]
    with (output / 'stdout/javac.log').open('x') as out, (output / 'stderr/javac.log').open('x') as err:
        subprocess.run(compile_command, stdout=out, stderr=err, check=True, timeout=30)
    manifest = {'schema_version': 'direct-relational-v1', 'argv': sys.argv, 'grid': grid,
        'repetitions': args.repetitions, 'expected_slots': len(planned_slots(grid, args.repetitions)),
        'timeout_s': args.timeout, 'memory_gib': args.memory_gib, 'native_java_heap': '1g',
        'log_tolerance': args.log_tolerance,
        'source_snapshot': snapshot, 'runner_sha256': sha(__file__), 'jar': str(args.jar), 'jar_sha256': sha(args.jar),
        'adapter_sha256': sha(adapter), 'repo': str(args.repo),
        'repo_sha': subprocess.check_output(['git', '-C', str(args.repo), 'rev-parse', 'HEAD'], text=True).strip(),
        'repo_status_porcelain': subprocess.check_output(['git', '-C', str(args.repo), 'status', '--porcelain'], text=True),
        'python': sys.version, 'psutil_version': psutil.__version__, 'platform': platform.platform(),
        'java_version': subprocess.run([str(args.java), '-version'], text=True, capture_output=True).stderr,
        'compile_command': compile_command, 'native_options': {'alpha': 0, 'verbose': False, 'ondemand': False, 'parameterised': False},
        'representation': 'direct parametric BLOG with every original predicate retained; no controller grounding, relation marginalization or unary bit recoding',
        'lifting_confirmation': 'not inferred from parametric input; independent untimed diagnostic required',
        'failure_gate': 'Every preflight domain is attempted independently. Formal runs start independently of preflight; first formal failure stops later repetitions/domains of that family/engine.',
        'timing': {'charged_total_s': 'native fresh model generation+write + adapter parse/construct/infer; BP original source construction+compile+solve',
                   'charged_process_wall_s': 'external model generation+write + child whole-process elapsed',
                   'excluded': 'independent reference evaluation, source snapshots, javac, result validation and output serialization'},
        'environment': {k: environment.get(k) for k in ('PATH', 'LD_LIBRARY_PATH', 'GANAK', 'PYTHONHASHSEED')},
        'oracles': {}, 'oracle_cost_s': {}, 'case_metadata': {}}
    write_json(output / 'manifest.json', manifest)
    records, stopped = [], {}
    with (output / 'results.jsonl').open('x') as stream:
        for slot in planned_slots(grid, args.repetitions):
            row = dict(slot)
            name = '-'.join(map(str, slot_key(row)))
            key = row['family'], row['engine']
            if row['phase'] == 'formal' and key in stopped:
                row.update(status='not_attempted', reason=stopped[key], measurement=None)
            else:
                row = execute_slot(args, models, reference, manifest, output, row, environment)
                if row['phase'] == 'formal' and row['status'] != 'ok':
                    stopped[key] = f"{name}: {row['status']}"
            records.append(row)
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
            stream.flush()
            write_json(output / 'summary.json', make_summary(records, args.repetitions))
            print(name, row['status'], f"charged_total={row.get('charged_total_s')}", f"wall={row.get('charged_process_wall_s')}", flush=True)
    audit_coverage(records, grid, args.repetitions)
    write_json(output / 'complete.json', {'complete': True, 'slots': len(records), 'statuses': dict(Counter(r['status'] for r in records))})


def audit_results(output):
    output = Path(output).resolve()
    manifest = json.loads((output / 'manifest.json').read_text())
    rows = [json.loads(line) for line in (output / 'results.jsonl').read_text().splitlines()]
    audit_coverage(rows, manifest['grid'], manifest['repetitions'])
    assert len(rows) == manifest['expected_slots']
    assert sha(manifest['jar']) == manifest['jar_sha256']
    for source in manifest['source_snapshot']:
        assert sha(source['snapshot']) == source['sha256']
    pids = [r['pid'] for r in rows if 'pid' in r]
    assert len(pids) == len(set(pids)), 'Non-fresh process PID reused'
    for row in rows:
        if row['status'] == 'not_attempted':
            assert 'process_wall_s' not in row
            continue
        if row['engine'] == 'lve' and 'model' in row:
            assert sha(row['model']) == row['model_sha256']
        if row['engine'] == 'lve' and 'command' in row:
            assert '-Xmx1g' in row['command']
        if row['status'] == 'ok':
            assert validate(row, manifest['oracles'][f"{row['family']}/n{row['n']}"] , manifest['log_tolerance'])['status'] == 'ok'
            assert row['peak_rss_bytes'] <= manifest['memory_gib'] * 1024 ** 3
            assert math.isclose(row['charged_total_s'], row['external_preprocessing_s'] + row['measurement']['total_s'], rel_tol=1e-12)
            assert math.isclose(row['charged_process_wall_s'], row['external_preprocessing_s'] + row['process_wall_s'], rel_tol=1e-12)
            if row['engine'] == 'bp':
                assert row['measurement']['worker_sha256'] == manifest['runner_sha256']
                diagnostic_hash = next(s['sha256'] for s in manifest['source_snapshot'] if s['path'] == str(DIAGNOSTICS.resolve()))
                assert row['measurement']['diagnostics_sha256'] == diagnostic_hash
                expected_source = Path(manifest['repo']) / SOURCES[PAPER_FAMILIES[row['family']]]
                source_hash = next(s['sha256'] for s in manifest['source_snapshot'] if s['path'] == str(expected_source))
                assert row['measurement']['source_sha256'] == source_hash
    assert make_summary(rows, manifest['repetitions']) == json.loads((output / 'summary.json').read_text())
    print(json.dumps({'audit': 'PASS', 'slots': len(rows), 'fresh_processes': len(pids), 'statuses': dict(Counter(r['status'] for r in rows))}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models-module', type=Path, default=ROOT / 'direct_models.py')
    parser.add_argument('--reference-module', type=Path, default=ROOT / 'direct_reference.py')
    parser.add_argument('--output', type=Path, default=_output_for(__file__, 'results-r3'))
    parser.add_argument('--repo', type=Path, default=REPO)
    parser.add_argument('--bp-python', type=Path, default=PYTHON)
    parser.add_argument('--java', type=Path, default=JAVA)
    parser.add_argument('--jar', type=Path, default=JAR)
    parser.add_argument('--case-grid', type=Path)
    parser.add_argument('--families', nargs='+')
    parser.add_argument('--preflight-domains', type=int, nargs='+', default=[1, 2])
    parser.add_argument('--domains', type=int, nargs='+', default=[4, 8, 16, 32])
    parser.add_argument('--repetitions', type=int, default=3)
    parser.add_argument('--timeout', type=float, default=30.)
    parser.add_argument('--memory-gib', type=float, default=4.)
    parser.add_argument('--log-tolerance', type=float, default=1e-8)
    parser.add_argument('--bp-worker', action='store_true')
    parser.add_argument('--family')
    parser.add_argument('--n', type=int)
    parser.add_argument('--audit-results', type=Path)
    args = parser.parse_args()
    args.repo = args.repo.resolve()
    if args.bp_worker:
        bp_worker(args)
    elif args.audit_results:
        audit_results(args.audit_results)
    else:
        if args.repetitions < 1 or args.timeout <= 0 or args.memory_gib <= 0:
            parser.error('Positive repetition/resource limits are required')
        controller(args)


if __name__ == '__main__':
    main()
