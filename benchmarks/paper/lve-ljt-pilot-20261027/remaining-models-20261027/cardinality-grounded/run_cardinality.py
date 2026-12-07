#!/usr/bin/env python3
"""Finite-domain nonnegative encodings of the remaining C2 paper benchmarks.

Cardinality rows name all domain constants. This is deliberately a partially
grounded representation, not a claimed lifted treatment of counting quantifiers.
Neither the pinned native engines nor production BP-DP is modified.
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
from fractions import Fraction
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import time

import psutil

ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parents[1]
REPO = _repository_root()
JAR = _lifted_jar()
FAMILIES = ('permutations', 'endofunctions', 'derangements',
            'undirected-2-regular', 'undirected-3-regular', 'undirected-4-regular',
            '2-edge-disjoint-perfect-matchings', '3-edge-disjoint-perfect-matchings',
            '4-edge-disjoint-perfect-matchings',
            'properly-3-coloured-undirected-3-regular',
            'properly-4-coloured-undirected-3-regular',
            'properly-5-coloured-undirected-3-regular',
            'properly-4-coloured-undirected-2-regular',
            'properly-4-coloured-undirected-4-regular')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def config(family):
    if family in ('permutations', 'endofunctions', 'derangements'):
        return {'layers': 1, 'degree': 1, 'symmetric': False,
                'irreflexive': family == 'derangements',
                'incoming': family != 'endofunctions', 'colours': 1}
    if 'edge-disjoint' in family:
        return {'layers': int(family[0]), 'degree': 1, 'symmetric': True,
                'irreflexive': True, 'incoming': False, 'colours': 1}
    return {'layers': 1, 'degree': int(family.split('-')[-2]),
            'symmetric': True, 'irreflexive': True, 'incoming': False,
            'colours': int(family.split('-')[1]) if family.startswith('properly-') else 1}


def regular_graphs(n, degree):
    """Independent exhaustive simple-graph generator with exact degree pruning."""
    remaining = [degree] * n

    def visit(v, edges):
        if v == n:
            if not any(remaining):
                yield tuple(edges)
            return
        need = remaining[v]
        choices = [j for j in range(v + 1, n) if remaining[j] > 0]
        if not 0 <= need <= len(choices):
            return
        for neighbours in itertools.combinations(choices, need):
            remaining[v] = 0
            for j in neighbours:
                remaining[j] -= 1
            if all(0 <= remaining[j] <= n - v - 2 for j in range(v + 1, n)):
                yield from visit(v + 1, edges + [(v, j) for j in neighbours])
            for j in neighbours:
                remaining[j] += 1
            remaining[v] = need

    yield from visit(0, [])


def colourings(n, edges, colours):
    """Count labelled proper colourings via canonical colour-class construction."""
    earlier = [set() for _ in range(n)]
    for i, j in edges:
        earlier[max(i, j)].add(min(i, j))
    assigned = [-1] * n

    def visit(v, used):
        if v == n:
            return 1
        forbidden = {assigned[j] for j in earlier[v]}
        total = 0
        for label in range(used):
            if label not in forbidden:
                assigned[v] = label
                total += visit(v + 1, used)
        if used < colours:
            assigned[v] = used
            total += (colours - used) * visit(v + 1, used + 1)
        assigned[v] = -1
        return total

    return visit(0, 0)


def perfect_matchings(n):
    edge_index = {edge: i for i, edge in enumerate(itertools.combinations(range(n), 2))}

    def visit(vertices):
        if not vertices:
            yield 0
            return
        left = vertices[0]
        for right in vertices[1:]:
            for tail in visit(tuple(x for x in vertices[1:] if x != right)):
                yield tail | (1 << edge_index[left, right])

    return tuple(visit(tuple(range(n)))) if n % 2 == 0 else ()


def oracle(family, n):
    if family == 'permutations':
        return math.factorial(n)
    if family == 'endofunctions':
        return n ** n
    if family == 'derangements':
        return sum((-1) ** k * (math.factorial(n) // math.factorial(k)) for k in range(n + 1))
    cfg = config(family)
    if cfg['layers'] > 1:
        matchings = perfect_matchings(n)

        def visit(depth, used):
            if depth == cfg['layers']:
                return 1
            return sum(visit(depth + 1, used | matching) for matching in matchings if not used & matching)

        return visit(0, 0)
    graphs = tuple(regular_graphs(n, cfg['degree']))
    return sum(colourings(n, graph, cfg['colours']) for graph in graphs) if cfg['colours'] > 1 else len(graphs)


def potential(arguments, function):
    values = [str(float(function(*values))) for values in itertools.product((True, False), repeat=len(arguments))]
    return 'MultiArrayPotential[[' + ','.join(values) + ']] (' + ','.join(arguments) + ');\n'


def blog_text(family, n):
    cfg = config(family)
    layers = [f'E{i}' for i in range(cfg['layers'])]
    text = ('// Exact finite-domain encoding. Cardinality rows name every domain constant.\n'
            '// All restrictions gated by Probe; common normalized priors give Z_false=1.\n'
            'type Node;\nguaranteed Node ' + ','.join(f'p{i}' for i in range(n)) + ';\nrandom Boolean Probe;\n')
    for relation in layers:
        text += f'random Boolean {relation}(Node,Node);\n'
        text += 'parfactor Node X, Node Y. ' + potential([f'{relation}(X,Y)'], lambda _: .5)
        if cfg['irreflexive']:
            text += 'parfactor Node X. ' + potential(['Probe', f'{relation}(X,X)'], lambda probe, edge: not (probe and edge))
        if cfg['symmetric']:
            text += 'parfactor Node X, Node Y. ' + potential(['Probe', f'{relation}(X,Y)', f'{relation}(Y,X)'],
                                                                    lambda probe, left, right: not probe or left == right)
        text += 'parfactor Node X. ' + potential(['Probe'] + [f'{relation}(X,p{i})' for i in range(n)],
                                                  lambda probe, *row: not probe or sum(row) == cfg['degree'])
        if cfg['incoming']:
            text += 'parfactor Node Y. ' + potential(['Probe'] + [f'{relation}(p{i},Y)' for i in range(n)],
                                                      lambda probe, *row: not probe or sum(row) == 1)
    if len(layers) > 1:
        text += 'parfactor Node X, Node Y. ' + potential(['Probe'] + [f'{relation}(X,Y)' for relation in layers],
                                                        lambda probe, *edges: not probe or sum(edges) <= 1)
    colours = cfg['colours']
    if colours > 1:
        bits = (colours - 1).bit_length()
        for bit in range(bits):
            text += f'random Boolean C{bit}(Node);\n'

        def label(values):
            return sum((not value) << (bits - 1 - i) for i, value in enumerate(values))

        text += 'parfactor Node X. ' + potential([f'C{i}(X)' for i in range(bits)],
                                                  lambda *values: 1 / colours if label(values) < colours else 0)
        text += 'parfactor Node X, Node Y. ' + potential(['Probe', 'E0(X,Y)'] + [f'C{i}(X)' for i in range(bits)] + [f'C{i}(Y)' for i in range(bits)],
            lambda probe, edge, *values: not (probe and edge and label(values[:bits]) == label(values[bits:])))
    correction_log = cfg['layers'] * n * n * math.log(2) + n * math.log(colours)
    return text + 'query Probe;\n', correction_log


def bp_worker(args):
    sys.path[:0] = [str(args.repo / 'src'), str(args.repo)]
    from benchmarks.run_paper import build_paper_benchmark_case
    from wfomc import AlgoName, Domain, solve
    started = time.perf_counter()
    case = build_paper_benchmark_case(args.family, args.n)
    instance = case.build_problem()
    built = time.perf_counter()
    answer = solve(instance.problem, Domain.of_size(args.n), algo=AlgoName.BOUNDARY_PROFILE)
    solved = time.perf_counter()
    value = Fraction(answer.constant_value()) / case.correction_divisor_for('boundary-profile')
    if value.denominator != 1 or value < 0:
        raise ValueError('Expected nonnegative integer after benchmark correction')
    print(json.dumps({'status': 'ok', 'engine': 'bp', 'value_exact': str(value.numerator),
                      'family': args.family, 'n': args.n, 'build_s': built - started,
                      'inference_s': solved - built, 'total_s': solved - started,
                      'correction_divisor': str(case.correction_divisor_for('boundary-profile')),
                      'variant': case.variant, 'precision': 'exact FMPQ',
                      'scope': 'original production benchmark factory, including signed/C2 reduction and correction; build+solve with decomposition search'}), flush=True)


def bounded(command, log, timeout, env=None):
    started, peak, reason = time.perf_counter(), 0, None
    with log.open('x') as stream:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        monitored = psutil.Process(process.pid)
        while process.poll() is None:
            try:
                peak = max(peak, sum(p.memory_info().rss for p in [monitored] + monitored.children(recursive=True) if p.is_running()))
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            if peak > 4 * 1024 ** 3:
                reason = 'rss_limit'
            elif time.perf_counter() - started > timeout:
                reason = 'timeout'
            if reason:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                break
            time.sleep(.025)
        process.wait()
    result = None
    contents = log.read_text(errors='replace')
    for line in contents.splitlines():
        if line.startswith('{') and line.endswith('}'):
            result = json.loads(line)
    status = reason or ('process_ok' if process.returncode == 0 else 'error')
    if reason is None and 'Requested array size exceeds VM limit' in contents:
        status = 'java_array_size_limit'
    elif reason is None and 'Java heap space' in contents:
        status = 'java_heap_space'
    return {'command': command, 'status': status, 'returncode': process.returncode,
            'process_wall_s': time.perf_counter() - started, 'peak_rss_bytes': peak,
            'log': str(log), 'measurement': result}


def validate(row, expected, correction):
    result = row['measurement']
    if result is None:
        return {'status': 'missing_measurement'}
    if row['engine'] == 'bp':
        same = int(result['value_exact']) == expected
        return {'status': 'ok' if same else 'answer_mismatch', 'answer_matches': same}
    pt, pf = result['prob_true'], result['prob_false']
    if not (isinstance(pt, (float, int)) and isinstance(pf, (float, int))
            and math.isfinite(pt) and math.isfinite(pf) and pf > 0 and pt >= 0
            and abs(pt + pf - 1) < 1e-12):
        return {'status': 'invalid_posterior'}
    if expected == 0:
        same = pt == 0
        return {'status': 'ok' if same else 'answer_mismatch', 'answer_matches': same, 'expected_zero': True}
    if pt == 0:
        return {'status': 'numerical_underflow'}
    recovered = math.log(pt) - math.log(pf) + correction
    error = abs(recovered - math.log(expected))
    return {'status': 'ok' if error < 1e-8 else 'answer_mismatch', 'answer_matches': error < 1e-8,
            'recovered_log_z': recovered, 'log_z_abs_error': error}


def controller(args):
    output = (_output_for(__file__, args.tag)).resolve()
    output.mkdir(parents=True, exist_ok=False)
    for subdir in ('models', 'logs', 'classes', 'source-snapshot'):
        (output / subdir).mkdir()
    adapter = PILOT / 'CountAdapter.java'
    shutil.copyfile(adapter, output / 'source-snapshot/CountAdapter.java')
    shutil.copyfile(__file__, output / 'source-snapshot/run_cardinality.py')
    compile_command = [str(_javac_executable()), '-cp', str(args.jar), '-d', str(output / 'classes'), str(output / 'source-snapshot/CountAdapter.java')]
    compiled = subprocess.run(compile_command, capture_output=True, text=True, timeout=30)
    (output / 'logs/javac.log').write_text(compiled.stdout + compiled.stderr)
    if compiled.returncode:
        raise RuntimeError('Unmodified CountAdapter compilation failed')
    cases = []
    for family in args.families:
        for n in args.domains:
            started = time.perf_counter()
            expected = oracle(family, n)
            oracle_s = time.perf_counter() - started
            started = time.perf_counter()
            text, correction = blog_text(family, n)
            model = output / 'models' / f'{family}-n{n}.blog'
            model.write_text(text)
            cases.append({'family': family, 'n': n, 'oracle_exact': str(expected), 'oracle_s': oracle_s,
                          'model': str(model), 'model_sha256': sha(model), 'correction_log': correction,
                          'model_generation_s': time.perf_counter() - started})
    source_paths = ('benchmarks/cases.py', 'benchmarks/run_paper.py', 'src/wfomc/algo/boundary_profile/plan.py',
                    'src/wfomc/algo/boundary_profile/kernel.py', 'src/wfomc/engine/orchestration.py')
    manifest = {'date': '2026-10-27', 'scope': 'PARTIALLY GROUNDED finite-n positive native factors; not a lifted cardinality encoding',
                'families': args.families, 'domains': args.domains, 'repetitions': 1, 'planned_slots': len(cases) * 3,
                'timeout_s': args.timeout, 'rss_limit_gib': 4, 'java_heap_gib': 1,
                'stop_policy': 'first non-ok for a backend/family stops that backend/family at larger domains',
                'zero_cases': 'validated zero counts retained separately from positive timing evidence',
                'native_precision': 'binary64', 'bp_precision': 'exact FMPQ',
                'false_reference_z': 1, 'recovery': 'logZ=log(pt)-log(pf)+k*n^2*log2+n*log(c); uniform common priors; all hardrestrictions gated',
                'jar': str(args.jar), 'jar_sha256': sha(args.jar), 'adapter_sha256': sha(adapter), 'runner_sha256': sha(__file__),
                'repo': str(args.repo), 'repo_head': subprocess.check_output(['git', '-C', str(args.repo), 'rev-parse', 'HEAD'], text=True).strip(),
                'repo_diff_sha256': hashlib.sha256(subprocess.check_output(['git', '-C', str(args.repo), 'diff', 'HEAD'])).hexdigest(),
                'source_sha256': {p: sha(args.repo / p) for p in source_paths}, 'python': sys.executable,
                'java_version': subprocess.run([str(_java_executable()), '-version'], text=True, capture_output=True).stderr,
                'platform': platform.platform(), 'cpu_affinity': 'not set; other family pilots may run concurrently',
                'cases': cases, 'compile_command': compile_command}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    stopped, records = {}, []
    env = dict(os.environ, PYTHONHASHSEED='0', PYTHONPATH=str(args.repo / 'src'))
    with (output / 'results.jsonl').open('x') as stream:
        for case in cases:
            for engine in ('lve', 'ljt', 'bp'):
                key = (case['family'], engine)
                row = {**case, 'engine': engine, 'rep': 0}
                if key in stopped:
                    row.update(status='not_attempted', reason=stopped[key], measurement=None)
                else:
                    if engine == 'bp':
                        command = [sys.executable, str(Path(__file__).resolve()), '--bp-worker', '--family', case['family'], '--n', str(case['n']), '--repo', str(args.repo)]
                    else:
                        command = [str(_java_executable()), '-Xmx1g', '-cp', str(output / 'classes') + os.pathsep + str(args.jar), 'CountAdapter', engine, case['model']]
                    row.update(bounded(command, output / 'logs' / f"{case['family']}-n{case['n']}-{engine}.log", args.timeout, env if engine == 'bp' else None))
                    if row['status'] == 'process_ok':
                        row.update(validate(row, int(case['oracle_exact']), case['correction_log']))
                    if row['status'] != 'ok':
                        stopped[key] = f"stop after n={case['n']}: {row['status']}"
                records.append(row)
                stream.write(json.dumps(row, sort_keys=True) + '\n')
                stream.flush()
                print(case['family'], case['n'], engine, row['status'], row.get('process_wall_s'), flush=True)
    summary = {'slots': len(records), 'statuses': dict(Counter(r['status'] for r in records)),
               'single_trial_not_medians': True,
               'rows': [{k: r.get(k) for k in ('family', 'n', 'engine', 'status', 'oracle_exact', 'process_wall_s', 'reason')}
                        | {'total_s': r['measurement'].get('total_s') if r.get('measurement') else None} for r in records]}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=REPO)
    parser.add_argument('--jar', type=Path, default=JAR)
    parser.add_argument('--tag', default='results-scout')
    parser.add_argument('--families', nargs='+', default=list(FAMILIES))
    parser.add_argument('--domains', nargs='+', type=int, default=[2, 4, 6])
    parser.add_argument('--timeout', type=float, default=30)
    parser.add_argument('--bp-worker', action='store_true')
    parser.add_argument('--family', choices=FAMILIES)
    parser.add_argument('--n', type=int)
    args = parser.parse_args()
    if args.bp_worker:
        bp_worker(args)
    else:
        controller(args)


if __name__ == '__main__':
    main()
