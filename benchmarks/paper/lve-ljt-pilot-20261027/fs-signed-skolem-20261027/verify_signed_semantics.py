#!/usr/bin/env python3
"""Independent exact small-domain audit of the FS signed witness elimination.

This verifier runs no inference engine.  It enumerates original Boolean worlds
and explicit assignments to the signed unary predicate, rather than using the
inclusion--exclusion oracle as its definition of the target.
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
from fractions import Fraction
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent
SOURCE = _repository_root() / 'models/friends-smokes.wfomcs'
ORACLE = ROOT.parent / 'remaining-models-20261027/existential-models/run_existential.py'
WEIGHT = Fraction(27, 10)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_source(path=SOURCE):
    """Confirm the actual source, including literal rather than log weights."""
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    expected = [r'\forall X: (~fr(X,X)) &',
                r'\forall X: (\forall Y: (fr(X,Y) -> fr(Y,X))) &',
                r'\forall X: (\forall Y: (aux(X,Y) <-> (fr(X,Y) & sm(X) -> sm(Y)))) &',
                r'\forall X: (\exists Y: (fr(X,Y)))']
    if lines[:4] != expected or lines[-1] != '2.7 1 aux':
        raise AssertionError('Actual FS formula or literal weights changed')
    return {'path': str(path), 'sha256': sha(path), 'literal_true_weight': '27/10',
            'literal_false_weight': '1', 'weight_is_log_weight': False}


def graph_worlds(n):
    """Bijective enumeration of all symmetric, irreflexive labelled F worlds."""
    pairs = tuple(itertools.combinations(range(n), 2))
    for edge_bits in itertools.product((False, True), repeat=len(pairs)):
        matrix = [[False] * n for _ in range(n)]
        for (x, y), value in zip(pairs, edge_bits):
            matrix[x][y] = matrix[y][x] = value
        yield tuple(tuple(row) for row in matrix)


def original_weight(matrix, smokers, require_nonisolation=True):
    n = len(smokers)
    if any(matrix[x][x] for x in range(n)):
        return Fraction(0)
    if any(matrix[x][y] != matrix[y][x] for x in range(n) for y in range(n)):
        return Fraction(0)
    if require_nonisolation and any(not any(row) for row in matrix):
        return Fraction(0)
    # aux is uniquely fixed by the original equivalence.  Include X=Y.
    aux_true = sum((not (matrix[x][y] and smokers[x])) or smokers[y]
                   for x in range(n) for y in range(n))
    return WEIGHT ** aux_true


def signed_weight(matrix, smokers, witness):
    if any(matrix[x][y] and not witness[x]
           for x in range(len(smokers)) for y in range(len(smokers))):
        return Fraction(0)
    return (-1) ** sum(not value for value in witness) * original_weight(matrix, smokers, False)


def verify_domain(n):
    original = expanded = absolute = Fraction(0)
    original_worlds = expanded_terms = pointwise_checks = 0
    diagonal_omission_total = Fraction(0)
    for matrix in graph_worlds(n):
        for smokers in itertools.product((False, True), repeat=n):
            expected = original_weight(matrix, smokers)
            original += expected
            original_worlds += bool(expected)
            local_signed = Fraction(0)
            for witness in itertools.product((False, True), repeat=n):
                value = signed_weight(matrix, smokers, witness)
                local_signed += value
                expanded += value
                absolute += abs(value)
                expanded_terms += 1
            if local_signed != expected:
                raise AssertionError(('Pointwise signed-extension mismatch', n, matrix, smokers))
            pointwise_checks += 1
            if expected:
                diagonal_omission_total += expected / WEIGHT ** n
    if original != expanded:
        raise AssertionError('Original and signed partitions differ')
    # Omitting the true diagonal aux atoms must change this nonzero target.
    if original and original == diagonal_omission_total:
        raise AssertionError('Diagonal-feature check was not discriminating')
    return {'n': n, 'original_exact': str(original), 'signed_expanded_exact': str(expanded),
            'equal_exactly': True, 'satisfying_original_worlds': original_worlds,
            'pointwise_worlds_checked': pointwise_checks, 'explicit_signed_terms_checked': expanded_terms,
            'diagonal_aux_factor': str(WEIGHT ** n),
            'absolute_signed_term_sum': str(absolute),
            'small_case_cancellation_ratio': float(absolute / original) if original else None}


def verify_renaming(n):
    """Object permutations and a bijective predicate-key rename change no weight."""
    domain_checks = predicate_checks = 0
    old_to_new = {'fr': 'AcquaintanceRenamed', 'sm': 'UsesTobaccoRenamed',
                  'aux': 'ImplicationFeatureRenamed', 'A': 'WitnessMarkerRenamed'}
    for matrix in graph_worlds(n):
        for smokers in itertools.product((False, True), repeat=n):
            expected = original_weight(matrix, smokers)
            for permutation in itertools.permutations(range(n)):
                permuted_matrix = tuple(tuple(matrix[permutation[x]][permutation[y]] for y in range(n)) for x in range(n))
                permuted_smokers = tuple(smokers[permutation[x]] for x in range(n))
                if original_weight(permuted_matrix, permuted_smokers) != expected:
                    raise AssertionError('Object-name permutation changed original weight')
                domain_checks += 1
            # This checks independent semantic storage, not a particular parser.
            env = {old_to_new['fr']: matrix, old_to_new['sm']: smokers}
            if original_weight(env[old_to_new['fr']], env[old_to_new['sm']]) != expected:
                raise AssertionError('Predicate-key rename changed meaning')
            predicate_checks += 1
    return {'n': n, 'object_permutation_checks': domain_checks,
            'predicate_key_rename_checks': predicate_checks,
            'scope': 'Exact semantic renaming; not a native parser or solver invariance test'}


def load_oracle():
    spec = importlib.util.spec_from_file_location('existing_fs_oracle_audited', ORACLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if module.A != WEIGHT:
        raise AssertionError('Existing oracle uses a different numeric weight')
    return module


def parse_serialized(text, names=None):
    """Parse the actual narrow BLOG table format, independently of the runner."""
    names = names or {'F': 'F', 'S': 'S', 'A': 'A', 'Probe': 'Probe'}
    canonical = {value: key for key, value in names.items()}
    domain = re.search(r'^guaranteed\s+\w+\s+\w+\[(\d+)\];', text, re.M)
    if domain is None:
        raise AssertionError('Missing finite-domain declaration')
    n = int(domain.group(1))
    declarations = []
    for match in re.finditer(r'^random Boolean (\w+)(?:\(([^)]*)\))?;', text, re.M):
        name, arguments = match.groups()
        declarations.append((canonical[name], len(arguments.split(',')) if arguments else 0))
    if set(declarations) != {('F', 2), ('S', 1), ('A', 1), ('Probe', 0)}:
        raise AssertionError('Unexpected random-variable declarations')
    parsed = []
    for line in text.splitlines():
        if not line.startswith('parfactor '):
            continue
        match = re.fullmatch(r'parfactor (.*?)\. MultiArrayPotential\[\[(.*?)\]\] \((.*)\);', line)
        if match is None:
            raise AssertionError('Unrecognized serialized parfactor')
        declarations_text, table_text, arguments_text = match.groups()
        variables = [part.strip().split()[-1] for part in declarations_text.split(',')]
        variable_positions = {variable: index for index, variable in enumerate(variables)}
        terms = re.findall(r'\w+\([^)]*\)|\w+', arguments_text)
        scopes = []
        for term in terms:
            atom = re.fullmatch(r'(\w+)(?:\(([^)]*)\))?', term)
            name, argument_text = atom.groups()
            arguments = tuple(variable_positions[arg.strip()] for arg in argument_text.split(',')) if argument_text else ()
            scopes.append((canonical[name], arguments))
        values = tuple(float(value) for value in table_text.split(','))
        if len(values) != 2 ** len(scopes):
            raise AssertionError('Serialized factor table has wrong size')
        parsed.append({'variables': len(variables), 'scopes': tuple(scopes), 'values': values})
    return n, parsed


def check_local_tables(parsed):
    """Check every emitted entry against the intended gate, not comments."""
    expected = {
        (('S', (0,)),): lambda s: .5,
        (('F', (0, 1)),): lambda f: .5,
        (('Probe', ()), ('A', (0,))): lambda p, a: (1 if a else -1) if p else .5,
        (('Probe', ()), ('F', (0, 1)), ('A', (0,))): lambda p, f, a: not p or not f or a,
        (('Probe', ()), ('F', (0, 0))): lambda p, f: not p or not f,
        (('Probe', ()), ('F', (0, 1)), ('F', (1, 0))): lambda p, f, r: not p or f == r,
        (('Probe', ()), ('F', (0, 1)), ('S', (0,)), ('S', (1,))):
            lambda p, f, sx, sy: Fraction(10, 27) if p and f and sx and not sy else 1,
    }
    if len(parsed) != len(expected) or {factor['scopes'] for factor in parsed} != set(expected):
        raise AssertionError('Missing, extra, or wrongly scoped factor')
    checks = 0
    for factor in parsed:
        for values, actual in zip(itertools.product((True, False), repeat=len(factor['scopes'])), factor['values']):
            target = float(expected[factor['scopes']](*values))
            if actual != target:
                raise AssertionError(('Serialized gate entry mismatch', factor['scopes'], values, actual, target))
            checks += 1
    return checks


def enumerate_serialized(n, factors, probe):
    """Evaluate all expanded ground worlds using only the parsed tables."""
    atoms = [('F', (x, y)) for x in range(n) for y in range(n)]
    atoms += [(predicate, (x,)) for predicate in ('S', 'A') for x in range(n)]
    indices = {atom: index for index, atom in enumerate(atoms)}
    ground_factors = []
    for factor in factors:
        for assignment in itertools.product(range(n), repeat=factor['variables']):
            scope = [None if predicate == 'Probe' else indices[(predicate, tuple(assignment[i] for i in arguments))]
                     for predicate, arguments in factor['scopes']]
            ground_factors.append((factor['values'], scope))
    terms = []
    for world in itertools.product((False, True), repeat=len(atoms)):
        weight = 1.
        for values, scope in ground_factors:
            index = 0
            for atom in scope:
                index = 2 * index + int(not (probe if atom is None else world[atom]))
            weight *= values[index]
            if weight == 0:
                break
        terms.append(weight)
    return math.fsum(terms), math.fsum(abs(value) for value in terms), len(terms)


def verify_serialized(path):
    text = path.read_text()
    n, parsed = parse_serialized(text)
    local_checks = check_local_tables(parsed)
    original = sum((original_weight(matrix, smokers) for matrix in graph_worlds(n)
                    for smokers in itertools.product((False, True), repeat=n)), Fraction(0))
    correction = Fraction(2 ** (n * n + n)) * WEIGHT ** (n * n)
    expected_true = original / correction
    target, absolute, worlds = enumerate_serialized(n, parsed, True)
    reference, _, _ = enumerate_serialized(n, parsed, False)
    if reference != 1. or not math.isclose(target, float(expected_true), rel_tol=1e-12, abs_tol=1e-15):
        raise AssertionError(('Actual serialized branch mass mismatch', path, target, reference, expected_true))
    renamed = text
    replacements = {'Person': 'RenamedPopulation', 'p': 'renamedObject', 'X': 'U', 'Y': 'V',
                    'F': 'RenamedFriend', 'S': 'RenamedSmoker', 'A': 'RenamedWitness', 'Probe': 'RenamedSelector'}
    renamed = re.sub(r'\b(?:' + '|'.join(replacements) + r')\b', lambda match: replacements[match.group()], renamed)
    renamed_n, renamed_factors = parse_serialized(renamed, {name: replacements[name] for name in ('F', 'S', 'A', 'Probe')})
    check_local_tables(renamed_factors)
    if renamed_n != n or renamed_factors != parsed:
        raise AssertionError('Domain/predicate/logvar alpha-renaming changed parsed factors')
    renamed_target, _, _ = enumerate_serialized(n, renamed_factors, True)
    renamed_reference, _, _ = enumerate_serialized(n, renamed_factors, False)
    if (renamed_target, renamed_reference) != (target, reference):
        raise AssertionError('Serialized alpha-renaming changed branch masses')
    return {'path': str(path), 'sha256': sha(path), 'n': n, 'local_table_entries_checked': local_checks,
            'ground_worlds_per_branch': worlds, 'probe_true_mass_binary64': target,
            'probe_true_expected_exact': str(expected_true), 'probe_false_mass_binary64': reference,
            'probe_false_exact_symbolic': '1: normalized S/F priors and false A=(1/2,1/2); all other false factors=1',
            'correction_exact': str(correction), 'recovered_count_relative_error': abs(target / float(expected_true) - 1),
            'signed_absolute_mass_binary64': absolute, 'serialized_alpha_renaming_passed': True,
            'native_inference_executed': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--replace-audit', action='store_true', help='Replace this derived audit report, never raw inference records')
    parser.add_argument('--models', type=Path, nargs='*', default=[])
    args = parser.parse_args()
    source = check_source()
    oracle = load_oracle()
    cases = []
    for n in (2, 3, 4):
        case = verify_domain(n)
        reference = oracle.exact_oracle('friends-smokers', n)
        if reference != Fraction(case['original_exact']):
            raise AssertionError(('Existing exact_oracle mismatch', n))
        case['existing_exact_oracle_matches'] = True
        case['renaming'] = verify_renaming(n)
        cases.append(case)
    report = {'status': 'ok', 'scope': 'Independent exact enumeration only; no native inference',
              'source': source, 'existing_oracle': {'path': str(ORACLE), 'sha256': sha(ORACLE)},
              'verifier_sha256': sha(__file__), 'cases': cases,
              'serialized_models': [verify_serialized(path) for path in args.models],
              'signed_premise': 'Fresh unary A; F(X,Y) implies A(X); weights A=true:1,A=false:-1',
              'numeric_caveat': 'Signed algebra can cancel. Exact equivalence does not certify floating-point stability or shipped-JAR support.'}
    text = json.dumps(report, indent=2) + '\n'
    if args.output:
        with args.output.open('w' if args.replace_audit else 'x') as stream:
            stream.write(text)
    print(text, end='')


if __name__ == '__main__':
    main()
