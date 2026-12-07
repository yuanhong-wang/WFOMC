#!/usr/bin/env python3
"""Exact design audit for a separately labelled pair-marginalized FS control.

No native inference is run. Friendship has already been eliminated analytically;
this representation must not be reported as native discovery of that lifting.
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
STATES = ((True, True), (True, False), (False, True), (False, False))
STATE_NAMES = ('smokeWitness', 'smokeNoWitness', 'noSmokeWitness', 'noSmokeNoWitness')
A = Fraction(27, 10)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sign(state):
    return 1 if state[1] else -1


def raw_pair(left, right):
    """Sum the two legal symmetric F assignments on ONE unordered pair."""
    sx, ax = left
    sy, ay = right
    # F=false: both implication-feature atoms are true, hence a^2.
    absent = A * A
    # F=true is allowed only when both witness bits are true.
    present = A ** (2 - int(sx != sy)) if ax and ay else 0
    return absent + present


def normalized_pair(left, right):
    return raw_pair(left, right) / (A * A)


def enumerate_exact(n, smoker_half=False, include_null=False, reference=False):
    states = STATES + ((None,) if include_null else ())
    total, absolute = Fraction(0), Fraction(0)
    for world in itertools.product(states, repeat=n):
        if None in world:
            continue  # Shared unary NULL guard, in both Probe branches.
        if reference:
            term = Fraction(1, 4) ** n
        else:
            term = Fraction(1, 2) ** n if smoker_half else Fraction(1)
            for state in world:
                term *= sign(state)
            for x in range(n):
                for y in range(x + 1, n):
                    term *= normalized_pair(world[x], world[y])
        total += term
        absolute += abs(term)
    return total, absolute


def compositions(n, length):
    if length == 1:
        yield (n,)
    else:
        for first in range(n + 1):
            for rest in compositions(n - first, length - 1):
                yield (first,) + rest


def histogram_exact(n, smoker_half=False):
    total = Fraction(0)
    terms = 0
    for counts in compositions(n, 4):
        term = Fraction(math.factorial(n), math.prod(math.factorial(k) for k in counts))
        if smoker_half:
            term /= 2 ** n
        for i, count in enumerate(counts):
            term *= sign(STATES[i]) ** count
            term *= normalized_pair(STATES[i], STATES[i]) ** math.comb(count, 2)
        for i in range(4):
            for j in range(i + 1, 4):
                term *= normalized_pair(STATES[i], STATES[j]) ** (counts[i] * counts[j])
        total += term
        terms += 1
    return total, terms


def enumerate_ordered_double(n, smoker_half=False):
    """Check the two ordered sqrt factors per unordered pair, including NULL."""
    unary_true = [float(sign(state)) * (.5 if smoker_half else 1) for state in STATES] + [0.]
    unary_false = [.25] * 4 + [0.]
    pair_true = [[math.sqrt(float(normalized_pair(STATES[i], STATES[j]))) if i < 4 and j < 4 else 1.
                  for j in range(5)] for i in range(5)]
    branch_totals = []
    for probe in (True, False):
        terms = []
        for world in itertools.product(range(5), repeat=n):
            term = math.prod((unary_true if probe else unary_false)[state] for state in world)
            if term and probe:
                for x in range(n):
                    for v in range(n):
                        if x != v:
                            term *= pair_true[world[x]][world[v]]
            terms.append(term)
        branch_totals.append(math.fsum(terms))
    return {'true_mass': branch_totals[0], 'false_mass': branch_totals[1],
            'ordered_pair_table': pair_true, 'unary_true': unary_true, 'unary_false': unary_false}


def model_text(n, smoker_half=False):
    """Candidate BLOG, using documented enum order + last NULL guard.

    This function does not certify parser/range behaviour for a new model; a
    native Type.range() preflight must confirm these exact five table indices.
    """
    unary_true = [float(sign(state)) * (.5 if smoker_half else 1) for state in STATES] + [0.]
    unary_false = [.25] * 4 + [0.]
    pair = [math.sqrt(float(normalized_pair(STATES[i], STATES[j]))) if i < 4 and j < 4 else 1.
            for i in range(5) for j in range(5)]
    values = lambda entries: ','.join(repr(value) for value in entries)
    return ('// SECOND representation: F already summed analytically, not native F elimination.\n'
            '// Enum table order must be verified: four declared constants, then NULL.\n'
            f'type Person;\nguaranteed Person p[{n}];\n'
            'type JointState;\nguaranteed JointState ' + ','.join(STATE_NAMES) + ';\n'
            'random JointState StateOf(Person);\nrandom Boolean Probe;\n'
            'parfactor Person X. MultiArrayPotential[[' + values(unary_true + unary_false) + ']] (Probe,StateOf(X));\n'
            'parfactor Person X, Person V : X != V. MultiArrayPotential[[' + values(pair + [1.] * 25) + ']] (Probe,StateOf(X),StateOf(V));\n'
            'query Probe;\n')


def verify_actual_serialized(path, native_range_path=None):
    """Parse the parent's actual h/2 tables and exhaust their constrained groundings.

    This does not import the parent generator and does not invoke its parser or
    inference engine.  Every input table entry and the inequality are checked.
    """
    text = path.read_text()
    n_match = re.search(r'^guaranteed\s+Person\s+p\[(\d+)\];', text, re.M)
    joint_match = re.search(r'^guaranteed\s+Joint\s+([^;]+);', text, re.M)
    if n_match is None or joint_match is None:
        raise AssertionError('Unexpected finite-domain or enum declaration')
    n = int(n_match.group(1))
    labels = [label.strip() for label in joint_match.group(1).split(',')]
    if labels != ['j00', 'j01', 'j10', 'j11']:
        raise AssertionError('Unexpected enum ordering')
    states = [tuple(bool(int(bit)) for bit in label[1:]) for label in labels]
    lines = [line for line in text.splitlines() if line.startswith('parfactor ')]
    if len(lines) != 2 or 'random Boolean F(' in text or '#(' in text:
        raise AssertionError('Not the intended pair-pre-eliminated representation')
    unary_match = re.fullmatch(r'parfactor Person X\. MultiArrayPotential\[\[(.*?)\]\] \(Probe,J\(X\)\);', lines[0])
    pair_match = re.fullmatch(r'parfactor Person X, Person V\s*:\s*X\s*!=\s*V\. MultiArrayPotential\[\[(.*?)\]\] \(Probe,J\(X\),J\(V\)\);', lines[1])
    include_diagonal = False
    if pair_match is None:
        pair_match = re.fullmatch(r'parfactor Person X, Person V\. MultiArrayPotential\[\[(.*?)\]\] \(Probe,J\(X\),J\(V\)\);', lines[1])
        include_diagonal = pair_match is not None
    if unary_match is None or pair_match is None:
        raise AssertionError('Actual scopes or constraint syntax differ')
    unary = [float(value) for value in unary_match.group(1).split(',')]
    pair = [float(value) for value in pair_match.group(1).split(',')]
    expected_unary = [(-math.sqrt(2) if not state[1] else 1.) if include_diagonal
                      else float(sign(state)) for state in states] + [0.] + [.25] * 4 + [0.]
    if unary != expected_unary or len(pair) != 50:
        raise AssertionError('Actual unary/NULL table or pair dimensions differ')
    for probe_index, i, j in itertools.product(range(2), range(5), range(5)):
        expected = (math.sqrt(float(normalized_pair(states[i], states[j]) / 2))
                    if probe_index == 0 and i < 4 and j < 4 else 1.)
        if pair[probe_index * 25 + i * 5 + j] != expected:
            raise AssertionError(('Actual pair table differs', probe_index, i, j))
    if native_range_path is None:
        candidate_range = path.parent.parent / 'native-range.json'
        if candidate_range.exists():
            native_range_path = candidate_range
    if native_range_path:
        inspected = json.loads(native_range_path.read_text())
        if inspected['range'][:4] != labels or inspected['null_index'] != 4 or inspected['size'] != 5:
            raise AssertionError('Recorded native Type.range() does not match tables')
    # Enumerate all 5^n states, including forbidden NULL, and exactly those
    # ordered variable substitutions satisfying the serialized inequality.
    ordered_substitutions = [(x, v) for x in range(n) for v in range(n) if include_diagonal or x != v]
    if len(ordered_substitutions) != (n * n if include_diagonal else n * (n - 1)):
        raise AssertionError('Wrong inequality-grounding multiplicity')
    totals = []
    for probe_index in range(2):
        terms = []
        for world in itertools.product(range(5), repeat=n):
            term = math.prod(unary[probe_index * 5 + state] for state in world)
            if term:
                for x, v in ordered_substitutions:
                    term *= pair[probe_index * 25 + world[x] * 5 + world[v]]
            terms.append(term)
        totals.append(math.fsum(terms))
    ideal_target = enumerate_exact(n)[0] / 2 ** math.comb(n, 2)
    if totals[1] != 1. or not math.isclose(totals[0], float(ideal_target), rel_tol=1e-12, abs_tol=1e-15):
        raise AssertionError(('Actual serialized branch sum differs', n, totals, ideal_target))
    if n == 2 and ideal_target / (1 + ideal_target) != Fraction(37, 64):
        raise AssertionError('Wrong independent two-object posterior sanity check')
    return {'path': str(path), 'sha256': sha(path), 'n': n,
        'native_range_record': str(native_range_path) if native_range_path else None,
        'native_range_record_sha256': sha(native_range_path) if native_range_path else None,
        'enum_states_smoke_witness': [[s, a] for s, a in states], 'null_index': 4,
        'representation': 'all ordered pairs with unary diagonal correction' if include_diagonal else 'X!=V with no diagonal correction',
        'all_60_serialized_entries_match': True, 'ordered_pair_groundings': len(ordered_substitutions),
        'diagonal_correction_exact': 'u_i / sqrt(h_ii/2), so u_i_corrected*sqrt(h_ii/2)=sign(A_i)' if include_diagonal else 'not needed: diagonal pairs excluded',
        'serialized_unary_times_diagonal': [unary[i] * pair[i * 5 + i] for i in range(4)] if include_diagonal else None,
        'enumerated_worlds_per_branch': 5 ** n, 'target_mass_exact': str(ideal_target),
        'reference_mass_exact': '1', 'target_mass_from_actual_binary64_tables': totals[0],
        'reference_mass_from_actual_binary64_tables': totals[1],
        'ideal_probe_true': str(ideal_target / (1 + ideal_target)),
        'ideal_probe_false': str(1 / (1 + ideal_target)),
        'correction_exact': str(2 ** math.comb(n, 2) * A ** (n * n)),
        'relative_mass_error': abs(totals[0] / float(ideal_target) - 1) if ideal_target else None,
        'no_native_parser_or_inference_called': True,
        'constraint_scope': ('All n^2 serialized ordered-pair substitutions exhaustively instantiated; no inequality is present'
                            if include_diagonal else 'Exact semantics of serialized X!=V exhaustively instantiated; native runtime constraint handling is not inferred')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--models', type=Path, nargs='*', default=[])
    parser.add_argument('--native-range', type=Path)
    parser.add_argument('--replace-audit', action='store_true')
    args = parser.parse_args()
    verifier_path = ROOT / 'verify_signed_semantics.py'
    spec = importlib.util.spec_from_file_location('independent_original_fs_semantics', verifier_path)
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    cases = []
    for n in (1, 2, 3, 4):
        original = sum((verifier.original_weight(matrix, smokers)
                        for matrix in verifier.graph_worlds(n)
                        for smokers in itertools.product((False, True), repeat=n)), Fraction(0))
        for smoker_half in (False, True):
            target, absolute = enumerate_exact(n, smoker_half, True)
            histogram, terms = histogram_exact(n, smoker_half)
            reference, _ = enumerate_exact(n, smoker_half, True, True)
            correction = A ** (n * n) * (2 ** n if smoker_half else 1)
            if reference != 1 or target != histogram or target * correction != original:
                raise AssertionError(('Exact representation mismatch', n, smoker_half))
            doubles = enumerate_ordered_double(n, smoker_half)
            if doubles['false_mass'] != 1 or not math.isclose(doubles['true_mass'], float(target), rel_tol=1e-12, abs_tol=1e-15):
                raise AssertionError(('Ordered sqrt-table mismatch', n, smoker_half))
            if terms != math.comb(n + 3, 3):
                raise AssertionError('Wrong four-state histogram count')
            cases.append({'n': n, 'target_smoker_half': smoker_half, 'original_exact': str(original),
                'target_mass_exact': str(target), 'reference_mass_exact': str(reference),
                'correction_exact': str(correction), 'histogram_terms': terms,
                'joint_enumeration_with_null_worlds': 5 ** n, 'exact_checks_passed': True,
                'ordered_sqrt_target_binary64': doubles['true_mass'],
                'sqrt_rounding_relative_error': abs(doubles['true_mass'] / float(target) - 1) if target else None,
                'absolute_signed_target_mass': str(absolute)})
    report = {'status': 'ok', 'scope': 'Independent mathematical/encoding design only; no native inference or parser invocation',
        'source_audit': verifier.check_source(), 'verifier_sha256': sha(verifier_path), 'script_sha256': sha(__file__),
        'state_order_smoke_witness': [[s, a] for s, a in STATES],
        'raw_pair_kernel': [[str(raw_pair(left, right)) for right in STATES] for left in STATES],
        'normalized_pair_kernel': [[str(normalized_pair(left, right)) for right in STATES] for left in STATES],
        'diagonal': 'F(X,X)=false; original aux contributes a per object, already restored by a^(n^2) after normalized pair elimination',
        'recommended_normalization': 'No target S half-prior: true unary [1,-1,1,-1,0], false unary [1/4,1/4,1/4,1/4,0]; C=a^(n^2), Zfalse=1',
        'alternative_normalization': 'Retain target S half-prior: true unary [1/2,-1/2,1/2,-1/2,0], same false unary; C=2^n*a^(n^2)',
        'ordered_pair_encoding': 'X!=V, nonnegative sqrt(h) in target, pair1 in reference; both orientations multiply to h',
        'enum_null_requirement': 'Verify native Type.range() order on this specific new model; last NULL must have unary0 in both Probe branches; NULL pair entries1',
        'native_grammar_audit': 'Pinned BLOGParser.cup vars_opt_constraint admits typed variables : formula; BLOGLexer.lex recognizes !=; no parser executed here',
        'model_candidate_n2_no_smoker_half': model_text(2), 'cases': cases,
        'actual_parent_serialized_models': [verify_actual_serialized(path, args.native_range) for path in args.models],
        'qualification': 'F was analytically pre-eliminated. Success would concern this signed four-state representation, not native lifting from original F or a fully automatic compiler.'}
    text = json.dumps(report, indent=2) + '\n'
    if args.output:
        with args.output.open('w' if args.replace_audit else 'x') as stream:
            stream.write(text)
    print(text, end='')


if __name__ == '__main__':
    main()
