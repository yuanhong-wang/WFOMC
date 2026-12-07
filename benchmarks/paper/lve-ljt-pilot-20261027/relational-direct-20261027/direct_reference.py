#!/usr/bin/env python3
"""Independent references, never supplied as native potentials.

Analytic relation summation is used ONLY in the answer oracle, not to prepare
the direct native model. MLN numeric weights are exact binary64 rationals as in
the production parser. Large eight-type cases use positive log-histogram sums.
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


from decimal import Decimal, localcontext
from functools import lru_cache
from fractions import Fraction
import hashlib
import itertools
import math
from pathlib import Path

from flint import fmpq, fmpz

SOURCE_PATHS = [Path(__file__).with_name(name) for name in
                ('test_direct_reference.py', 'grid.json', 'test_direct_models.py', 'test_direct_relational.py')]

AREAS = ('AI', 'Systems', 'Theory', 'Graphics')
AA_MATCH = (1.45, 1.10, .85, .65)
AA_UNARY = (.18, -.12, .16, .07, -.04, -.11)
WEB_UNARY = (.13, .17, -.03, .06, .21, .02, -.08, -.16)
WEB_RULES = ((3, 1, 1.15), (3, 2, .80), (3, 4, 1.20),
             (0, 4, 1.35), (1, 6, 1.05), (5, 6, .95))


def weight(theta):
    number = Fraction(math.exp(theta))
    return fmpq(number.numerator, number.denominator)


def as_fraction(value):
    return Fraction(int(value.p), int(value.q))


def exact_summary(value):
    value = as_fraction(value) if isinstance(value, fmpq) else Fraction(value)
    if value == 0:
        return {'zero': True, 'log_z_decimal': None, 'reference_kind': 'exact rational zero'}
    if value < 0:
        raise ValueError('Reference count must be nonnegative')
    digest = hashlib.sha256()
    for integer in (value.numerator, value.denominator):
        payload = integer.to_bytes((integer.bit_length() + 7) // 8, 'big')
        digest.update(len(payload).to_bytes(8, 'big'))
        digest.update(payload)
    with localcontext() as context:
        context.prec = 100
        logarithm = Decimal(value.numerator).ln() - Decimal(value.denominator).ln()
    return {'zero': False, 'value_sha256': digest.hexdigest(), 'log_z_decimal': str(logarithm),
            'numerator_bits': value.numerator.bit_length(), 'denominator_bits': value.denominator.bit_length(),
            'reference_kind': 'independent exact rational sum'}


@lru_cache(None)
def fs_value(n):
    # Inclusion--exclusion over isolated vertices; their smoking labels are
    # summed first. No BP state or decomposition is used.
    m = n * n // 4
    p37, p54 = [fmpz(1)], [fmpz(1)]
    for _ in range(m):
        p37.append(p37[-1] * 37)
        p54.append(p54[-1] * 54)
    total = fmpz(0)
    for r in range(n + 1):
        mr = r * r // 4
        inner = fmpz(0)
        for s in range(r // 2 + 1):
            exponent = s * (r - s)
            inner += (1 if 2 * s == r else 2) * math.comb(r, s) * p37[exponent] * p54[mr - exponent]
        total += (-1) ** (n - r) * math.comb(n, r) * (1 << (n - r + math.comb(r, 2))) * inner * p54[m - mr]
    return fmpq(total * fmpz(27) ** (n * n), p54[m] * fmpz(10) ** (n * n))


@lru_cache(None)
def imdb_value(n):
    a, b, c = map(weight, (1.5, .1, 1.3))
    return ((1 + a) * (4 * b * c) ** n + 2 * a * ((1 + b) * (1 + c)) ** n) ** n


@lru_cache(None)
def id2_value(n):
    e = weight(1.)
    z0, z1, z2 = 2 * e * e, e * e + e, e * e + 1
    powers = [[z ** k for k in range(n + 1)] for z in (z0, z1, z2)]
    factorial = [math.factorial(k) for k in range(n + 1)]
    total = fmpq(0)
    # Condition on four (Level3,NegativeRegulation) populations, then sum the
    # two target-only attributes and each directed Regulates atom.
    for m00 in range(n + 1):
        for m01 in range(n - m00 + 1):
            for m10 in range(n - m00 - m01 + 1):
                m11 = n - m00 - m01 - m10
                n0, n1 = m00 + m10, m01 + m11
                l0, l1 = m00 + m01, m10 + m11
                none = powers[0][n]
                by_n = powers[0][n0] * powers[1][n1]
                by_l = powers[0][l0] * powers[1][l1]
                both = powers[0][m00] * powers[1][m01 + m10] * powers[2][m11]
                f0, f1 = 2 * (none + by_n), none + by_n + by_l + both
                coefficient = factorial[n] // math.prod(factorial[k] for k in (m00, m01, m10, m11))
                total += coefficient * f0 ** l0 * f1 ** l1
    return total


def typed_components(family):
    if family == 'academic-advising':
        role = list(map(weight, AA_UNARY[:2]))
        area = list(map(weight, AA_UNARY[2:]))
        match = list(map(weight, AA_MATCH))
        constant = math.prod(match)
        local = [role[i // 4] * area[i % 4] * constant for i in range(8)]
        pair = [[constant * (1 + weight(-.4) * (1 if i % 4 == j % 4 else 1 / match[i % 4]))
                 if i < 4 <= j else constant for j in range(8)] for i in range(8)]
    elif family == 'webkb-link-classification':
        unary = list(map(weight, WEB_UNARY))
        rules = [weight(theta) for _, _, theta in WEB_RULES]
        constant = math.prod(rules)
        local = [u * constant for u in unary]
        pair = [[constant + weight(-.3) * math.prod(w for (src, dst, _), w in zip(WEB_RULES, rules)
                                                  if i != src or j == dst)
                 for j in range(8)] for i in range(8)]
    else:
        raise ValueError(family)
    return local, pair


def typed_exact_value(family, n):
    local, pair = typed_components(family)
    total = fmpq(0)
    for labels in itertools.product(range(8), repeat=n):
        value = math.prod(local[i] for i in labels)
        for x in range(n):
            for y in range(n):
                if x != y:
                    value *= pair[labels[x]][labels[y]]
        total += value
    return total


def compositions(n, slots):
    if slots == 1:
        yield (n,)
    else:
        for first in range(n + 1):
            for tail in compositions(n - first, slots - 1):
                yield (first,) + tail


def rational_log(value):
    # Avoid float(value) overflow, retaining binary64 log precision only for
    # the large positive histogram reference, not for accepted exact hashes.
    return math.log(int(value.p)) - math.log(int(value.q))


@lru_cache(None)
def typed_log_value(family, n):
    local, pair = typed_components(family)
    lu = list(map(rational_log, local))
    diagonal = [rational_log(pair[i][i]) for i in range(8)]
    cross = [(i, j, rational_log(pair[i][j]) + rational_log(pair[j][i]))
             for i in range(8) for j in range(i + 1, 8)]
    lf = [math.lgamma(k + 1) for k in range(n + 1)]
    peak, accumulated, states = -math.inf, 0., 0
    for counts in compositions(n, 8):
        term = lf[n] - math.fsum(lf[k] for k in counts)
        term += math.fsum(k * lu[i] + k * (k - 1) * diagonal[i] for i, k in enumerate(counts))
        term += math.fsum(counts[i] * counts[j] * value for i, j, value in cross)
        if term > peak:
            accumulated = accumulated * math.exp(peak - term) + 1
            peak = term
        else:
            accumulated += math.exp(term - peak)
        states += 1
    return peak + math.log(accumulated), states


@lru_cache(None)
def summary(family, n):
    if family == 'friends-smokers':
        return exact_summary(fs_value(n))
    if family == 'imdb-worked-under-fo2':
        return exact_summary(imdb_value(n))
    if family == 'id2-gene-regulation':
        return exact_summary(id2_value(n))
    if n <= 3:
        return exact_summary(typed_exact_value(family, n))
    value, states = typed_log_value(family, n)
    return {'zero': False, 'log_z_decimal': repr(value), 'reference_kind': 'independent positive type-histogram log sum, binary64',
            'histogram_states': states, 'value_sha256': None,
            'qualification': 'Numerical reference only; no exact equality claim at these larger eight-type settings'}


if __name__ == '__main__':
    import json
    for family in ('friends-smokers', 'imdb-worked-under-fo2', 'id2-gene-regulation', 'academic-advising', 'webkb-link-classification'):
        print(json.dumps({'family': family, 'n': 2, **summary(family, 2)}))
