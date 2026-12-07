"""Original-world checks independent of the aggregate reference formulas."""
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


from decimal import Decimal
import itertools
import math
import re
import unittest

from flint import fmpq
import direct_models as models
import direct_reference as ref


def original_worlds(family, n):
    bits = (False, True)
    if family == 'friends-smokers':
        for friendship in itertools.product(bits, repeat=n*n):
            if any(friendship[x*n+x] for x in range(n)):
                continue
            if any(friendship[x*n+y] != friendship[y*n+x] for x in range(n) for y in range(n)):
                continue
            if any(not any(friendship[x*n+y] for y in range(n)) for x in range(n)):
                continue
            for smokers in itertools.product(bits, repeat=n):
                world = {('fr', x, y): friendship[x*n+y] for x in range(n) for y in range(n)}
                world.update({('sm', x): smokers[x] for x in range(n)})
                satisfied = 0
                for x in range(n):
                    for y in range(n):
                        truth = not (friendship[x*n+y] and smokers[x]) or smokers[y]
                        world[('aux', x, y)] = truth
                        satisfied += truth
                # Every non-isolated row forces A=true; other signed worlds
                # cancel by the separately tested existential identity.
                world.update({('A', x): True for x in range(n)})
                yield world, fmpq(27, 10) ** satisfied
    elif family == 'imdb-worked-under-fo2':
        a, b, c = map(ref.weight, (1.5, .1, 1.3))
        for values in itertools.product(bits, repeat=2*n+2*n*n):
            d, actor = values[:n], values[n:2*n]
            movie, under = values[2*n:2*n+n*n], values[2*n+n*n:]
            world = {('Director', x): d[x] for x in range(n)}
            world.update({('Actor', x): actor[x] for x in range(n)})
            world.update({('MovieMember', x, y): movie[x*n+y] for x in range(n) for y in range(n)})
            world.update({('WorkedUnder', x, y): under[x*n+y] for x in range(n) for y in range(n)})
            count1 = sum(d[x] or actor[x] for x in range(n))
            count2 = sum(movie[y*n+x] or not d[x] for x in range(n) for y in range(n))
            count3 = sum(not under[x*n+y] or not d[x] for x in range(n) for y in range(n))
            yield world, a ** count1 * b ** count2 * c ** count3
    elif family == 'id2-gene-regulation':
        e = ref.weight(1.)
        names = ('SiID2Level3', 'SiID2Other', 'PlasmaMembrane', 'CellProliferation', 'NegativeRegulationCellProliferation')
        for values in itertools.product(bits, repeat=5*n+n*n):
            unary = [values[i*n:(i+1)*n] for i in range(5)]
            level, other, plasma, cell, negative = unary
            if any(level[x] == other[x] for x in range(n)):
                continue
            relation = values[5*n:]
            world = {(name, x): unary[i][x] for i, name in enumerate(names) for x in range(n)}
            world.update({('Regulates', x, y): relation[x*n+y] for x in range(n) for y in range(n)})
            count = 0
            for x in range(n):
                for y in range(n):
                    count += not (plasma[y] and level[y] and level[x]) or relation[x*n+y]
                    count += not (cell[y] and negative[x]) or relation[x*n+y]
            yield world, e ** count
    else:
        aa = family == 'academic-advising'
        names = ('Faculty', 'Student') + ref.AREAS if aa else ('Student', 'Faculty', 'Staff', 'Department', 'Course', 'Project', 'Publication', 'Other')
        relation_name = 'Advises' if aa else 'Links'
        role = list(map(ref.weight, ref.AA_UNARY[:2]))
        area = list(map(ref.weight, ref.AA_UNARY[2:]))
        web_unary = list(map(ref.weight, ref.WEB_UNARY))
        match = list(map(ref.weight, ref.AA_MATCH))
        transition = [ref.weight(theta) for _, _, theta in ref.WEB_RULES]
        edge_weight = ref.weight(-.4 if aa else -.3)
        for labels in itertools.product(range(8), repeat=n):
            for edges in itertools.product(bits, repeat=n*n):
                if any(edges[x*n+x] for x in range(n)):
                    continue
                if aa and any(edges[x*n+y] and not (labels[x] < 4 <= labels[y])
                              for x in range(n) for y in range(n)):
                    continue
                world = {}
                for x in range(n):
                    for i, name in enumerate(names):
                        world[(name, x)] = ((labels[x] < 4) if i == 0 else (labels[x] >= 4) if i == 1 else labels[x] % 4 == i - 2) if aa else labels[x] == i
                world.update({(relation_name, x, y): edges[x*n+y] for x in range(n) for y in range(n)})
                value = math.prod(role[i//4] * area[i%4] if aa else web_unary[i] for i in labels)
                for x in range(n):
                    for y in range(n):
                        linked = edges[x*n+y]
                        if linked:
                            value *= edge_weight
                        if aa:
                            for i, w in enumerate(match):
                                if not (linked and labels[x] % 4 == i) or labels[y] % 4 == i:
                                    value *= w
                        else:
                            for (src, dst, _), w in zip(ref.WEB_RULES, transition):
                                if not (labels[x] == src and linked) or labels[y] == dst:
                                    value *= w
                yield world, value


def serialized_evaluator(family, n):
    factors = []
    for line in models.build_text(family, n).splitlines():
        if not line.startswith('parfactor'):
            continue
        declarations, table, terms = re.match(r'parfactor (.*?)\. MultiArrayPotential\[\[(.*?)\]\] \((.*)\);', line).groups()
        variables = [part.split()[-1] for part in declarations.split(',')]
        values = list(map(float, table.split(',')))
        terms = re.findall(r'Probe|\w+\([^)]*\)', terms)
        for numbers in itertools.product(range(n), repeat=len(variables)):
            substitution = dict(zip(variables, numbers))
            scope = []
            for term in terms:
                if term == 'Probe':
                    scope.append(None)
                else:
                    name, args = term[:-1].split('(')
                    scope.append((name,) + tuple(substitution[arg] for arg in args.split(',')))
            factors.append((scope, values))
    def evaluate(world):
        result = 1.
        for scope, values in factors:
            index = 0
            for atom in scope:
                index = 2 * index + (0 if atom is None or world[atom] else 1)
            result *= values[index]
        return result
    return evaluate


class ReferenceTests(unittest.TestCase):
    def test_original_world_counts(self):
        for family in models.FAMILIES:
            for n in (1, 2):
                with self.subTest(family=family, n=n):
                    value = sum((value for _, value in original_worlds(family, n)), fmpq(0))
                    self.assertEqual(ref.exact_summary(value), ref.summary(family, n))

    def test_actual_serialized_target_weights(self):
        for family in models.FAMILIES:
            for n in (1, 2):
                with self.subTest(family=family, n=n):
                    evaluate = serialized_evaluator(family, n)
                    shift = float(Decimal(models.metadata(family, n)['log_c_decimal']))
                    for world, original in original_worlds(family, n):
                        expected = float(ref.as_fraction(original)) * math.exp(-shift)
                        self.assertTrue(math.isclose(evaluate(world), expected, rel_tol=1e-12, abs_tol=1e-100))

    def test_typed_log_oracle_small_exact(self):
        for family in ('academic-advising', 'webkb-link-classification'):
            for n in (1, 2, 3):
                expected = float(Decimal(ref.exact_summary(ref.typed_exact_value(family, n))['log_z_decimal']))
                actual, _ = ref.typed_log_value(family, n)
                self.assertAlmostEqual(actual, expected, places=10)


if __name__ == '__main__':
    unittest.main()
