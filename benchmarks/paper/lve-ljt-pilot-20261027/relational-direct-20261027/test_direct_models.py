"""Non-native tests for the direct original-predicate schema translations."""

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

from fractions import Fraction
import itertools
import math
import re
import unittest

import direct_models as direct


def serialized_mass(family, n, probe):
    """Read emitted tables, independently expand them only for unit tests."""
    text = direct.build_text(family, n)
    declarations = re.findall(r'^random Boolean (\w+)\(([^)]*)\);', text, re.M)
    atoms = [(predicate,) + arguments for predicate, types in declarations
             for arguments in itertools.product(range(n), repeat=len(types.split(',')))]
    indices = {atom: index for index, atom in enumerate(atoms)}
    factors = []
    for line in text.splitlines():
        if not line.startswith('parfactor '):
            continue
        declarations_text, values_text, arguments_text = re.fullmatch(r'parfactor (.*?)\. MultiArrayPotential\[\[(.*?)\]\] \((.*)\);', line).groups()
        variables = [part.strip().split()[-1] for part in declarations_text.split(',')]
        terms = re.findall(r'\w+\([^)]*\)|\w+', arguments_text)
        values = [float(value) for value in values_text.split(',')]
        if len(values) != 2 ** len(terms):
            raise AssertionError('Bad emitted table size')
        for assignment in itertools.product(range(n), repeat=len(variables)):
            substitution = dict(zip(variables, assignment))
            scope = []
            for term in terms:
                if term == 'Probe':
                    scope.append(None)
                else:
                    predicate, args = term[:-1].split('(')
                    scope.append(indices[(predicate,) + tuple(substitution[arg] for arg in args.split(','))])
            factors.append((values, scope))
    terms = []
    for world in itertools.product((True, False), repeat=len(atoms)):
        weight = 1.
        for values, scope in factors:
            offset = 0
            for index in scope:
                offset = 2 * offset + int(not (probe if index is None else world[index]))
            weight *= values[offset]
            if weight == 0:
                break
        terms.append(weight)
    return math.fsum(terms)


class DirectModelTests(unittest.TestCase):
    def test_boolean_parser_precedence(self):
        schema = direct.make_schema('P(X) & Q(Y) -> R(X,Y)', 1)
        for p, q, r in itertools.product((True, False), repeat=3):
            self.assertEqual(direct.evaluate(schema.expression, dict(zip(schema.atoms, (p, q, r)))), not (p and q) or r)
        schema = direct.make_schema('aux(X,Y) <-> ((fr(X,Y) & sm(X)) -> sm(Y))', 1)
        for aux, friend, sx, sy in itertools.product((True, False), repeat=4):
            self.assertEqual(direct.evaluate(schema.expression, dict(zip(schema.atoms, (aux, friend, sx, sy)))), aux == (not (friend and sx) or sy))

    def test_original_predicates_and_schema_counts(self):
        expected = {
            'friends-smokers': ({'fr': 2, 'sm': 1, 'aux': 2}, 5),
            'imdb-worked-under-fo2': ({'Director': 1, 'Actor': 1, 'MovieMember': 2, 'WorkedUnder': 2}, 3),
            'id2-gene-regulation': ({'SiID2Level3': 1, 'SiID2Other': 1, 'PlasmaMembrane': 1, 'CellProliferation': 1, 'NegativeRegulationCellProliferation': 1, 'Regulates': 2}, 4),
            'academic-advising': ({'Faculty': 1, 'Student': 1, 'AI': 1, 'Systems': 1, 'Theory': 1, 'Graphics': 1, 'Advises': 2}, 23),
            'webkb-link-classification': ({'Student': 1, 'Faculty': 1, 'Staff': 1, 'Department': 1, 'Course': 1, 'Project': 1, 'Publication': 1, 'Other': 1, 'Links': 2}, 45),
        }
        for family, (predicates, count) in expected.items():
            with self.subTest(family=family):
                metadata = direct.metadata(family, 2)
                self.assertEqual(metadata['original_predicates'], predicates)
                self.assertEqual(metadata['schema_count'], count)
                self.assertEqual(metadata['atom_count'], sum(2 ** arity for arity in predicates.values()))
                text = direct.build_text(family, 2)
                for predicate in predicates:
                    self.assertIn('random Boolean ' + predicate + '(', text)
                self.assertNotIn('#(', text)
                self.assertNotIn('!=', text)
                self.assertFalse(metadata['external_grounding'])
                self.assertFalse(metadata['external_original_predicate_elimination'])
                self.assertFalse(metadata['external_bit_encoding'])

    def test_all_reference_tables_and_soft_bounds(self):
        for family in direct.FAMILIES:
            for schema in direct.source_schemas(family):
                values = direct.schema_table(schema)
                self.assertTrue(all(value == 1 for value in values[len(values) // 2:]))
                self.assertTrue(all(0 <= value <= 1 for value in values))
            self.assertEqual(serialized_mass(family, 1, False), 1.)

    def test_n1_original_counts_without_predicate_elimination(self):
        e = math.exp
        imdb_a, imdb_b, imdb_c = e(1.5), e(.1), e(1.3)
        expected = {
            'friends-smokers': 0.,
            'imdb-worked-under-fo2': (1 + imdb_a) * 4 * imdb_b * imdb_c + 2 * imdb_a * (1 + imdb_b) * (1 + imdb_c),
            'id2-gene-regulation': 16 * e(1) ** 2 + (3 * e(1) + 1) ** 2,
            'academic-advising': (e(.18) + e(-.12)) * sum(e(w) for w in (.16, .07, -.04, -.11)) * math.prod(e(w) for w in (1.45, 1.10, .85, .65)),
            'webkb-link-classification': sum(e(w) for w in (.13, .17, -.03, .06, .21, .02, -.08, -.16)) * math.prod(e(w) for w in (1.15, .8, 1.2, 1.35, 1.05, .95)),
        }
        for family, target in expected.items():
            with self.subTest(family=family):
                actual = serialized_mass(family, 1, True) * math.exp(float(direct.metadata(family, 1)['log_c_decimal']))
                self.assertTrue(math.isclose(actual, target, rel_tol=1e-12, abs_tol=1e-12), (family, actual, target))

    def test_fs_n2_original_literal_weight_and_signed_extension(self):
        a = Fraction(27, 10)
        expected = 2 * a ** 4 + 2 * a ** 3
        target = serialized_mass('friends-smokers', 2, True)
        correction = 2 ** (2 * 2 * 2 + 2) * a ** (2 * 2)
        self.assertTrue(math.isclose(target * float(correction), float(expected), rel_tol=1e-12))
        self.assertEqual(serialized_mass('friends-smokers', 2, False), 1.)
        text = direct.build_text('friends-smokers', 2)
        self.assertIn('(Probe,aux(X,Y),fr(X,Y),sm(X),sm(Y))', text)
        self.assertIn('[[1.0,-1.0,0.5,0.5]] (Probe,A(X))', text)

    def test_metadata_keeps_diagonal_schema_multiplicity_and_alias(self):
        for family in direct.FAMILIES:
            metadata = direct.metadata(family, 3)
            for schema in metadata['schemas']:
                self.assertEqual(schema['grounding_count'], 3 ** len(schema['variables']))
        self.assertEqual(direct.build_text('imdb-worked-under', 2), direct.build_text('imdb-worked-under-fo2', 2))
        for invalid in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                direct.build_text('friends-smokers', invalid)


if __name__ == '__main__':
    unittest.main()
