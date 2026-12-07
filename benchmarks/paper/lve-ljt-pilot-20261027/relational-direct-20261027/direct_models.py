#!/usr/bin/env python3
"""Direct schema-to-parfactor inputs preserving all original paper predicates.

No original predicate is eliminated, bit-encoded, or externally grounded.  MLN
formulas are translated one schema at a time.  FS retains its original binary
aux equivalence and replaces only the existential with a fresh signed unary A.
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


from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
import hashlib
import itertools
import math
from pathlib import Path
import re


REPO = _repository_root()
SOURCE_FILES = {
    'friends-smokers': 'models/friends-smokes.wfomcs',
    'imdb-worked-under-fo2': 'models/paper/imdb-worked-under-fo2.mln',
    'id2-gene-regulation': 'models/paper/id2-gene-regulation.mln',
    'academic-advising': 'models/paper/academic-advising.mln',
    'webkb-link-classification': 'models/paper/webkb-link-classification.mln',
}
FAMILIES = tuple(SOURCE_FILES)
ALIASES = {'imdb-worked-under': 'imdb-worked-under-fo2'}
TOKEN = re.compile(r'\s*(<->|->|[~&|(),]|[A-Za-z_]\w*)')


@dataclass(frozen=True)
class Atom:
    predicate: str
    arguments: tuple[str, ...]

    def text(self):
        return self.predicate + '(' + ','.join(self.arguments) + ')'


@dataclass(frozen=True)
class Schema:
    formula: str
    expression: tuple
    atoms: tuple[Atom, ...]
    variables: tuple[str, ...]
    source_line: int
    log_weight: str | None = None
    literal_true_weight: Fraction | None = None
    note: str = ''


class FormulaParser:
    """Small Boolean parser for the exact syntax in these five source files."""
    def __init__(self, formula):
        self.tokens = []
        position = 0
        while position < len(formula):
            match = TOKEN.match(formula, position)
            if match is None:
                raise ValueError(f'Unsupported source syntax at {formula[position:]}')
            self.tokens.append(match.group(1))
            position = match.end()
        self.position = 0
        self.atoms = []

    def accept(self, token):
        if self.position < len(self.tokens) and self.tokens[self.position] == token:
            self.position += 1
            return True
        return False

    def expect(self, token):
        if not self.accept(token):
            raise ValueError(f'Expected {token}, remaining {self.tokens[self.position:]}')

    def parse(self):
        expression = self.iff()
        if self.position != len(self.tokens):
            raise ValueError('Unconsumed source formula tokens')
        return expression

    def iff(self):
        left = self.implication()
        while self.accept('<->'):
            left = ('iff', left, self.implication())
        return left

    def implication(self):
        left = self.disjunction()
        return ('implies', left, self.implication()) if self.accept('->') else left

    def disjunction(self):
        left = self.conjunction()
        while self.accept('|'):
            left = ('or', left, self.conjunction())
        return left

    def conjunction(self):
        left = self.unary()
        while self.accept('&'):
            left = ('and', left, self.unary())
        return left

    def unary(self):
        if self.accept('~'):
            return ('not', self.unary())
        if self.accept('('):
            expression = self.iff()
            self.expect(')')
            return expression
        if self.position >= len(self.tokens):
            raise ValueError('Missing atom')
        name = self.tokens[self.position]
        self.position += 1
        if not re.fullmatch(r'[A-Za-z_]\w*', name):
            raise ValueError('Expected predicate name')
        self.expect('(')
        arguments = []
        while True:
            if self.position >= len(self.tokens):
                raise ValueError('Missing argument')
            argument = self.tokens[self.position]
            self.position += 1
            if argument not in ('X', 'Y'):
                raise ValueError('Sources must have only the two variable symbols X,Y')
            arguments.append(argument)
            if not self.accept(','):
                break
        self.expect(')')
        atom = Atom(name, tuple(arguments))
        if atom not in self.atoms:
            self.atoms.append(atom)
        return ('atom', atom)


def evaluate(expression, values):
    operator = expression[0]
    if operator == 'atom':
        return values[expression[1]]
    if operator == 'not':
        return not evaluate(expression[1], values)
    left, right = evaluate(expression[1], values), evaluate(expression[2], values)
    return {'and': lambda: left and right, 'or': lambda: left or right,
            'implies': lambda: not left or right, 'iff': lambda: left == right}[operator]()


def make_schema(formula, line, log_weight=None, literal_true_weight=None, note=''):
    parser = FormulaParser(formula.strip())
    expression = parser.parse()
    variables = tuple(sorted({argument for atom in parser.atoms for argument in atom.arguments}))
    return Schema(formula.strip(), expression, tuple(parser.atoms), variables, line,
                  log_weight, literal_true_weight, note)


def canonical_family(family):
    family = ALIASES.get(family, family)
    if family not in SOURCE_FILES:
        raise ValueError(f'Unknown family: {family}')
    return family


def source_schemas(family):
    family = canonical_family(family)
    source = REPO / SOURCE_FILES[family]
    if family == 'friends-smokers':
        actual = [line.strip() for line in source.read_text().splitlines() if line.strip()]
        required = [r'\forall X: (~fr(X,X)) &',
                    r'\forall X: (\forall Y: (fr(X,Y) -> fr(Y,X))) &',
                    r'\forall X: (\forall Y: (aux(X,Y) <-> (fr(X,Y) & sm(X) -> sm(Y)))) &',
                    r'\forall X: (\exists Y: (fr(X,Y)))']
        if actual[:4] != required or actual[-1] != '2.7 1 aux':
            raise ValueError('The actual FS source no longer matches this direct translation')
        return [make_schema('~fr(X,X)', 1),
                make_schema('fr(X,Y) -> fr(Y,X)', 2),
                make_schema('aux(X,Y) <-> ((fr(X,Y) & sm(X)) -> sm(Y))', 3),
                make_schema('fr(X,Y) -> A(X)', 4, note='Only existential elimination: fresh signed A'),
                make_schema('aux(X,Y)', 7, literal_true_weight=Fraction(27, 10),
                            note='Original literal weight 2.7, not a log weight')]
    schemas = []
    for line_number, line in enumerate(source.read_text().splitlines(), 1):
        line = line.split('#', 1)[0].strip()
        if not line or re.fullmatch(r'\w+\s*=\s*\d+', line):
            continue
        if line.endswith('.'):
            schemas.append(make_schema(line[:-1], line_number))
        else:
            match = re.fullmatch(r'([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s+(.+)', line)
            if match is None:
                raise ValueError(f'Unrecognized MLN source line {line_number}')
            schemas.append(make_schema(match.group(2), line_number, log_weight=match.group(1)))
    return schemas


def original_predicates(family, schemas=None):
    family = canonical_family(family)
    schemas = source_schemas(family) if schemas is None else schemas
    predicates = {}
    for schema in schemas:
        for atom in schema.atoms:
            if family == 'friends-smokers' and atom.predicate == 'A':
                continue
            arity = len(atom.arguments)
            if atom.predicate in predicates and predicates[atom.predicate] != arity:
                raise ValueError('Inconsistent original predicate arity')
            predicates[atom.predicate] = arity
    if 'Probe' in predicates or 'A' in predicates and family == 'friends-smokers':
        raise ValueError('Fresh predicate name collision')
    return predicates


def numeric_weight(schema):
    if schema.literal_true_weight is not None:
        return float(schema.literal_true_weight)
    return math.exp(float(schema.log_weight)) if schema.log_weight is not None else None


def factor_text(variables, terms, values):
    quantifiers = ', '.join('Person ' + variable for variable in variables)
    return ('parfactor ' + quantifiers + '. MultiArrayPotential[['
            + ','.join(repr(float(value)) for value in values) + ']] (' + ','.join(terms) + ');\n')


def schema_table(schema):
    weight = numeric_weight(schema)
    scale = max(1., weight) if weight is not None else 1.
    values = []
    for probe, *bits in itertools.product((True, False), repeat=1 + len(schema.atoms)):
        satisfied = evaluate(schema.expression, dict(zip(schema.atoms, bits)))
        if not probe:
            value = 1.
        elif weight is None:
            value = float(satisfied)
        else:
            value = (weight if satisfied else 1.) / scale
        values.append(value)
    return values


def build_text(family, n):
    family = canonical_family(family)
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError('Positive integer domain size required')
    schemas = source_schemas(family)
    predicates = original_predicates(family, schemas)
    text = ('// DIRECT original-predicate schema translation; no pair elimination, bit encoding or external grounding.\n'
            '// Probe=false is neutral; common original-atom priors give unit reference partition.\n'
            f'type Person;\nguaranteed Person p[{n}];\nrandom Boolean Probe;\n')
    for predicate, arity in predicates.items():
        text += 'random Boolean ' + predicate + '(' + ','.join(['Person'] * arity) + ');\n'
    if family == 'friends-smokers':
        text += 'random Boolean A(Person);\n'
    for predicate, arity in predicates.items():
        variables = ('X', 'Y')[:arity]
        text += factor_text(variables, [predicate + '(' + ','.join(variables) + ')'], [.5, .5])
    if family == 'friends-smokers':
        text += '// Fresh existential marker only; no additional common prior on A.\n'
        text += factor_text(('X',), ['Probe', 'A(X)'], [1., -1., .5, .5])
    for schema in schemas:
        text += f'// Original source line {schema.source_line}: {schema.formula}\n'
        text += factor_text(schema.variables, ['Probe'] + [atom.text() for atom in schema.atoms], schema_table(schema))
    return text + 'query Probe;\n'


def metadata(family, n):
    family = canonical_family(family)
    build_text(family, n)  # Validate arguments and the current source before metadata.
    source = REPO / SOURCE_FILES[family]
    schemas = source_schemas(family)
    predicates = original_predicates(family, schemas)
    atom_count = sum(n ** arity for arity in predicates.values())
    details = []
    with localcontext() as context:
        context.prec = 100
        log_c = atom_count * Decimal(2).ln()
        for schema in schemas:
            weight = numeric_weight(schema)
            if schema.literal_true_weight is not None:
                exact = schema.literal_true_weight
                shift_log = (Decimal(exact.numerator) / Decimal(exact.denominator)).ln() if exact > 1 else Decimal(0)
            elif weight is not None and weight > 1:
                shift_log = Decimal.from_float(weight).ln()
            else:
                shift_log = Decimal(0)
            groundings = n ** len(schema.variables)
            log_c += groundings * shift_log
            details.append({'source_line': schema.source_line, 'formula': schema.formula,
                'variables': list(schema.variables), 'grounding_count': groundings,
                'kind': 'literal-weight' if schema.literal_true_weight is not None else ('soft-log-weight' if schema.log_weight is not None else 'hard'),
                'log_weight': schema.log_weight, 'literal_true_weight': str(schema.literal_true_weight) if schema.literal_true_weight is not None else None,
                'parser_numeric_exp_weight': repr(weight) if schema.log_weight is not None else None,
                'shift_log_decimal': str(shift_log), 'note': schema.note})
    return {'family': family, 'n': n, 'source_path': str(source),
            'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'model_sha256': hashlib.sha256(build_text(family, n).encode()).hexdigest(),
            'original_predicates': predicates, 'atom_count': atom_count,
            'fresh_predicates': {'Probe': 0, **({'A': 1} if family == 'friends-smokers' else {})},
            'schema_count': len(schemas), 'schemas': details, 'log_c_decimal': str(log_c),
            'reference_partition_exact': '1', 'recovery': 'logZ=log(Ptrue)-log(Pfalse)+log_c_decimal',
            'weight_semantics': 'FS literal weights; MLN source log weights converted with math.exp(float(theta)) as in production parser; finite binary64 table serialization',
            'representation': 'All original predicates retained; each formula schema becomes one parfactor; only FS existential uses fresh signed A',
            'normalization': 'Common1/2 prior on every original ground Boolean atom; target hard restrictions Probe-gated; each soft factor divided by its known maximum; fresh A is signed only in target and uniform1/2 in reference',
            'includes_diagonal_groundings': True, 'external_grounding': False,
            'external_original_predicate_elimination': False, 'external_bit_encoding': False}
