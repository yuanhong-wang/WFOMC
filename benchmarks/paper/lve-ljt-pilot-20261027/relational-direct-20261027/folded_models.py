#!/usr/bin/env python3
"""Direct original-schema inputs with common priors multiplied into factors.

This only reassociates constant prior factors. It does not eliminate a variable,
replace predicates by bits/categories, merge source schemas, or instantiate any
domain individuals. It has exactly the same Probe mixture as direct_models.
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


import hashlib
from pathlib import Path
import direct_models as direct

FAMILIES = direct.FAMILIES
SOURCE_PATHS = [Path(direct.__file__)] + [Path(__file__).with_name(name) for name in
    ('test_direct_reference.py', 'test_folded_models.py', 'test_folded_lve.py')]


def assignments(family):
    schemas = direct.source_schemas(family)
    predicates = direct.original_predicates(family, schemas)
    assigned, leftovers = {}, []
    for predicate, arity in predicates.items():
        for index, schema in enumerate(schemas):
            # Each grounding of this schema contains this original ground atom
            # exactly once as (X), (X,Y), or (Y,X), never (X,X) in a binary prior.
            found = any(atom.predicate == predicate and len(schema.variables) == arity
                        and len(set(atom.arguments)) == arity
                        and set(atom.arguments) == set(schema.variables) for atom in schema.atoms)
            if found:
                assigned.setdefault(index, []).append(predicate)
                break
        else:
            leftovers.append(predicate)
    return assigned, leftovers


def build_text(family, n):
    family = direct.canonical_family(family)
    direct.build_text(family, n)  # Validate the actual source and domain.
    schemas = direct.source_schemas(family)
    predicates = direct.original_predicates(family, schemas)
    assigned, leftovers = assignments(family)
    text = ('// DIRECT original-predicate input; common priors folded into original schema tables.\n'
            '// No external grounding, original-predicate elimination, bit encoding or schema merging.\n'
            f'type Person;\nguaranteed Person p[{n}];\nrandom Boolean Probe;\n')
    for predicate, arity in predicates.items():
        text += 'random Boolean ' + predicate + '(' + ','.join(['Person'] * arity) + ');\n'
    if family == 'friends-smokers':
        text += 'random Boolean A(Person);\n'
        text += direct.factor_text(('X',), ['Probe', 'A(X)'], [1., -1., .5, .5])
    for predicate in leftovers:
        variables = ('X', 'Y')[:predicates[predicate]]
        text += direct.factor_text(variables, [predicate + '(' + ','.join(variables) + ')'], [.5, .5])
    for index, schema in enumerate(schemas):
        multiplier = .5 ** len(assigned.get(index, []))
        text += f'// Original source line {schema.source_line}: {schema.formula}; constant prior factor {multiplier}.\n'
        text += direct.factor_text(schema.variables, ['Probe'] + [atom.text() for atom in schema.atoms],
                                   [multiplier * value for value in direct.schema_table(schema)])
    return text + 'query Probe;\n'


def metadata(family, n):
    result = direct.metadata(family, n)
    assigned, leftovers = assignments(family)
    result.update(model_sha256=hashlib.sha256(build_text(family, n).encode()).hexdigest(),
                  representation='Every original predicate/schema retained; common uniform atom priors multiplied into existing tables when their schema grounding matches one-to-one',
                  prior_assignment_schema_indices=assigned, separate_prior_predicates=leftovers,
                  same_probe_mixture_as_separate_prior_direct_input=True)
    return result
