"""Validate factor reassociation without performing model inference."""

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

import re
import unittest
import direct_models
import folded_models
import test_direct_reference as common


class FoldedSemanticTests(common.ReferenceTests):
    def setUp(self):
        self.original = common.models
        common.models = folded_models

    def tearDown(self):
        common.models = self.original

    def test_unchanged_predicates_correction_and_fixed_schemas(self):
        for family in folded_models.FAMILIES:
            original = direct_models.metadata(family, 2)
            folded = folded_models.metadata(family, 2)
            self.assertEqual(original['original_predicates'], folded['original_predicates'])
            self.assertEqual(original['log_c_decimal'], folded['log_c_decimal'])
            assigned, leftovers = folded_models.assignments(family)
            all_assigned = [p for names in assigned.values() for p in names] + leftovers
            self.assertEqual(sorted(all_assigned), sorted(original['original_predicates']))
            self.assertEqual(len(all_assigned), len(set(all_assigned)))
            first = re.sub(r'p\[2\]', 'p[DOMAIN]', folded_models.build_text(family, 2))
            second = re.sub(r'p\[4\]', 'p[DOMAIN]', folded_models.build_text(family, 4))
            self.assertEqual(first, second)


if __name__ == '__main__':
    unittest.main()
