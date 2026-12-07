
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
import json
import math
from pathlib import Path
import re
import unittest

from run_cardinality import FAMILIES, ROOT, blog_text, colourings, config, oracle, regular_graphs, sha, validate


def serialized_target_mass(family, n):
    """Evaluate actual serialized factor entries, independently of their builder."""
    text, correction = blog_text(family, n)
    relation_names = re.findall(r'random Boolean (E\d+)\(Node,Node\)', text)
    colour_names = re.findall(r'random Boolean (C\d+)\(Node\)', text)
    atoms = [(name, x, y) for name in relation_names for x in range(n) for y in range(n)]
    atoms += [(name, x) for name in colour_names for x in range(n)]
    indices = {atom: i for i, atom in enumerate(atoms)}
    factors = []
    for line in text.splitlines():
        if not line.startswith('parfactor'):
            continue
        declarations, values, arguments = re.match(r'parfactor (.*?)\. MultiArrayPotential\[\[(.*?)\]\] \((.*)\);', line).groups()
        variables = [part.strip().split()[-1] for part in declarations.split(',')]
        scopes = re.findall(r'Probe|[EC]\d+\([^)]*\)', arguments)
        values = list(map(float, values.split(',')))
        if 'Probe' in scopes:
            # Every hard restriction is neutral in the false branch.
            self_half = len(values) // 2
            assert all(value == 1 for value in values[self_half:])
        for assignment in itertools.product(range(n), repeat=len(variables)):
            substitution = dict(zip(variables, assignment))
            def instantiate(term):
                if term == 'Probe':
                    return None
                name, args = term[:-1].split('(')
                return indices[(name,) + tuple(substitution[arg] if arg in substitution else int(arg[1:]) for arg in args.split(','))]
            factors.append((values, [instantiate(term) for term in scopes]))
    total = 0.
    for world in itertools.product((True, False), repeat=len(atoms)):
        weight = 1.
        for values, scope in factors:
            offset = 0
            for atom in scope:
                offset = 2 * offset + int(atom is not None and not world[atom])
            weight *= values[offset]
            if not weight:
                break
        total += weight
    return total * math.exp(correction)


class OracleTests(unittest.TestCase):
    def test_closed_counting_problems(self):
        self.assertEqual(oracle('permutations', 4), 24)
        self.assertEqual(oracle('endofunctions', 4), 256)
        self.assertEqual(oracle('derangements', 4), 9)

    def test_regular_graphs(self):
        self.assertEqual([len(tuple(regular_graphs(4, d))) for d in (2, 3, 4)], [3, 1, 0])
        self.assertEqual([len(tuple(regular_graphs(6, d))) for d in (2, 3, 4)], [70, 70, 15])

    def test_ordered_disjoint_matchings(self):
        self.assertEqual([oracle(f'{k}-edge-disjoint-perfect-matchings', 4) for k in (2, 3, 4)], [6, 6, 0])

    def test_colour_counter_against_explicit_assignments(self):
        for edges in ((), ((0, 1), (1, 2)), ((0, 1), (1, 2), (0, 2))):
            for c in (2, 3, 4):
                brute = sum(all(labels[i] != labels[j] for i, j in edges)
                            for labels in itertools.product(range(c), repeat=3))
                self.assertEqual(colourings(3, edges, c), brute)

    def test_complete_four_vertex_graph(self):
        for c in (3, 4, 5):
            expected = c * (c - 1) * (c - 2) * (c - 3)
            self.assertEqual(oracle(f'properly-{c}-coloured-undirected-3-regular', 4), expected)

    def test_positive_unit_reference(self):
        for family in FAMILIES:
            cfg = config(family)
            n = 2
            # Uniform independent binary relations and guarded uniform colours.
            self.assertEqual(Fraction(1, 2) ** (cfg['layers'] * n * n) * 2 ** (cfg['layers'] * n * n), 1)
            text, correction = blog_text(family, n)
            self.assertIn('p0', text)
            self.assertIn('p1', text)
            self.assertIn('query Probe;', text)
            self.assertGreater(correction, 0)

    def test_actual_serialized_potentials_against_small_world_counts(self):
        for family in FAMILIES:
            with self.subTest(family=family):
                recovered = serialized_target_mass(family, 2)
                self.assertTrue(math.isclose(recovered, oracle(family, 2), rel_tol=1e-12, abs_tol=1e-12))


@unittest.skip("Historical artifact audit: run the original frozen suite against its archive; migrated runner hashes intentionally differ.")
class CompletedScoutTests(unittest.TestCase):
    def batches(self):
        for tag, slots in (('results-scout', 126), ('closed-form-extension', 27)):
            directory = ROOT / tag
            manifest = json.loads((directory / 'manifest.json').read_text())
            rows = [json.loads(line) for line in (directory / 'results.jsonl').read_text().splitlines()]
            yield directory, manifest, rows, slots

    def test_complete_single_trial_coverage(self):
        for directory, manifest, rows, slots in self.batches():
            self.assertEqual(len(rows), slots)
            self.assertEqual(manifest['planned_slots'], slots)
            expected = {(case['family'], case['n'], engine) for case in manifest['cases'] for engine in ('lve', 'ljt', 'bp')}
            self.assertEqual({(r['family'], r['n'], r['engine']) for r in rows}, expected)
            self.assertEqual(len(expected), slots)
            self.assertTrue(all(r['rep'] == 0 for r in rows))

    def test_sources_and_generated_models_unchanged(self):
        for directory, manifest, _, _ in self.batches():
            self.assertEqual(sha(directory / 'source-snapshot/run_cardinality.py'), manifest['runner_sha256'])
            self.assertEqual(sha(ROOT / 'run_cardinality.py'), manifest['runner_sha256'])
            self.assertEqual(sha(directory / 'source-snapshot/CountAdapter.java'), manifest['adapter_sha256'])
            self.assertEqual(sha(manifest['jar']), manifest['jar_sha256'])
            for path, digest in manifest['source_sha256'].items():
                self.assertEqual(sha(Path(manifest['repo']) / path), digest)
            for case in manifest['cases']:
                self.assertEqual(sha(case['model']), case['model_sha256'])
                self.assertEqual(str(oracle(case['family'], case['n'])), case['oracle_exact'])

    def test_all_successful_answers_and_timings(self):
        for _, _, rows, _ in self.batches():
            for row in rows:
                if row['status'] == 'ok':
                    self.assertEqual(validate(row, int(row['oracle_exact']), row['correction_log'])['status'], 'ok')
                    self.assertTrue(math.isfinite(row['measurement']['total_s']))
                    self.assertGreater(row['measurement']['total_s'], 0)
                    self.assertGreaterEqual(row['process_wall_s'], row['measurement']['total_s'])

    def test_stop_policy_and_unattempted_measurements(self):
        for _, _, rows, _ in self.batches():
            stopped = set()
            for row in rows:
                key = row['family'], row['engine']
                if key in stopped:
                    self.assertEqual(row['status'], 'not_attempted')
                    self.assertIsNone(row['measurement'])
                    self.assertNotIn('process_wall_s', row)
                    self.assertIn('reason', row)
                elif row['status'] != 'ok':
                    self.assertNotEqual(row['status'], 'not_attempted')
                    stopped.add(key)


if __name__ == '__main__':
    unittest.main()
