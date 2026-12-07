"""Dependency-free checks; run: python -m unittest discover -s this-directory."""

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import sys
import time
import unittest

SOURCE = Path(__file__).with_name("run_odsq_diagnostics.py")
SPEC = importlib.util.spec_from_file_location("odsq_diagnostics", SOURCE)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class WidthTests(unittest.TestCase):
    def test_independent_macro_expansion(self):
        tree = SimpleNamespace(root=0, nodes=[SimpleNamespace(kind="independent", members=(0, 1, 2, 3))])
        matrix = tuple(tuple(1 for _ in range(4)) for _ in range(4))
        widths = MODULE.ordinary_widths(matrix, MODULE.expanded_binary_tree(tree))
        self.assertEqual(widths, {"p": 4, "d": 1, "q": 2, "nodes": 7})

    def test_path_profiles(self):
        matrix = tuple(tuple(2 if abs(i - j) == 1 else 1 for j in range(4)) for i in range(4))
        tree = SimpleNamespace(root=0, nodes=[SimpleNamespace(kind="independent", members=(0, 1, 2, 3))])
        widths = MODULE.ordinary_widths(matrix, MODULE.expanded_binary_tree(tree))
        self.assertEqual((widths["d"], widths["q"]), (2, 4))

    def test_leaf_and_empty(self):
        self.assertEqual(MODULE.ordinary_widths(((9,),), MODULE.BinaryNode((0,)))["q"], 0)
        self.assertEqual(MODULE.ordinary_widths((), None)["p"], 0)

    def test_join_preserved(self):
        nodes = [SimpleNamespace(kind="leaf", members=(0,)),
                 SimpleNamespace(kind="symmetric", members=(1, 2, 3)),
                 SimpleNamespace(kind="join", members=(0, 1, 2, 3), left=0, right=1)]
        root = MODULE.expanded_binary_tree(SimpleNamespace(root=2, nodes=nodes))
        self.assertEqual(root.left.members, (0,))
        self.assertEqual(root.right.members, (1, 2, 3))


class AccountingTests(unittest.TestCase):
    def test_nested_exclusive_stages(self):
        ledger = MODULE.TimingLedger()
        started = time.perf_counter()
        with ledger.stage("cell_compile"):
            with ledger.stage("tree_search"):
                sum(range(1000))
        report = ledger.report(time.perf_counter() - started)
        self.assertGreaterEqual(report["residual_s"], 0)
        self.assertEqual(report["stage_calls"]["tree_search"], 1)
        self.assertAlmostEqual(report["wall_total_s"], report["accounted_plus_residual_s"])

    def test_negative_residual_rejected(self):
        ledger = MODULE.TimingLedger()
        ledger.seconds["dp"] = 1
        with self.assertRaises(AssertionError):
            ledger.report(0.5)

    def test_equality_checked_cache(self):
        cache = MODULE.EqualityCache()
        calls = []

        def builder(weights, matrix, arithmetic, **kwargs):
            calls.append(1)
            return object()

        weights, matrix, arithmetic = (1, 2), ((1, 3), (3, 1)), object()
        first = cache.get_or_build(weights, matrix, arithmetic, {"planner_strategy": "auto"}, builder)
        second = cache.get_or_build(weights, matrix, arithmetic, {"planner_strategy": "auto"}, builder)
        self.assertIs(first, second)
        cache.get_or_build((2, 2), matrix, arithmetic, {"planner_strategy": "auto"}, builder)
        self.assertEqual((cache.calls, cache.hits, cache.misses), (3, 1, 2))

    def test_template_cache_reuses_graph_when_current_targets_change(self):
        @dataclass(frozen=True)
        class Options:
            planner_strategy: str = "auto"

        cache = MODULE.TemplateCache()
        arithmetic = object()
        # Different logical source targets are compiled independently; they are
        # not arguments to the scalar graph builder and must not enter its key.
        sources = [SimpleNamespace(cardinality_target=n, sentence="P(x)",
                                   weights={"P": (1, 1)}) for n in (6, 8)]
        keys = [MODULE.template_structure_key(source.sentence, source.weights,
                arithmetic, frozenset(), None, Options()) for source in sources]
        calls = []

        def build():
            calls.append(1)
            return object()

        first = cache.get_or_build(keys[0], build)
        second = cache.get_or_build(keys[1], build)
        self.assertIs(first, second)
        self.assertEqual([source.cardinality_target for source in sources], [6, 8])
        self.assertEqual((cache.calls, cache.hits, cache.misses), (2, 1, 1))
        changed_weights = MODULE.template_structure_key("P(x)", {"P": (2, 1)},
            arithmetic, frozenset(), None, Options())
        self.assertIsNot(cache.get_or_build(changed_weights, build), first)
        changed_options = MODULE.template_structure_key("P(x)", {"P": (1, 1)},
            arithmetic, frozenset(), None, Options("tail-caterpillar"))
        self.assertIsNot(cache.get_or_build(changed_options, build), first)


if __name__ == "__main__":
    unittest.main()
