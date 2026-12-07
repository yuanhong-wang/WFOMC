"""Independent, engine-free acceptance checks for the paper experiment sources.

This inventory is deliberately checked in: these tests must work without the
original paper workspace, Java, Ganak, or access to historical result folders.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

import pytest


_ROOT = Path(__file__).resolve().parents[2]
_PAPER = _ROOT / "benchmarks" / "paper"
_PILOT = "lve-ljt-pilot-20261027"

# Enumerate the 92 imported Python/Java sources so a partial release cannot
# pass via a directory glob. The original server launcher is archived separately.
_SOURCE_GROUPS = {
    "": """
        analyze_odsq_results.py run_odsq_batch.py run_odsq_diagnostics.py
        run_odsq_recovery.py test_odsq_diagnostics.py
    """,
    "full-grid": """
        analyze.py census.py run_full_grid.py status.py
        test_full_grid.py test_fullgrid_analysis.py test_status.py
    """,
    _PILOT: """
        CountAdapter.java analyze_pilot.py bp_worker.py run_pilot.py test_pilot.py
    """,
    f"{_PILOT}/additional-smoke": "test_colour2_smoke.py",
    f"{_PILOT}/categorical-width-audit-20261028": """
        CategoricalPartitionAdapter.java CategoricalWidthTrace.java
    """,
    f"{_PILOT}/direct-partition-check-20261028": """
        JdiNoProbeWidthTrace.java NoProbePartitionAdapter.java
    """,
    f"{_PILOT}/fs-signed-skolem-20261027": """
        FsDiagnosticAdapter.java GroundVerificationAdapter.java
        analyze_fs.py analyze_fs_diagnostics.py pair_marginalized_semantics.py
        run_alpha1_control.py run_encoding_controls.py run_fs_diagnostics.py
        run_fs_signed.py run_pair_marginalized.py run_pair_scaling.py
        test_fs_diagnostics.py test_fs_signed.py test_pair_marginalized.py
        verify_ground_ve.py verify_ljt_alpha.py verify_signed_semantics.py
        verify_signed_toy.py
    """,
    f"{_PILOT}/imdb-pilot": """
        bp_imdb_worker.py run_imdb_pilot.py test_imdb_pilot.py
    """,
    f"{_PILOT}/lifted-width-audit-20261028": "JdiWidthTrace.java",
    f"{_PILOT}/other-models-20261027/academic-advising": """
        run_academic_pilot.py run_collapsed_pilot.py test_academic_pilot.py
    """,
    f"{_PILOT}/other-models-20261027/id2-gene-regulation": """
        analyze_id2.py run_heap_sensitivity.py run_id2.py test_id2.py
    """,
    f"{_PILOT}/other-models-20261027/webkb-link-classification": """
        bp_worker.py run_webkb.py test_webkb.py
    """,
    f"{_PILOT}/relational-direct-20261027": """
        analyze_direct.py direct_models.py direct_reference.py folded_models.py
        run_direct_relational.py run_folded_lve.py test_direct_models.py
        test_direct_reference.py test_direct_relational.py test_folded_lve.py
        test_folded_models.py
    """,
    f"{_PILOT}/relational-direct-20261027/operator-audits/quiet-after-only":
        "QuietCounterAdapter.java",
    f"{_PILOT}/remaining-models-20261027/asymmetric-and-feasibility": """
        bp_asymmetric_worker.py input_spec.py run_asymmetric.py test_asymmetric.py
    """,
    f"{_PILOT}/remaining-models-20261027/cardinality-counted": """
        run_counted.py test_counted.py
    """,
    f"{_PILOT}/remaining-models-20261027/cardinality-grounded": """
        run_cardinality.py test_cardinality.py
    """,
    f"{_PILOT}/remaining-models-20261027/cardinality-grounded/heap-3g-control":
        "run_controls.py test_controls.py",
    f"{_PILOT}/remaining-models-20261027/existential-models": """
        InspectNativeTables.java analyze_existential.py run_existential.py
        test_existential.py
    """,
    f"{_PILOT}/remaining-models-20261027/existential-models/heap-3g-control":
        "run_control.py test_control.py",
    f"{_PILOT}/remaining-models-20261027/proper-colouring": """
        run_proper_colouring.py test_proper_colouring.py
    """,
    f"{_PILOT}/scaling-20261027/bp-scout": """
        run_bp_repetitions.py run_bp_scout.py test_bp_scout.py
    """,
    f"{_PILOT}/scaling-20261027/encoding-scout": """
        InspectRange.java reproduce.py run_enum_scout.py
    """,
    f"{_PILOT}/scaling-20261027/imdb-scaled": """
        run_imdb_scaled.py test_imdb_scaled.py
    """,
}
_CANONICAL_SOURCES = frozenset(
    str(PurePosixPath(prefix) / name)
    for prefix, names in _SOURCE_GROUPS.items()
    for name in names.split()
)
_REQUIRED_CONFIGS = frozenset((
    "selection.json", "full-grid/catalog.json",
    f"{_PILOT}/relational-direct-20261027/grid.json",
))
_PAPER_DATA_FILES = frozenset((
    "benchmark_problem_instances.tex",
    "decomposition-ablation/results.csv",
    "new-paper-cases/results.csv",
    "paper-core/results.csv",
    "paper-core-additional-2x/results.csv",
    "paper-new-mln-additional-1x/results.csv",
    "typed-sparse-interaction/results.csv",
))
_PAPER_DATA_SUPPORT = frozenset((".gitattributes", "README.md", "SHA256SUMS"))
_FROZEN_HASHES = {
    "selection.json":
        "ece2f4759b667ab05143df869711a368620d8a5c5eb61fa8898d192a4487df9a",
    "run_odsq_diagnostics.py":
        "6c909a633128e078150fb444118acd373a81ccb6bd0df872805fd61688c9a290",
}
_HISTORICAL_UNCHANGED = frozenset(("run_odsq_diagnostics.py",))
_ARCHIVE_MARKERS = (
    "source-snapshot", "results", "analysis-", "profile-", "logs",
)
_MACHINE_PATH = re.compile(r"/(?:Users/|home/|Library/Java/|tmp/)")
_HISTORICAL_LOCK_AUDIT = (
    f"{_PILOT}/remaining-models-20261027/existential-models/heap-3g-control/test_control.py"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def manifest() -> dict:
    manifest = json.loads((_PAPER / "migration-manifest.json").read_text())
    assert isinstance(manifest["schema_version"], int)
    assert manifest["schema_version"] >= 1
    assert isinstance(manifest["source_label"], str) and manifest["source_label"]
    assert isinstance(manifest["entries"], list) and manifest["entries"]
    return manifest


@pytest.fixture(scope="module")
def entries(manifest) -> list[dict]:
    return manifest["entries"]


def test_manifest_entries_are_portable_unique_and_hash_checked(entries) -> None:
    sources = []
    targets = []
    for entry in entries:
        for field in ("source", "target"):
            value = entry[field]
            assert isinstance(value, str) and value
            relative = PurePosixPath(value)
            assert not relative.is_absolute(), value
            assert ".." not in relative.parts and "\\" not in value, value
            assert str(relative) == value, value
        assert isinstance(entry["role"], str) and entry["role"]
        assert isinstance(entry["modified"], bool)
        for field in ("source_sha256", "integrated_sha256"):
            assert re.fullmatch(r"[0-9a-f]{64}", entry[field]), entry
        assert entry["modified"] == (
            entry["source_sha256"] != entry["integrated_sha256"]
        ), entry
        target = _PAPER / entry["target"]
        assert target.is_file() and not target.is_symlink(), entry["target"]
        assert _sha256(target) == entry["integrated_sha256"], entry["target"]
        sources.append(entry["source"])
        targets.append(entry["target"])
    assert len(sources) == len(set(sources)), "duplicate original source"
    assert len(targets) == len(set(targets)), "duplicate integrated target"


def test_all_canonical_sources_and_required_inputs_are_imported(entries) -> None:
    assert len(_CANONICAL_SOURCES) == 92
    actual = {entry["source"] for entry in entries}
    missing = (_CANONICAL_SOURCES | _REQUIRED_CONFIGS) - actual
    assert not missing, "missing original source paths:\n" + "\n".join(sorted(missing))
    assert "run_odsq_recovery.initial-executed.py" not in actual


def test_frozen_helper_and_selection_remain_unchanged(entries) -> None:
    by_source = {entry["source"]: entry for entry in entries}
    for source, digest in _FROZEN_HASHES.items():
        entry = by_source[source]
        assert not entry["modified"], source
        assert entry["source_sha256"] == entry["integrated_sha256"] == digest, source


def test_full_grid_release_keeps_historical_provenance_without_server_metadata(manifest, entries) -> None:
    launcher = "full-grid/launch.py"
    assert manifest["archived_sources"] == [{
        "source": launcher,
        "source_sha256": "1ba84f4001600d087eb3c834708fa3abddff16e83f0ee7ae4008eb23d6ecbc11",
        "role": "historical-launch",
    }]
    assert all(launcher not in (entry["source"], entry["target"]) for entry in entries)
    assert not (_PAPER / launcher).exists()
    assert not (_PAPER / launcher).is_symlink()

    entry = next(entry for entry in entries if entry["source"] == "full-grid/catalog.json")
    assert entry["source_sha256"] == "4decdb50174b5ed63a52f74d2882159577e01ba95f25f1daa1405e70a8037639"
    assert entry["modified"]
    catalog_text = (_PAPER / entry["target"]).read_text(encoding="utf-8")
    assert not _MACHINE_PATH.search(catalog_text)
    assert {
        "verified_server_checkout", "verified_server_commit", "verified_server_dirty_sha256",
        "verified_against", "server_grid_exact_match",
    }.isdisjoint(json.loads(catalog_text))


def test_only_explicit_small_fixtures_can_come_from_result_directories(entries) -> None:
    fixture_sources = {
        entry["source"] for entry in entries if entry["role"] == "fixture"
    }
    assert (
        f"{_PILOT}/scaling-20261027/encoding-scout/results/CountAdapter.java"
        in fixture_sources
    )
    assert any(
        source.endswith("/source-snapshot/InspectRange.java")
        and "/fs-signed-skolem-20261027/" in source
        for source in fixture_sources
    ), "missing frozen FS InspectRange.java fixture"
    for entry in entries:
        source = PurePosixPath(entry["source"])
        target = PurePosixPath(entry["target"])
        for relative in (source, target):
            assert relative.suffix not in {
                ".class", ".jar", ".jsonl", ".csv", ".log", ".out", ".err",
            }, relative
        if source.suffix == ".json":
            assert entry["source"] in _REQUIRED_CONFIGS, entry
        from_archive = any(
            any(part.startswith(marker) for marker in _ARCHIVE_MARKERS)
            for relative in (source, target)
            for part in relative.parts[:-1]
        )
        if from_archive:
            assert entry["role"] == "fixture", entry
            assert source.suffix in {".java", ".blog", ".tex"}, entry
            assert not entry["modified"], entry
            if source.suffix == ".java":
                assert (
                    entry["source"] == (
                        f"{_PILOT}/scaling-20261027/encoding-scout/results/CountAdapter.java"
                    )
                    or (
                        source.name == "InspectRange.java"
                        and "source-snapshot" in source.parts
                        and "fs-signed-skolem-20261027" in source.parts
                    )
                ), entry


def test_import_does_not_vendor_unlisted_raw_evidence(entries) -> None:
    listed = {entry["target"] for entry in entries} | {
        f"data/{name}" for name in _PAPER_DATA_FILES | _PAPER_DATA_SUPPORT
    }
    unlisted_data = []
    for path in _PAPER.rglob("*"):
        if not path.is_file() or "__pycache__" in path.parts:
            continue
        relative = path.relative_to(_PAPER).as_posix()
        if relative in listed or relative in {".gitattributes", "migration-manifest.json"}:
            continue
        if relative.startswith("data/"):
            unlisted_data.append(relative)
            continue
        if any(
            any(part.startswith(marker) for marker in _ARCHIVE_MARKERS)
            for part in path.relative_to(_PAPER).parts[:-1]
        ):
            unlisted_data.append(relative)
            continue
        # New implementation support and documentation are not migrated inputs.
        if path.suffix in {".py", ".md", ".rst"}:
            continue
        unlisted_data.append(relative)
    assert not unlisted_data, "unlisted imported data:\n" + "\n".join(sorted(unlisted_data))


def test_public_paper_data_has_its_own_checksum_inventory() -> None:
    data = _PAPER / "data"
    checksum_file = data / "SHA256SUMS"
    names = []
    for line in checksum_file.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        assert name in _PAPER_DATA_FILES
        path = data / name
        assert path.is_file() and not path.is_symlink()
        assert _sha256(path) == digest, name
        names.append(name)
    assert sorted(names) == sorted(_PAPER_DATA_FILES)


def test_maintained_code_has_no_machine_local_defaults(entries) -> None:
    exceptions = {
        entry["target"]
        for entry in entries
        if entry["source"] in _HISTORICAL_UNCHANGED or entry["role"] == "fixture"
    }
    violations = []
    for path in sorted(_PAPER.rglob("*.py")):
        relative = path.relative_to(_PAPER).as_posix()
        if relative in exceptions:
            continue
        tree = ast.parse(path.read_text(), filename=relative)
        historical_expectations = set()
        if relative == _HISTORICAL_LOCK_AUDIT:
            # This skipped archive audit checks a recorded lock filename; it
            # does not configure a live lock. Preserve the exact assertion,
            # exempting only its expected value, not the file or method body.
            audit = next(
                node for node in tree.body
                if isinstance(node, ast.ClassDef) and node.name == "HeapControlTests"
            )
            assert any(
                isinstance(node, ast.Call)
                and ast.unparse(node.func) == "unittest.skip"
                for node in audit.decorator_list
            ), "historical lock audit must remain explicitly skipped"
            method = next(
                node for node in audit.body
                if isinstance(node, ast.FunctionDef)
                and node.name == "test_shared_lock_intervals_and_wait_exclusion"
            )
            actual = ast.parse('self.manifest["lock_path"]', mode="eval").body
            assertions = [
                node for node in ast.walk(method)
                if isinstance(node, ast.Call)
                and ast.unparse(node.func) == "self.assertEqual"
                and len(node.args) == 2
                and ast.dump(node.args[0]) == ast.dump(actual)
            ]
            assert len(assertions) == 1
            expected = assertions[0].args[1]
            assert isinstance(expected, ast.Constant)
            assert expected.value == "/tmp/wfomc-native-3g-20261027.lock"
            historical_expectations.add(id(expected))
        docstrings = {
            id(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        }
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in docstrings
                and id(node) not in historical_expectations
                and _MACHINE_PATH.search(node.value)
            ):
                violations.append(f"{relative}:{node.lineno}: {node.value!r}")
    assert not violations, "machine-local code paths:\n" + "\n".join(violations)


def test_imported_python_does_not_invoke_shell_engines(entries) -> None:
    violations = []
    for entry in entries:
        if PurePosixPath(entry["target"]).suffix != ".py":
            continue
        path = _PAPER / entry["target"]
        for node in ast.walk(ast.parse(path.read_text(), filename=entry["target"])):
            if not isinstance(node, ast.Call):
                continue
            uses_shell = any(
                keyword.arg == "shell"
                and not (
                    isinstance(keyword.value, ast.Constant)
                    and keyword.value.value is False
                )
                for keyword in node.keywords
            )
            name = ast.unparse(node.func)
            if uses_shell or name in {
                "os.system", "os.popen", "subprocess.getoutput", "subprocess.getstatusoutput",
            }:
                violations.append(f"{entry['target']}:{node.lineno}: {name}")
    assert not violations, "shell invocation in imported code:\n" + "\n".join(violations)


def test_catalog_preserves_the_exact_existing_paper_grid(entries) -> None:
    entry = next(entry for entry in entries if entry["source"] == "full-grid/catalog.json")
    catalog = json.loads((_PAPER / entry["target"]).read_text())
    paper = ast.parse((_ROOT / "benchmarks" / "run_paper.py").read_text())
    constants = {}
    for node in paper.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    constants[target.id] = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            constants[node.target.id] = node.value

    def literal(expression):
        # Resolve e.g. _FRIENDS_SMOKERS without importing the benchmark module
        # or evaluating its problem builders. Calls remain invalid literals.
        if isinstance(expression, ast.Name):
            return literal(constants[expression.id])
        if isinstance(expression, ast.Tuple):
            return tuple(literal(item) for item in expression.elts)
        return ast.literal_eval(expression)

    expected = {
        (family, domain)
        for family, domains in literal(constants["PAPER_DOMAIN_GRIDS"])
        for domain in domains
    }
    cases = catalog["cases"]
    actual = {(case["family"], case["domain_size"]) for case in cases}
    assert len(expected) == len(cases) == len(actual) == 336
    assert len({family for family, _ in actual}) == 28
    assert actual == expected
    assert len({case["case_key"] for case in cases}) == len(cases)
