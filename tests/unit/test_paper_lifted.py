"""Migrated protocol checks: small semantic fixtures and mocked controllers only.

No Java compiler, inference engine, external result cohort, or benchmark job is
started. Original mixed suites remain next to their sources; only explicitly
selected pure classes are bridged into the normal project test suite.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from benchmarks.paper.paths import paper_root


PILOT = paper_root() / "lve-ljt-pilot-20261027"
REPO = paper_root().parents[1]
INTEGRATION = importlib.import_module("benchmarks.paper.lve-ljt-pilot-20261027.integration")

PURE_CLASSES = [
    ("imdb-pilot/test_imdb_pilot.py", "EncodingTests"),
    ("scaling-20261027/imdb-scaled/test_imdb_scaled.py", "ScaledModelTests"),
    ("scaling-20261027/bp-scout/test_bp_scout.py", "AnswerTests"),
    ("other-models-20261027/academic-advising/test_academic_pilot.py", "OracleTests"),
    ("other-models-20261027/id2-gene-regulation/test_id2.py", "ID2Tests"),
    ("other-models-20261027/webkb-link-classification/test_webkb.py", "EncodingTests"),
    ("remaining-models-20261027/cardinality-grounded/test_cardinality.py", "OracleTests"),
    ("remaining-models-20261027/cardinality-counted/test_counted.py", "RepresentationTests"),
    ("remaining-models-20261027/existential-models/test_existential.py", "ExistentialTests"),
    ("remaining-models-20261027/proper-colouring/test_proper_colouring.py", "OracleTests"),
    ("fs-signed-skolem-20261027/test_fs_signed.py", "SignedEncodingTests"),
    ("fs-signed-skolem-20261027/test_pair_marginalized.py", "PairControlTests"),
    ("relational-direct-20261027/test_direct_models.py", "DirectModelTests"),
    ("relational-direct-20261027/test_direct_reference.py", "ReferenceTests"),
    ("relational-direct-20261027/test_folded_models.py", "FoldedSemanticTests"),
    ("relational-direct-20261027/test_direct_relational.py", "ControllerTests"),
    ("relational-direct-20261027/test_folded_lve.py", "FoldedControllerTests"),
]

HELP_RUNNERS = [
    "run_pilot.py",
    "imdb-pilot/run_imdb_pilot.py",
    "scaling-20261027/imdb-scaled/run_imdb_scaled.py",
    "scaling-20261027/bp-scout/run_bp_scout.py",
    "scaling-20261027/bp-scout/run_bp_repetitions.py",
    "scaling-20261027/encoding-scout/run_enum_scout.py",
    "scaling-20261027/encoding-scout/reproduce.py",
    "other-models-20261027/academic-advising/run_academic_pilot.py",
    "other-models-20261027/academic-advising/run_collapsed_pilot.py",
    "other-models-20261027/id2-gene-regulation/run_id2.py",
    "other-models-20261027/webkb-link-classification/run_webkb.py",
    "remaining-models-20261027/asymmetric-and-feasibility/run_asymmetric.py",
    "remaining-models-20261027/cardinality-grounded/run_cardinality.py",
    "remaining-models-20261027/cardinality-counted/run_counted.py",
    "remaining-models-20261027/existential-models/run_existential.py",
    "remaining-models-20261027/proper-colouring/run_proper_colouring.py",
    "fs-signed-skolem-20261027/run_fs_signed.py",
    "fs-signed-skolem-20261027/run_encoding_controls.py",
    "fs-signed-skolem-20261027/run_alpha1_control.py",
    "fs-signed-skolem-20261027/run_pair_marginalized.py",
    "fs-signed-skolem-20261027/run_pair_scaling.py",
    "fs-signed-skolem-20261027/run_fs_diagnostics.py",
    "fs-signed-skolem-20261027/verify_signed_semantics.py",
    "fs-signed-skolem-20261027/pair_marginalized_semantics.py",
    "relational-direct-20261027/analyze_direct.py",
]


def child_environment(leaf):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(map(str, [REPO / "src", REPO, paper_root(), leaf]))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("WFOMC_PAPER_RUN_ENGINE_TESTS", None)
    return env


@pytest.mark.parametrize("relative,class_name", PURE_CLASSES)
def test_original_pure_semantic_and_controller_classes(relative, class_name):
    path = PILOT / relative
    result = subprocess.run(
        [sys.executable, "-m", "unittest", f"{path.stem}.{class_name}", "-q"],
        cwd=path.parent, env=child_environment(path.parent),
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("relative", HELP_RUNNERS)
def test_runner_help_is_side_effect_free_from_another_cwd(relative, tmp_path):
    path = PILOT / relative
    env = child_environment(path.parent)
    env["WFOMC_PAPER_OUTPUT"] = str(tmp_path / "unused-runs")
    env["WFOMC_PAPER_ARCHIVE"] = str(tmp_path / "absent-archive")
    env["WFOMC_LIFTED_JAR"] = str(tmp_path / "absent.jar")
    result = subprocess.run(
        [sys.executable, str(path), "--help"], cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "usage:" in result.stdout.lower()
    assert list(tmp_path.iterdir()) == []


def test_pilot_known_counts_and_oriented_encoding():
    module = importlib.import_module("benchmarks.paper.lve-ljt-pilot-20261027.run_pilot")
    for family, counts in {"path": (78, 926), "tree": (78, 938), "cycle": (80, 992)}.items():
        for n, expected in zip((2, 3), counts):
            assert module.exact_histogram_count(family, n) == expected
            assert module.exact_label_count(family, n) == expected
        text = module.blog_text(family, 3)
        values = list(map(int, text.split("MultiArrayPotential[[", 1)[1].split("]]", 1)[0].split(",")))
        assert len(values) == 128
        assert values[64:] == [1] * 64
        for i in range(8):
            for j in range(8):
                desired = 2 if tuple(sorted((i + 1, j + 1))) in module.EDGES[family] else 1
                assert values[8 * i + j] * values[8 * j + i] == desired


def test_source_and_fixture_coverage():
    originals = [p for p in PILOT.rglob("*") if p.suffix in {".py", ".java"}
                 and "fixtures" not in p.relative_to(PILOT).parts
                 and p.name != "integration.py"]
    assert len(originals) == 80
    assert len([p for p in originals if p.suffix == ".java"]) == 11
    assert len([p for p in PILOT.rglob("*.blog")]) == 23
    assert (PILOT / "relational-direct-20261027/grid.json").is_file()
    assert not any(p.suffix in {".class", ".jsonl", ".log"} for p in PILOT.rglob("*"))


@pytest.mark.parametrize("relative,digest", [
    ("fixtures/encoding-scout/CountAdapter.java", "017c271fecf6cee8f8861bcee95c6f1617d00703117d29f7427d9bd1a9714d8a"),
    ("fixtures/joint-range/InspectRange.java", "e8b1266ffe5a9d2c6b3d35f7cdd00a6839786f24be607b0308b3151b8ad68acf"),
])
def test_frozen_runtime_fixture_bytes(relative, digest):
    assert hashlib.sha256((PILOT / relative).read_bytes()).hexdigest() == digest


def test_output_and_archive_paths_are_separate_and_side_effect_free(monkeypatch, tmp_path):
    runs, archive = tmp_path / "runs", tmp_path / "archive"
    monkeypatch.setenv("WFOMC_PAPER_OUTPUT", str(runs))
    monkeypatch.setenv("WFOMC_PAPER_ARCHIVE", str(archive))
    source = PILOT / "remaining-models-20261027/cardinality-counted/run_counted.py"
    assert INTEGRATION.output_for(source, "new-run") == runs / PILOT.name / source.parent.relative_to(PILOT) / "new-run"
    assert INTEGRATION.archive_for(source, "../cardinality-grounded/results-scout") == archive / PILOT.name / "remaining-models-20261027/cardinality-grounded/results-scout"
    with pytest.raises(ValueError):
        INTEGRATION.output_for(source, "../escape")
    with pytest.raises(ValueError):
        INTEGRATION.output_for(source, REPO / "src/unsafe-output")
    with pytest.raises(ValueError):
        INTEGRATION.output_for(source, archive / "unsafe-output")
    assert list(tmp_path.iterdir()) == []


def test_native_contract_suite_is_opt_in():
    source = (PILOT / "fs-signed-skolem-20261027/test_fs_diagnostics.py").read_text()
    assert "WFOMC_PAPER_RUN_ENGINE_TESTS" in source
    assert "@unittest.skipUnless" in source


def test_historical_control_does_not_execute(tmp_path):
    source = PILOT / "fs-signed-skolem-20261027/verify_ground_ve.py"
    result = subprocess.run([sys.executable, str(source)], cwd=tmp_path,
                            env=child_environment(source.parent), capture_output=True, text=True, timeout=10)
    assert result.returncode != 0
    assert "no engines have been started" in result.stderr
    assert list(tmp_path.iterdir()) == []


def _synthetic_direct_and_folded(tmp_path):
    """Terminal failure cohorts exercise real audits without any inference."""
    analyzer = importlib.import_module("benchmarks.paper.lve-ljt-pilot-20261027.relational-direct-20261027.analyze_direct")
    direct, folded = tmp_path / "direct", tmp_path / "folded"
    direct.mkdir()
    folded.mkdir()
    jar = tmp_path / "synthetic.jar"
    jar.write_bytes(b"synthetic non-executable hash fixture")
    grid, repetitions = {"synthetic-family": {"preflight": [1], "domains": [2]}}, 2

    def records(slots):
        output, stopped = [], set()
        for slot in slots:
            key = slot["family"], slot["engine"]
            if slot["phase"] == "formal" and key in stopped:
                output.append({**slot, "status": "not_attempted", "reason": "first synthetic failure", "measurement": None})
            else:
                output.append({**slot, "status": "timeout", "measurement": None})
                if slot["phase"] == "formal":
                    stopped.add(key)
        return output

    def write(directory, manifest, raw, summary):
        for name, data in [("manifest.json", manifest), ("summary.json", summary),
                           ("complete.json", {"complete": True, "slots": len(raw)})]:
            (directory / name).write_text(json.dumps(data))
        (directory / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in raw))

    common = {"grid": grid, "repetitions": repetitions, "jar": str(jar),
              "jar_sha256": analyzer.sha(jar), "source_snapshot": [], "oracles": {},
              "memory_gib": 4, "log_tolerance": 1e-8}
    direct_rows = records(analyzer.base.planned_slots(grid, repetitions))
    write(direct, {**common, "expected_slots": len(direct_rows)}, direct_rows,
          analyzer.base.make_summary(direct_rows, repetitions))
    folded_rows = records(analyzer.folded.planned_slots(grid, repetitions))
    folded_manifest = {**common, "expected_slots": len(folded_rows), "engines": ["lve"],
                       "bp_rerun": False, "bp_results": str(direct),
                       "bp_results_file_sha256": {name: analyzer.sha(direct / name) for name in
                           ("manifest.json", "results.jsonl", "summary.json", "complete.json")}}
    write(folded, folded_manifest, folded_rows,
          analyzer.folded.summary(folded_rows, repetitions, analyzer.read_json(direct / "summary.json")))
    return analyzer, direct, folded, jar


def test_fresh_analyzer_audits_small_dynamic_grid_without_archive(tmp_path, monkeypatch):
    analyzer, direct, folded, _ = _synthetic_direct_and_folded(tmp_path)
    monkeypatch.setenv("WFOMC_PAPER_ARCHIVE", str(tmp_path / "absent-archive"))
    output = tmp_path / "reports"
    before = {str(p): p.read_bytes() for root in (direct, folded) for p in root.rglob("*") if p.is_file()}
    result = analyzer.analyze_fresh(direct, folded, output)
    assert len(result["comparison"]) == 1
    assert result["batches"]["separate_prior"]["repetitions"] == 2
    assert result["operator_audit"] is None
    assert "test_snapshot_qa" not in result
    assert result["comparison"][0]["lve_over_bp_charged_total_ratio"] is None
    assert {p.name for p in output.iterdir()} == {"analysis.json", "comparison.csv", "timing-table.md"}
    assert "2-process" in (output / "timing-table.md").read_text()
    assert before == {str(p): p.read_bytes() for root in (direct, folded) for p in root.rglob("*") if p.is_file()}
    with pytest.raises(FileExistsError):
        analyzer.analyze_fresh(direct, folded, output)


def test_fresh_analyzer_preserves_strict_artifact_audit(tmp_path):
    analyzer, direct, folded, jar = _synthetic_direct_and_folded(tmp_path)
    jar.write_bytes(b"changed fixture")
    with pytest.raises(AssertionError):
        analyzer.analyze_fresh(direct, folded, tmp_path / "reports")
    assert not (tmp_path / "reports").exists()


def test_fresh_analyzer_rejects_input_tree_outputs_and_timing_operator_audit(tmp_path):
    analyzer, direct, folded, _ = _synthetic_direct_and_folded(tmp_path)
    with pytest.raises(ValueError):
        analyzer.analyze_fresh(direct, folded, direct / "derived")
    operator = tmp_path / "operator.json"
    operator.write_text(json.dumps({"timing_eligible": True}))
    with pytest.raises(AssertionError):
        analyzer.analyze_fresh(direct, folded, tmp_path / "reports", operator)
    assert not (tmp_path / "reports").exists()


def test_cohort_ranges_use_configured_repetitions():
    analyzer = importlib.import_module("benchmarks.paper.lve-ljt-pilot-20261027.relational-direct-20261027.analyze_direct")
    raw = [{"phase": "formal", "family": "tiny", "n": 2, "engine": "lve", "status": "ok", "time": value}
           for value in (1., 2.)]
    assert analyzer.cohort_range(raw, "tiny", 2, "lve", "time", 2) == [1., 2.]
    assert analyzer.cohort_range(raw, "tiny", 2, "lve", "time", 3) is None


def test_oracle_audit_output_is_guarded_before_computation(monkeypatch):
    module = importlib.import_module("benchmarks.paper.lve-ljt-pilot-20261027.fs-signed-skolem-20261027.run_pair_scaling")
    monkeypatch.setattr(module, "ExactFSOracle", lambda *args: pytest.fail("Oracle must not execute for a protected output"))
    with pytest.raises(ValueError):
        module.oracle_audit(REPO / "src/forbidden-audit.json")
