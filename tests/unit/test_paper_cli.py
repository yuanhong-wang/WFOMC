"""Test the paper benchmark command without running engines."""

from pathlib import Path
import sys

import pytest

from benchmarks.paper import paths


@pytest.fixture(autouse=True)
def clean_configuration(monkeypatch):
    for key in ("WFOMC_REPO", "WFOMC_PYTHON", "WFOMC_JAVA", "WFOMC_JAVAC",
                "WFOMC_LIFTED_JAR", "WFOMC_PAPER_OUTPUT", "WFOMC_PAPER_ARCHIVE", "JAVA_HOME"):
        monkeypatch.delenv(key, raising=False)


def test_checkout_and_interpreter_are_discovered_without_old_workspace():
    repo = paths.repository_root()
    assert (repo / "pyproject.toml").is_file()
    assert paths.python_executable() == Path(sys.executable)
    assert paths.paper_root() == repo / "benchmarks/paper"
    assert paths.output_root() == repo / "benchmark-results/paper/runs"
    assert paths.artifact_root() == repo / "benchmark-results/paper/archive"


def test_configured_paths_take_precedence_without_creating_directories(tmp_path, monkeypatch):
    values = {"WFOMC_REPO": tmp_path / "checkout", "WFOMC_PYTHON": tmp_path / "python",
              "WFOMC_JAVA": tmp_path / "java", "WFOMC_JAVAC": tmp_path / "javac",
              "WFOMC_LIFTED_JAR": tmp_path / "baseline.jar", "WFOMC_PAPER_OUTPUT": tmp_path / "runs",
              "WFOMC_PAPER_ARCHIVE": tmp_path / "archive"}
    for key, value in values.items():
        monkeypatch.setenv(key, str(value))
    assert paths.repository_root() == values["WFOMC_REPO"]
    assert paths.python_executable() == values["WFOMC_PYTHON"]
    assert paths.java_executable() == values["WFOMC_JAVA"]
    assert paths.javac_executable() == values["WFOMC_JAVAC"]
    assert paths.lifted_jar() == values["WFOMC_LIFTED_JAR"]
    assert paths.output_root() == values["WFOMC_PAPER_OUTPUT"]
    assert paths.artifact_root() == values["WFOMC_PAPER_ARCHIVE"]
    assert list(tmp_path.iterdir()) == []


def test_java_home_fallback_and_explicit_override(tmp_path, monkeypatch):
    monkeypatch.setenv("JAVA_HOME", str(tmp_path / "jdk"))
    assert paths.java_executable() == tmp_path / "jdk/bin/java"
    assert paths.javac_executable() == tmp_path / "jdk/bin/javac"
    monkeypatch.setenv("WFOMC_JAVA", str(tmp_path / "other/java"))
    assert paths.java_executable() == tmp_path / "other/java"


def test_optional_archive_paths_do_not_require_old_data(tmp_path, monkeypatch):
    monkeypatch.setenv("WFOMC_PAPER_ARCHIVE", str(tmp_path / "absent"))
    assert paths.artifact_path("group/results.jsonl", required=False) == tmp_path / "absent/group/results.jsonl"
    with pytest.raises(FileNotFoundError, match="WFOMC_PAPER_ARCHIVE"):
        paths.artifact_root(required=True)
    with pytest.raises(ValueError):
        paths.artifact_path("../escape", required=False)
    with pytest.raises(ValueError):
        paths.artifact_path(tmp_path, required=False)


def test_relative_environment_paths_are_fixed_before_switching_child_cwd(tmp_path, monkeypatch):
    from benchmarks.paper import cli
    from benchmarks.paper.registry import experiment
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("WFOMC_PAPER_OUTPUT", "relative-runs")
    monkeypatch.setenv("WFOMC_PAPER_ARCHIVE", "relative-archive")
    monkeypatch.setenv("WFOMC_LIFTED_JAR", "relative.jar")
    config = cli.RuntimeConfig.defaults()
    assert config.output == tmp_path / "relative-runs"
    assert config.archive == tmp_path / "relative-archive"
    assert config.jar == tmp_path / "relative.jar"
    invocation = cli.make_invocation(experiment("relational-direct"), ["--help"], config)
    assert invocation.command[invocation.command.index("--output") + 1] == str(tmp_path / "relative-runs/relational-direct")


def test_output_guard_protects_sources_and_external_evidence(tmp_path):
    repo, archive = tmp_path / "repo", tmp_path / "archive"
    paths.validate_output(repo / "benchmark-results/paper/new", repo, archive)
    paths.validate_output(tmp_path / "external-run", repo, archive)
    for path in (repo, repo / "benchmarks/paper/new", repo / "src/wfomc/new", archive / "new"):
        with pytest.raises(ValueError):
            paths.validate_output(path, repo, archive)


def test_missing_or_unpinned_baseline_is_rejected_without_execution(tmp_path):
    with pytest.raises(FileNotFoundError, match="WFOMC_LIFTED_JAR"):
        paths.validate_lifted_jar(tmp_path / "missing.jar")
    jar = tmp_path / "wrong.jar"
    jar.write_bytes(b"not the pinned baseline")
    with pytest.raises(ValueError, match="checksum mismatch"):
        paths.validate_lifted_jar(jar)


def test_registry_has_distinct_protocols_and_no_fixed_server_launcher():
    from benchmarks.paper.registry import EXPERIMENTS
    names = {entry.name for entry in EXPERIMENTS}
    assert {"full-grid", "width-census", "relational-direct", "relational-folded",
            "sparse-pilot", "fs-signed", "fs-pair", "cardinality-counted",
            "cardinality-grounded"} <= names
    assert len(names) == len(EXPERIMENTS)
    assert all(not entry.script.endswith("launch.py") for entry in EXPERIMENTS)


def test_dispatch_uses_argv_and_explicit_path_precedence(tmp_path, monkeypatch):
    from benchmarks.paper import cli
    from benchmarks.paper.registry import Experiment
    source = tmp_path / "sources"
    source.mkdir()
    (source / "case.py").write_text(
        'import argparse\np=argparse.ArgumentParser()\n'
        'p.add_argument("--repo")\np.add_argument("--output")\n'
        'p.add_argument("--jar")\np.add_argument("--bp-python")\n')
    monkeypatch.setattr(cli, "paper_root", lambda: source)
    config = cli.RuntimeConfig.defaults()
    entry = Experiment("fake", "case.py", "test", "mock-only case")
    explicit = tmp_path / "custom.jar"
    invocation = cli.make_invocation(entry, ["--jar", str(explicit), "--domains", "4", "8"], config)
    assert invocation.command[:2] == [str(config.python), str(source / "case.py")]
    assert invocation.command.count("--jar") == 1
    assert invocation.command[invocation.command.index("--jar") + 1] == str(explicit)
    assert invocation.command[-3:] == ["--domains", "4", "8"]
    assert invocation.environment["WFOMC_LIFTED_JAR"] == str(explicit)
    assert invocation.cwd == config.repo
    assert not (tmp_path / "outputs").exists()


def test_list_and_dry_run_do_not_spawn_or_create_outputs(tmp_path, monkeypatch, capsys):
    from benchmarks.paper import cli
    monkeypatch.setenv("WFOMC_PAPER_OUTPUT", str(tmp_path / "outputs"))
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: pytest.fail("Unexpected subprocess"))
    assert cli.main(["list", "--json"]) == 0
    assert "relational-direct" in capsys.readouterr().out
    assert cli.main(["run", "--dry-run", "relational-direct", "--", "--help"]) == 0
    assert "run_direct_relational.py" in capsys.readouterr().out
    assert not (tmp_path / "outputs").exists()


def test_child_environment_does_not_inherit_arbitrary_pythonpath(monkeypatch):
    from benchmarks.paper import cli
    from benchmarks.paper.registry import experiment
    monkeypatch.setenv("PYTHONPATH", "/unrelated/possibly-shadowing-modules")
    invocation = cli.make_invocation(experiment("relational-direct"), ["--help"], cli.RuntimeConfig.defaults())
    assert "/unrelated" not in invocation.environment["PYTHONPATH"]


def test_explicit_output_cannot_target_sources():
    from benchmarks.paper import cli
    from benchmarks.paper.registry import experiment
    config = cli.RuntimeConfig.defaults()
    with pytest.raises(ValueError, match="sources"):
        cli.make_invocation(experiment("relational-direct"), ["--output", str(paths.paper_root() / "new")], config)


def test_output_guard_also_protects_integrated_sources_with_another_solver_repo(tmp_path):
    with pytest.raises(ValueError, match="sources"):
        paths.validate_output(paths.paper_root() / "new", tmp_path / "other-checkout", tmp_path / "archive")


def test_folded_run_defaults_to_the_matching_new_bp_batch(tmp_path):
    from dataclasses import replace
    from benchmarks.paper import cli
    from benchmarks.paper.registry import experiment
    config = replace(cli.RuntimeConfig.defaults(), output=tmp_path / "runs")
    invocation = cli.make_invocation(experiment("relational-folded"), ["--help"], config)
    assert invocation.command[invocation.command.index("--bp-results") + 1] == str(tmp_path / "runs/relational-direct")


def test_explicit_domain_or_family_selectors_are_not_overridden_by_default_grid():
    from benchmarks.paper import cli
    from benchmarks.paper.registry import experiment
    for flags in (["--domains", "4", "8"], ["--families", "imdb-worked-under-fo2"]):
        invocation = cli.make_invocation(experiment("relational-direct"), flags, cli.RuntimeConfig.defaults())
        assert "--case-grid" not in invocation.command


@pytest.mark.parametrize("flags", [
    ["--output", "safe", "--output", "unsafe"],
    ["--output=safe", "--output=unsafe"],
    ["--output", "safe", "--out", "unsafe"],
    ["--jar", "first.jar", "--jar", "second.jar"],
])
def test_duplicate_managed_options_cannot_bypass_validation(flags):
    from benchmarks.paper import cli
    from benchmarks.paper.registry import experiment
    with pytest.raises(ValueError, match="Repeated managed option"):
        cli.make_invocation(experiment("relational-direct"), flags, cli.RuntimeConfig.defaults())


def test_abbreviated_output_is_validated_as_the_native_parser_would_interpret_it():
    from benchmarks.paper import cli
    from benchmarks.paper.registry import experiment
    with pytest.raises(ValueError, match="sources"):
        cli.make_invocation(experiment("relational-direct"),
                            ["--out", str(paths.paper_root() / "unsafe")], cli.RuntimeConfig.defaults())


def test_help_is_not_mistaken_for_helper_file():
    from benchmarks.paper import cli
    assert cli._normalize_arguments(["--help"], {"--helper-file"}) == ["--help"]


def test_generated_oracle_audit_cannot_overwrite_sources():
    from benchmarks.paper import cli
    from benchmarks.paper.registry import experiment
    with pytest.raises(ValueError, match="sources"):
        cli.make_invocation(experiment("fs-scaling"),
                            ["--validate-oracle-only", "--oracle-audit", str(paths.paper_root() / "audit.json")],
                            cli.RuntimeConfig.defaults())


def test_every_registered_help_from_an_unrelated_directory_is_engine_free(tmp_path, monkeypatch):
    import json
    import os
    import subprocess
    from benchmarks.paper.registry import EXPERIMENTS
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(map(str, (paths.repository_root(), paths.repository_root() / "src")))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["WFOMC_LIFTED_JAR"] = str(tmp_path / "missing.jar")
    env["WFOMC_PAPER_ARCHIVE"] = str(tmp_path / "missing-archive")
    env["WFOMC_PAPER_OUTPUT"] = str(tmp_path / "unused-runs")
    for entry in EXPERIMENTS:
        result = subprocess.run([sys.executable, "-m", "benchmarks.paper", "run", entry.name, "--", "--help"],
                                cwd=tmp_path, env=env, capture_output=True, text=True, timeout=20)
        assert result.returncode == 0, entry.name + ": " + result.stdout + result.stderr
        assert "usage:" in result.stdout.lower(), entry.name
    assert list(tmp_path.iterdir()) == []
