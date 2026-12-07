"""Maintained discovery/configuration layer; experimental protocols stay separate."""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
from typing import Sequence

from . import paths
from .paths import paper_root
from .registry import EXPERIMENTS, Experiment, experiment


@dataclass(frozen=True)
class RuntimeConfig:
    repo: Path
    python: Path
    java: Path
    javac: Path
    jar: Path
    output: Path
    archive: Path

    @classmethod
    def defaults(cls) -> RuntimeConfig:
        return cls(paths.repository_root(), paths.python_executable(), paths.java_executable(),
                   paths.javac_executable(), paths.lifted_jar(), paths.output_root(), paths.artifact_root())


@dataclass(frozen=True)
class Invocation:
    command: list[str]
    environment: dict[str, str]
    cwd: Path
    output: Path | None
    workspace: Path | None
    config: RuntimeConfig


def _option_value(arguments: Sequence[str], option: str) -> str | None:
    for index, value in enumerate(arguments):
        if value == option:
            if index + 1 >= len(arguments) or arguments[index + 1].startswith("--"):
                raise ValueError(f"{option} requires a value")
            return arguments[index + 1]
        if value.startswith(option + "="):
            return value.split("=", 1)[1]
    return None


def _options(script: Path) -> set[str]:
    """Read declared CLI options without importing arbitrary historical code."""
    tree = ast.parse(script.read_text(), filename=str(script))
    return {arg.value for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
            for arg in node.args if isinstance(arg, ast.Constant)
            and isinstance(arg.value, str) and arg.value.startswith("--")}


def _normalize_arguments(arguments: list[str], options: set[str]) -> list[str]:
    """Normalize argparse abbreviations and reject ambiguous path overrides.

    Historical parsers permit abbreviated options and use the final repeated
    option. Validate exactly the argv they will receive, not a safe-looking
    first occurrence followed by an unchecked override.
    """
    managed = {"--repo-root", "--repo", "--python", "--bp-python", "--java", "--jar",
               "--output-dir", "--output", "--tag", "--work", "--selection", "--catalog",
               "--helper-file", "--case-grid", "--bp-results", "--oracle-audit"}
    counts: dict[str, int] = {}
    result = []
    end_options = False
    for token in arguments:
        if token == "--":
            end_options = True
        if token.startswith("--") and token != "--" and not end_options:
            name, separator, value = token.partition("=")
            if name == "--help":
                result.append(token)
                continue
            matches = [option for option in options if option.startswith(name)]
            if name not in options and len(matches) == 1:
                name = matches[0]
            if name in managed:
                counts[name] = counts.get(name, 0) + 1
                if counts[name] > 1:
                    raise ValueError(f"Repeated managed option is not allowed: {name}")
            token = name + separator + value
        result.append(token)
    return result


def make_invocation(entry: Experiment, forwarded: Sequence[str], config: RuntimeConfig) -> Invocation:
    config = replace(config, repo=config.repo.resolve(), jar=config.jar.expanduser().absolute(),
                     output=config.output.expanduser().absolute(), archive=config.archive.expanduser().absolute())
    forwarded = list(forwarded)
    if forwarded[:1] == ["--"]:
        forwarded.pop(0)
    script = paper_root() / entry.script
    if not script.is_file():
        raise FileNotFoundError(f"Missing integrated experiment source: {script}")
    options = _options(script)
    forwarded = _normalize_arguments(forwarded, options)
    # Native explicit options override shared defaults and propagate to helpers.
    overrides = {}
    for key, flags in {"repo": ("--repo-root", "--repo"), "python": ("--bp-python", "--python"),
                       "java": ("--java",), "jar": ("--jar",)}.items():
        value = next((_option_value(forwarded, flag) for flag in flags
                      if _option_value(forwarded, flag) is not None), None)
        if value is not None:
            overrides[key] = Path(value).expanduser().absolute()
    config = replace(config, **overrides)
    defaults = []

    def supply(option: str, value: str | Path) -> None:
        if option in options and _option_value(forwarded, option) is None:
            defaults.extend((option, str(value)))

    for option, value in (("--repo-root", config.repo), ("--repo", config.repo),
                          ("--bp-python", config.python), ("--python", config.python),
                          ("--java", config.java), ("--jar", config.jar),
                          ("--selection", paper_root() / "selection.json"),
                          ("--catalog", paper_root() / "full-grid/catalog.json"),
                          ("--helper-file", paper_root() / "run_odsq_diagnostics.py")):
        supply(option, value)
    output = None
    output_option = next((name for name in ("--output-dir", "--output", "--tag") if name in options), None)
    if output_option:
        provided = _option_value(forwarded, output_option)
        if provided is None:
            output = config.output / entry.name
            supply(output_option, output)
        else:
            output = Path(provided).expanduser()
            if not output.is_absolute():
                output = config.output / entry.name / output if output_option == "--tag" else output.absolute()
            # Normalize relative tags: source-relative output paths are forbidden.
            for index, token in enumerate(forwarded):
                if token == output_option:
                    forwarded[index + 1] = str(output)
                    break
                if token.startswith(output_option + "="):
                    forwarded[index] = output_option + "=" + str(output)
                    break
        paths.validate_output(output, config.repo, config.archive)
    workspace = None
    if "--work" in options:
        workspace = Path(_option_value(forwarded, "--work") or config.output / "native-work").expanduser().absolute()
        paths.validate_output(workspace, config.repo, config.archive)
        supply("--work", workspace)
    if entry.name == "relational-direct" and not any(
        _option_value(forwarded, flag) is not None
        for flag in ("--domains", "--families", "--preflight-domains")
    ):
        supply("--case-grid", script.with_name("grid.json"))
    if entry.name == "relational-folded":
        # Historical source fingerprints must not be substituted with migrated
        # ones: a new folded run consumes the matching new direct baseline.
        supply("--bp-results", config.output / "relational-direct")
    if entry.name == "relational-analysis":
        supply("--direct-results", config.output / "relational-direct")
        supply("--folded-results", config.output / "relational-folded")
    oracle_output = _option_value(forwarded, "--oracle-audit")
    if "--validate-oracle-only" in forwarded and oracle_output is not None:
        paths.validate_output(Path(oracle_output), config.repo, config.archive)
    env = dict(os.environ)
    for key, value in {"WFOMC_REPO": config.repo, "WFOMC_PYTHON": config.python,
                       "WFOMC_JAVA": config.java, "WFOMC_JAVAC": config.javac,
                       "WFOMC_LIFTED_JAR": config.jar, "WFOMC_PAPER_OUTPUT": config.output,
                       "WFOMC_PAPER_ARCHIVE": config.archive}.items():
        env[key] = str(value)
    # Avoid unrelated workspace modules shadowing stdlib imports in workers.
    env["PYTHONPATH"] = os.pathsep.join(map(str, (config.repo, config.repo / "src", paper_root(), script.parent)))
    return Invocation([str(config.python), str(script), *defaults, *forwarded], env, config.repo,
                      output, workspace, config)


def _check_execution(entry: Experiment, invocation: Invocation, arguments: Sequence[str]) -> None:
    paths.validate_repository(invocation.config.repo)
    paths.validate_executable(invocation.config.python, "Python")
    native_arguments = invocation.command[2:]
    if "--help" in native_arguments or "-h" in native_arguments:
        return
    if "--validate-oracle-only" in native_arguments:
        return
    if entry.linux_only and platform.system() != "Linux":
        raise ValueError(f"{entry.name} retains its Linux taskset/fork protocol; use a Linux host, or --dry-run/--help.")
    if entry.requires_jar:
        paths.validate_lifted_jar(invocation.config.jar)
        if "--prepare-only" not in native_arguments:
            paths.validate_executable(invocation.config.java, "Java")
            paths.validate_executable(invocation.config.javac, "Javac")
    if entry.requires_archive and not invocation.config.archive.is_dir():
        raise FileNotFoundError("This control requires unchanged historical artifacts; supply --archive-root or WFOMC_PAPER_ARCHIVE.")
    if entry.native_workspace and "--prepare-only" not in arguments:
        if invocation.workspace is None or not all((invocation.workspace / name).is_file()
                                                  for name in ("CountAdapter.class", "bp_worker.py")):
            raise FileNotFoundError("Prepare the sparse-pilot workspace first with 'python -m benchmarks.paper prepare-native'.")


def verify_sources() -> dict[str, object]:
    manifest = json.loads((paper_root() / "migration-manifest.json").read_text())
    issues = []
    for entry in manifest["entries"]:
        path = paper_root() / entry["target"]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != entry["integrated_sha256"]:
            issues.append(entry["target"])
    return {"verified": not issues, "entries": len(manifest["entries"]), "issues": issues}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("repo", "python", "java", "javac", "jar", "output-root", "archive-root"):
        parser.add_argument("--" + flag, type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="List distinct maintained experiment entry points")
    listing.add_argument("--json", action="store_true")
    run = commands.add_parser("run", help="Run one explicitly selected experiment; use '-- --help' for native help")
    run.add_argument("--dry-run", action="store_true", help="Show argv/configuration without executing or writing")
    run.add_argument("name", choices=[entry.name for entry in EXPERIMENTS])
    run.add_argument("arguments", nargs=argparse.REMAINDER)
    commands.add_parser("verify", help="Verify integrated source/config inventory; no engines")
    commands.add_parser("doctor", help="Show configured paths without launching binaries")
    prepare = commands.add_parser("prepare-native", help="Compile the unmodified native-query adapter outside timed runs")
    prepare.add_argument("--work", type=Path)
    prepare.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    config = RuntimeConfig.defaults()
    config = replace(config, **{field: getattr(args, argument).expanduser().absolute()
                               for field, argument in (("repo", "repo"), ("python", "python"),
                                                       ("java", "java"), ("javac", "javac"),
                                                       ("jar", "jar"), ("output", "output_root"),
                                                       ("archive", "archive_root"))
                               if getattr(args, argument) is not None})
    try:
        if args.command == "list":
            if args.json:
                print(json.dumps([asdict(entry) for entry in EXPERIMENTS], indent=2))
            else:
                for entry in EXPERIMENTS:
                    print(f"{entry.name:24} {entry.group:22} {entry.description}")
            return 0
        if args.command == "doctor":
            print(json.dumps({key: {"path": str(value), "exists": value.exists()}
                              for key, value in asdict(config).items()}, indent=2))
            return 0
        if args.command == "verify":
            result = verify_sources()
            print(json.dumps(result, indent=2))
            return 0 if result["verified"] else 1
        if args.command == "prepare-native":
            work = (args.work or config.output / "native-work").expanduser().absolute()
            paths.validate_output(work, config.repo, config.archive)
            adapter = paper_root() / "lve-ljt-pilot-20261027/CountAdapter.java"
            command = [str(config.javac), "-cp", str(config.jar), "-d", str(work), str(adapter)]
            if args.dry_run:
                print(json.dumps({"command": command, "workspace": str(work)}, indent=2))
                return 0
            paths.validate_lifted_jar(config.jar)
            paths.validate_executable(config.javac, "Javac")
            worker = adapter.with_name("bp_worker.py")
            if (work / worker.name).exists() and (work / worker.name).read_bytes() != worker.read_bytes():
                raise ValueError("Native workspace has a different BP worker; choose a fresh --work directory.")
            work.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(worker, work / worker.name)
            return subprocess.run(command, cwd=config.repo, check=False).returncode
        entry = experiment(args.name)
        invocation = make_invocation(entry, args.arguments, config)
        if args.dry_run:
            print(json.dumps({"command": invocation.command, "cwd": str(invocation.cwd),
                              "configuration": {key: str(value) for key, value in asdict(invocation.config).items()}}, indent=2))
            return 0
        _check_execution(entry, invocation, args.arguments)
        if invocation.output is not None and not any(
            flag in invocation.command[2:]
            for flag in ("--help", "-h", "--audit-results", "--validate-oracle-only")
        ):
            invocation.output.parent.mkdir(parents=True, exist_ok=True)
        return subprocess.run(invocation.command, cwd=invocation.cwd, env=invocation.environment, check=False).returncode
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
