from __future__ import annotations

import json

import pytest
from matplotlib.figure import Figure

from scripts.plot_benchmark_results import _plot_scaling_panel
from scripts.plot_paper_results import (
    COMBINATORIAL_SPECIFICATION_ROWS,
    COLOURED_REGULAR_GROUPS,
    RELATIONAL_MODEL_PANELS,
    _failure_legend_handles,
    aggregate_repetition_rows,
)


def _row(
    *,
    algorithm: str,
    status: str = "ok",
    repetitions: int,
    samples: list[float],
    result: str = "42",
) -> dict[str, str]:
    return {
        "protocol": "cold-stop",
        "series": "core/example/default",
        "case": "core/example/n10",
        "family": "example",
        "category": "core",
        "variant": "default",
        "input_variant": "default",
        "domain_size": "10",
        "comparison_group": "",
        "correction_divisor": "1",
        "commit": "abc",
        "algorithm": algorithm,
        "status": status,
        "solver_time_s": str(samples[0]) if samples else "",
        "solver_time_min_s": str(min(samples)) if samples else "",
        "solver_time_max_s": str(max(samples)) if samples else "",
        "solver_time_samples_s": json.dumps(samples),
        "result": result if status == "ok" else "",
        "repetitions": str(repetitions),
        "timeout_s": "300",
        "memory_gib": "4",
        "error": "",
    }


def test_aggregate_repetition_rows_reports_three_sample_median() -> None:
    primary = [
        _row(
            algorithm=algorithm,
            repetitions=2,
            samples=[2.0, 4.0],
        )
        for algorithm in ("boundary-profile", "fast")
    ]
    third = [
        _row(
            algorithm=algorithm,
            repetitions=1,
            samples=[3.0],
        )
        for algorithm in ("boundary-profile", "fast")
    ]

    rows = aggregate_repetition_rows(primary, third)

    assert {row["status"] for row in rows} == {"ok"}
    assert {row["solver_time_s"] for row in rows} == {3.0}
    assert {
        tuple(json.loads(str(row["solver_time_samples_s"])))
        for row in rows
    } == {(3.0, 2.0, 4.0)}
    assert {row["comparison_status"] for row in rows} == {"match"}


def test_aggregate_repetition_rows_requires_all_batches_to_succeed() -> None:
    primary = [
        _row(
            algorithm="boundary-profile",
            status="timeout",
            repetitions=2,
            samples=[],
        )
    ]
    third = [
        _row(
            algorithm="boundary-profile",
            repetitions=1,
            samples=[1.0],
        )
    ]

    [row] = aggregate_repetition_rows(primary, third)

    assert row["status"] == "timeout"
    assert row["solver_time_s"] == ""
    assert row["solver_time_samples_s"] == "[]"


def test_aggregate_repetition_rows_rejects_exact_result_disagreement() -> None:
    primary = [
        _row(
            algorithm="boundary-profile",
            repetitions=2,
            samples=[1.0, 1.1],
            result="42",
        )
    ]
    third = [
        _row(
            algorithm="boundary-profile",
            repetitions=1,
            samples=[1.0],
            result="43",
        )
    ]

    with pytest.raises(ValueError, match="different exact results"):
        aggregate_repetition_rows(primary, third)


def test_paper_failure_legend_only_shows_resource_limits() -> None:
    assert [handle.get_label() for handle in _failure_legend_handles()] == [
        "Timeout",
        "Memory limit",
    ]


def test_supplement_groups_follow_benchmark_problem_classes() -> None:
    combinatorial = {
        panel[2]
        for row in COMBINATORIAL_SPECIFICATION_ROWS
        for panel in row
    }
    coloured_regular = {
        panel[2]
        for group in COLOURED_REGULAR_GROUPS
        for panel in group[1]
        if panel[2] != "friends-smokers"
    }
    relational = {panel[2] for panel in RELATIONAL_MODEL_PANELS}

    assert len(combinatorial) == 19
    assert "friends-smokers" not in combinatorial
    assert len(coloured_regular) == 5
    assert relational == {
        "friends-smokers",
        "academic-advising",
        "id2-gene-regulation",
        "imdb-worked-under-fo2",
        "webkb-link-classification",
    }


def test_scaling_panel_omits_error_and_incomplete_run_markers() -> None:
    rows = [
        {
            "category": "core",
            "family": "example",
            "variant": "default",
            "algorithm": "boundary-profile",
            "domain_size": str(domain),
            "status": status,
            "solver_time_s": "",
        }
        for domain, status in enumerate(
            ("timeout", "memory", "error", "skipped-after-resource"),
            start=1,
        )
    ]
    figure = Figure()
    axis = figure.subplots()
    _plot_scaling_panel(
        axis,
        rows,
        specification=("Example", "core", "example", "default"),
        panel_name="a",
        timeout_s=300,
        algorithms=("boundary-profile",),
    )
    assert len(axis.collections) == 2
