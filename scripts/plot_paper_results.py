#!/usr/bin/env python3
"""Aggregate the paper repetitions and generate publication figures."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from benchmarks.run import RESULT_FIELDS, mark_correctness
from scripts.plot_benchmark_results import (
    ALGORITHMS,
    GROUPED_SCALING_CLASSES,
    LABELS,
    _algorithm_legend_handles,
    _panel_label,
    _plot_scaling_panel,
    _style,
    read_results,
    summarize,
    validate_results,
)


Panel = tuple[str, str, str, str]

MAIN_PANEL_ROWS: tuple[tuple[Panel, ...], ...] = (
    (
        ("Cell tree", "core", "typed-tree-relation-k8", "default"),
        (
            "3-regular",
            "core",
            "undirected-3-regular",
            "fo2-cardinality-reduction",
        ),
        ("ID2 gene regulation", "core", "id2-gene-regulation", "default"),
    ),
    (
        (
            "Cell asymmetric",
            "core",
            "typed-asymmetric-relation-k8",
            "default",
        ),
        (
            "3-matchings",
            "core",
            "3-edge-disjoint-perfect-matchings",
            "fo2-cardinality-reduction",
        ),
        ("IMDB WorkedUnder", "core", "imdb-worked-under-fo2", "default"),
    ),
)
MAIN_COLUMN_HEADINGS = (
    "Sparse-interaction families",
    "Combinatorial structures",
    "Relational models",
)

STANDARD_GROUPS = GROUPED_SCALING_CLASSES[:4]
STANDARD_ROW_LABELS = (
    "Regular\ngraphs",
    "Proper\ncolourings",
    "Edge-disjoint\nperfect matchings",
    "Functions\nand relations",
)
TYPED_GROUP = GROUPED_SCALING_CLASSES[4]
COLOURED_REGULAR_GROUPS = GROUPED_SCALING_CLASSES[5:7]
MLN_GROUP = GROUPED_SCALING_CLASSES[7]
FRIENDS_SMOKERS_PANEL = COLOURED_REGULAR_GROUPS[1][1][-1]
COLOURED_REGULAR_PANELS = (
    *COLOURED_REGULAR_GROUPS[0][1],
    *COLOURED_REGULAR_GROUPS[1][1][:-1],
)
COMBINATORIAL_SPECIFICATION_ROWS = (
    *(specifications for _label, specifications in STANDARD_GROUPS),
    COLOURED_REGULAR_PANELS,
)
COMBINATORIAL_ROW_LABELS = (
    *STANDARD_ROW_LABELS,
    "Coupled\ncolour-degree",
)
RELATIONAL_MODEL_PANELS = (FRIENDS_SMOKERS_PANEL, *MLN_GROUP[1])

_METADATA_FIELDS = (
    "series",
    "case",
    "family",
    "category",
    "variant",
    "input_variant",
    "domain_size",
    "comparison_group",
    "correction_divisor",
    "commit",
    "algorithm",
    "protocol",
    "timeout_s",
    "memory_gib",
)
_STATUS_PRIORITY = {
    "skipped-after-resource": 1,
    "timeout": 2,
    "memory": 3,
    "unsupported": 4,
    "invalid": 5,
    "error": 6,
}


def _row_key(row: Mapping[str, str]) -> tuple[str, str]:
    return row["case"], row["algorithm"]


def _timing_samples(row: Mapping[str, str]) -> list[float]:
    value = row.get("solver_time_samples_s", "")
    return [float(item) for item in json.loads(value or "[]")]


def _validate_successful_samples(row: Mapping[str, str]) -> None:
    if row["status"] != "ok":
        return
    samples = _timing_samples(row)
    expected = int(row["repetitions"])
    if len(samples) != expected:
        raise ValueError(
            f"{_row_key(row)} has {len(samples)} successful samples; "
            f"expected {expected}"
        )


def aggregate_repetition_rows(
    primary_rows: Sequence[Mapping[str, str]],
    third_rows: Sequence[Mapping[str, str]],
    *,
    expected_repetitions: int = 3,
) -> list[dict[str, object]]:
    """Combine the two-repetition run with one disjoint third-repetition run."""

    primary_by_key = {_row_key(row): row for row in primary_rows}
    third_by_key = {_row_key(row): row for row in third_rows}
    if len(primary_by_key) != len(primary_rows):
        raise ValueError("primary results contain duplicate case/algorithm rows")
    if len(third_by_key) != len(third_rows):
        raise ValueError("third-repetition results contain duplicate rows")
    missing = primary_by_key.keys() - third_by_key.keys()
    extra = third_by_key.keys() - primary_by_key.keys()
    if missing or extra:
        raise ValueError(
            "repetition batches do not cover the same case/algorithm keys: "
            f"missing={len(missing)}, extra={len(extra)}"
        )

    aggregated: list[dict[str, object]] = []
    for key, primary in primary_by_key.items():
        third = third_by_key[key]
        for field in _METADATA_FIELDS:
            if primary.get(field, "") != third.get(field, ""):
                raise ValueError(
                    f"{key} differs in {field}: "
                    f"{primary.get(field)!r} != {third.get(field)!r}"
                )
        _validate_successful_samples(primary)
        _validate_successful_samples(third)

        primary_samples = _timing_samples(primary)
        third_samples = _timing_samples(third)
        samples = [*third_samples, *primary_samples]
        both_ok = primary["status"] == third["status"] == "ok"
        if both_ok and len(samples) != expected_repetitions:
            raise ValueError(
                f"{key} has {len(samples)} total samples; "
                f"expected {expected_repetitions}"
            )
        if both_ok and primary["result"] != third["result"]:
            raise ValueError(f"{key} returned different exact results")

        row: dict[str, object] = dict(primary)
        row["repetitions"] = expected_repetitions
        row["batch_statuses"] = json.dumps(
            [third["status"], primary["status"]],
            separators=(",", ":"),
        )
        row["series_total_s"] = ""
        if both_ok:
            row["status"] = "ok"
            row["solver_time_s"] = statistics.median(samples)
            row["solver_time_min_s"] = min(samples)
            row["solver_time_max_s"] = max(samples)
            row["solver_time_samples_s"] = json.dumps(
                samples,
                separators=(",", ":"),
            )
            row["result"] = primary["result"]
            row["error"] = ""
        else:
            failures = [
                status
                for status in (third["status"], primary["status"])
                if status != "ok"
            ]
            row["status"] = max(
                failures,
                key=lambda status: _STATUS_PRIORITY.get(status, 0),
            )
            row["solver_time_s"] = ""
            row["solver_time_min_s"] = ""
            row["solver_time_max_s"] = ""
            row["solver_time_samples_s"] = "[]"
            row["result"] = primary["result"] or third["result"]
            row["error"] = (
                "not all repetitions succeeded: "
                f"third={third['status']}, additional-2x={primary['status']}"
            )
        aggregated.append(row)

    mark_correctness(aggregated)
    return aggregated


def write_aggregated_csv(
    rows: Sequence[Mapping[str, object]],
    output: Path,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (*RESULT_FIELDS, "batch_statuses")
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def _geomean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return math.exp(statistics.fmean(math.log(value) for value in values))


def _paired_family_stats(
    rows: Sequence[Mapping[str, object]],
    family: str,
    competitor: str,
) -> dict[str, object]:
    by_case: dict[str, dict[str, Mapping[str, object]]] = {}
    for row in rows:
        if row["family"] == family:
            by_case.setdefault(str(row["case"]), {})[
                str(row["algorithm"])
            ] = row
    ratios: list[float] = []
    points: list[tuple[int, float]] = []
    for selected in by_case.values():
        bp = selected.get("boundary-profile")
        other = selected.get(competitor)
        if (
            bp is None
            or other is None
            or bp["status"] != "ok"
            or other["status"] != "ok"
        ):
            continue
        ratio = float(other["solver_time_s"]) / float(bp["solver_time_s"])
        ratios.append(ratio)
        points.append((int(bp["domain_size"]), ratio))
    largest = max(points, default=None)
    return {
        "pairs": len(ratios),
        "geometric_mean_competitor_over_bp_dp": _geomean(ratios),
        "median_competitor_over_bp_dp": (
            statistics.median(ratios) if ratios else None
        ),
        "bp_dp_faster_cases": sum(value > 1 for value in ratios),
        "largest_common_domain": largest[0] if largest else None,
        "ratio_at_largest_common_domain": largest[1] if largest else None,
    }


def paper_summary(
    rows: Sequence[Mapping[str, object]],
    *,
    source_paths: Sequence[Path],
) -> dict[str, object]:
    summary = summarize(rows)  # type: ignore[arg-type]
    families = sorted({str(row["family"]) for row in rows})
    family_summary: dict[str, object] = {}
    for family in families:
        selected = [row for row in rows if row["family"] == family]
        maximum_domains = {
            algorithm: max(
                (
                    int(row["domain_size"])
                    for row in selected
                    if row["algorithm"] == algorithm
                    and row["status"] == "ok"
                ),
                default=None,
            )
            for algorithm in ALGORITHMS
        }
        family_summary[family] = {
            "cases": len({str(row["case"]) for row in selected}),
            "maximum_successful_domain": maximum_domains,
            "fast_vs_bp_dp": _paired_family_stats(rows, family, "fast"),
            "incremental3_vs_bp_dp": _paired_family_stats(
                rows,
                family,
                "incremental3",
            ),
        }

    by_case: dict[str, dict[str, Mapping[str, object]]] = {}
    for row in rows:
        by_case.setdefault(str(row["case"]), {})[
            str(row["algorithm"])
        ] = row
    fastest = Counter()
    all_three_successful = 0
    for selected in by_case.values():
        if all(
            selected[algorithm]["status"] == "ok"
            for algorithm in ALGORITHMS
        ):
            all_three_successful += 1
            fastest[
                min(
                    ALGORITHMS,
                    key=lambda algorithm: float(
                        selected[algorithm]["solver_time_s"]
                    ),
                )
            ] += 1

    mixed_batches = sum(
        len(set(json.loads(str(row["batch_statuses"])))) > 1
        for row in rows
    )
    comparison_cases = Counter()
    for selected in by_case.values():
        statuses = {
            str(row["comparison_status"])
            for row in selected.values()
            if row["status"] == "ok"
        }
        successful = sum(row["status"] == "ok" for row in selected.values())
        if successful < 2:
            comparison_cases["fewer_than_two_successful"] += 1
        elif statuses == {"match"}:
            comparison_cases["match"] += 1
        elif "mismatch" in statuses:
            comparison_cases["mismatch"] += 1
        else:
            comparison_cases["other"] += 1

    summary.update(
        {
            "aggregation": {
                "policy": "all three repetitions must succeed; median reported",
                "expected_repetitions": 3,
                "mixed_batch_status_rows": mixed_batches,
                "sources": [
                    {
                        "path": str(path),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    }
                    for path in source_paths
                ],
            },
            "all_three_successful_cases": all_three_successful,
            "fastest_on_all_three_successful": dict(sorted(fastest.items())),
            "comparison_cases": dict(sorted(comparison_cases.items())),
            "families": family_summary,
        }
    )
    return summary


def _failure_legend_handles() -> list[Line2D]:
    return [
        Line2D(
            [0],
            [0],
            color="#666666",
            marker=marker,
            markerfacecolor=("none" if hollow else "#666666"),
            linestyle="none",
            label=label,
        )
        for marker, hollow, label in (
            ("v", True, "Timeout"),
            ("X", False, "Memory limit"),
        )
    ]


def _save_figure(figure: plt.Figure, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, bbox_inches="tight", pad_inches=0.015, dpi=300)
    figure.savefig(
        output.with_suffix(".png"),
        bbox_inches="tight",
        pad_inches=0.015,
        dpi=300,
    )
    plt.close(figure)


def _plot_specification_rows(
    rows: Sequence[Mapping[str, object]],
    output: Path,
    *,
    specification_rows: Sequence[Sequence[Panel]],
    timeout_s: float,
    figsize: tuple[float, float],
    column_headings: Sequence[str] = (),
    row_labels: Sequence[str] = (),
) -> None:
    _style()
    columns = max(len(items) for items in specification_rows)
    figure, axes = plt.subplots(
        len(specification_rows),
        columns,
        figsize=figsize,
        squeeze=False,
    )
    selected_families = {
        specification[2]
        for specifications in specification_rows
        for specification in specifications
    }
    successful = [
        float(row["solver_time_s"])
        for row in rows
        if row["family"] in selected_families and row["status"] == "ok"
    ]
    lower_limit = max(min(successful, default=timeout_s) / 1.8, 1e-3)
    panel_index = 0
    for row_index, specifications in enumerate(specification_rows):
        for column_index in range(columns):
            axis = axes[row_index, column_index]
            if column_index >= len(specifications):
                axis.set_visible(False)
                continue
            _plot_scaling_panel(
                axis,
                rows,  # type: ignore[arg-type]
                specification=specifications[column_index],
                panel_name=_panel_label(panel_index),
                timeout_s=timeout_s,
                lower_limit=lower_limit,
                show_xlabel=False,
                show_ylabel=False,
            )
            panel_index += 1

    bottom = 0.09
    top = 0.82 if column_headings else 0.90
    left = 0.075 if row_labels else 0.055
    figure.tight_layout(
        rect=(left, bottom, 0.995, top),
        h_pad=0.75,
        w_pad=0.55,
    )
    figure.legend(
        handles=(*_algorithm_legend_handles(), *_failure_legend_handles()),
        loc="upper center",
        bbox_to_anchor=(0.52, 0.995),
        ncol=5,
        frameon=False,
        handlelength=1.8,
        handletextpad=0.35,
        columnspacing=1.1,
        fontsize=7.0,
    )
    figure.text(
        0.52,
        0.015,
        "Domain size $n$",
        ha="center",
        va="bottom",
        fontsize=8.2,
    )
    if row_labels:
        figure.text(
            left,
            top + 0.012,
            "Runtime (s)",
            ha="left",
            va="bottom",
            fontsize=7.7,
        )
    else:
        figure.text(
            0.008,
            (bottom + top) / 2,
            "Runtime (s)",
            rotation=90,
            ha="center",
            va="center",
            fontsize=8.2,
        )
    if column_headings:
        for column_index, heading in enumerate(column_headings):
            bounds = axes[0, column_index].get_position()
            figure.text(
                (bounds.x0 + bounds.x1) / 2,
                0.865,
                heading,
                ha="center",
                va="center",
                fontweight="bold",
                fontsize=8.5,
            )
    if row_labels:
        for row_index, label in enumerate(row_labels):
            bounds = axes[row_index, 0].get_position()
            figure.text(
                0.027,
                (bounds.y0 + bounds.y1) / 2,
                label,
                rotation=90,
                ha="center",
                va="center",
                fontweight="bold",
                fontsize=8.2,
            )
    _save_figure(figure, output)


def plot_paper_figures(
    rows: Sequence[Mapping[str, object]],
    figure_dir: Path,
    *,
    timeout_s: float = 300,
) -> None:
    _plot_specification_rows(
        rows,
        figure_dir / "paper-representative-scaling.pdf",
        specification_rows=MAIN_PANEL_ROWS,
        timeout_s=timeout_s,
        figsize=(7.05, 2.85),
        column_headings=MAIN_COLUMN_HEADINGS,
    )
    _plot_specification_rows(
        rows,
        figure_dir / "paper-core-domain-scaling.pdf",
        specification_rows=COMBINATORIAL_SPECIFICATION_ROWS,
        timeout_s=timeout_s,
        figsize=(7.05, 7.15),
        row_labels=COMBINATORIAL_ROW_LABELS,
    )
    _plot_specification_rows(
        rows,
        figure_dir / "typed-sparse-interaction-scaling.pdf",
        specification_rows=[TYPED_GROUP[1]],
        timeout_s=timeout_s,
        figsize=(7.05, 1.85),
    )
    _plot_specification_rows(
        rows,
        figure_dir / "relational-mln-scaling.pdf",
        specification_rows=[RELATIONAL_MODEL_PANELS],
        timeout_s=timeout_s,
        figsize=(7.05, 1.85),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "primary_results",
        type=Path,
        help="complete two-repetition CSV for all paper cases",
    )
    parser.add_argument(
        "--third-results",
        type=Path,
        nargs="+",
        required=True,
        help="disjoint one-repetition CSVs whose union covers all paper cases",
    )
    parser.add_argument("--aggregate-csv", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    parser.add_argument("--expected-cases", type=int, default=336)
    parser.add_argument("--timeout", type=float, default=300)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    primary = read_results(args.primary_results)
    validate_results(primary, expected_cases=args.expected_cases)
    third = [
        row
        for path in args.third_results
        for row in read_results(path)
    ]
    aggregated = aggregate_repetition_rows(primary, third)
    validate_results(aggregated, expected_cases=args.expected_cases)
    write_aggregated_csv(aggregated, args.aggregate_csv)
    summary = paper_summary(
        aggregated,
        source_paths=(args.primary_results, *args.third_results),
    )
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    plot_paper_figures(
        aggregated,
        args.figure_dir,
        timeout_s=args.timeout,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
