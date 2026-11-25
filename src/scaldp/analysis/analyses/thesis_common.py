"""Shared pieces of the thesis-figure analyses (H-E148).

Runs carry their thesis cell in the manifest record (`thesis_cell`, written by
`scaldp.reporting.thesis.runs_manifest`): student, arm, λ, seed, group and
label. These helpers group runs per student and per cell, aggregate per-seed
curves with `seed-iqm/v1`, and emit each figure as a PNG plus its salted SVG
twin (decision 2026-10-21 Q1).

Per-seed values always stay visible next to an aggregate. A curve aggregate
exists only at the x values every seed of the group recorded; elsewhere the
group shows its seed lines alone.
"""

from __future__ import annotations

import math
from typing import Any, Callable

from ..errors import UnavailableError
from .base import AnalysisContext, AnalysisOutput, FigureArtifact

STUDENT_ORDER = ("trudi", "gaussian")
STUDENT_TITLE = {"trudi": "TruDi (diffusion) student", "gaussian": "Gaussian student"}
ARM_ORDER = {"zero": 0, "kd": 1, "am": 2}
FIGURE_EXTS = ("png", "svg")


def cell_of(run: Any) -> dict[str, Any]:
    """The run's thesis cell; refuses a run the thesis manifest did not label."""
    cell = (run.raw or {}).get("thesis_cell")
    if not isinstance(cell, dict) or "group" not in cell:
        raise UnavailableError(
            f"run {run.run_id!r} has no thesis_cell; build the manifest with "
            "scripts/thesis_figures.py"
        )
    return cell


def group_key(cell: dict[str, Any]) -> tuple[int, float]:
    return (ARM_ORDER[cell["arm"]], float(cell["lambda"] or 0.0))


def runs_by_student(ctx: AnalysisContext) -> dict[str, dict[str, list[Any]]]:
    """student -> group label (ordered zero, KD λ↑, AM λ↑) -> runs (seed order)."""
    grouped: dict[str, dict[str, list[Any]]] = {}
    keys: dict[str, tuple[int, float]] = {}
    for run in ctx.runs:
        cell = cell_of(run)
        grouped.setdefault(cell["student"], {}).setdefault(cell["group"], []).append(
            run
        )
        keys[cell["group"]] = group_key(cell)
    ordered: dict[str, dict[str, list[Any]]] = {}
    for student in STUDENT_ORDER:
        if student not in grouped:
            continue
        groups = grouped[student]
        ordered[student] = {
            group: sorted(groups[group], key=lambda run: cell_of(run)["seed"])
            for group in sorted(groups, key=lambda name: keys[name])
        }
    return ordered


def finite_points(xs: list[float], ys: list[Any]) -> tuple[list[float], list[float]]:
    points = [
        (float(x), float(y))
        for x, y in zip(xs, ys)
        if y is not None and isinstance(y, (int, float)) and math.isfinite(y)
    ]
    return [p[0] for p in points], [p[1] for p in points]


def seed_iqm_curve(
    seeds: list[tuple[list[float], list[float]]],
) -> tuple[list[float], list[float], list[int]]:
    """seed-iqm/v1 at every x all seeds recorded; returns xs, iqm, n."""
    from .. import seed_statistics

    if not seeds:
        return [], [], []
    tables = [dict(zip(xs, ys)) for xs, ys in seeds]
    common = sorted(set(tables[0]).intersection(*tables[1:]))
    values = [[table[x] for table in tables] for x in common]
    return (
        common,
        [seed_statistics.iqm(row) for row in values],
        [len(row) for row in values],
    )


def milestone_index(xs: list[float], target: float) -> int | None:
    """First recorded x at or after target (the runner's default policy)."""
    for index, x in enumerate(xs):
        if x >= target:
            return index
    return None


def add_figure(
    output: AnalysisOutput,
    artifact_id: str,
    student: str,
    render: Callable[[Any], None],
) -> None:
    """One PNG plus its SVG twin; both bytes come from the same renderer."""
    for ext in FIGURE_EXTS:
        output.figures.append(
            FigureArtifact(
                artifact_id=artifact_id, ext=ext, render=render, run_id=student
            )
        )
