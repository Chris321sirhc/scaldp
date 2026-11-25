from __future__ import annotations

from typing import Any

from ..errors import ProfileConflictError, UnavailableError
from ..metrics import CoverageGap, MetricFrame
from ..figures import PALETTE
from .base import (
    AnalysisContext,
    AnalysisOutput,
    FigureArtifact,
    TableArtifact,
    eval_checkpoints,
    make_frame,
    make_gap,
    table_payload,
)
from .. import figures

# The four panels, in the migrated figure's order (verbatim metric keys).
_PANEL_METRICS: tuple[tuple[str, str, str, str, str], ...] = (
    ("return", "return_mean", "mean", "episode_return", "mean"),
    ("fall_rate", "fall_rate", "mean", "fraction", "rate"),
    (
        "tracking_error_xy",
        "velocity_tracking_error_mean",
        "mean",
        "velocity_error",
        "mean",
    ),
    ("episode_length", "episode_length_mean", "mean", "steps", "mean"),
)


def run(ctx: AnalysisContext) -> AnalysisOutput:
    """Overlay of at least two runs within ONE environment profile.

    Cross-environment pooled comparisons are refused (exit 2). Within one
    environment the overlay is labeled exploratory unless condition,
    protocol, and units all match, in which case the figure/table says so.
    Task, mode, condition, reward, or protocol differences produce separate
    explicitly labeled panels; misaligned runs are never averaged and rows
    are never pooled across terrain families.

    Migrates scripts/plot_run_comparison.py appearance exactly (four shared-x
    panels, fixed positional palette, reading-aid caption).
    """
    if len(ctx.runs) < 2:
        raise UnavailableError("need at least two runs")
    profiles = sorted({run.env_profile for run in ctx.runs})
    if len(profiles) > 1:
        raise ProfileConflictError(
            "cross-environment comparison refused: runs declare different env "
            f"profiles {profiles}; pool only within one environment"
        )

    condition = ctx.parameters.get("condition")
    output = AnalysisOutput(analysis="run_comparison")

    per_run: list[tuple[Any, list[dict[str, Any]]]] = []
    all_inputs: list[dict[str, Any]] = []
    all_refs: list[dict[str, Any]] = []
    for run in ctx.runs:
        rows, warnings, inputs, row_refs = eval_checkpoints(ctx, run, condition)
        output.warnings.extend(warnings)
        all_inputs.extend(inputs)
        all_refs.extend(row_refs)
        per_run.append((run, rows))
        if not rows:
            output.metadata.setdefault("unavailable_runs", []).append(
                {
                    "run_id": run.run_id,
                    "reason": f"no eval_json source contributing condition {condition!r}",
                }
            )

    contributing = [(run, rows) for run, rows in per_run if rows]
    if len(contributing) < 2:
        raise UnavailableError(
            "need at least two runs with eval checkpoints for condition "
            f"{condition!r}; got {len(contributing)}"
        )

    exploratory_reasons = _compatibility_reasons(contributing, condition)
    exploratory = bool(exploratory_reasons)
    comparison_metadata: dict[str, Any] = {
        "exploratory": exploratory,
        "matched": not exploratory,
        "env_profile": profiles[0],
        "condition": condition,
    }
    if exploratory:
        comparison_metadata["reason"] = "; ".join(exploratory_reasons)
    else:
        comparison_metadata["reason"] = (
            "identical protocol and units: matched comparison"
        )
    output.metadata["comparison"] = comparison_metadata

    frames: list[MetricFrame] = []
    coverage: list[CoverageGap] = []
    series: list[list[dict[str, Any]]] = []
    labels: list[str] = []
    for run, rows in contributing:
        run_frames, run_gaps = _panel_frames(ctx, run, rows)
        frames.extend(run_frames)
        coverage.extend(run_gaps)
        series.append(rows)
        labels.append(run.label)
    if coverage:
        output.metadata.setdefault("coverage", []).extend(
            gap.to_dict() for gap in coverage
        )

    payload = table_payload(
        ctx=ctx,
        analysis="run_comparison",
        run_id=None,
        run_ids=[run.run_id for run, _ in contributing],
        frames=frames,
        coverage=coverage,
        metadata=comparison_metadata,
        inputs=all_inputs,
        row_refs=all_refs,
    )
    output.tables.append(
        TableArtifact(
            artifact_id="run-comparison",
            payload=payload,
            csv_rows=[frame.to_dict() for frame in frames],
        )
    )

    colors = PALETTE[: len(series)]
    if len(series) > len(PALETTE):
        raise UnavailableError(
            f"received {len(series)} runs, but the fixed palette supports at most {len(PALETTE)}"
        )
    output.figures.append(
        FigureArtifact(
            artifact_id="run-comparison",
            ext="png",
            render=lambda path,
            _s=series,
            _l=labels,
            _c=colors: figures.comparison_figure(_s, _l, _c, path),
        )
    )
    return output


def _compatibility_reasons(
    contributing: list[tuple[Any, list[dict[str, Any]]]], condition: Any
) -> list[str]:
    """Why this overlay is exploratory rather than a matched comparison."""
    reasons: list[str] = []
    task_ids = sorted({run.task_id for run, _ in contributing})
    if len(task_ids) > 1:
        reasons.append(f"task_id differs across runs: {task_ids}")
    declared_conditions = sorted(
        {
            source.condition
            for run, _ in contributing
            for source in run.sources
            if source.kind == "eval_json" and source.condition is not None
        }
    )
    if len(declared_conditions) > 1:
        reasons.append(f"declared eval conditions differ: {declared_conditions}")
    elif condition is not None and declared_conditions == [condition]:
        pass  # matched condition
    protocols = sorted(
        {
            str(run.raw.get("protocol_id"))
            for run, _ in contributing
            if run.raw.get("protocol_id") is not None
        }
    )
    if len(protocols) > 1:
        reasons.append(f"protocol_id differs across runs: {protocols}")
    if not protocols:
        reasons.append("no run declares a protocol_id; matchedness is unverified")
    return reasons


def _panel_frames(
    ctx: AnalysisContext, run: Any, rows: list[dict[str, Any]]
) -> tuple[list[MetricFrame], list[CoverageGap]]:
    frames: list[MetricFrame] = []
    coverage: list[CoverageGap] = []
    for row in rows:
        for canonical, key, statistic, unit, aggregation in _PANEL_METRICS:
            value = row.get(key)
            if value is None:
                coverage.append(
                    make_gap(
                        run,
                        row.get("_source_id"),
                        canonical,
                        "transitions",
                        row["transitions"],
                        f"{key} not recorded at this checkpoint",
                        raw_key=key,
                    )
                )
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                coverage.append(
                    make_gap(
                        run,
                        row.get("_source_id"),
                        canonical,
                        "transitions",
                        row["transitions"],
                        f"{key} is not numeric at this checkpoint",
                        raw_key=key,
                    )
                )
                continue
            frames.append(
                make_frame(
                    ctx,
                    run,
                    row.get("_source_id"),
                    raw_key=key,
                    canonical_metric=canonical,
                    value=numeric,
                    unit=unit,
                    aggregation=aggregation,
                    axis_kind="transitions",
                    axis_value=row["transitions"],
                    statistic=statistic,
                )
            )
    return frames, coverage
