from __future__ import annotations

from typing import Any

from ..errors import UnavailableError
from ..metrics import CoverageGap, MetricFrame
from .base import (
    AnalysisContext,
    AnalysisOutput,
    FigureArtifact,
    TableArtifact,
    episodes_detail_at,
    eval_checkpoints,
    make_frame,
    make_gap,
    table_payload,
)
from .. import figures

# (canonical metric, series key, statistic, unit, aggregation)
_FRAME_SPECS: tuple[tuple[str, str, str, str, str], ...] = (
    ("return", "return_mean", "mean", "episode_return", "mean"),
    ("return", "return_std", "std", "episode_return", "std"),
    ("episode_length", "episode_length_mean", "mean", "steps", "mean"),
    ("episode_length", "episode_length_max", "max", "steps", "max"),
    (
        "tracking_error_xy",
        "velocity_tracking_error_mean",
        "mean",
        "velocity_error",
        "mean",
    ),
    (
        "tracking_error_yaw",
        "velocity_tracking_error_yaw_mean",
        "mean",
        "velocity_error",
        "mean",
    ),
    ("fall_rate", "fall_rate", "mean", "fraction", "rate"),
    ("terminated_fraction", "terminated_fraction", "mean", "fraction", "rate"),
)

# Fields the migrated curves figure needs at every drawn checkpoint.
_CURVE_FIELDS = (
    "return_mean",
    "return_std",
    "fall_rate",
    "velocity_tracking_error_mean",
    "velocity_tracking_error_yaw_mean",
    "episode_length_mean",
    "episode_length_max",
)


def run(ctx: AnalysisContext) -> AnalysisOutput:
    """Evaluation curves for the explicitly selected condition.

    Migrates scripts/plot_eval_curves.py appearance exactly: 2x2 checkpoint
    curves (return with ±1 SD band, fall rate, tracking error, episode
    length) plus the optional final-distribution PNG that requires
    episodes_detail. Flat and prefixed JSON both work; recorded transitions
    stay the x-axis. Preserves Chris's existing plot edits byte-for-byte in
    layout and styling.

    Outputs: eval-curves JSON table (required), eval-curves PNG (required),
    final-distribution PNG (optional; unavailable without episodes_detail).
    """
    condition = ctx.parameters.get("condition")
    output = AnalysisOutput(analysis="eval_curves")
    produced = False
    for run in ctx.runs:
        rows, warnings, inputs, row_refs = eval_checkpoints(ctx, run, condition)
        output.warnings.extend(warnings)

        drawable = [
            row for row in rows if all(row.get(f) is not None for f in _CURVE_FIELDS)
        ]
        if len(drawable) < len(rows):
            skipped = len(rows) - len(drawable)
            output.warnings.append(
                f"run {run.run_id}: {skipped} checkpoint(s) missing curve fields; "
                "excluded from the figure, kept in the table/coverage"
            )
        if not rows:
            output.metadata.setdefault("unavailable_runs", []).append(
                {
                    "run_id": run.run_id,
                    "reason": f"no eval_json source contributing condition {condition!r}",
                }
            )
            continue

        frames, coverage = _checkpoint_frames(ctx, run, rows)
        output.frames.extend(frames)
        if coverage:
            output.metadata.setdefault("coverage", []).extend(
                gap.to_dict() for gap in coverage
            )

        payload = table_payload(
            ctx=ctx,
            analysis="eval_curves",
            run_id=run.run_id,
            frames=frames,
            coverage=coverage,
            metadata={"condition": condition},
            inputs=inputs,
            row_refs=row_refs,
        )
        output.tables.append(
            TableArtifact(
                artifact_id="eval-curves",
                payload=payload,
                csv_rows=[frame.to_dict() for frame in frames],
                run_id=run.run_id,
                condition=condition,
            )
        )

        if drawable:
            output.figures.append(
                FigureArtifact(
                    artifact_id="eval-curves",
                    ext="png",
                    render=lambda path,
                    _rows=drawable,
                    _label=run.label: figures.curves_figure(_rows, path, _label),
                    run_id=run.run_id,
                    condition=condition,
                )
            )
        else:
            # eval-curves PNG is a required artifact; absence is unavailable.
            output.metadata.setdefault("optional_unavailable", []).append(
                {
                    "run_id": run.run_id,
                    "artifact_id": "eval-curves",
                    "reason": "no checkpoint carries every curve field",
                }
            )

        distribution = _distribution_figure(ctx, run, rows, condition)
        if isinstance(distribution, FigureArtifact):
            output.figures.append(distribution)
        else:
            output.metadata.setdefault("optional_unavailable", []).append(
                {
                    "run_id": run.run_id,
                    "artifact_id": "final-distribution",
                    "reason": distribution,
                }
            )
        produced = True

    if not produced:
        output.status = "unavailable"
        output.reason = (
            f"no run contributed eval checkpoints for condition {condition!r}"
        )
    return output


def _checkpoint_frames(
    ctx: AnalysisContext, run: Any, rows: list[dict[str, Any]]
) -> tuple[list[MetricFrame], list[CoverageGap]]:
    frames: list[MetricFrame] = []
    coverage: list[CoverageGap] = []
    for row in rows:
        episodes = row.get("episodes")
        count = int(episodes) if isinstance(episodes, (int, float)) else None
        for canonical, key, statistic, unit, aggregation in _FRAME_SPECS:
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
                    window_count=count,
                    sample_count=count,
                )
            )
    return frames, coverage


def _distribution_figure(
    ctx: AnalysisContext, run: Any, rows: list[dict[str, Any]], condition: Any
) -> FigureArtifact | str:
    """final-distribution PNG when episodes_detail exists at the terminal
    checkpoint; otherwise the unavailability reason."""
    if not rows:
        return "no checkpoints"
    from .base import _adapter_result

    final = rows[-1]
    source_id = final.get("_source_id")
    result = _adapter_result(ctx, run, source_id) if source_id else None
    detail, reason = episodes_detail_at(result, final["transitions"])
    if detail is None:
        return reason or "episodes_detail unavailable"
    needed = ("return", "length", "velocity_error_xy", "fell")
    if any(key not in detail for key in needed):
        return "episodes_detail lacks " + ", ".join(
            k for k in needed if k not in detail
        )

    figure_row = dict(final)
    figure_row["episodes_detail"] = detail
    episodes = final.get("episodes", len(detail["return"]))
    if isinstance(episodes, float) and episodes.is_integer():
        # the series asset floatified the record; the legacy caption prints
        # the producer's whole episode count ("100 episodes", never "100.0")
        episodes = int(episodes)
    figure_row["episodes"] = episodes
    figure_row.setdefault("episode_length_max", max(detail["length"]))
    figure_row.setdefault(
        "episode_length_mean", sum(detail["length"]) / len(detail["length"])
    )
    return FigureArtifact(
        artifact_id="final-distribution",
        ext="png",
        render=lambda path,
        _rows=[figure_row],
        _label=run.label: figures.distribution_figure(_rows, path, _label),
        run_id=run.run_id,
        condition=condition,
    )
