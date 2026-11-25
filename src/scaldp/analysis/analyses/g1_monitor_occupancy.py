from __future__ import annotations

from typing import Any

from ..errors import ProfileConflictError, RequestError
from ..metrics import CoverageGap, MetricFrame
from ..registry import environment_profile
from .base import (
    MONITOR_SCHEMAS,
    AnalysisContext,
    AnalysisOutput,
    FigureArtifact,
    TableArtifact,
    _adapter_result,
    make_frame,
    make_gap,
    table_payload,
)
from .. import figures

MONITOR_ASSET = "monitor"


def run(ctx: AnalysisContext) -> AnalysisOutput:
    """Retained legacy occupancy as g1_monitor_occupancy: monitoring-only,
    not required in v1, g1_velocity only (ant_flat is exit 2).

    Renders the legacy monitor content (exact live source occupancy beside
    the allocated 100-episode sample; scripts/run_report.py
    _write_monitor_svg) as a PNG, and emits per-row, per-column, and total
    occupancy frames. The payload declares no column-to-family mapping, so
    frames carry terrain_row but never an invented terrain_family.
    """
    output = AnalysisOutput(analysis="g1_monitor_occupancy")
    produced = False
    for run in ctx.runs:
        if run.env_profile == "ant_flat":
            raise RequestError(
                f"g1_monitor_occupancy is a G1 terrain-grid analysis; run "
                f"{run.run_id!r} declares ant_flat, which has no terrain grid. "
                "G1 monitoring is never applied to Ant."
            )
        environment_profile(run.env_profile)  # unknown profile: exit 2

        payloads, inputs, refs, warnings = _monitor_payloads(ctx, run)
        output.warnings.extend(warnings)
        if not payloads:
            output.metadata.setdefault("unavailable_runs", []).append(
                {
                    "run_id": run.run_id,
                    "reason": "no monitor payload under the selected sources "
                    "(adapter asset key 'monitor')",
                }
            )
            continue

        profile = environment_profile(run.env_profile)
        frames: list[Any] = []
        coverage: list[Any] = []
        for payload in payloads:
            run_frames, run_gaps = _payload_frames(ctx, run, payload, profile)
            frames.extend(run_frames)
            coverage.extend(run_gaps)
        if coverage:
            output.metadata.setdefault("coverage", []).extend(
                gap.to_dict() for gap in coverage
            )
        output.frames.extend(frames)

        selected = max(payloads, key=lambda p: p.get("transitions", 0))
        payload = table_payload(
            ctx=ctx,
            analysis="g1_monitor_occupancy",
            run_id=run.run_id,
            frames=frames,
            coverage=coverage,
            metadata={
                "selected_transitions": selected.get("transitions"),
                "schema": selected.get("schema_version"),
                "payload_count": len(payloads),
            },
            inputs=inputs,
            row_refs=refs,
        )
        output.tables.append(
            TableArtifact(
                artifact_id="monitor-occupancy",
                payload=payload,
                csv_rows=[frame.to_dict() for frame in frames],
                run_id=run.run_id,
            )
        )

        output.figures.append(
            FigureArtifact(
                artifact_id="monitor-occupancy",
                ext="png",
                render=lambda path, _p=selected: _render_occupancy(_p, path),
                run_id=run.run_id,
            )
        )
        produced = True

    if not produced:
        output.status = "unavailable"
        output.reason = "no run carries a monitor payload"
    return output


def _monitor_payloads(
    ctx: AnalysisContext, run: Any
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    payloads: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []
    refs: list[dict[str, Any]] = []
    warnings: list[str] = []
    for source in run.sources:
        if source.kind != "eval_json":
            continue
        if source.schema not in MONITOR_SCHEMAS:
            continue
        result = _adapter_result(ctx, run, source.source_id)
        asset = result.typed_assets.get(MONITOR_ASSET) if result is not None else None
        if asset is None:
            warnings.append(
                f"run {run.run_id}: monitor-schema source {source.source_id!r} "
                f"exposes no typed_assets[{MONITOR_ASSET!r}]"
            )
            continue
        if isinstance(asset, dict):
            payloads.append(asset)
        elif isinstance(asset, list):
            payloads.extend(item for item in asset if isinstance(item, dict))
        if result is not None:
            inputs.extend(result.inputs or [])
            refs.extend(result.raw_row_refs or [])
    return payloads, inputs, refs, warnings


def _grid_of(payload: dict[str, Any], key: str) -> list[list[int]] | None:
    matrix = payload.get(key)
    if not isinstance(matrix, list) or not matrix:
        return None
    grid: list[list[int]] = []
    for row in matrix:
        if not isinstance(row, list):
            return None
        cells: list[int] = []
        for cell in row:
            if not isinstance(cell, int) or isinstance(cell, bool) or cell < 0:
                return None
            cells.append(cell)
        grid.append(cells)
    return grid


def _payload_frames(
    ctx: AnalysisContext, run: Any, payload: dict[str, Any], profile: Any
) -> tuple[list[Any], list[Any]]:
    frames: list[MetricFrame] = []
    coverage: list[CoverageGap] = []
    transitions = payload.get("transitions")
    if not isinstance(transitions, (int, float)) or isinstance(transitions, bool):
        return frames, coverage
    source = _grid_of(payload, "source_occupancy")
    sampled = _grid_of(payload, "sampled_occupancy")
    if source is None or sampled is None:
        coverage.append(
            make_gap(
                run,
                None,
                "monitor:occupancy",
                "transitions",
                float(transitions),
                "payload lacks integer source_occupancy/sampled_occupancy matrices",
                raw_key="monitor_current",
            )
        )
        return frames, coverage
    rows, columns = len(source), len(source[0])
    expected = profile.terrain_grid or (rows, columns)
    if (rows, columns) != expected:
        raise ProfileConflictError(
            f"monitor grid {(rows, columns)} contradicts profile "
            f"{profile.profile_id} terrain grid {expected}"
        )

    def total(grid: list[list[int]]) -> int:
        return sum(sum(row) for row in grid)

    for name, grid in (("source", source), ("sampled", sampled)):
        frames.append(
            make_frame(
                ctx,
                run,
                None,
                raw_key=f"monitor:{name}_occupancy",
                canonical_metric=f"monitor:{name}_occupancy_total",
                value=float(total(grid)),
                unit="cells",
                aggregation="count",
                axis_kind="transitions",
                axis_value=float(transitions),
                statistic="sum",
                derived={"grid": [rows, columns]},
            )
        )
        for r, row in enumerate(grid):
            frames.append(
                make_frame(
                    ctx,
                    run,
                    None,
                    raw_key=f"monitor:{name}_row:{r}",
                    canonical_metric=f"monitor:{name}_row_occupancy",
                    value=float(sum(row)),
                    unit="cells",
                    aggregation="count",
                    axis_kind="transitions",
                    axis_value=float(transitions),
                    statistic="sum",
                    terrain_row=r,
                )
            )
        for c in range(columns):
            column_total = sum(grid[r][c] for r in range(rows))
            frames.append(
                make_frame(
                    ctx,
                    run,
                    None,
                    raw_key=f"monitor:{name}_col:{c}",
                    canonical_metric=f"monitor:{name}_column_occupancy",
                    value=float(column_total),
                    unit="cells",
                    aggregation="count",
                    axis_kind="transitions",
                    axis_value=float(transitions),
                    statistic="sum",
                    terrain_family=None,  # the payload declares no column->family map
                )
            )
    return frames, coverage


def _render_occupancy(payload: dict[str, Any], path: Any) -> None:
    """The legacy monitor content as PNG: exact source occupancy beside the
    allocated sample, same layout and shading as _write_monitor_svg."""
    plt = figures.mpl()
    source = payload.get("source_occupancy")
    sampled = payload.get("sampled_occupancy")
    fig = plt.figure(figsize=(9, 5), dpi=100)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 900)
    ax.set_ylim(500, 0)  # SVG-style y-down pixel space
    ax.axis("off")

    def text(x, y, s, *, size=13, weight="normal", color="#000"):
        ax.text(
            x,
            y,
            s,
            fontsize=size * 0.75,
            fontweight=weight,
            color=color,
            family="sans-serif",
            va="baseline",
        )

    text(24, 28, "monitor_current", size=20, weight="bold")
    text(
        24,
        50,
        "Monitoring-only: exact live source occupancy versus allocated 100-episode sample",
    )
    cell, origin_y = 18, 95
    matrices = [
        ("Exact source occupancy", source, 40),
        ("Allocated sample (N=100)", sampled, 500),
    ]
    for title, matrix, offset in matrices:
        if not isinstance(matrix, list) or not matrix:
            continue
        text(offset, 82, title, size=14, weight="bold")
        maximum = max(max(row) for row in matrix) or 1
        for r, row in enumerate(matrix):
            for c, value in enumerate(row):
                shade = int(245 - 180 * float(value) / maximum)
                ax.add_patch(
                    plt.Rectangle(
                        (offset + c * cell, origin_y + r * cell),
                        cell - 1,
                        cell - 1,
                        facecolor=(shade / 255, shade / 255, 1.0),
                        edgecolor="none",
                    )
                )
        text(offset, origin_y + 10 * cell + 22, "row ↓ / column →", size=11)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
