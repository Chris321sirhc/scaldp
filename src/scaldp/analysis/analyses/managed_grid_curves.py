"""managed_grid_curves (F10): managed checkpoint-grid curves per thesis cell.

Context for the training shape, not verdict data. Input is the verified
`managed_grid` asset; each point is the condition's declared-row-weight
aggregate at one checkpoint (`managed_grid_tables.aggregate_lines`, the same
reduction λ selection reads). A refused aggregate (absent row, null mean) is
no point: the curve has a gap there, and the table keeps the refusal reason.
Per-seed lines stay visible; the thick line is seed-IQM at checkpoints every
seed of the group scored. The evaluator's trial CI is trial uncertainty only
and is not drawn.
"""

from __future__ import annotations

from typing import Any

from ..errors import UnavailableError
from ..metrics import AdapterResult
from .. import figures
from .base import AnalysisContext, AnalysisOutput, TableArtifact, table_payload
from .managed_grid_tables import aggregate_lines
from .thesis_common import (
    STUDENT_TITLE,
    add_figure,
    cell_of,
    runs_by_student,
    seed_iqm_curve,
)

PANELS: tuple[tuple[str, str, str], ...] = (
    ("task_return_v1", "Task return (managed eval)", "native reward"),
    ("survived_to_horizon_v1", "Survived to horizon", "fraction"),
    ("fall_v1", "Fall", "episode fraction"),
    ("tracking_xy_v1", "Linear velocity tracking error", "m/s"),
)


def _grid(ctx: AnalysisContext, run: Any) -> tuple[Any, AdapterResult] | None:
    for source in run.sources:
        if source.kind != "managed_grid":
            continue
        result = ctx.prepared.get(run.run_id, {}).get(source.source_id)
        if isinstance(result, AdapterResult) and "managed_grid" in result.typed_assets:
            return source, result
    return None


def run(ctx: AnalysisContext) -> AnalysisOutput:
    output = AnalysisOutput(analysis="managed_grid_curves")
    condition = ctx.parameters.get("condition") or "mixed"
    lines_by_run: dict[str, list[dict[str, Any]]] = {}
    inputs: list[dict[str, Any]] = []
    refs: list[dict[str, Any]] = []
    for run_record in ctx.runs:
        found = _grid(ctx, run_record)
        if found is None:
            output.warnings.append(
                f"run {run_record.run_id!r} has no verified managed grid"
            )
            continue
        source, result = found
        lines = [
            line
            for line in aggregate_lines(
                run_record, source, result.typed_assets["managed_grid"]
            )
            if line["condition"] == condition
        ]
        lines_by_run[run_record.run_id] = lines
        inputs.extend(result.inputs)
        refs.extend(result.raw_row_refs)
    if not lines_by_run:
        raise UnavailableError("no run carries a verified managed grid")
    rows: list[dict[str, Any]] = []
    for student, groups in runs_by_student(ctx).items():
        panels = []
        for metric, title, unit in PANELS:
            panel_groups = []
            for group, runs in groups.items():
                seeds, raw = [], []
                for run_record in runs:
                    if run_record.run_id not in lines_by_run:
                        continue
                    points = sorted(
                        (line["transitions"], line["equal_row_mean"])
                        for line in lines_by_run[run_record.run_id]
                        if line["metric"] == metric and line["state"] == "complete"
                    )
                    xs = [float(x) for x, _ in points]
                    ys = [float(y) for _, y in points]
                    raw.append((xs, ys))
                    seeds.append(
                        (cell_of(run_record)["label"], [x / 1e6 for x in xs], ys)
                    )
                agg_xs, agg_ys, counts = seed_iqm_curve(raw)
                for x, y, n in zip(agg_xs, agg_ys, counts):
                    rows.append(
                        {
                            "student": student,
                            "group": group,
                            "run_id": None,
                            "label": f"{group} seed-IQM",
                            "condition": condition,
                            "metric": metric,
                            "unit": unit,
                            "transitions": int(x),
                            "value": y,
                            "n_seeds": n,
                            "state": "seed_iqm",
                            "reason": None,
                        }
                    )
                panel_groups.append(
                    {
                        "group": group,
                        "seeds": seeds,
                        "aggregate": ([x / 1e6 for x in agg_xs], agg_ys)
                        if agg_xs
                        else None,
                    }
                )
            panels.append({"title": title, "unit": unit, "groups": panel_groups})
        for runs in groups.values():
            for run_record in runs:
                for line in lines_by_run.get(run_record.run_id, []):
                    if line["metric"] not in {metric for metric, _t, _u in PANELS}:
                        continue
                    rows.append(
                        {
                            "student": student,
                            "group": cell_of(run_record)["group"],
                            "run_id": run_record.run_id,
                            "label": cell_of(run_record)["label"],
                            "condition": condition,
                            "metric": line["metric"],
                            "unit": line["unit"],
                            "transitions": line["transitions"],
                            "value": line["equal_row_mean"],
                            "n_seeds": 1,
                            "state": line["state"],
                            "reason": line["reason"],
                        }
                    )
        colours = figures.stable_colours(list(groups))
        title = f"Managed checkpoint grid, {condition} — {STUDENT_TITLE[student]}"
        caption = (
            "Declared-row-weight aggregate per checkpoint; thin lines are seeds, thick is "
            "seed-IQM. Training-shape context, not the verdict figure (F1)."
        )

        def render(out, panels=panels, colours=colours, title=title, caption=caption):
            figures.seed_group_curves_figure(
                panels, colours, suptitle=title, caption=caption, out=out, columns=2
            )

        add_figure(output, "grid-curves", student, render)
    refused = [row for row in rows if row["state"] == "refused"]
    if refused:
        output.warnings.append(
            f"{len(refused)} grid point(s) refused; see their reason column"
        )
    payload = table_payload(
        ctx=ctx,
        analysis="managed_grid_curves",
        run_id=None,
        run_ids=sorted(lines_by_run),
        frames=[],
        metadata={
            "rows": rows,
            "condition": condition,
            "estimate": "declared row weights over the condition's declared rows",
            "aggregate": "seed-iqm/v1 at checkpoints every seed of the group scored",
        },
        inputs=inputs,
        row_refs=refs,
    )
    output.tables.append(
        TableArtifact(artifact_id="grid-curves", payload=payload, csv_rows=rows)
    )
    return output
