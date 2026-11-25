"""ppo_training_curves: RSL-RL training telemetry for PPO-vs-PPO comparisons.

Reads TensorBoard event files (source kind tfevents) written by RSL-RL runs
and plots the fixed panel set — Train/*, Metrics/twist/*, Curriculum/
terrain_levels — with one colour per run identity. The axis is the recorded
trainer step, never relabelled as transitions. TruDi training keys differ,
so they are never mixed into these panels: the panels are exact-tag, and a
run whose series carries TruDi trainer keys gets a naming warning instead of
a pooled curve.
"""

from __future__ import annotations

import math
from typing import Any

from .. import figures
from ..errors import UnavailableError
from ..metrics import MetricFrame
from .base import (
    AnalysisContext,
    AnalysisOutput,
    FigureArtifact,
    TableArtifact,
    make_frame,
    merge_run_series,
    table_payload,
)

SERIES_KINDS = ("tfevents",)

# Diagnostic TruDi trainer keys that must never enter a PPO training panel.
TRUDI_TRAINER_PREFIXES = ("env/Episode_Reward/", "family/", "term/")


def run(ctx: AnalysisContext) -> AnalysisOutput:
    """Fixed-panel training curves from tfevents sources.

    Outputs: one ppo-training-curves JSON table (required) and one PNG
    (required). Panels without data print "no recorded values"; the caption
    names every tag no run recorded.
    """
    output = AnalysisOutput(analysis="ppo_training_curves")
    curves: dict[str, dict[str, tuple[list[float], list[float]]]] = {}
    colours_input: list[str] = []
    trudi_runs: list[str] = []
    missing_tags = {tag for tag, _title, _unit in figures.TRAINING_PANELS}
    table_frames: list[MetricFrame] = []

    for run_record in ctx.runs:
        merged = merge_run_series(ctx, run_record, SERIES_KINDS)
        if merged is None:
            continue
        run_id = run_record.run_id
        colours_input.append(run_id)
        trudi_keys = sorted(
            {key for key in merged["series"] if key.startswith(TRUDI_TRAINER_PREFIXES)}
        )
        if trudi_keys:
            trudi_runs.append(run_id)
            output.warnings.append(
                f"run {run_id}: TruDi training keys present ({trudi_keys[0]}, …); "
                "they are excluded from PPO training panels"
            )
        for tag, _title, _unit in figures.TRAINING_PANELS:
            values = merged["series"].get(tag)
            if values is None:
                continue
            missing_tags.discard(tag)
            finite = [
                (index, float(value))
                for index, value in enumerate(values)
                if value is not None and math.isfinite(float(value))
            ]
            if not finite:
                continue
            xs = [float(merged["axis_values"][index]) for index, _value in finite]
            ys = [value for _index, value in finite]
            curves.setdefault(tag, {})[run_id] = (xs, ys)
            for index, value in finite:
                table_frames.append(
                    make_frame(
                        ctx,
                        run_record,
                        _source_id_for(merged, index),
                        raw_key=tag,
                        canonical_metric=tag,
                        value=value,
                        unit=_unit,
                        aggregation="mean",
                        axis_kind="step",
                        axis_value=float(merged["axis_values"][index]),
                        statistic="raw",
                        segment_id=merged["segments"][index],
                    )
                )

    if not colours_input:
        raise UnavailableError(
            "no run has a tfevents source with a series asset; PPO training "
            "curves need RSL-RL event files"
        )
    try:
        colours = figures.stable_colours(colours_input)
    except ValueError as error:
        raise UnavailableError(str(error)) from error

    panels: list[tuple[str, str, dict[str, tuple[list[float], list[float]]]]] = [
        (tag, title, curves.get(tag, {}))
        for tag, title, _unit in figures.TRAINING_PANELS
    ]
    caption_parts = [
        "PPO training telemetry (diagnostic) · axis: trainer step, not transitions."
    ]
    if missing_tags:
        caption_parts.append(
            "No run recorded: " + ", ".join(sorted(missing_tags)) + "."
        )
    if trudi_runs:
        caption_parts.append(
            "TruDi training keys are excluded: " + ", ".join(sorted(trudi_runs)) + "."
        )

    output.figures.append(
        FigureArtifact(
            artifact_id="ppo-training-curves",
            ext="png",
            render=lambda path: figures.training_curves_figure(
                panels,
                colours,
                suptitle="PPO training curves",
                caption=" ".join(caption_parts),
                out=path,
            ),
        )
    )
    payload = table_payload(
        ctx=ctx,
        analysis="ppo_training_curves",
        run_id=None,
        run_ids=sorted(colours_input),
        frames=table_frames,
        metadata={
            "axis": "step",
            "panels": [tag for tag, _title, _unit in figures.TRAINING_PANELS],
            "missing_tags": sorted(missing_tags),
            "excluded_trudi_runs": sorted(trudi_runs),
            "colours": colours,
        },
    )
    output.tables.append(
        TableArtifact(
            artifact_id="ppo-training-curves",
            payload=payload,
            csv_rows=[frame.to_dict() for frame in table_frames],
        )
    )
    output.frames = table_frames
    return output


def _source_id_for(merged: dict[str, Any], index: int) -> str | None:
    """The source id that owns one merged row, for frame lineage."""
    sources = merged.get("sources") or []
    if index < len(sources):
        return str(sources[index])
    return None
