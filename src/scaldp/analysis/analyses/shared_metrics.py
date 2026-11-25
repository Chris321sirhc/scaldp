"""shared_metrics: the same figure set for every metric a set of runs shares.

Panel vocabulary and order are fixed: the canonical comparability table
(docs/reference/logging-authority.md) plus the stratified efficiencies
(trudi/stratified.py). Nothing outside the two vocabularies is plotted and
nothing is invented. Runs are grouped by protocol — environment profile,
condition, declared protocol id, episode count — so different evaluation
protocols never share an axis unlabelled: they become separately labelled
figures. The panel set of one group is the intersection of the metrics its
runs actually recorded; a run without a panelled metric shows "unavailable"
in its slot, never a zero.

Colours are derived from run identity (not input order), so a run keeps its
colour across every figure this analysis writes.

EF6b adds the managed vocabulary (`managed_grid` sources): the evaluator's
versioned metrics under their own names, never mapped onto a legacy panel.
Managed frames always carry a condition fingerprint, so a managed group never
shares an axis with a legacy group, and different sensors stay separate panels.
Their trial-CI frames enter the table, not the plotted means.
"""

from __future__ import annotations

import re
from typing import Any

from .. import figures
from ..errors import UnavailableError
from ..metrics import AdapterResult, CoverageGap, MetricFrame
from .base import (
    AnalysisContext,
    AnalysisOutput,
    FigureArtifact,
    TableArtifact,
    make_gap,
    table_payload,
)

# Evaluation adapters whose frames count as run evidence here.
EVAL_SOURCE_KINDS = ("eval_json", "ppo_eval_json", "managed_grid")

# (canonical metric, panel label, unit). Order is the panel order of every
# figure; units are the adapters' canonical unit strings, verbatim.
PANEL_METRICS: tuple[tuple[str, str, str], ...] = (
    ("return", "Episode return", "episode_return"),
    ("episode_length", "Mean episode length", "steps"),
    ("episode_length_max", "Max episode length", "steps"),
    ("fall_rate", "Fall rate", "fraction"),
    ("terminated_fraction", "Terminated fraction", "fraction"),
    ("tracking_error_xy", "Velocity tracking error (xy)", "m_per_s"),
    ("tracking_error_yaw", "Velocity tracking error (yaw)", "rad/s"),
    ("path_efficiency", "Path efficiency", "fraction"),
    ("displacement_efficiency", "Displacement efficiency", "fraction"),
    ("command_progress", "Command progress", "m"),
    ("command_progress_efficiency", "Command-progress efficiency", "fraction"),
)
LEGACY_PANEL_KEYS = frozenset(key for key, _label, _unit in PANEL_METRICS)

# Managed evaluator vocabulary (analysis/adapters/managed_grid.py), units
# verbatim from the evaluator. Appended after the legacy panels.
MANAGED_PANEL_METRICS: tuple[tuple[str, str, str], ...] = (
    ("task_return_v1", "Task return (v1)", "native_reward"),
    ("survived_to_horizon_v1", "Survived to horizon (v1)", "fraction"),
    ("survival_seconds_v1", "Survival time (v1)", "s"),
    ("fall_v1", "Fall fraction (v1)", "episode_fraction"),
    ("tracking_xy_v1", "Planar velocity error (v1)", "m/s"),
    ("tracking_yaw_v1", "Yaw-rate error (v1)", "rad/s"),
    ("travel_v1/path_length", "Path length (v1)", "m"),
    ("travel_v1/displacement", "Displacement (v1)", "m"),
    ("travel_v1/straightness", "Straightness (v1)", "ratio"),
    ("travel_v1/commanded_path", "Commanded path (v1)", "m"),
    ("travel_v1/path_efficiency", "Path efficiency (v1)", "ratio"),
    ("travel_v1/displacement_efficiency", "Displacement efficiency (v1)", "ratio"),
    ("travel_v1/command_progress", "Command progress (v1)", "m"),
    (
        "travel_v1/command_progress_efficiency",
        "Command-progress efficiency (v1)",
        "ratio",
    ),
)
MANAGED_PANEL_KEYS = frozenset(key for key, _label, _unit in MANAGED_PANEL_METRICS)
PANEL_METRICS = PANEL_METRICS + MANAGED_PANEL_METRICS
PANEL_KEYS = LEGACY_PANEL_KEYS | MANAGED_PANEL_KEYS

# Managed trial-CI bounds: tabled with their provenance, never plotted as means.
CI_STATISTICS = ("ci95_low", "ci95_high")


def _sanitize_part(value: Any) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    return cleaned or "x"


def _is_std(frame: MetricFrame) -> bool:
    return frame.statistic == "std" or frame.aggregation == "std"


def _is_ci(frame: MetricFrame) -> bool:
    return frame.statistic in CI_STATISTICS


def _collect_frames(ctx: AnalysisContext) -> dict[str, list[MetricFrame]]:
    """Every canonical panel-vocabulary frame per run, from both evaluation
    adapters. Analyses are pure over prepared evidence; nothing is re-read."""
    collected: dict[str, list[MetricFrame]] = {}
    for run in ctx.runs:
        frames: list[MetricFrame] = []
        for source in run.sources:
            if source.kind not in EVAL_SOURCE_KINDS:
                continue
            result = ctx.prepared.get(run.run_id, {}).get(source.source_id)
            if not isinstance(result, AdapterResult):
                continue
            frames.extend(
                frame for frame in result.frames if frame.canonical_metric in PANEL_KEYS
            )
        collected[run.run_id] = frames
    return collected


def _episode_count(frames: list[MetricFrame]) -> int | None:
    for frame in frames:
        if frame.sample_count is not None:
            return int(frame.sample_count)
    return None


def _frames_fingerprint(frames: list[MetricFrame]) -> str | None:
    """The condition fingerprint shared by these frames, when they carry one."""
    for frame in frames:
        if frame.condition_fingerprint:
            return frame.condition_fingerprint
    return None


def _groups(
    ctx: AnalysisContext, collected: dict[str, list[MetricFrame]]
) -> dict[tuple[Any, ...], dict[str, list[MetricFrame]]]:
    """Protocol groups: (env_profile, task_id, condition, declared
    protocol_id, episodes) -> run_id -> frames. Headline conditions and
    stratified rows never share a group; a declared run protocol_id
    (run.raw) participates too, so runs evaluated under different protocols
    split apart.

    AZ WP-Q1: the condition component of the key is the record's
    condition_fingerprint when the producer wrote one -- the same protocol
    overlays whatever label each family published it under -- and the
    condition label when it did not, which keeps every historical record on
    today's label split."""
    groups: dict[tuple[Any, ...], dict[str, list[MetricFrame]]] = {}
    for run in ctx.runs:
        frames = collected.get(run.run_id) or []
        if not frames:
            continue
        by_condition: dict[str | None, list[MetricFrame]] = {}
        for frame in frames:
            by_condition.setdefault(frame.condition_id, []).append(frame)
        declared = run.raw.get("protocol_id") if isinstance(run.raw, dict) else None
        for condition, condition_frames in by_condition.items():
            fingerprint = _frames_fingerprint(condition_frames)
            group_condition = fingerprint or (condition or "headline")
            key = (
                run.env_profile,
                run.task_id,
                group_condition,
                declared if isinstance(declared, str) else None,
                _episode_count(condition_frames),
            )
            groups.setdefault(key, {})[run.run_id] = condition_frames
    return groups


def _mean_frames(frames: list[MetricFrame]) -> list[MetricFrame]:
    return [frame for frame in frames if not _is_std(frame) and not _is_ci(frame)]


def _final_value(
    frames_at_final: list[MetricFrame], std_frame: MetricFrame | None
) -> tuple[float | None, float | None, float | None]:
    """Final value and spread at one checkpoint. Stratified rows spread over
    their min–max with the mean drawn; headline values spread over ±1 SD
    when the record carries a return std. Nothing is invented otherwise."""
    means = _mean_frames(frames_at_final)
    if not means:
        return None, None, None
    if len(means) > 1 or means[0].terrain_row is not None:
        values = [float(frame.value) for frame in means]
        return sum(values) / len(values), min(values), max(values)
    value = float(means[0].value)
    if std_frame is not None:
        std = float(std_frame.value)
        return value, value - std, value + std
    return value, None, None


def run(ctx: AnalysisContext) -> AnalysisOutput:
    """Comparable figures for the metrics the selected runs share.

    Outputs per protocol group: a final-value PNG (required), a checkpoint-
    curve PNG (optional; only when a run has more than one checkpoint), and
    one analysis-metrics/v1 table (JSON + CSV) carrying every plotted number
    with its provenance through the runner.
    """
    output = AnalysisOutput(analysis="shared_metrics")
    collected = _collect_frames(ctx)
    contributing = sorted(run_id for run_id, frames in collected.items() if frames)
    if not contributing:
        raise UnavailableError(
            "no run contributed canonical evaluation frames "
            "(eval_json or ppo_eval_json sources)"
        )
    try:
        colours = figures.stable_colours(contributing)
    except ValueError as error:
        raise UnavailableError(str(error)) from error

    output.metadata["run_ids"] = contributing
    output.metadata["colours"] = colours
    groups = _groups(ctx, collected)
    group_records: list[dict[str, Any]] = []
    all_frames: list[MetricFrame] = []
    all_gaps: list[CoverageGap] = []
    all_inputs: list[dict[str, Any]] = []
    all_refs: list[dict[str, Any]] = []

    for key in sorted(groups, key=lambda item: tuple(str(part) for part in item)):
        env_profile, task_id, condition, protocol_id, episodes = key
        members = groups[key]
        group_run_ids = sorted(members)
        labels = {
            run.run_id: run.label for run in ctx.runs if run.run_id in group_run_ids
        }

        # run_id -> canonical -> axis -> frames at that checkpoint
        per_run: dict[str, dict[str, dict[float, list[MetricFrame]]]] = {}
        std_at: dict[str, dict[float, MetricFrame]] = {}
        for run_id in group_run_ids:
            for frame in members[run_id]:
                if _is_ci(frame):
                    all_frames.append(frame)
                    continue
                if _is_std(frame):
                    std_at.setdefault(run_id, {})[float(frame.axis_value)] = frame
                    continue
                per_run.setdefault(run_id, {}).setdefault(
                    frame.canonical_metric, {}
                ).setdefault(float(frame.axis_value), []).append(frame)
                all_frames.append(frame)

        # Panel set: the intersection of what this group's runs recorded.
        available = {run_id: set(metrics) for run_id, metrics in per_run.items()}
        panels = [
            (canonical, label, unit)
            for canonical, label, unit in PANEL_METRICS
            if available and all(canonical in available[run_id] for run_id in available)
        ]
        # A group excludes only from its own vocabulary, so legacy groups
        # keep their pre-EF6b exclusion lists.
        vocabulary = (
            MANAGED_PANEL_KEYS
            if any(metrics & MANAGED_PANEL_KEYS for metrics in available.values())
            else LEGACY_PANEL_KEYS
        )
        excluded = sorted(vocabulary - {panel[0] for panel in panels})

        episodes_label = (
            f"{episodes} episodes" if episodes else "episode count not recorded"
        )
        protocol_label = f"{task_id} · {condition} · {episodes_label}"
        if protocol_id:
            protocol_label = (
                f"{task_id} · {condition} · protocol {protocol_id} · {episodes_label}"
            )
        suptitle = f"Shared metrics — {env_profile} — {protocol_label}"
        caption = (
            "Exploratory comparison. Panels are the intersection of the runs' recorded "
            "canonical metrics and stratified efficiencies; runs without a value show "
            '"unavailable". Different protocols are separate figures.'
        )
        group_slug = "--".join(
            _sanitize_part(part)
            for part in (
                env_profile,
                task_id,
                condition,
                protocol_id or "default",
                episodes or "unknown-episodes",
            )
        )

        final_panels: list[dict[str, Any]] = []
        curve_panels: list[dict[str, Any]] = []
        multi_checkpoint = False
        # Each run's final checkpoint: the latest axis it recorded in this
        # group. A panelled metric without a value there shows "unavailable"
        # — the metric stopped being recorded before the run ended.
        final_axis: dict[str, float] = {}
        for run_id in group_run_ids:
            axes = [
                axis for metrics in per_run.get(run_id, {}).values() for axis in metrics
            ]
            if axes:
                final_axis[run_id] = max(axes)
        for canonical, label, unit in panels:
            final_runs: list[
                tuple[str, str, float | None, float | None, float | None]
            ] = []
            curve_runs: list[tuple[str, str, list[float], list[float]]] = []
            for run_id in group_run_ids:
                checkpoints = per_run.get(run_id, {}).get(canonical, {})
                if not checkpoints:
                    final_runs.append((run_id, labels[run_id], None, None, None))
                    curve_runs.append((run_id, labels[run_id], [], []))
                    all_gaps.append(
                        make_gap(
                            next(run for run in ctx.runs if run.run_id == run_id),
                            None,
                            canonical,
                            "transitions",
                            final_axis.get(run_id),
                            f"metric not recorded for this run under {condition}",
                        )
                    )
                    continue
                run_final = final_axis.get(run_id)
                value: float | None = None
                lo: float | None = None
                hi: float | None = None
                if run_final is not None and run_final in checkpoints:
                    value, lo, hi = _final_value(
                        checkpoints[run_final], std_at.get(run_id, {}).get(run_final)
                    )
                else:
                    all_gaps.append(
                        make_gap(
                            next(run for run in ctx.runs if run.run_id == run_id),
                            None,
                            canonical,
                            "transitions",
                            run_final,
                            "metric not recorded at the run's final checkpoint; "
                            "the curve keeps the checkpoints that were recorded",
                        )
                    )
                ordered = sorted(checkpoints)
                multi_checkpoint = multi_checkpoint or len(ordered) >= 2
                curve_runs.append(
                    (
                        run_id,
                        labels[run_id],
                        [axis / 1e6 for axis in ordered],
                        [
                            sum(float(f.value) for f in checkpoints[axis])
                            / len(checkpoints[axis])
                            for axis in ordered
                        ],
                    )
                )
                final_runs.append((run_id, labels[run_id], value, lo, hi))
            final_panels.append(
                {
                    "key": canonical,
                    "label": label,
                    "unit": unit,
                    "runs": final_runs,
                }
            )
            curve_panels.append(
                {
                    "key": canonical,
                    "label": label,
                    "unit": unit,
                    "runs": curve_runs,
                }
            )

        output.figures.append(
            FigureArtifact(
                artifact_id="shared-metrics-final",
                ext="png",
                render=lambda path,
                _panels=final_panels,
                _title=suptitle,
                _caption=caption: figures.final_panels_figure(
                    _panels,
                    colours,
                    suptitle=_title,
                    caption=_caption,
                    out=path,
                ),
                run_id=None,
                condition=group_slug,
            )
        )
        if multi_checkpoint:
            output.figures.append(
                FigureArtifact(
                    artifact_id="shared-metrics-curves",
                    ext="png",
                    render=lambda path,
                    _panels=curve_panels,
                    _title=suptitle,
                    _caption=caption: figures.metric_curves_figure(
                        _panels,
                        colours,
                        suptitle=_title,
                        caption=_caption,
                        out=path,
                    ),
                    run_id=None,
                    condition=group_slug,
                )
            )
        else:
            output.metadata.setdefault("optional_unavailable", []).append(
                {
                    "artifact_id": "shared-metrics-curves",
                    "condition": group_slug,
                    "reason": "no run has more than one checkpoint",
                }
            )

        group_records.append(
            {
                "env_profile": env_profile,
                "task_id": task_id,
                "condition": condition,
                "protocol_id": protocol_id,
                "episodes": episodes,
                "run_ids": group_run_ids,
                "panels": [panel[0] for panel in panels],
                "excluded_metrics": excluded,
                "protocol_label": protocol_label,
                # AZ WP-Q1 provenance: the fingerprint this group overlays by
                # (None for historical, label-split groups) and the condition
                # labels its members published under.
                "condition_fingerprint": _frames_fingerprint(
                    [frame for frames in members.values() for frame in frames]
                ),
                "condition_labels": sorted(
                    {
                        str(frame.condition_id) if frame.condition_id else "headline"
                        for frames in members.values()
                        for frame in frames
                    }
                ),
            }
        )

    # AZ WP-Q1: when a protocol bucket (same env, task, declared protocol and
    # episode count) splits into several groups whose fingerprints disagree,
    # the split is a fingerprint mismatch, not a silent separation. Historical
    # buckets -- no fingerprint anywhere -- split by label as they always did
    # and carry no note.
    fingerprint_notes: list[dict[str, Any]] = []
    protocol_buckets: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for record in group_records:
        protocol_buckets.setdefault(
            (
                record["env_profile"],
                record["task_id"],
                record["protocol_id"],
                record["episodes"],
            ),
            [],
        ).append(record)
    for bucket in protocol_buckets.values():
        if len(bucket) < 2:
            continue
        fingerprints = {record["condition_fingerprint"] for record in bucket}
        if len(fingerprints) < 2:
            continue
        fingerprint_notes.append(
            {
                "note": "fingerprint mismatch",
                "env_profile": bucket[0]["env_profile"],
                "task_id": bucket[0]["task_id"],
                "protocol_id": bucket[0]["protocol_id"],
                "episodes": bucket[0]["episodes"],
                "groups": [
                    {
                        "condition": record["condition"],
                        "condition_fingerprint": record["condition_fingerprint"],
                        "condition_labels": record["condition_labels"],
                        "run_ids": record["run_ids"],
                    }
                    for record in bucket
                ],
            }
        )

    inputs, refs = _provenance(ctx)
    all_inputs.extend(inputs)
    all_refs.extend(refs)
    payload = table_payload(
        ctx=ctx,
        analysis="shared_metrics",
        run_id=None,
        run_ids=contributing,
        frames=all_frames,
        coverage=all_gaps,
        metadata={
            "groups": group_records,
            "colours": colours,
            **(
                {"fingerprint_mismatch": fingerprint_notes} if fingerprint_notes else {}
            ),
        },
        inputs=all_inputs,
        row_refs=all_refs,
    )
    output.tables.append(
        TableArtifact(
            artifact_id="shared-metrics",
            payload=payload,
            csv_rows=[frame.to_dict() for frame in all_frames],
        )
    )
    output.frames = all_frames
    if all_gaps:
        output.metadata["coverage"] = [gap.to_dict() for gap in all_gaps]
    return output


def _provenance(
    ctx: AnalysisContext,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Hashed input identities and raw row refs of every contributing
    evaluation source, for the table's provenance block."""
    inputs: list[dict[str, Any]] = []
    refs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for run in ctx.runs:
        for source in run.sources:
            if source.kind not in EVAL_SOURCE_KINDS or source.source_id in seen:
                continue
            seen.add(source.source_id)
            result = ctx.prepared.get(run.run_id, {}).get(source.source_id)
            if not isinstance(result, AdapterResult):
                continue
            inputs.extend(result.inputs or [])
            refs.extend(result.raw_row_refs or [])
    return inputs, refs
