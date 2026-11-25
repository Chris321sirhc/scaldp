from __future__ import annotations

from typing import Any

from ..errors import UnavailableError
from ..metrics import CoverageGap, MetricFrame
from .base import (
    EPISODE_S,
    AnalysisContext,
    AnalysisOutput,
    FigureArtifact,
    TableArtifact,
    artifact_filename,
    env_term_names,
    make_frame,
    make_gap,
    milestone_indices,
    per_step_term_arrays,
    require_series,
    series_column,
    table_payload,
)
from .. import figures
from ..figures import PALETTE


def run(ctx: AnalysisContext) -> AnalysisOutput:
    """Producer-weighted signed reward terms with declared time
    normalization.

    Per-step conversion for Episode_Reward/* episode sums:
    value * episode_seconds / episode_length_mean (the declared mapping; the
    weight is never applied twice). Absolute share is
    abs(term) / sum_i abs(term_i) over one aggregation window, labeled with
    its denominator, unavailable for a zero denominator. Never a percentage
    of a cancellation-prone signed sum. Episode task return and matching
    return are not split from per-step means. Reward components are not
    actor-loss terms.

    Outputs: reward-terms JSON/CSV (required) and the positive/negative
    panels figure (optional).
    """
    params = ctx.parameters
    policy = params.get("milestone_policy") or ctx.options.milestone_policy
    milestones = params.get("milestones")
    normalization = params.get("normalization") or "per_step"
    if normalization != "per_step":
        # v1 declares per_step only; anything else is an invalid request.
        from ..errors import RequestError

        raise RequestError(
            f"unsupported normalization {normalization!r}; v1 declares 'per_step'"
        )

    output = AnalysisOutput(analysis="reward_composition")
    produced = False
    for run in ctx.runs:
        try:
            merged = require_series(ctx, run, ("trainer_log", "wandb_export"))
        except UnavailableError as error:
            output.warnings.append(str(error))
            output.metadata.setdefault("unavailable_runs", []).append(
                {"run_id": run.run_id, "reason": str(error)}
            )
            continue

        frames, coverage, warnings = _run_frames(ctx, run, merged, milestones, policy)
        output.frames.extend(frames)
        output.warnings.extend(warnings)
        if coverage:
            output.metadata.setdefault("coverage", []).extend(
                gap.to_dict() for gap in coverage
            )

        payload = table_payload(
            ctx=ctx,
            analysis="reward_composition",
            run_id=run.run_id,
            frames=frames,
            coverage=coverage,
            metadata={
                "milestone_policy": policy,
                "normalization": normalization,
                "share_mode": "absolute_gross",
                "episode_seconds": EPISODE_S,
                "milestones": [m for m in milestones] if milestones else None,
            },
            inputs=merged["inputs"],
            row_refs=merged["row_refs"],
        )
        output.tables.append(
            TableArtifact(
                artifact_id="reward-terms",
                payload=payload,
                csv_rows=[frame.to_dict() for frame in frames],
                run_id=run.run_id,
            )
        )

        panel = _reward_panels_figure(ctx, run, merged, milestones, policy)
        if panel is not None:
            output.figures.append(panel)
        else:
            output.metadata.setdefault("optional_unavailable", []).append(
                {
                    "run_id": run.run_id,
                    "artifact_id": "reward-panels",
                    "reason": "no env/Episode_Reward terms in the merged series",
                }
            )
        produced = True

    if not produced:
        output.status = "unavailable"
        output.reason = "no run produced a training series"
    return output


def _run_frames(
    ctx: AnalysisContext,
    run: Any,
    merged: dict[str, Any],
    milestones: list[Any] | None,
    policy: str,
) -> tuple[list[MetricFrame], list[CoverageGap], list[str]]:
    """Signed per-step term frames and absolute-share frames per milestone.

    Values at a milestone are the RAW recorded per-step values (no
    smoothing): the composition view, distinct from term_sizes' smoothed
    diagnostics.
    """
    import numpy as np

    axis = merged["axis_values"]
    warnings = list(merged["warnings"])
    terms = env_term_names(merged)
    term_arrays = per_step_term_arrays(merged, terms)
    scalars = (
        ("reward:task_reward", "task_reward_mean"),
        ("reward:matching_penalty", "matching_penalty_mean"),
        ("reward:shaped_reward", "shaped_reward_mean"),
    )

    frames: list[MetricFrame] = []
    coverage: list[CoverageGap] = []
    pairs = milestone_indices(axis, milestones, policy)

    def raw_at(arr: Any, index: int) -> float | None:
        value = float(arr[index])
        return value if np.isfinite(value) else None

    def emit_scalar(
        canonical: str, raw_key: str, arr: Any, index: int, requested: Any
    ) -> None:
        value = raw_at(arr, index)
        if value is None:
            coverage.append(
                make_gap(
                    run,
                    merged["sources"][index],
                    canonical,
                    merged["axis_kind"],
                    requested if requested is not None else axis[index],
                    "no finite value at the selected recorded step",
                    raw_key=raw_key,
                )
            )
            return
        derived = {"value_scope": "per_step_mean"}
        if requested is not None:
            derived["requested_milestone"] = requested
        frames.append(
            make_frame(
                ctx,
                run,
                merged["sources"][index],
                raw_key=raw_key,
                canonical_metric=canonical,
                value=value,
                unit="reward_per_step",
                aggregation="mean",
                axis_kind=merged["axis_kind"],
                axis_value=axis[index],
                segment_id=merged["segments"][index],
                statistic="mean",
                derived=derived,
            )
        )

    for requested, index in pairs:
        values: dict[str, float] = {}
        for term in terms:
            value = raw_at(term_arrays[term], index)
            if value is None:
                coverage.append(
                    make_gap(
                        run,
                        merged["sources"][index],
                        f"reward_term:{term}",
                        merged["axis_kind"],
                        requested if requested is not None else axis[index],
                        "no finite per-step value at the selected recorded step "
                        "(missing term or episode_length_mean)",
                        raw_key=f"env/Episode_Reward/{term}",
                    )
                )
                continue
            values[term] = value
            derived = {
                "normalization": "episode_sum * episode_seconds / episode_length_mean",
                "episode_seconds": EPISODE_S,
                "weight": "producer",
            }
            if requested is not None:
                derived["requested_milestone"] = requested
            frames.append(
                make_frame(
                    ctx,
                    run,
                    merged["sources"][index],
                    raw_key=f"env/Episode_Reward/{term}",
                    canonical_metric=f"reward_term:{term}",
                    value=value,
                    unit="reward_per_step",
                    aggregation="mean",
                    axis_kind=merged["axis_kind"],
                    axis_value=axis[index],
                    segment_id=merged["segments"][index],
                    statistic="mean",
                    derived=derived,
                )
            )

        # Absolute share over the same window's terms: abs(v_i) / sum_j |v_j|.
        # Never a share of the cancellation-prone signed sum.
        denominator = sum(abs(v) for v in values.values())
        window = requested if requested is not None else axis[index]
        if denominator == 0.0:
            for term in values:
                coverage.append(
                    make_gap(
                        run,
                        merged["sources"][index],
                        f"reward_share:{term}",
                        merged["axis_kind"],
                        window,
                        "zero denominator",
                        raw_key=f"env/Episode_Reward/{term}",
                    )
                )
        else:
            for term, value in values.items():
                derived = {
                    "denominator": "sum_abs_weighted_terms",
                    "denominator_value": denominator,
                }
                if requested is not None:
                    derived["requested_milestone"] = requested
                frames.append(
                    make_frame(
                        ctx,
                        run,
                        merged["sources"][index],
                        raw_key=f"env/Episode_Reward/{term}",
                        canonical_metric=f"reward_share:{term}",
                        value=abs(value) / denominator,
                        unit="share",
                        aggregation="share",
                        axis_kind=merged["axis_kind"],
                        axis_value=axis[index],
                        segment_id=merged["segments"][index],
                        statistic="share",
                        derived=derived,
                    )
                )

        for canonical, raw_key in scalars:
            emit_scalar(
                canonical, raw_key, series_column(merged, raw_key), index, requested
            )

    return frames, coverage, warnings


def _reward_panels_figure(
    ctx: AnalysisContext,
    run: Any,
    merged: dict[str, Any],
    milestones: list[Any] | None,
    policy: str,
) -> FigureArtifact | None:
    """Positive and negative term panels at the terminal milestone, per run."""
    terms = env_term_names(merged)
    if not terms:
        return None
    axis = merged["axis_values"]
    term_arrays = per_step_term_arrays(merged, terms)
    pairs = milestone_indices(axis, milestones, policy)
    if not pairs:
        return None
    index = pairs[-1][1]
    label = run.label

    def render(path) -> None:
        import numpy as np

        plt = figures.mpl()
        values = {}
        for term in terms:
            value = float(term_arrays[term][index])
            if np.isfinite(value):
                values[term] = value
        positive = sorted(
            ((t, v) for t, v in values.items() if v > 0), key=lambda item: -item[1]
        )
        negative = sorted(
            ((t, v) for t, v in values.items() if v < 0), key=lambda item: item[1]
        )
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
        fig.patch.set_facecolor(figures.SURFACE)
        window = f"{axis[index] / 1e6:.1f}M"
        for ax, items, color, title in (
            (axes[0], positive, PALETTE[2], f"Positive terms (per step, {window})"),
            (axes[1], negative, "#e34948", f"Negative terms (per step, {window})"),
        ):
            if items:
                names = [t for t, _ in items]
                vals = [v for _, v in items]
                positions = range(len(names))
                ax.bar(positions, vals, color=color, width=0.72)
                ax.set_xticks(list(positions))
                ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8)
                for position, value in zip(positions, vals):
                    ax.annotate(
                        f"{value:.4g}",
                        xy=(position, value),
                        xytext=(0, 3 if value >= 0 else -11),
                        textcoords="offset points",
                        ha="center",
                        fontsize=7,
                        color=figures.INK_2,
                    )
            else:
                ax.text(
                    0.5,
                    0.5,
                    "no terms of this sign at this window",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    color=figures.INK_2,
                    fontsize=9,
                )
            figures.style_axes_eval(ax, None, "reward per step")
            ax.set_title(title, color=figures.INK, fontsize=10, loc="left")
        fig.suptitle(
            f"Reward composition — {label}",
            color=figures.INK,
            fontsize=12,
            x=0.007,
            ha="left",
            y=0.99,
        )
        fig.tight_layout(rect=(0, 0.01, 1, 0.9))
        fig.savefig(path, facecolor=figures.SURFACE)
        plt.close(fig)

    return FigureArtifact(
        artifact_id="reward-panels", ext="png", render=render, run_id=run.run_id
    )
