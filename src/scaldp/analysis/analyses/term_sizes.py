from __future__ import annotations

from typing import Any

from ..errors import UnavailableError
from ..metrics import CoverageGap, MetricFrame
from .base import (
    AnalysisContext,
    AnalysisOutput,
    FigureArtifact,
    TableArtifact,
    artifact_filename,
    env_term_names,
    family_names,
    make_frame,
    make_gap,
    milestone_indices,
    per_step_term_arrays,
    require_series,
    series_column,
    table_payload,
)
from .. import figures

SMOOTHING_DEFAULT = 9
# The readout milestones, as raw transitions (plots.py: m in millions).
DEFAULT_MILESTONES = (1e6, 1e7, 2.5e7, 5e7, 1e8, 1.5e8, 2.5e8)


def run(ctx: AnalysisContext) -> AnalysisOutput:
    """Observed term sizes (Q, entropy, alpha, beta, KL, violation,
    matching penalty, task/shaped rewards, env/* terms) as diagnostics.

    v = (KL >= kl_bound); the objective at trudi/diffusion.py:476-491 masks
    the three actor terms, and entropy_loss / lagrangian_loss are optimizer
    terms, not actor terms. Exact term and gradient fields stay unavailable
    until S-T-TERM-LOGGING; requesting the exact-term panel yields an
    `unavailable` artifact, never an estimate. Logged entropy is not
    -log_probs because of terminal_cost.

    Milestone policy selects actual recorded steps. Smoothing (default 9
    updates, edge-padded moving mean) replicates
    docs/current/term-size-readout-2026-09-16/plots.py; with
    milestone_policy=nearest_recorded_step the milestone readout must match
    that readout's summary.json.

    Outputs: term-sizes JSON/CSV (required), term-curves figure (optional).
    """
    params = ctx.parameters
    smoothing = int(params.get("smoothing") or SMOOTHING_DEFAULT)
    policy = params.get("milestone_policy") or ctx.options.milestone_policy
    milestones = params.get("milestones")
    if not milestones:
        milestones = list(DEFAULT_MILESTONES)

    output = AnalysisOutput(analysis="term_sizes")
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

        frames, coverage, warnings = _run_frames(
            ctx, run, merged, milestones, policy, smoothing
        )
        output.frames.extend(frames)
        output.warnings.extend(warnings)
        _record_coverage(output, coverage)

        payload = table_payload(
            ctx=ctx,
            analysis="term_sizes",
            run_id=run.run_id,
            frames=frames,
            coverage=coverage,
            metadata={
                "milestone_policy": policy,
                "smoothing": smoothing,
                "milestones": [_milestone_json(m) for m in milestones],
            },
            inputs=merged["inputs"],
            row_refs=merged["row_refs"],
        )
        output.tables.append(
            TableArtifact(
                artifact_id="term-sizes",
                payload=payload,
                csv_rows=[frame.to_dict() for frame in frames],
                run_id=run.run_id,
            )
        )

        figure = _term_curves_figure(ctx, run, merged, smoothing)
        if figure is not None:
            output.figures.append(figure)
        else:
            output.metadata.setdefault("optional_unavailable", []).append(
                {
                    "run_id": run.run_id,
                    "artifact_id": "term-curves",
                    "reason": "no env/Episode_Reward terms in the merged series",
                }
            )
        produced = True

    if not produced:
        output.status = "unavailable"
        output.reason = "no run produced a training series"
    return output


def _milestone_json(milestone: Any) -> Any:
    return milestone if milestone is not None else None


def _record_coverage(output: AnalysisOutput, coverage: list[CoverageGap]) -> None:
    output.metadata.setdefault("coverage", []).extend(gap.to_dict() for gap in coverage)


def _smoothed(arr: Any, smoothing: int) -> Any:
    return figures.smooth(arr, smoothing)


def _run_frames(
    ctx: AnalysisContext,
    run: Any,
    merged: dict[str, Any],
    milestones: list[Any],
    policy: str,
    smoothing: int,
) -> tuple[list[MetricFrame], list[CoverageGap], list[str]]:
    """All term_sizes frames for one run: plots.py math, MetricFrame records."""
    import numpy as np

    axis = merged["axis_values"]
    n = len(axis)
    warnings: list[str] = list(merged["warnings"])

    task = series_column(merged, "task_reward_mean")
    pen = series_column(merged, "matching_penalty_mean")
    ep_task = series_column(merged, "task_episode_return_mean")
    ep_shaped = series_column(merged, "episode_return_mean")
    terms = env_term_names(merged)
    term_arrays = per_step_term_arrays(merged, terms)
    if terms:
        gross = np.nansum(np.abs(np.vstack(list(term_arrays.values()))), axis=0)
    else:
        gross = np.full(n, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = pen / gross

    smoothed = {
        "term:task_reward": _smoothed(task, smoothing),
        "term:matching_penalty": _smoothed(pen, smoothing),
        "term:pen_over_gross": _smoothed(ratio, smoothing),
        "term:episode_task_return": _smoothed(ep_task, smoothing),
        "term:episode_shaped_return": _smoothed(ep_shaped, smoothing),
    }
    for term in terms:
        smoothed[f"term:size:{term}"] = _smoothed(term_arrays[term], smoothing)

    frames: list[MetricFrame] = []
    coverage: list[CoverageGap] = []
    pairs = milestone_indices(axis, milestones, policy)
    if not pairs:
        return frames, coverage, warnings

    stat_name = f"smoothed_mean_{smoothing}"

    def emit(
        canonical: str,
        arr: Any,
        index: int,
        requested: Any,
        *,
        raw_key: str,
        unit: str,
        aggregation: str = "mean",
        statistic: str | None = None,
        derived: dict[str, Any] | None = None,
    ) -> None:
        value = float(arr[index])
        if not np.isfinite(value):
            coverage.append(
                make_gap(
                    run,
                    merged["sources"][index],
                    canonical,
                    merged["axis_kind"],
                    _requested_or_recorded(requested, axis[index]),
                    "no finite smoothed value at the selected recorded step",
                    raw_key=raw_key,
                )
            )
            return
        extra = {"smoothing": smoothing}
        if requested is not None:
            extra["requested_milestone"] = requested
        if derived:
            extra.update(derived)
        frames.append(
            make_frame(
                ctx,
                run,
                merged["sources"][index],
                raw_key=raw_key,
                canonical_metric=canonical,
                value=value,
                unit=unit,
                aggregation=aggregation,
                axis_kind=merged["axis_kind"],
                axis_value=axis[index],
                segment_id=merged["segments"][index],
                statistic=statistic or stat_name,
                derived=extra,
            )
        )

    for requested, index in pairs:
        emit(
            "term:task_reward",
            smoothed["term:task_reward"],
            index,
            requested,
            raw_key="task_reward_mean",
            unit="reward_per_step",
        )
        emit(
            "term:matching_penalty",
            smoothed["term:matching_penalty"],
            index,
            requested,
            raw_key="matching_penalty_mean",
            unit="reward_per_step",
        )
        emit(
            "term:pen_over_gross",
            smoothed["term:pen_over_gross"],
            index,
            requested,
            raw_key="matching_penalty_mean",
            unit="ratio",
            derived={
                "ratio_of": "matching_penalty_mean / sum(abs(env/Episode_Reward/*) per step)"
            },
        )
        emit(
            "term:episode_task_return",
            smoothed["term:episode_task_return"],
            index,
            requested,
            raw_key="task_episode_return_mean",
            unit="reward_per_step",
            derived={"value_scope": "episode_sum"},
        )
        emit(
            "term:episode_shaped_return",
            smoothed["term:episode_shaped_return"],
            index,
            requested,
            raw_key="episode_return_mean",
            unit="reward_per_step",
            derived={"value_scope": "episode_sum"},
        )
        for term in terms:
            emit(
                f"term:size:{term}",
                smoothed[f"term:size:{term}"],
                index,
                requested,
                raw_key=f"env/Episode_Reward/{term}",
                unit="reward_per_step",
                derived={
                    "normalization": "episode_sum * episode_seconds / episode_length_mean",
                    "episode_seconds": 20.0,
                },
            )
        # n_terms_bigger_than_pen, verbatim semantics: |smoothed term| >
        # smoothed penalty at the milestone; NaN comparisons count as False.
        if "term:matching_penalty" in smoothed and terms:
            pen_at = float(smoothed["term:matching_penalty"][index])
            bigger = 0
            for term in terms:
                term_at = float(smoothed[f"term:size:{term}"][index])
                if abs(term_at) > pen_at:
                    bigger += 1
            frames.append(
                make_frame(
                    ctx,
                    run,
                    merged["sources"][index],
                    raw_key="env/Episode_Reward/*",
                    canonical_metric="term:n_terms_bigger_than_penalty",
                    value=bigger,
                    unit="count",
                    aggregation="count",
                    axis_kind=merged["axis_kind"],
                    axis_value=axis[index],
                    segment_id=merged["segments"][index],
                    statistic="count",
                    derived={
                        "smoothing": smoothing,
                        **(
                            {"requested_milestone": requested}
                            if requested is not None
                            else {}
                        ),
                        "comparison": "abs(smoothed term) > smoothed matching penalty",
                    },
                )
            )

    # First positive crossing of the smoothed task reward: once per run.
    stask = smoothed["term:task_reward"]
    positive = stask > 0
    if positive.any():
        cross = int(np.argmax(positive))
        frames.append(
            make_frame(
                ctx,
                run,
                merged["sources"][cross],
                raw_key="task_reward_mean",
                canonical_metric="term:zero_cross_transitions",
                value=float(axis[cross]),
                unit="transitions",
                aggregation="value",
                axis_kind=merged["axis_kind"],
                axis_value=axis[cross],
                segment_id=merged["segments"][cross],
                statistic=stat_name,
                derived={"smoothing": smoothing, "kind": "first_positive_crossing"},
            )
        )
    else:
        coverage.append(
            make_gap(
                run,
                merged["sources"][-1],
                "term:zero_cross_transitions",
                merged["axis_kind"],
                None,
                "no positive smoothed task reward",
                raw_key="task_reward_mean",
            )
        )

    # Per-family penalty at the terminal milestone of this analysis (the last
    # requested milestone; with the default set that is the one nearest 250M,
    # matching the readout's families_final).
    terminal_index = pairs[-1][1]
    for family in family_names(merged):
        emit(
            f"term:family_penalty:{family}",
            _smoothed(
                series_column(merged, f"family/{family}/penalty_mean"), smoothing
            ),
            terminal_index,
            pairs[-1][0],
            raw_key=f"family/{family}/penalty_mean",
            unit="reward_per_step",
        )
    return frames, coverage, warnings


def _requested_or_recorded(requested: Any, recorded: Any) -> Any:
    return requested if requested is not None else recorded


def _term_curves_figure(
    ctx: AnalysisContext, run: Any, merged: dict[str, Any], smoothing: int
) -> FigureArtifact | None:
    """The readout's <run>_env_split.png panel, one PNG per run."""
    import numpy as np

    terms = env_term_names(merged)
    if not terms:
        return None
    axis = merged["axis_values"]
    x = np.asarray([float(t) / 1e6 for t in axis], float)
    pen = series_column(merged, "matching_penalty_mean")
    term_arrays = per_step_term_arrays(merged, terms)

    def render(path) -> None:
        plt = figures.mpl()
        with figures.readout_style(plt):
            fig, a = plt.subplots(figsize=(11, 5.2), constrained_layout=True)
            order = sorted(
                terms,
                key=lambda t: -float(
                    np.nanmax(np.abs(figures.smooth(term_arrays[t], smoothing)))
                ),
            )
            big = order[:7]
            for i, term in enumerate(big):
                a.plot(
                    x,
                    figures.smooth(term_arrays[term], smoothing),
                    color=figures.READOUT_COLORS[i],
                    lw=1.4,
                    label=term,
                )
            if len(order) > 7:
                rest = np.nansum(np.vstack([term_arrays[t] for t in order[7:]]), axis=0)
                a.plot(
                    x,
                    figures.smooth(rest, smoothing),
                    color=figures.READOUT_MUTED,
                    lw=1.2,
                    label=f"other {len(order) - 7} terms (sum)",
                )
            a.plot(
                x,
                -figures.smooth(pen, smoothing),
                color="#e34948",
                lw=2.4,
                ls="--",
                label="− matching penalty",
            )
            a.axhline(0, color=figures.READOUT_MUTED, lw=0.8)
            a.set_title(
                f"env/* task terms per step vs matching penalty — {run.label} ({smoothing}-update mean)",
                loc="left",
                color=figures.READOUT_INK,
            )
            a.set_xlabel("transitions (M)")
            a.set_ylabel("reward per step")
            a.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
            fig.savefig(path, dpi=150)
            plt.close(fig)

    condition = None
    return FigureArtifact(
        artifact_id="term-curves",
        ext="png",
        render=render,
        run_id=run.run_id,
        condition=condition,
    )
