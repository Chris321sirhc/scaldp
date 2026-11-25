from __future__ import annotations

import math
from typing import Any

from ..errors import ProfileConflictError, RequestError, UnavailableError
from ..metrics import AdapterResult, CoverageGap, MetricFrame
from ..registry import environment_profile
from .base import (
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

# Frame statistics emitted per joint, in order, as available in the cell.
FRAME_STATISTICS = ("mean", "std", "p50", "p95")

# action_probe source kinds carry the whole probe cell JSON under this key.
CELL_ASSET = "cell"


def run(ctx: AnalysisContext) -> AnalysisOutput:
    """Typed precomputed action distributions.

    Reads action_probe assets only (never simulator, replay, checkpoint, or
    pickle code). Stage and joint selection via parameters; the stage must
    exist in the asset. Named-joint histograms use the observed profile
    action dimension; requesting the G1 morphology overlay or 29-dimensional
    helpers for ant_flat is an invalid request (exit 2). Ant assets are typed
    8-joint and never reuse G1 JSON.

    Outputs: action-distributions JSON/CSV (required), violins figure
    (optional).
    """
    stage = ctx.parameters.get("stage") or "post_clip"
    joints_param = ctx.parameters.get("joints")

    output = AnalysisOutput(analysis="action_distributions")
    produced = False
    for run in ctx.runs:
        result = _probe_result(ctx, run)
        if result is None:
            output.metadata.setdefault("unavailable_runs", []).append(
                {
                    "run_id": run.run_id,
                    "reason": "no action_probe source with a cell asset",
                }
            )
            continue
        cell = result.typed_assets.get(CELL_ASSET)
        if not isinstance(cell, dict):
            output.metadata.setdefault("unavailable_runs", []).append(
                {"run_id": run.run_id, "reason": "action_probe cell asset is missing"}
            )
            continue

        _check_profile(run, cell)

        entries, stage_note = _stage_entries(cell, stage)
        if entries is None:
            raise UnavailableError(
                f"stage {stage!r} is not available in the cell for run "
                f"{run.run_id!r}: {stage_note}"
            )
        selected = _select_joints(run, cell, entries, joints_param)
        axis_kind, axis_value = _axis_of(cell)

        frames: list[MetricFrame] = []
        coverage: list[CoverageGap] = []
        for index, name, entry in selected:
            for statistic in FRAME_STATISTICS:
                value = entry.get(statistic)
                if value is None:
                    continue  # statistic not in the cell
                try:
                    numeric = float(value)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(numeric):
                    coverage.append(
                        make_gap(
                            run,
                            result.source_id,
                            f"action:{stage}",
                            axis_kind,
                            axis_value,
                            f"{statistic} is non-finite for joint {name!r}",
                            raw_key=f"action_statistics/{stage}/{name}",
                        )
                    )
                    continue
                frames.append(
                    make_frame(
                        ctx,
                        run,
                        result.source_id,
                        raw_key=f"action_statistics/{stage}/{name}",
                        canonical_metric=f"action:{stage}",
                        value=numeric,
                        unit=(cell.get("units") or
                              ("normalized_action" if cell.get("stage") ==
                               "post-tanh normalized manager action; no extra clip"
                               else "action_position")),
                        aggregation="value",
                        axis_kind=axis_kind,
                        axis_value=axis_value,
                        joint=name,
                        statistic=statistic,
                        derived={
                            "stage": stage,
                            "joint_index": index,
                            **stage_note,
                        },
                    )
                )

        output.frames.extend(frames)
        if coverage:
            output.metadata.setdefault("coverage", []).extend(
                gap.to_dict() for gap in coverage
            )

        payload = table_payload(
            ctx=ctx,
            analysis="action_distributions",
            run_id=run.run_id,
            frames=frames,
            coverage=coverage,
            metadata={
                "stage": stage,
                "joints": [name for _, name, _ in selected],
                "cell": cell.get("cell"),
                "task_id": cell.get("task_id"),
                "policy_kind": cell.get("policy_kind"),
                "steps": (cell.get("action_statistics") or {}).get("steps"),
            },
            inputs=list(result.inputs or []),
            row_refs=list(result.raw_row_refs or []),
        )
        output.tables.append(
            TableArtifact(
                artifact_id="action-distributions",
                payload=payload,
                csv_rows=[frame.to_dict() for frame in frames],
                run_id=run.run_id,
            )
        )

        violins = _violins_figure(ctx, run, result, stage, selected)
        if isinstance(violins, FigureArtifact):
            output.figures.append(violins)
        else:
            output.metadata.setdefault("optional_unavailable", []).append(
                {
                    "run_id": run.run_id,
                    "artifact_id": "action-violins",
                    "reason": violins,
                }
            )
        produced = True

    if not produced:
        output.status = "unavailable"
        output.reason = "no run carries an action_probe cell"
    return output


def _probe_result(ctx: AnalysisContext, run: Any) -> AdapterResult | None:
    for source in run.sources:
        if source.kind != "action_probe":
            continue
        result = _adapter_result(ctx, run, source.source_id)
        if result is not None and isinstance(result.typed_assets.get(CELL_ASSET), dict):
            return result
    return None


def _observed_dimension(cell: dict[str, Any]) -> int | None:
    stats = cell.get("action_statistics") or {}
    entries = stats.get("per_joint")
    if isinstance(entries, list) and entries:
        return len(entries)
    return None


def _check_profile(run: Any, cell: dict[str, Any]) -> None:
    """Observed action dimension must agree with the run's environment
    profile; ant_flat demands exactly 8 and never a G1 asset."""
    observed = _observed_dimension(cell)
    profile = environment_profile(run.env_profile)
    if observed is None:
        return
    if run.env_profile == "ant_flat":
        if observed != 8:
            raise RequestError(
                f"profile conflict: run {run.run_id!r} declares ant_flat, whose "
                f"action dimension is 8, but the observed action asset has "
                f"{observed} joints. G1 assets are never relabeled as Ant."
            )
    elif observed != profile.action_dim:
        raise ProfileConflictError(
            f"profile conflict: run {run.run_id!r} declares {run.env_profile} "
            f"(action dimension {profile.action_dim}) but the observed action "
            f"asset has {observed} joints"
        )


def _stage_entries(
    cell: dict[str, Any], stage: str
) -> tuple[list[dict[str, Any]] | None, dict[str, Any]]:
    """Resolve the requested stage to the cell's per-joint records.

    The producer records the PRE-clip action vector (then applies the clip),
    so:

    - raw / pre_clip -> action_statistics.per_joint (always);
    - post_clip      -> per_joint only when no clip was applied or the clip
      never bound (binding fraction 0), otherwise unavailable: deriving a
      post-clip distribution by clamping percentiles would be wrong;
    - tanh           -> per_joint for a tanh-bounded policy (ctrudi);
    - physical       -> action_statistics.per_joint_target.
    """
    stats = cell.get("action_statistics") or {}
    per_joint = stats.get("per_joint")
    if not isinstance(per_joint, list) or not per_joint:
        return None, {"reason": "cell has no action_statistics.per_joint records"}
    note: dict[str, Any] = {}
    if stage in ("raw", "pre_clip"):
        note["source_records"] = "action_statistics.per_joint (pre-clip policy output)"
        return per_joint, note
    if stage == "physical":
        targets = stats.get("per_joint_target")
        if not isinstance(targets, list) or not targets:
            return None, {
                "reason": "cell has no action_statistics.per_joint_target records"
            }
        note["source_records"] = (
            "action_statistics.per_joint_target (post-scale joint target)"
        )
        return targets, note
    if stage == "post_clip":
        clip = stats.get("clip")
        over = stats.get("fraction_dimsteps_over_clip")
        if clip is None:
            note["source_records"] = "action_statistics.per_joint (no clip declared)"
            return per_joint, note
        if isinstance(over, (int, float)) and float(over) == 0.0:
            note["source_records"] = "action_statistics.per_joint"
            note["clip"] = clip
            note["note"] = (
                "clip never bound; the recorded distribution equals the applied one"
            )
            return per_joint, note
        return None, {
            "reason": (
                f"the cell stores only the pre-clip distribution and the clip at "
                f"{clip} bound (fraction_dimsteps_over_clip={over}); post-clip "
                "statistics are not in the asset"
            )
        }
    if stage == "tanh":
        if cell.get("policy_kind") == "ctrudi":
            note["source_records"] = (
                "action_statistics.per_joint (tanh-bounded policy output)"
            )
            return per_joint, note
        return None, {
            "reason": (
                f"tanh stage applies to tanh-bounded policies; this cell is "
                f"{cell.get('policy_kind')!r}"
            )
        }
    return None, {"reason": f"unknown stage {stage!r}"}


def _select_joints(
    run: Any, cell: dict[str, Any], entries: list[dict[str, Any]], joints_param: Any
) -> list[tuple[int, str, dict[str, Any]]]:
    """Resolve the joints parameter against the OBSERVED joint list; never
    invent names for a profile."""
    observed: list[str] = []
    for position, entry in enumerate(entries):
        name = entry.get("joint") if isinstance(entry, dict) else None
        observed.append(str(name) if name is not None else f"dim_{position}")
    if not joints_param:
        return [
            (position, observed[position], entries[position])
            for position in range(len(entries))
        ]
    if isinstance(joints_param, (str, int)):
        joints_param = [joints_param]
    selected: list[tuple[int, str, dict[str, Any]]] = []
    for request in joints_param:
        if isinstance(request, bool):
            raise RequestError(f"invalid joint selection {request!r}")
        if isinstance(request, int):
            if not 0 <= request < len(entries):
                raise RequestError(
                    f"joint index {request} is outside the observed action "
                    f"dimension {len(entries)} of run {run.run_id!r}"
                )
            selected.append((request, observed[request], entries[request]))
            continue
        matches = [i for i, name in enumerate(observed) if name == str(request)]
        if not matches:
            raise RequestError(
                f"joint {request!r} is not in the observed joint set of run "
                f"{run.run_id!r} ({len(observed)} joints); never invent joint "
                "names for a profile"
            )
        index = matches[0]
        selected.append((index, observed[index], entries[index]))
    return selected


def _axis_of(cell: dict[str, Any]) -> tuple[str, float]:
    transitions = cell.get("transitions")
    if isinstance(transitions, (int, float)) and not isinstance(transitions, bool):
        return "transitions", float(transitions)
    return "index", 0.0


def _violins_figure(
    ctx: AnalysisContext,
    run: Any,
    result: AdapterResult,
    stage: str,
    selected: list[tuple[int, str, dict[str, Any]]],
) -> FigureArtifact | str:
    """Per-joint violins when the cell carries samples; unavailable otherwise."""
    samples: list[tuple[str, list[float]]] = []
    for _, name, entry in selected:
        raw = entry.get("sample") if isinstance(entry, dict) else None
        if isinstance(raw, list) and raw:
            values = []
            for item in raw:
                try:
                    value = float(item)
                except (TypeError, ValueError):
                    break
                if math.isfinite(value):
                    values.append(value)
            if values:
                samples.append((name, values))
    if not samples:
        return "the cell carries no per-joint samples (no 'sample' lists)"

    def render(path) -> None:
        plt = figures.mpl()
        fig, ax = plt.subplots(
            figsize=(max(6.0, 0.45 * len(samples) + 2.0), 4.2), dpi=150
        )
        fig.patch.set_facecolor(figures.SURFACE)
        dataset = [values for _, values in samples]
        ax.violinplot(dataset, positions=range(1, len(dataset) + 1), showmedians=True)
        ax.set_xticks(range(1, len(dataset) + 1))
        ax.set_xticklabels([name for name, _ in samples], rotation=90, fontsize=7)
        ax.axhline(0.0, color=figures.INK_3, linewidth=0.8, linestyle=(0, (4, 3)))
        figures.style_axes_eval(ax, None, "action")
        ax.set_title(
            f"Action distributions ({stage}) — {run.label}",
            color=figures.INK,
            fontsize=10,
            loc="left",
        )
        fig.tight_layout()
        fig.savefig(path, facecolor=figures.SURFACE)
        plt.close(fig)

    return FigureArtifact(
        artifact_id="action-violins", ext="png", render=render, run_id=run.run_id
    )
