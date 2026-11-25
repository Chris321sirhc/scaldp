"""Thesis training-telemetry figures (H-E148): F11, F12 and F3.

All three read the `metrics.jsonl` mirror through the trainer_log reader and
never make a return claim; managed eval is the only verdict surface.

- training_diagnostics (F11): student loss, entropy and temperature keys, plus
  every `guided_kd/` key a KD cell logged. Panels exist only for keys found.
- reward_terms_logged (F12): every `Episode_Reward/<term>` exactly as mjlab
  logged it. No per-step conversion: the shipped reward_composition analysis
  converts with G1's 20 s episode constant and reads the `env/` W&B spelling,
  neither of which holds for these Go2 runs.
- wall_clock (F3): cumulative sum of per-iteration `Perf/collection_time` +
  `Perf/learning_time` (control-plane go 2026-10-21). `Perf/total_fps` is a
  rate and is never summed. Startup, checkpoint writes and grid evaluation are
  outside both timers, so this is training compute time, not elapsed time.
  Reported per student with the GPU from the run's Slurm log (decision
  2026-10-21): the students trained on different GPUs.

Tables hold the raw value of every key at each milestone (first recorded step
at or after every `milestone_every` transitions, plus the last step) per run,
with the group's seed-IQM beside the seed values. Figures smooth for display
only (edge-padded moving mean, window `smoothing`; 1 disables it).
"""

from __future__ import annotations

import math
from typing import Any, Callable

from ..errors import UnavailableError
from .. import figures
from .base import (
    AnalysisContext,
    AnalysisOutput,
    TableArtifact,
    require_series,
    table_payload,
)
from .thesis_common import (
    STUDENT_TITLE,
    add_figure,
    cell_of,
    finite_points,
    milestone_index,
    runs_by_student,
    seed_iqm_curve,
)

F11_KEYS: tuple[tuple[str, str, str], ...] = (
    ("trudi/actor_loss", "Actor loss", "loss"),
    ("trudi/critic_loss", "Critic loss", "loss"),
    ("trudi/auxiliary_loss", "Auxiliary loss", "loss"),
    ("trudi/policy_entropy", "Policy entropy", "nats"),
    ("trudi/entropy_temperature", "Entropy temperature (alpha)", "alpha"),
    ("trudi/trust_region_multiplier", "Trust-region multiplier (beta)", "beta"),
    ("trudi/reverse_kl", "Reverse KL to the previous policy", "nats"),
    ("trudi/policy_sigma_min", "Policy sigma, min", "sigma"),
    ("trudi/policy_sigma_max", "Policy sigma, max", "sigma"),
)
KD_PREFIXES = ("trudi/guided_kd/", "guided_kd/")
REWARD_PREFIX = "Episode_Reward/"
WALL_KEYS = ("Perf/collection_time", "Perf/learning_time")
WALL_KEY = "wall_clock_hours"


def _series(ctx: AnalysisContext, output: AnalysisOutput) -> dict[str, dict[str, Any]]:
    """run_id -> merged trainer_log series; runs without one become warnings."""
    merged: dict[str, dict[str, Any]] = {}
    for run in ctx.runs:
        try:
            merged[run.run_id] = require_series(ctx, run, ("trainer_log",))
        except UnavailableError as error:
            output.warnings.append(str(error))
    if not merged:
        raise UnavailableError("no run carries a trainer_log series")
    return merged


def _columns(merged: dict[str, Any], key: str) -> tuple[list[float], list[float]]:
    xs = [float(x) for x in merged["axis_values"]]
    return finite_points(xs, merged["series"].get(key) or [])


def _wall_clock(merged: dict[str, Any]) -> tuple[list[float], list[float]]:
    """Cumulative hours at every step that logged both timers."""
    xs, hours, total = [], [], 0.0
    collection = merged["series"].get(WALL_KEYS[0]) or []
    learning = merged["series"].get(WALL_KEYS[1]) or []
    for x, c, lt in zip(merged["axis_values"], collection, learning):
        if c is None or lt is None or not (math.isfinite(c) and math.isfinite(lt)):
            continue
        total += c + lt
        xs.append(float(x))
        hours.append(total / 3600.0)
    return xs, hours


def _milestones(xs: list[float], every: int) -> list[int]:
    if not xs:
        return []
    picks = []
    target = every
    while target <= xs[-1]:
        index = milestone_index(xs, target)
        if index is not None and index not in picks:
            picks.append(index)
        target += every
    if len(xs) - 1 not in picks:
        picks.append(len(xs) - 1)
    return picks


def _build(
    ctx: AnalysisContext,
    *,
    analysis: str,
    artifact_table: str,
    artifact_figure: str,
    panels_for: Callable[[dict[str, dict[str, Any]]], list[tuple[str, str, str]]],
    curve: Callable[[dict[str, Any], str], tuple[list[float], list[float]]],
    suptitle: str,
    caption: str,
    smoothing: int,
    extra_columns: Callable[[Any], dict[str, Any]] = lambda run: {},
    student_note: Callable[[str], str] = lambda student: "",
) -> AnalysisOutput:
    output = AnalysisOutput(analysis=analysis)
    merged = _series(ctx, output)
    every = int(ctx.parameters.get("milestone_every") or 15_000_000)
    rows: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []
    refs: list[dict[str, Any]] = []
    for series in merged.values():
        inputs.extend(series["inputs"])
        refs.extend(series["row_refs"])
    students = runs_by_student(ctx)
    for student, groups in students.items():
        student_merged = {
            run.run_id: merged[run.run_id]
            for runs in groups.values()
            for run in runs
            if run.run_id in merged
        }
        keys = panels_for(student_merged)
        if not keys:
            output.warnings.append(f"{student}: no panel key was logged by any run")
            continue
        panels = []
        for key, title, unit in keys:
            panel_groups = []
            for group, runs in groups.items():
                seeds, raw_seeds = [], []
                for run in runs:
                    if run.run_id not in merged:
                        continue
                    xs, ys = curve(merged[run.run_id], key)
                    raw_seeds.append((xs, ys))
                    shown = (
                        list(figures.smooth(ys, smoothing))
                        if smoothing > 1 and ys
                        else ys
                    )
                    seeds.append((cell_of(run)["label"], [x / 1e6 for x in xs], shown))
                    for index in _milestones(xs, every):
                        rows.append(
                            {
                                "student": student,
                                "group": group,
                                "run_id": run.run_id,
                                "label": cell_of(run)["label"],
                                "seed": cell_of(run)["seed"],
                                "key": key,
                                "unit": unit,
                                "transitions": int(xs[index]),
                                "value": ys[index],
                                **extra_columns(run),
                            }
                        )
                agg_xs, agg_ys, counts = seed_iqm_curve(raw_seeds)
                if agg_ys and smoothing > 1:
                    agg_ys = list(figures.smooth(agg_ys, smoothing))
                panel_groups.append(
                    {
                        "group": group,
                        "seeds": seeds,
                        "aggregate": ([x / 1e6 for x in agg_xs], agg_ys)
                        if agg_xs
                        else None,
                        "n_seeds": max(counts) if counts else 0,
                    }
                )
            panels.append({"title": title, "unit": unit, "groups": panel_groups})
        colours = figures.stable_colours(list(groups))
        title = f"{suptitle} — {STUDENT_TITLE[student]}{student_note(student)}"

        def render(out, panels=panels, colours=colours, title=title):
            figures.seed_group_curves_figure(
                panels, colours, suptitle=title, caption=caption, out=out
            )

        add_figure(output, artifact_figure, student, render)
    if not rows:
        raise UnavailableError(f"{analysis}: no run logged any panel key")
    payload = table_payload(
        ctx=ctx,
        analysis=analysis,
        run_id=None,
        run_ids=sorted(merged),
        frames=[],
        metadata={
            "rows": rows,
            "milestone_policy": "recorded_step_at_or_after",
            "milestone_every": every,
            "figure_smoothing": smoothing,
            "aggregate": "seed-iqm/v1 at x values every seed of the group recorded",
        },
        inputs=inputs,
        row_refs=refs,
    )
    output.tables.append(
        TableArtifact(artifact_id=artifact_table, payload=payload, csv_rows=rows)
    )
    return output


def _present(student_merged: dict[str, dict[str, Any]]) -> set[str]:
    return {key for series in student_merged.values() for key in series["series"]}


def run_training_diagnostics(ctx: AnalysisContext) -> AnalysisOutput:
    def panels_for(student_merged):
        present = _present(student_merged)
        keys = [entry for entry in F11_KEYS if entry[0] in present]
        kd = sorted(key for key in present if key.startswith(KD_PREFIXES))
        return keys + [(key, key.split("/", 1)[1], "as logged") for key in kd]

    return _build(
        ctx,
        analysis="training_diagnostics",
        artifact_table="training-diagnostics",
        artifact_figure="training-diagnostics",
        panels_for=panels_for,
        curve=_columns,
        suptitle="Training diagnostics",
        caption="Training telemetry from metrics.jsonl; thin lines are seeds, thick is seed-IQM. "
        "Diagnostic context, never a return claim.",
        smoothing=int(ctx.parameters.get("smoothing") or 1),
    )


def run_reward_terms_logged(ctx: AnalysisContext) -> AnalysisOutput:
    def panels_for(student_merged):
        terms = sorted(
            key for key in _present(student_merged) if key.startswith(REWARD_PREFIX)
        )
        return [
            (key, key[len(REWARD_PREFIX) :].replace("_", " "), "as logged")
            for key in terms
        ]

    return _build(
        ctx,
        analysis="reward_terms_logged",
        artifact_table="reward-terms-logged",
        artifact_figure="reward-terms-logged",
        panels_for=panels_for,
        curve=_columns,
        suptitle="Reward terms as logged",
        caption="Episode_Reward/<term> exactly as mjlab logs it (weighted episode sum over the "
        "episode-length cap), no per-step conversion. Thin: seeds; thick: seed-IQM.",
        smoothing=int(ctx.parameters.get("smoothing") or 1),
    )


def run_wall_clock(ctx: AnalysisContext) -> AnalysisOutput:
    def panels_for(student_merged):
        present = _present(student_merged)
        if not all(key in present for key in WALL_KEYS):
            return []
        return [(WALL_KEY, "Cumulative training compute time", "hours")]

    def gpus(student: str) -> str:
        names = sorted(
            {
                str((run.raw or {}).get("gpu") or "GPU unrecorded")
                for run in ctx.runs
                if cell_of(run)["student"] == student
            }
        )
        return ", ".join(names)

    output = _build(
        ctx,
        analysis="wall_clock",
        artifact_table="wall-clock",
        artifact_figure="wall-clock",
        panels_for=panels_for,
        curve=lambda merged, _key: _wall_clock(merged),
        suptitle="Training wall clock",
        caption="Cumulative Perf/collection_time + Perf/learning_time per iteration; excludes "
        "startup, checkpointing and grid evaluation. Students ran on different GPUs.",
        smoothing=1,
        extra_columns=lambda run: {"gpu": (run.raw or {}).get("gpu")},
        student_note=lambda student: f" ({gpus(student)})",
    )
    output.metadata["gpu_by_student"] = {
        student: gpus(student) for student in runs_by_student(ctx)
    }
    return output
