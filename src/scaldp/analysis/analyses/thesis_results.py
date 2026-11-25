"""Thesis result figures (H-E148): F1/T1, F6, F7/F8/T3 and F2/T2.

All four read only verified managed grids (the verdict surface) through the
`managed_grid` asset, reduced per checkpoint with the declared row weights
(`managed_grid_tables.aggregate_lines`), on the selection protocol's
condition and metric (mixed, `task_return_v1`; data contract §4). Statistics
are seed-level `seed-iqm/v1` with seed-bootstrap CIs (contract §3); per-seed
values sit beside every aggregate in the tables.

- final_return_intervals (F1, T1): each run's value at its last grid checkpoint.
  The selected λ per (student, arm) is D7.3's own `lambda_selection.choose`
  over the arm's complete λ set; an arm with a missing λ shows every λ it has
  and says "selection pending", never a guessed selection.
- sweep_curves (F6): the whole λ sweep per arm with the λ = 0 control band.
- arm_contrasts (F7, F8, T3): IQM differences with an unpaired seed bootstrap
  (each arm's seeds resampled independently; seed numbers never pair runs).
  F7: reward − loss per student at the selected λ. F8a: loss: TruDi − Gaussian.
  F8b/T3: (TruDi: loss − Base) − (Gaussian: loss − Base).
- threshold_crossings (F2, T2): the first grid checkpoint whose seed value
  reaches a fraction of the reference return; seeds that never reach it are
  right-censored at their last checkpoint. The reference comes only from an
  explicit `thesis-reference-return/v1` file (`reference_file`); without it the
  curves render and the crossing overlay is skipped, never estimated. The
  overlay is informative: it never gates, filters or drops a run or an eval row
  and never feeds λ selection (decision 2026-10-21).

A run whose last-checkpoint aggregate is refused, or whose valid episode count
is below the requested count, is absent from that figure and named in the
table's exclusions; its absence shows in T1's n column.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from ..errors import RequestError, UnavailableError
from ..metrics import AdapterResult
from .. import figures
from ..results.labels import arm_label, single_arm_label, student_label
from .base import AnalysisContext, AnalysisOutput, TableArtifact, table_payload
from .managed_grid_tables import aggregate_lines
from .thesis_common import (
    STUDENT_ORDER,
    STUDENT_TITLE,
    add_figure,
    cell_of,
    group_key,
    seed_iqm_curve,
)

def _stats():
    """seed_statistics imports numpy; keep it out of package import (purity test)."""
    from .. import seed_statistics

    return seed_statistics


CONDITION = "mixed"
METRIC = "task_return_v1"
UNIT = "native_reward"
REFERENCE_SCHEMA = "thesis-reference-return/v1"
HEADLINE_FRACTION = 0.8
SENSITIVITY_FRACTIONS = (0.7, 0.8, 0.9)
LETTER = {"trudi": "T", "gaussian": "G"}


# ------------------------------------------------------------------ evidence


def _grid_points(ctx: AnalysisContext, output: AnalysisOutput):
    """run_id -> (cell, sorted [(transitions, value)], final line, exclusion reason)."""
    points: dict[str, dict[str, Any]] = {}
    inputs: list[dict[str, Any]] = []
    refs: list[dict[str, Any]] = []
    for run in ctx.runs:
        cell = cell_of(run)
        found = None
        for source in run.sources:
            result = ctx.prepared.get(run.run_id, {}).get(source.source_id)
            if (
                source.kind == "managed_grid"
                and isinstance(result, AdapterResult)
                and "managed_grid" in result.typed_assets
            ):
                found = (source, result)
        if found is None:
            output.warnings.append(f"run {run.run_id!r} has no verified managed grid")
            continue
        source, result = found
        inputs.extend(result.inputs)
        refs.extend(result.raw_row_refs)
        asset = result.typed_assets["managed_grid"]
        lines = [
            line
            for line in aggregate_lines(run, source, asset)
            if line["condition"] == CONDITION and line["metric"] == METRIC
        ]
        curve = sorted(
            (int(line["transitions"]), float(line["equal_row_mean"]))
            for line in lines
            if line["state"] == "complete"
        )
        last = max((int(line["transitions"]) for line in lines), default=None)
        final = next((line for line in lines if line["transitions"] == last), None)
        reason = None
        if final is None:
            reason = f"no {CONDITION} {METRIC} at any checkpoint"
        elif final["state"] != "complete":
            reason = f"last checkpoint aggregate refused: {final['reason']}"
        elif final["unit"] != UNIT:
            reason = f"unit {final['unit']!r}, expected {UNIT!r}"
        elif final["valid_count"] != final["requested_count"]:
            reason = f"{final['valid_count']} of {final['requested_count']} requested episodes valid"
        points[run.run_id] = {
            "run": run,
            "cell": cell,
            "curve": curve,
            "final_transitions": last,
            "final": None if reason else float(final["equal_row_mean"]),
            "excluded": reason,
        }
    if not points:
        raise UnavailableError("no run carries a verified managed grid")
    return points, inputs, refs


def _groups(
    points: dict[str, dict[str, Any]],
) -> dict[tuple[str, str, float], list[dict[str, Any]]]:
    groups: dict[tuple[str, str, float], list[dict[str, Any]]] = {}
    for item in points.values():
        cell = item["cell"]
        key = (cell["student"], cell["arm"], float(cell["lambda"] or 0.0))
        groups.setdefault(key, []).append(item)
    for items in groups.values():
        items.sort(key=lambda item: item["cell"]["seed"])
    return dict(
        sorted(
            groups.items(),
            key=lambda kv: (STUDENT_ORDER.index(kv[0][0]), group_key(kv[1][0]["cell"])),
        )
    )


def _summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    kept = [item for item in items if item["final"] is not None]
    values = [item["final"] for item in kept]
    iqm = _stats().iqm(values) if values else None
    ci = _stats().bootstrap_iqm_ci(values) if len(values) > 1 else None
    return {
        "group": items[0]["cell"]["group"],
        "seeds": [item["cell"]["seed"] for item in kept],
        "values": values,
        "n": len(values),
        "n_excluded": len(items) - len(kept),
        "iqm": iqm,
        "ci": ci,
        "ci_reason": None if ci else _stats().INSUFFICIENT_SEEDS,
        "final_transitions": sorted({item["final_transitions"] for item in kept}),
    }


def _selections(
    summaries: dict[tuple[str, str, float], dict[str, Any]], design: dict[str, Any]
):
    """(student, arm) -> {"selected", "best", "reason"} via lambda_selection.choose."""
    from ..lambda_selection import LambdaRow, SelectionRefused, choose

    out: dict[tuple[str, str], dict[str, Any]] = {}
    for student in STUDENT_ORDER:
        for arm in ("kd", "am"):
            present = {
                lam: s
                for (st, a, lam), s in summaries.items()
                if st == student and a == arm
            }
            if not present:
                continue
            expected = sorted(design.get(arm) or present)
            missing = [
                lam for lam in expected if lam not in present or present[lam]["n"] == 0
            ]
            if missing:
                out[(student, arm)] = {
                    "selected": None,
                    "best": None,
                    "reason": f"selection pending: lambda {missing} not scored yet",
                }
                continue
            rows = [
                LambdaRow(
                    lam=lam,
                    cell=s["group"],
                    seeds=s["seeds"],
                    values=s["values"],
                    iqm=s["iqm"],
                    ci=s["ci"],
                )
                for lam, s in sorted(present.items())
            ]
            try:
                best, selected, reason = choose(rows)
            except SelectionRefused as refused:
                out[(student, arm)] = {
                    "selected": None,
                    "best": None,
                    "reason": "; ".join(refused.reasons),
                }
                continue
            out[(student, arm)] = {"selected": selected, "best": best, "reason": reason}
    return out


def _design(ctx: AnalysisContext) -> dict[str, list[float]]:
    """Declared λ per arm (parameter `lambdas`), so a missing λ is visible."""
    declared = ctx.parameters.get("lambdas") or {}
    return {arm: [float(v) for v in values] for arm, values in declared.items()}


def _table(ctx, output, analysis, artifact, rows, run_ids, inputs, refs, metadata):
    payload = table_payload(
        ctx=ctx,
        analysis=analysis,
        run_id=None,
        run_ids=run_ids,
        frames=[],
        metadata={"rows": rows, **metadata},
        inputs=inputs,
        row_refs=refs,
    )
    output.tables.append(
        TableArtifact(artifact_id=artifact, payload=payload, csv_rows=rows)
    )


def _statistics_record() -> dict[str, Any]:
    return {
        "condition": CONDITION,
        "metric": METRIC,
        "estimate": "declared row weights over the condition's declared rows, last grid checkpoint",
        "reducer": _stats().settings(),
    }


def _exclusion_rows(points) -> list[dict[str, Any]]:
    return [
        {"run_id": run_id, "label": item["cell"]["label"], "reason": item["excluded"]}
        for run_id, item in sorted(points.items())
        if item["excluded"]
    ]


# ------------------------------------------------------------------ F1 / T1


def run_final_return_intervals(ctx: AnalysisContext) -> AnalysisOutput:
    output = AnalysisOutput(analysis="final_return_intervals")
    points, inputs, refs = _grid_points(ctx, output)
    groups = _groups(points)
    summaries = {key: _summary(items) for key, items in groups.items()}
    selections = _selections(summaries, _design(ctx))
    rows = []
    for (student, arm, lam), summary in summaries.items():
        selection = selections.get((student, arm), {})
        rows.append(
            {
                "student": student,
                "arm": arm,
                "lambda": lam,
                "group": summary["group"],
                "n": summary["n"],
                "n_excluded": summary["n_excluded"],
                "seeds": " ".join(str(s) for s in summary["seeds"]),
                "seed_values": json.dumps(summary["values"]),
                "iqm": summary["iqm"],
                "ci95_low": summary["ci"][0] if summary["ci"] else None,
                "ci95_high": summary["ci"][1] if summary["ci"] else None,
                "ci_reason": summary["ci_reason"],
                "selected": arm == "zero" or selection.get("selected") == lam,
                "selection": "control" if arm == "zero" else selection.get("reason"),
                "final_transitions": json.dumps(summary["final_transitions"]),
            }
        )
    _table(
        ctx,
        output,
        "final_return_intervals",
        "final-returns",
        rows,
        sorted(points),
        inputs,
        refs,
        {
            **_statistics_record(),
            "exclusions": _exclusion_rows(points),
            "headline_label": "selected on the same seeds",
        },
    )
    shown = []
    for row in rows:
        pending = row["selection"] and str(row["selection"]).startswith(
            "selection pending"
        )
        if row["selected"] or pending or row["arm"] == "zero":
            shown.append(row)
    if any(row["n"] for row in shown):
        categories = [
            {
                "label": row["group"]
                + ("" if row["selected"] or row["arm"] == "zero" else " (pending)"),
                "values": json.loads(row["seed_values"]),
                "iqm": row["iqm"],
                "ci": (row["ci95_low"], row["ci95_high"])
                if row["ci95_low"] is not None
                else None,
                "colour_key": row["student"],
            }
            for row in shown
        ]
        colours = {"trudi": figures.PALETTE[0], "gaussian": figures.PALETTE[1]}

        def render(out, categories=categories, colours=colours):
            figures.interval_points_figure(
                categories,
                colours,
                ylabel="final task return (native reward)",
                suptitle="Final return per cell (mixed suite, last grid checkpoint)",
                caption="Point: seed-IQM; bar: 95% seed-bootstrap CI; dots: seeds. "
                "Arms at their D7.3-selected lambda, selected on the same seeds.",
                out=out,
            )

        add_figure(output, "final-returns", "all", render)
    return output


# ------------------------------------------------------------------ F6


def run_sweep_curves(ctx: AnalysisContext) -> AnalysisOutput:
    output = AnalysisOutput(analysis="sweep_curves")
    points, inputs, refs = _grid_points(ctx, output)
    summaries = {key: _summary(items) for key, items in _groups(points).items()}
    selections = _selections(summaries, _design(ctx))
    panels, rows = [], []
    for student in STUDENT_ORDER:
        zero = summaries.get((student, "zero", 0.0))
        for arm in ("kd", "am"):
            arm_rows = [
                (lam, s)
                for (st, a, lam), s in summaries.items()
                if st == student and a == arm
            ]
            if not arm_rows:
                continue
            selection = selections.get((student, arm), {})
            for lam, s in arm_rows:
                rows.append(
                    {
                        "student": student,
                        "arm": arm,
                        "lambda": lam,
                        "group": s["group"],
                        "n": s["n"],
                        "seed_values": json.dumps(s["values"]),
                        "iqm": s["iqm"],
                        "ci95_low": s["ci"][0] if s["ci"] else None,
                        "ci95_high": s["ci"][1] if s["ci"] else None,
                        "selected": selection.get("selected") == lam,
                        "selection": selection.get("reason"),
                    }
                )
            panels.append(
                {
                    "title": f"{single_arm_label(student, arm)} sweep ({STUDENT_TITLE[student]})",
                    "points": [
                        (lam, s["values"], s["iqm"], s["ci"]) for lam, s in arm_rows
                    ],
                    "control": (zero["iqm"], zero["ci"])
                    if zero and zero["n"]
                    else None,
                    "selected": selection.get("selected"),
                    "note": selection.get("reason"),
                }
            )
    if not rows:
        raise UnavailableError("no loss or reward arm cell has a scored final checkpoint")
    _table(
        ctx,
        output,
        "sweep_curves",
        "lambda-sweep",
        rows,
        sorted(points),
        inputs,
        refs,
        {**_statistics_record(), "exclusions": _exclusion_rows(points)},
    )

    def render(out, panels=panels):
        figures.sweep_figure(
            panels,
            suptitle="Lambda sweep per treatment arm (mixed suite, last grid checkpoint)",
            caption="Points: seed-IQM with 95% seed-bootstrap CI, dots: seeds; band: the "
            "teacher-free lambda = 0 control; ring: D7.3-selected lambda.",
            out=out,
        )

    add_figure(output, "lambda-sweep", "all", render)
    return output


# ------------------------------------------------------------------ F7 / F8 / T3


def bootstrap_difference(
    terms: list[tuple[float, list[float]]],
    *,
    replicates: int | None = None,
    seed: int | None = None,
) -> tuple[float, tuple[float, float] | None]:
    """Σ sign·IQM(values) and its unpaired seed-bootstrap 95% CI.

    Each term's seeds are resampled independently with replacement (contract
    §3: no pairing by seed number). None CI when any term has under two seeds.
    """
    import numpy as np

    replicates = _stats().BOOTSTRAP_REPLICATES if replicates is None else replicates
    seed = _stats().ANALYSIS_SEED if seed is None else seed
    estimate = sum(sign * _stats().iqm(values) for sign, values in terms)
    if any(len(values) < 2 for _sign, values in terms):
        return estimate, None
    rng = np.random.default_rng(seed)
    total = np.zeros(replicates)
    for sign, values in terms:
        array = np.asarray(values, dtype=float)
        draws = np.sort(
            array[rng.integers(0, array.size, size=(replicates, array.size))], axis=1
        )
        total += sign * (draws @ _stats().iqm_weights(array.size))
    low, high = np.percentile(
        total, [2.5, 97.5], method=_stats().PERCENTILE_METHOD
    )
    return float(estimate), (float(low), float(high))


def run_arm_contrasts(ctx: AnalysisContext) -> AnalysisOutput:
    output = AnalysisOutput(analysis="arm_contrasts")
    points, inputs, refs = _grid_points(ctx, output)
    summaries = {key: _summary(items) for key, items in _groups(points).items()}
    selections = _selections(summaries, _design(ctx))

    def at(student: str, arm: str) -> tuple[str, list[float]] | None:
        if arm == "zero":
            s = summaries.get((student, "zero", 0.0))
        else:
            lam = (selections.get((student, arm)) or {}).get("selected")
            s = summaries.get((student, arm, lam)) if lam is not None else None
        return (s["group"], s["values"]) if s and s["n"] else None

    specs = [
        ("F7", "TruDi: reward − loss", [(+1, "trudi", "am"), (-1, "trudi", "kd")]),
        ("F7", "Gaussian: reward − loss", [(+1, "gaussian", "am"), (-1, "gaussian", "kd")]),
        ("F8a", "loss: TruDi − Gaussian", [(+1, "trudi", "kd"), (-1, "gaussian", "kd")]),
        (
            "F8b",
            "(TruDi: loss − Base) − (Gaussian: loss − Base)",
            [
                (+1, "trudi", "kd"),
                (-1, "trudi", "zero"),
                (-1, "gaussian", "kd"),
                (+1, "gaussian", "zero"),
            ],
        ),
        ("T3", "TruDi: loss − Base", [(+1, "trudi", "kd"), (-1, "trudi", "zero")]),
        ("T3", "Gaussian: loss − Base", [(+1, "gaussian", "kd"), (-1, "gaussian", "zero")]),
    ]
    rows = []
    for figure_id, label, terms in specs:
        resolved = [(sign, at(student, arm)) for sign, student, arm in terms]
        if any(item is None for _sign, item in resolved):
            missing = [
                single_arm_label(s, a)
                for (sign, s, a), (_x, item) in zip(terms, resolved)
                if item is None
            ]
            rows.append(
                {
                    "contrast": label,
                    "figure": figure_id,
                    "estimate": None,
                    "ci95_low": None,
                    "ci95_high": None,
                    "terms": None,
                    "state": "unavailable",
                    "reason": f"no selected, scored cell for {', '.join(missing)}",
                }
            )
            continue
        estimate, ci = bootstrap_difference(
            [(sign, item[1]) for sign, item in resolved]
        )
        rows.append(
            {
                "contrast": label,
                "figure": figure_id,
                "estimate": estimate,
                "ci95_low": ci[0] if ci else None,
                "ci95_high": ci[1] if ci else None,
                "terms": json.dumps(
                    [[sign, item[0], item[1]] for sign, item in resolved]
                ),
                "state": "complete" if ci else "no_ci",
                "reason": None if ci else _stats().INSUFFICIENT_SEEDS,
            }
        )
    _table(
        ctx,
        output,
        "arm_contrasts",
        "arm-contrasts",
        rows,
        sorted(points),
        inputs,
        refs,
        {
            **_statistics_record(),
            "pairing": "unpaired; each arm's seeds resampled independently",
            "exclusions": _exclusion_rows(points),
        },
    )
    for artifact, ids, title in (
        ("contrast-h1b", ("F7",), "Reward minus loss at each arm's selected lambda (H1b)"),
        ("contrast-h2", ("F8a", "F8b"), "Diffusion vs Gaussian student (H2)"),
    ):
        shown = [row for row in rows if row["figure"] in ids]
        if not any(row["estimate"] is not None for row in shown):
            output.warnings.append(f"{artifact}: no contrast has its cells yet")
            continue

        def render(out, shown=shown, title=title):
            figures.contrast_figure(
                [
                    (
                        row["contrast"],
                        row["estimate"],
                        (row["ci95_low"], row["ci95_high"])
                        if row["ci95_low"] is not None
                        else None,
                        row["reason"],
                    )
                    for row in shown
                ],
                xlabel="difference in final task return (native reward)",
                suptitle=title,
                caption="Point: IQM difference; bar: 95% unpaired seed-bootstrap CI.",
                out=out,
            )

        add_figure(output, artifact, "all", render)
    return output


# ------------------------------------------------------------------ F2 / T2


def load_reference(path: str | None) -> dict[str, Any] | None:
    """The explicit reference-return file, or None. Never estimated here."""
    if not path:
        return None
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RequestError(f"reference_file {path}: {error}") from error
    value = payload.get("reference_return") if isinstance(payload, dict) else None
    if (
        payload.get("schema_version") != REFERENCE_SCHEMA
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or payload.get("unit") != UNIT
        or payload.get("condition") != CONDITION
    ):
        raise RequestError(
            f"reference_file {path}: needs {REFERENCE_SCHEMA} with a finite reference_return, "
            f"unit {UNIT!r} and condition {CONDITION!r}"
        )
    return payload


def crossing(
    curve: list[tuple[int, float]], threshold: float
) -> tuple[int | None, bool]:
    """(first checkpoint at or above threshold, censored). No interpolation."""
    for transitions, value in curve:
        if value >= threshold:
            return transitions, False
    return (curve[-1][0] if curve else None), True


def run_threshold_crossings(ctx: AnalysisContext) -> AnalysisOutput:
    output = AnalysisOutput(analysis="threshold_crossings")
    points, inputs, refs = _grid_points(ctx, output)
    reference = load_reference(ctx.parameters.get("reference_file"))
    fractions = tuple(
        float(f) for f in ctx.parameters.get("fractions") or SENSITIVITY_FRACTIONS
    )
    headline = float(ctx.parameters.get("headline_fraction") or HEADLINE_FRACTION)
    if headline not in fractions:
        raise RequestError(
            f"headline_fraction {headline} must be one of fractions {fractions}"
        )
    rows = []
    if reference is None:
        output.warnings.append(
            "no reference_file: crossing overlay skipped, curves only (reference eval H-E149 pending)"
        )
    else:
        for run_id, item in sorted(points.items()):
            for fraction in fractions:
                threshold = fraction * float(reference["reference_return"])
                at, censored = crossing(item["curve"], threshold)
                rows.append(
                    {
                        "run_id": run_id,
                        "label": item["cell"]["label"],
                        "group": item["cell"]["group"],
                        "student": item["cell"]["student"],
                        "fraction": fraction,
                        "headline": fraction == headline,
                        "threshold": threshold,
                        "crossing_transitions": None if censored else at,
                        "censored": censored,
                        "censored_at": at if censored else None,
                        "final_return": item["final"],
                    }
                )
    _table(
        ctx,
        output,
        "threshold_crossings",
        "crossings",
        rows,
        sorted(points),
        inputs,
        refs,
        {
            **_statistics_record(),
            "reference": reference,
            "fractions": list(fractions),
            "headline_fraction": headline,
            "rule": "first grid checkpoint with value >= fraction x reference; no interpolation; "
            "never reaching it is right-censored at the last checkpoint",
            "role": "informative only; never gates, filters or drops runs or eval rows; "
            "never feeds lambda or best-cell selection",
        },
    )
    by_student: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for item in points.values():
        cell = item["cell"]
        by_student.setdefault(cell["student"], {}).setdefault(cell["group"], []).append(
            item
        )
    for student in STUDENT_ORDER:
        if student not in by_student:
            continue
        groups = dict(
            sorted(
                by_student[student].items(), key=lambda kv: group_key(kv[1][0]["cell"])
            )
        )
        curves = []
        for group, items in groups.items():
            items.sort(key=lambda item: item["cell"]["seed"])
            seeds = [
                (
                    item["cell"]["label"],
                    [x / 1e6 for x, _ in item["curve"]],
                    [y for _, y in item["curve"]],
                )
                for item in items
                if item["curve"]
            ]
            agg_xs, agg_ys, _n = seed_iqm_curve(
                [
                    (
                        [float(x) for x, _ in item["curve"]],
                        [y for _, y in item["curve"]],
                    )
                    for item in items
                    if item["curve"]
                ]
            )
            curves.append(
                {
                    "group": group,
                    "seeds": seeds,
                    "aggregate": ([x / 1e6 for x in agg_xs], agg_ys)
                    if agg_xs
                    else None,
                }
            )
        marks = [row for row in rows if row["student"] == student and row["headline"]]
        thresholds = (
            [
                (f, f * float(reference["reference_return"]), f == headline)
                for f in fractions
            ]
            if reference
            else []
        )
        colours = figures.stable_colours(list(groups))

        def render(
            out,
            curves=curves,
            marks=marks,
            thresholds=thresholds,
            colours=colours,
            student=student,
        ):
            figures.crossing_figure(
                curves,
                marks,
                thresholds,
                colours,
                suptitle=f"Return over the checkpoint grid and threshold crossings — {STUDENT_TITLE[student]}",
                caption=(
                    "Thin: seeds; thick: seed-IQM. Dashed: 70/80/90% of the reference return "
                    "(80% headline); open markers: censored seeds at their last checkpoint. "
                    "Informative only."
                    if thresholds
                    else "Thin: seeds; thick: seed-IQM. No reference return yet: crossing overlay skipped."
                ),
                out=out,
            )

        add_figure(output, "crossings", student, render)
    return output
