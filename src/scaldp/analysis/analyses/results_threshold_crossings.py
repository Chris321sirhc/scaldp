"""Observed teacher-threshold crossings and seed-IQM return-curve summaries."""

from __future__ import annotations

import json
from pathlib import Path

from ..errors import RequestError
from ..hashing import sha256_file
from ..results.curves import comparability, curve_rows, headline_curves
from ..results.schema import NATIVE_RETURN
from ..results.table import group_frame, scoped, table_inputs
from ..results.teacher import reference_means
from .base import AnalysisContext, AnalysisOutput, TableArtifact, table_payload
from .thesis_common import seed_iqm_curve
from .thesis_results import crossing


def run(ctx: AnalysisContext) -> AnalysisOutput:
    st = scoped(ctx)
    fractions = tuple(ctx.parameters.get("fractions", [0.7, 0.8, 0.9]))
    headline = ctx.parameters.get("headline_fraction", 0.8)
    if headline not in fractions:
        raise RequestError("headline_fraction must be one of fractions")
    curves = headline_curves(st)
    row_frame = curve_rows(st)
    comparable = comparability(row_frame)
    common = comparable["common_window"]
    early = comparable["mismatched_points"]
    reference = reference_means(st, (NATIVE_RETURN,))
    reference_return = float(reference.loc[
        reference.condition == st.scope.headline_condition, "value"
    ].iloc[0])
    runs = st.runs.loc[st.runs.cohort.isin(st.scope.cohorts)]
    identities = {r["run_id"]: r for r in runs.to_dict("records")}
    rows = []
    for run_id, curve in sorted(curves.items()):
        cell = identities[run_id]
        for fraction in fractions:
            threshold = fraction * reference_return
            at, censored = crossing(curve, threshold)
            early_crossing = cell["student"] == "gaussian" and not censored and at in early
            rows.append(dict(
                run_id=run_id, label=f"{cell['group']} s{cell['seed']}",
                group=cell["group"], student=cell["student"], fraction=fraction,
                headline=fraction == headline, threshold=threshold,
                crossing_transitions=None if censored else at, censored=censored,
                censored_at=at if censored else None, final_return=curve[-1][1],
                arm=cell["arm"], **{"lambda": cell["lambda"]}, seed=cell["seed"],
                early_window_crossing=early_crossing,
                runtime_mismatch_crossing=early_crossing and cell["arm"] == "zero" and cell["seed"] == 0,
                comparability_note="H-E182: Gaussian early window precedes common runtime window" if early_crossing else "",
                first_observed_transitions=curve[0][0], checkpoint_count=len(curve),
                scope_id=st.scope.scope_id,
            ))

    def packed(value):
        return json.dumps(value, separators=(",", ":"), sort_keys=True)

    summaries = []
    for _, block in group_frame(runs):
        cells = sorted(block.to_dict("records"), key=lambda r: r["seed"])
        cell = cells[0]
        group_ids = {r["run_id"] for r in cells}
        restricted = cell["student"] == "gaussian" and cell["arm"] == "zero"
        seed_curves = [
            [(x, y) for x, y in curves.get(r["run_id"], []) if not restricted or x in common]
            for r in cells
        ]
        xs, ys, ns = seed_iqm_curve([
            ([x for x, _ in curve], [y for _, y in curve]) for curve in seed_curves
        ])
        for fraction in fractions:
            seed_rows = sorted([
                r for r in rows if r["run_id"] in group_ids and r["fraction"] == fraction
            ], key=lambda r: r["seed"])
            threshold = fraction * reference_return
            at, censored = crossing(list(zip(xs, ys)), threshold)
            summaries.append(dict(
                student=cell["student"], arm=cell["arm"], **{"lambda": cell["lambda"]},
                group=cell["group"], fraction=fraction, headline=fraction == headline,
                threshold=threshold, seeds=packed([r["seed"] for r in seed_rows]),
                run_ids=packed([r["run_id"] for r in seed_rows]),
                seed_crossing_transitions=packed([r["crossing_transitions"] for r in seed_rows]),
                censored_seeds=packed([r["seed"] for r in seed_rows if r["censored"]]),
                seed_censored_at=packed([r["censored_at"] for r in seed_rows]),
                early_window_seeds=packed([r["seed"] for r in seed_rows if r["early_window_crossing"]]),
                owner_summary="seed_iqm_curve; first observed return-curve crossing",
                summary_window="common_window only; H-E182" if restricted else "all checkpoints shared by group seeds",
                summary_first_transitions=xs[0] if xs else None,
                summary_last_transitions=xs[-1] if xs else None,
                summary_checkpoint_count=len(xs), summary_n_seeds=ns[0] if ns else 0,
                iqm_return_curve_crossing_transitions=None if censored else at,
                iqm_return_curve_censored=censored,
                iqm_return_curve_censored_at=at if censored else None,
                scope_id=st.scope.scope_id,
            ))
    counts = dict(
        input_rows=len(row_frame), checkpoints=sum(map(len, curves.values())),
        runs=len(curves), crossing_rows=len(rows), group_rows=len(summaries),
    )
    metadata = dict(
        **counts, scope_id=st.scope.scope_id,
        headline_condition=st.scope.headline_condition,
        reference_return=reference_return, headline_fraction=headline,
        sensitivity_fractions=list(fractions), common_window=common, early_window=early,
        group_summary="Owner seed-IQM return curve; no crossing-time statistic or survival estimator",
        rule="first observed checkpoint at or above threshold; no interpolation; censor at last checkpoint",
    )
    inputs = table_inputs(st)
    for path in sorted({r["source"] for r in comparable.get("rows", [])}):
        inputs.append(dict(
            role="evaluator-identity", path=path, sha256=sha256_file(Path(path))[0]
        ))
    output = AnalysisOutput(analysis="results_threshold_crossings")
    for artifact_id, records in (
        ("crossings", rows),
        ("headline-crossings", [r for r in rows if r["headline"]]),
        ("group-summaries", summaries),
    ):
        output.tables.append(TableArtifact(
            artifact_id=artifact_id, csv_rows=records,
            payload=table_payload(
                ctx=ctx, analysis=output.analysis, run_id=None, frames=[],
                run_ids=sorted(curves), metadata={**metadata, "rows": records},
                inputs=inputs,
            ),
        ))
    return output
