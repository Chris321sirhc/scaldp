"""D7.3 per-condition λ choices from A1 seed summaries."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..lambda_selection import LambdaRow, SelectionRefused, choose
from ..registry_results import TWO_METRICS
from ..results.seed_values import final_seed_values, summarize
from ..results.table import scoped, table_inputs
from ..results.selection import DEFAULT_SELECTION, read_selection
from ..hashing import sha256_file
from ..seed_statistics import INSUFFICIENT_SEEDS
from .base import AnalysisContext, AnalysisOutput, TableArtifact, table_payload


_COLUMNS = (
    "scope_id",
    "student",
    "arm",
    "condition",
    "metric",
    "lambda",
    "iqm",
    "ci95_low",
    "ci95_high",
    "best_lambda",
    "selected_lambda",
    "reason",
    "status",
    "headline_lambda",
    "headline_reason",
    "headline_as_of",
)
_KEYS = ("student", "arm", "condition", "metric")


def _python_rows(frame: pd.DataFrame) -> list[dict]:
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


def run(ctx: AnalysisContext) -> AnalysisOutput:
    st = scoped(ctx)
    selection_path = Path(ctx.parameters.get("selection_file", DEFAULT_SELECTION))
    declared = read_selection(selection_path)
    metrics = tuple(ctx.parameters.get("metrics", TWO_METRICS))
    unknown = sorted(set(metrics) - set(TWO_METRICS))
    if unknown:
        raise ValueError(f"unsupported λ-selection metrics {unknown}")

    summaries = summarize(final_seed_values(st, metrics))

    rows = summaries.loc[
        summaries["arm"].isin(("kd", "am")) & summaries["metric"].isin(metrics)
    ].copy()
    records = []
    for keys, block in rows.groupby(list(_KEYS), dropna=False, sort=True):
        ordered = block.sort_values("lambda")
        lambda_rows = []
        refused_seeds = []
        for item in ordered.to_dict("records"):
            values = [item.get(f"seed{i}") for i in range(3)]
            seeds = [i for i, value in enumerate(values) if pd.notna(value)]
            numeric_values = [float(values[i]) for i in seeds]
            ci = None
            if pd.notna(item.get("ci95_low")) and pd.notna(item.get("ci95_high")):
                ci = (float(item["ci95_low"]), float(item["ci95_high"]))
            iqm = float(item["iqm"]) if pd.notna(item.get("iqm")) else None
            status = item.get("status", "available")
            if len(seeds) < 2 or status != "available":
                refused_seeds.append(float(item["lambda"]))
            lambda_rows.append(
                LambdaRow(
                    lam=float(item["lambda"]),
                    cell=f"{keys[0]}/{keys[1]}/{keys[2]}/{keys[3]}",
                    seeds=seeds,
                    values=numeric_values,
                    iqm=iqm,
                    ci=ci,
                )
            )

        try:
            if refused_seeds:
                raise SelectionRefused(
                    [f"λ {refused_seeds}: {INSUFFICIENT_SEEDS}"]
                )
            best_lambda, selected_lambda, reason = choose(lambda_rows)
            status = "available"
        except SelectionRefused as refused:
            best_lambda = selected_lambda = None
            reason = "; ".join(refused.reasons)
            status = "refused"

        for item, selection in zip(ordered.to_dict("records"), lambda_rows):
            low, high = selection.ci if selection.ci is not None else (None, None)
            records.append(
                {
                    "scope_id": st.scope.scope_id,
                    **dict(zip(_KEYS, keys)),
                    "lambda": selection.lam,
                    "iqm": selection.iqm,
                    "ci95_low": low,
                    "ci95_high": high,
                    "best_lambda": best_lambda,
                    "selected_lambda": selected_lambda,
                    "reason": reason,
                    "status": status,
                    "headline_lambda": declared["weights"][keys[0]][keys[1]],
                    "headline_reason": declared["reason"],
                    "headline_as_of": declared["as_of"],
                }
            )

    frame = pd.DataFrame(records, columns=_COLUMNS)
    csv_rows = _python_rows(frame)
    output = AnalysisOutput(analysis="results_lambda_selection")
    payload = table_payload(
        ctx=ctx,
        analysis=output.analysis,
        run_id=None,
        frames=[],
        run_ids=sorted(
            st.runs.loc[st.runs["cohort"].isin(st.scope.cohorts), "run_id"].astype(str)
        ),
        inputs=table_inputs(st) + [dict(role="declared-selection", path=str(selection_path), sha256=sha256_file(selection_path)[0])],
        metadata={"scope_id": st.scope.scope_id},
    )
    payload["data"] = csv_rows
    output.tables.append(TableArtifact("lambda-selection", payload, csv_rows))
    refused_count = int((frame["status"] == "refused").sum()) if len(frame) else 0
    if refused_count:
        output.warnings.append(f"{refused_count} λ candidate rows refused; see reason")
    return output
