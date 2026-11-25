"""Teacher reference per condition and terrain row (H-R2 A6)."""

from __future__ import annotations

from typing import Any

from ..registry_results import CPE, NATIVE_RETURN
from ..results.table import scoped, table_inputs
from ..results.teacher import reference_rows
from .base import AnalysisContext, AnalysisOutput, TableArtifact, table_payload


def run(ctx: AnalysisContext) -> AnalysisOutput:
    st = scoped(ctx)
    metrics = ctx.parameters.get("metrics", [NATIVE_RETURN, CPE])
    frame = reference_rows(st, metrics)
    rows = frame.to_dict("records")
    output = AnalysisOutput(analysis="results_teacher_reference")
    payload = table_payload(
        ctx=ctx,
        analysis="results_teacher_reference",
        run_id=None,
        frames=[],
        run_ids=sorted(st.runs.loc[st.runs["cohort"] == "teacher-reference", "run_id"].astype(str)),
        metadata={"rows": rows},
        inputs=table_inputs(st),
    )
    output.tables.append(
        TableArtifact(artifact_id="teacher-reference", payload=payload, csv_rows=rows)
    )
    return output
