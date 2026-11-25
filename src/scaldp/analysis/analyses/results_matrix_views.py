"""Comparison matrices, agreement views and fixed-weight KD contrasts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..hashing import sha256_file
from ..analyses.thesis_results import bootstrap_difference
from ..registry_results import CPE, NATIVE_RETURN
from ..results.schema import parse_hypotheses, read_yaml
from ..results.seed_values import final_seed_values, summarize
from ..results.table import scoped, table_inputs
from ..results.teacher import reference_means
from .base import AnalysisContext, AnalysisOutput, TableArtifact, table_payload

_MATRIX_COLUMNS = (
    "scope_id", "student", "arm", "lambda", "condition", "metric", "seed0",
    "seed1", "seed2", "iqm", "ci95_low", "ci95_high", "delta_vs_zero",
    "teacher_value", "unit",
)
_SWEEP_COLUMNS = (
    "scope_id", "student", "arm", "condition", "metric", "lambda", "iqm",
    "ci95_low", "ci95_high", "delta_vs_zero",
)
_AGREEMENT_COLUMNS = (
    "scope_id", "view", "student", "arm", "lambda", "condition", "nr_delta",
    "cpe_delta", "nr_move", "cpe_move", "agreement_label", "agreement_class",
)
_KD_COLUMNS = (
    "scope_id", "student", "lambda", "condition", "metric", "estimate",
    "ci95_low", "ci95_high", "interval_class",
)


def _primary_rows(summaries: pd.DataFrame, scope):
    """Project dimensions absent from the §3.4 artifact keys without pooling them."""
    frame = summaries.copy()
    for key, preferred, declared in (
        ("inputs_ablation", "none", scope.inputs_ablations),
        ("spawn_regime", "default", scope.spawn_regimes),
    ):
        values = sorted(frame[key].dropna().unique().tolist())
        if preferred in values:
            frame = frame.loc[frame[key] == preferred]
        elif len(values) == 1:
            frame = frame.loc[frame[key] == values[0]]
        elif len(values) > 1:
            raise ValueError(f"{key} has multiple values but §3.4 matrix artifacts omit it: {values}")
    return frame


def _summary_views(seed_values: pd.DataFrame, teachers: pd.DataFrame, scope):
    """Return the table-backed matrix and sweep views from A1/A6 reductions."""
    summaries = _primary_rows(summarize(seed_values), scope)
    selected = summaries.loc[summaries.metric.isin((NATIVE_RETURN, CPE))].copy()
    zero = selected.loc[(selected.arm == "zero") & (selected["lambda"] == 0.0)].set_index(
        ["student", "condition", "metric"]
    )
    teacher_values = teachers.set_index(["condition", "metric"]).value
    records = []
    for row in selected.to_dict("records"):
        base = zero.loc[(row["student"], row["condition"], row["metric"])]
        teacher = teacher_values.loc[(row["condition"], row["metric"])]
        records.append({
            "scope_id": row["scope_id"], "student": row["student"], "arm": row["arm"],
            "lambda": row["lambda"], "condition": row["condition"], "metric": row["metric"],
            **{f"seed{i}": row[f"seed{i}"] for i in range(3)}, "iqm": row["iqm"],
            "ci95_low": row["ci95_low"], "ci95_high": row["ci95_high"],
            "delta_vs_zero": row["iqm"] - base.iqm if pd.notna(row["iqm"]) and pd.notna(base.iqm) else None,
            "teacher_value": teacher, "unit": row["unit"],
        })
    matrix = pd.DataFrame(records, columns=_MATRIX_COLUMNS)
    sweep = matrix[list(_SWEEP_COLUMNS)].copy()
    return matrix, sweep


def _move(delta: float, *, spread: bool, iqm: float, low: float, high: float) -> str:
    if spread and low <= iqm <= high:
        return "flat"
    # Parity rule: an exact zero delta is down.
    return "up" if delta > 0 else "down"


def _agreement(summaries: pd.DataFrame, scope, classes):
    scope_id = scope.scope_id
    summaries = _primary_rows(summaries, scope)
    cells = summaries.loc[summaries.metric.isin((NATIVE_RETURN, CPE))].set_index(
        ["student", "arm", "lambda", "condition", "metric"]
    )
    records = []
    for (student, arm, lam, condition), _ in cells.reset_index().loc[
        lambda f: f.arm != "zero"
    ].groupby(["student", "arm", "lambda", "condition"], sort=False):
        moves = {}
        deltas = {}
        for metric, short in ((NATIVE_RETURN, "nr"), (CPE, "cpe")):
            row = cells.loc[(student, arm, lam, condition, metric)]
            base = cells.loc[(student, "zero", 0.0, condition, metric)]
            delta = row.iqm - base.iqm
            deltas[short] = delta
            moves[short] = {
                view: _move(delta, spread=view == "spread", iqm=row.iqm,
                            low=base.ci95_low, high=base.ci95_high)
                for view in ("sign", "spread")
            }
        for view in ("sign", "spread"):
            nr_move, cpe_move = moves["nr"][view], moves["cpe"][view]
            match = next((item for item in classes
                          if item.nr in (nr_move, "any") and item.cpe in (cpe_move, "any")), None)
            if match is None:
                raise ValueError(f"no agreement class for ({nr_move}, {cpe_move})")
            records.append({
                "scope_id": scope_id, "view": view, "student": student, "arm": arm,
                "lambda": lam, "condition": condition, "nr_delta": deltas["nr"],
                "cpe_delta": deltas["cpe"], "nr_move": nr_move, "cpe_move": cpe_move,
                "agreement_label": match.label, "agreement_class": match.agreement_class,
            })
    return pd.DataFrame(records, columns=_AGREEMENT_COLUMNS)


def _kd_vs_base(seed_values: pd.DataFrame, scope):
    scope_id = scope.scope_id
    seed_values = _primary_rows(seed_values, scope)
    rows = []
    valid = seed_values.loc[seed_values.status == "available"]
    for (student, lam, condition, metric), group in valid.loc[valid.arm == "kd"].groupby(
        ["student", "lambda", "condition", "metric"], sort=False
    ):
        base = valid.loc[
            (valid.student == student) & (valid.arm == "zero")
            & (valid["lambda"] == 0.0) & (valid.condition == condition)
            & (valid.metric == metric)
        ]
        if len(group) != 3 or len(base) != 3:
            raise ValueError(f"KD − base requires three available seeds: {student}/{lam}/{condition}/{metric}")
        estimate, ci = bootstrap_difference([
            (1.0, group.sort_values("seed").value.astype(float).tolist()),
            (-1.0, base.sort_values("seed").value.astype(float).tolist()),
        ])
        low, high = ci if ci else (None, None)
        cls = "supported" if low > 0 else "against" if high < 0 else "mixed"
        rows.append({
            "scope_id": scope_id, "student": student, "lambda": lam,
            "condition": condition, "metric": metric, "estimate": estimate,
            "ci95_low": low, "ci95_high": high, "interval_class": cls,
        })
    return pd.DataFrame(rows, columns=_KD_COLUMNS)


def _records(frame: pd.DataFrame):
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


def run(ctx: AnalysisContext) -> AnalysisOutput:
    st = scoped(ctx)
    metrics = ctx.parameters.get("metrics", [NATIVE_RETURN, CPE])
    seed_values = final_seed_values(st, metrics)
    teacher = reference_means(st, metrics)
    matrix, sweep = _summary_views(seed_values, teacher, st.scope)
    hypotheses_path = Path(
        ctx.parameters.get("hypotheses_file")
        or Path(__file__).resolve().parents[4] / "configs/results/hypotheses.yaml"
    )
    hypotheses = parse_hypotheses(read_yaml(hypotheses_path))
    agreement = _agreement(summarize(seed_values), st.scope, hypotheses.agreement_classes)
    kd = _kd_vs_base(seed_values, st.scope)
    output = AnalysisOutput(analysis="results_matrix_views")
    inputs = table_inputs(st)
    inputs.append({"role": "hypotheses", "path": str(hypotheses_path), "sha256": sha256_file(hypotheses_path)[0]})
    for artifact, frame in (("matrix-cells", matrix), ("sweep-tables", sweep),
                            ("agreement", agreement), ("kd-vs-base", kd)):
        rows = _records(frame)
        payload = table_payload(
            ctx=ctx, analysis=output.analysis, run_id=None, frames=[],
            run_ids=sorted(st.runs.loc[st.runs.cohort.isin(st.scope.cohorts), "run_id"].astype(str)),
            inputs=inputs, metadata={"rows": rows},
        )
        output.tables.append(TableArtifact(artifact, payload, rows))
    return output
