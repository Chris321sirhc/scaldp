"""Routed teacher reference tables from managed-attempt eval rows."""

from __future__ import annotations

import math
from typing import Sequence

from .table import ScopedTable, corrected_evals
from ..registry_results import CPE, NATIVE_RETURN

METRIC_UNITS = {NATIVE_RETURN: "native_reward", CPE: "ratio"}
ROLE = "routed_teacher_reference"
# Preserve the existing collection's CSV key; the plan's prose currently
# hyphenates this label and needs a controller-side wording correction.
MEAN_ROW = "equal-row mean"
SE_METHOD = (
    "trial standard error per row = population_sd / sqrt(valid_count − 1); "
    "equal-row mean SE = sqrt(sum of row SE²) / rows"
)


def trial_se(cell, where: str) -> float:
    """Standard error of one row's trial mean from the evaluator's population SD."""
    sd, count = float(cell["population_sd"]), int(cell["valid_count"])
    if not math.isfinite(sd) or sd < 0 or count < 2:
        raise ValueError(
            f"teacher reference {where}: trial SE needs a finite population_sd "
            f"and at least two valid trials, found sd={sd}, n={count}"
        )
    return sd / math.sqrt(count - 1)


def reference_rows(st: ScopedTable, metrics: Sequence[str] | None = None):
    """Return per-row teacher values and equal-row means for each condition.

    Every condition and metric must contain exactly one value for each row
    declared by the scope. The mean uses Python's ordered sum to match the
    legacy reader's reduction.
    """
    import pandas as pd

    metrics = tuple(metrics or (NATIVE_RETURN, CPE))
    unknown = sorted(set(metrics) - set(METRIC_UNITS))
    if unknown:
        raise ValueError(f"unsupported teacher-reference metrics {unknown}")

    teachers = st.runs.loc[st.runs["cohort"] == "teacher-reference", "run_id"]
    evals = corrected_evals(st)
    frame = evals.loc[
        evals["run_id"].isin(teachers) & evals["metric"].isin(metrics)
    ].copy()
    if "statistic" in frame:
        frame = frame.loc[frame["statistic"] == "mean"]

    rows = []
    declared_rows = tuple(st.scope.rows)
    if not declared_rows:
        raise ValueError("teacher reference scope declares no terrain rows")
    for condition in st.scope.conditions:
        for metric in metrics:
            cells = frame.loc[
                (frame["condition"] == condition) & (frame["metric"] == metric)
            ]
            by_row = {}
            for row in declared_rows:
                cell = cells.loc[cells["terrain_row"] == row]
                if len(cell) != 1:
                    raise ValueError(
                        f"teacher reference {condition}/{metric}: expected one value "
                        f"for declared row {row}, found {len(cell)}"
                    )
                by_row[row] = cell.iloc[0]

            units = {str(cell["unit"]) for cell in by_row.values()}
            if units != {METRIC_UNITS[metric]}:
                raise ValueError(
                    f"teacher reference {condition}/{metric}: expected unit "
                    f"{METRIC_UNITS[metric]!r}, found {sorted(units)}"
                )
            values = [float(by_row[row]["value"]) for row in declared_rows]
            mean = sum(values) / len(values)
            valid_count = sum(int(by_row[row]["valid_count"]) for row in declared_rows)
            errors = {
                row: trial_se(by_row[row], f"{condition}/{metric}/{row}")
                for row in declared_rows
            }
            # Rows are independent trial sets with equal weight 1/R.
            mean_se = math.sqrt(sum(se * se for se in errors.values())) / len(errors)
            for row in declared_rows:
                cell = by_row[row]
                rows.append(
                    {
                        "role": ROLE,
                        "condition": condition,
                        "terrain_row": str(row),
                        "metric": metric,
                        "value": float(cell["value"]),
                        "unit": str(cell["unit"]),
                        "valid_count": int(cell["valid_count"]),
                        "trial_se": errors[row],
                        "source": str(cell["source"]),
                        "scope_id": st.scope.scope_id,
                    }
                )
            rows.append(
                {
                    "role": ROLE,
                    "condition": condition,
                    "terrain_row": MEAN_ROW,
                    "metric": metric,
                    "value": mean,
                    "unit": next(iter(units)),
                    "valid_count": valid_count,
                    "trial_se": mean_se,
                    "source": "equal-row mean of scoped teacher eval rows",
                    "scope_id": st.scope.scope_id,
                }
            )
    return pd.DataFrame(rows)


def reference_means(st: ScopedTable, metrics: Sequence[str] | None = None):
    """The per-condition, per-metric equal-row means used by downstream analyses."""
    return reference_rows(st, metrics).query("terrain_row == @MEAN_ROW").reset_index(drop=True)
