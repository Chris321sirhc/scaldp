"""Final checkpoint reductions and seed summaries over the scoped table.

The library retains GROUP_KEYS and refusal status. CSV consumers project the
collection's columns; JSON retains the identities needed to distinguish blind
runs and future cohorts. Context cohorts never enter student statistics.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace
from typing import Sequence

import pandas as pd

from ..analyses.managed_grid_tables import aggregate_lines
from ..seed_statistics import bootstrap_iqm_ci, iqm
from .schema import GROUP_KEYS
from .table import ScopedTable, corrected_evals, group_frame

SEED_COLUMNS = (
    "student",
    "arm",
    "lambda",
    "seed",
    "group",
    "condition",
    "metric",
    "value",
    "unit",
    "valid_observations",
    "requested_observations",
    "run_id",
    "transitions",
    "summary_paths",
)
SUMMARY_COLUMNS = (
    "student",
    "arm",
    "lambda",
    "condition",
    "metric",
    "group",
    "n",
    "seed0",
    "seed1",
    "seed2",
    "iqm",
    "ci95_low",
    "ci95_high",
    "unit",
    "valid_observations",
    "requested_observations",
)
IDENTITY_COLUMNS = tuple(k for k in GROUP_KEYS if k not in SEED_COLUMNS)


def _final_evaluations(st: ScopedTable, metrics: Sequence[str] | None = None):
    runs = st.runs.loc[st.runs["cohort"].isin(st.scope.cohorts)]
    # Validate identities before an inner join could conceal a bad run.
    group_frame(runs)
    final = corrected_evals(st).merge(
        runs[["run_id", "transitions"]],
        on=["run_id", "transitions"],
        validate="many_to_one",
    )
    if metrics is not None:
        final = final.loc[final["metric"].isin(metrics)]
    return runs, final


def final_seed_values(
    st: ScopedTable, metrics: Sequence[str] | None = None
) -> pd.DataFrame:
    """One final value per run/condition/metric, including explicit refusals.

    Final means runs.transitions, even if a later evaluation exists. Missing
    corrections, absent declared rows and invalid means never become a subset
    average. Arithmetic belongs to aggregate_lines, including its row order.
    """
    runs, final = _final_evaluations(st, metrics)
    wanted = (
        sorted(set(final["metric"]))
        if metrics is None
        else list(dict.fromkeys(metrics))
    )
    records = []
    for run in runs.to_dict("records"):
        if pd.isna(run["transitions"]):
            continue
        own = final.loc[final["run_id"] == run["run_id"]]
        for condition in st.scope.conditions:
            for metric in wanted:
                rows = own.loc[
                    (own["condition"] == condition) & (own["metric"] == metric)
                ]
                if rows.duplicated("terrain_row").any():
                    raise ValueError(
                        f"duplicate final cell: {run['run_id']} / {condition} / {metric}"
                    )
                cells = []
                for r in rows.to_dict("records"):
                    value = r["value"]
                    valid = (
                        pd.notna(value)
                        and math.isfinite(value)
                        and r["valid_count"] > 0
                    )
                    cells.append(
                        {
                            **{
                                k: r[k]
                                for k in (
                                    "transitions",
                                    "condition",
                                    "protocol",
                                    "observation_profile",
                                    "condition_fingerprint",
                                    "declared_rows",
                                    "declared_row_weights",
                                )
                            },
                            "row": r["terrain_row"],
                            "metrics": {
                                metric: {
                                    "mean": value if valid else None,
                                    **{
                                        k: r[k]
                                        for k in (
                                            "unit",
                                            "valid_count",
                                            "requested_count",
                                        )
                                    },
                                }
                            },
                        }
                    )
                reduced = aggregate_lines(
                    SimpleNamespace(run_id=run["run_id"], label=run["group"]),
                    SimpleNamespace(source_id="run-table"),
                    {"cells": cells},
                )
                result = reduced[0] if reduced else {}
                status = "available" if result.get("state") == "complete" else "refused"
                record = {
                    k: run[k]
                    for k in (*GROUP_KEYS, "seed", "group", "run_id", "transitions")
                }
                record.update(
                    condition=condition,
                    metric=metric,
                    value=result.get("equal_row_mean"),
                    unit=result.get("unit"),
                    valid_observations=result.get("valid_count"),
                    requested_observations=result.get("requested_count"),
                    summary_paths=json.dumps(
                        rows.sort_values("terrain_row")["summary_path"].tolist()
                    ),
                    status=status,
                    reason=result.get("reason")
                    or (None if cells else "no admitted final cells"),
                    scope_id=st.scope.scope_id,
                )
                records.append(record)
    return pd.DataFrame(
        records,
        columns=[*SEED_COLUMNS, *IDENTITY_COLUMNS, "status", "reason", "scope_id"],
    )


def summarize(seed_values: pd.DataFrame) -> pd.DataFrame:
    """IQM and seed-bootstrap CI, ordered by seed within every GROUP_KEYS group.

    A refused seed refuses its summary; no reduced-seed estimate replaces it.
    Duplicate seeds within an identity are a table defect.
    """
    records = []
    for keys, items in group_frame(seed_values, (*GROUP_KEYS, "condition", "metric")):
        items = items.sort_values("seed")
        if items["seed"].duplicated().any():
            raise ValueError(f"duplicate training seeds for {keys}")
        row = dict(zip((*GROUP_KEYS, "condition", "metric"), keys))
        rows = items.to_dict("records")
        values = [r["value"] for r in rows]
        available = all(r["status"] == "available" for r in rows)
        ci = bootstrap_iqm_ci(values) if available else None
        row.update(
            group=rows[0]["group"],
            n=len(rows),
            **{
                f"seed{i}": next((r["value"] for r in rows if r["seed"] == i), None)
                for i in range(3)
            },
            iqm=iqm(values) if available else None,
            ci95_low=ci[0] if ci else None,
            ci95_high=ci[1] if ci else None,
            unit=rows[0]["unit"],
            valid_observations=sum(r["valid_observations"] for r in rows)
            if available
            else None,
            requested_observations=sum(r["requested_observations"] for r in rows)
            if available
            else None,
            status="available" if available else "refused",
            scope_id=rows[0]["scope_id"],
        )
        records.append(row)
    return pd.DataFrame(
        records, columns=[*SUMMARY_COLUMNS, *IDENTITY_COLUMNS, "status", "scope_id"]
    )
