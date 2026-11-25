"""Final student values, seed summaries and collection-compatible matrices."""

from __future__ import annotations

import json
import math

import pandas as pd

from ..results.seed_values import (
    SEED_COLUMNS,
    SUMMARY_COLUMNS,
    _final_evaluations,
    final_seed_values,
    summarize,
)
from ..results.table import scoped, table_inputs
from ..seed_statistics import settings
from .base import AnalysisContext, AnalysisOutput, TableArtifact, table_payload


_ROW_COLUMNS = (
    "run_id",
    "label",
    "student",
    "arm",
    "cell",
    "lambda",
    "seed",
    "group",
    "gpu",
    "condition",
    "terrain_row",
    "transitions",
    "metric",
    "unit",
    "mean",
    "population_sd",
    "trial_ci95_low",
    "trial_ci95_high",
    "valid_count",
    "requested_count",
    "invalid_reasons",
    "spawn_regime",
    "condition_fingerprint",
    "summary_path",
    "summary_sha256",
    "scope_id",
)


def _records(frame):
    # JSON and CSV both receive Python scalars and nulls, never NaN/pd.NA.
    return [
        {
            key: (
                None
                if value is None
                or not isinstance(value, (list, dict))
                and pd.isna(value)
                else value.item()
                if hasattr(value, "item")
                else value
            )
            for key, value in row.items()
        }
        for row in frame.to_dict("records")
    ]


def _row_metrics(st, runs, final):
    missing = [key for key in ("label", "cell", "gpu") if key not in runs]
    if missing:
        raise ValueError(f"row-metrics requires runs columns {missing}")
    joined = final.merge(
        runs.drop(columns=["transitions", "spawn_regime"]),
        on="run_id",
        suffixes=("", "_run"),
        validate="many_to_one",
    )
    records = []
    for r in joined.to_dict("records"):
        ci = r["trial_ci_95"] or [None, None]
        records.append(
            {
                **r,
                "mean": r["value"],
                "trial_ci95_low": ci[0],
                "trial_ci95_high": ci[1],
                "invalid_reasons": json.dumps(r["invalid_reasons"], sort_keys=True),
                # The legacy CSV calls the eval source a spawn regime. The library's
                # grouping key remains the training reset regime from runs.
                "spawn_regime": f"rescore-{r['correction']}"
                if pd.notna(r["correction"]) and r["correction"]
                else "managed-grid",
                "scope_id": st.scope.scope_id,
            }
        )
    return pd.DataFrame(records, columns=_ROW_COLUMNS)


def run(ctx: AnalysisContext) -> AnalysisOutput:
    st = scoped(ctx)
    metrics = ctx.parameters.get("metrics")
    seeds = final_seed_values(st, metrics)
    summaries = summarize(seeds)
    runs, final = _final_evaluations(st, metrics)
    output = AnalysisOutput(analysis="results_final_rows")
    tables = {
        "seed-values": seeds[[*SEED_COLUMNS, "scope_id"]],
        "summaries": summaries[[*SUMMARY_COLUMNS, "scope_id"]],
    }
    tables["row-metrics"] = _row_metrics(st, runs, final)
    combination = []
    difficulty = []
    for r in seeds.to_dict("records"):
        base = {
            k: r[k] for k in ("run_id", "student", "arm", "seed", "condition", "metric")
        }
        combination.append(
            {
                **base,
                "weight": r["lambda"],
                "value": r["value"],
                "status": r["status"],
                "source": r["summary_paths"],
                "scope_id": st.scope.scope_id,
            }
        )
        own = final.loc[
            (final["run_id"] == r["run_id"])
            & (final["condition"] == r["condition"])
            & (final["metric"] == r["metric"])
        ]
        indexed = {cell["terrain_row"]: cell for cell in own.to_dict("records")}
        for level in st.scope.rows:
            cell = indexed.get(level)
            value = cell["value"] if cell else None
            available = (
                value is not None
                and pd.notna(value)
                and math.isfinite(value)
                and cell["valid_count"] > 0
            )
            difficulty.append(
                {
                    **base,
                    "weight": r["lambda"],
                    "terrain_row": level,
                    "value": value if available else None,
                    "status": "available" if available else "refused",
                    "source": cell["summary_path"] if cell else None,
                    "scope_id": st.scope.scope_id,
                }
            )
    columns = ["run_id", "student", "arm", "weight", "seed", "condition", "metric"]
    tables["difficulty-matrix"] = pd.DataFrame(
        difficulty,
        columns=[*columns, "terrain_row", "value", "status", "source", "scope_id"],
    )
    tables["combination-matrix"] = pd.DataFrame(
        combination, columns=[*columns, "value", "status", "source", "scope_id"]
    )
    for name, frame in tables.items():
        rows = _records(frame)
        # Preserve GROUP_KEYS and refusal details in JSON without changing the
        # collection's fixed CSV headers.
        detailed = (
            seeds
            if name == "seed-values"
            else summaries
            if name == "summaries"
            else frame
        )
        payload = table_payload(
            ctx=ctx,
            analysis=output.analysis,
            run_id=None,
            run_ids=runs["run_id"].tolist(),
            frames=[],
            metadata={"scope_id": st.scope.scope_id, "rows": _records(detailed)},
            inputs=table_inputs(st),
        )
        output.tables.append(TableArtifact(name, payload=payload, csv_rows=rows))
    payload = table_payload(
        ctx=ctx,
        analysis=output.analysis,
        run_id=None,
        frames=[],
        metadata={"scope_id": st.scope.scope_id, "settings": settings()},
        inputs=table_inputs(st),
    )
    output.tables.append(
        TableArtifact("statistics-settings", payload=payload, csv_rows=None)
    )
    refused = seeds.loc[seeds["status"] != "available"]
    if len(refused):
        output.warnings.append(
            f"{len(refused)} final seed values refused; see JSON status and reason"
        )
    return output
