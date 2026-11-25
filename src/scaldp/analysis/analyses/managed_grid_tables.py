"""managed_grid_tables: per-row and equal-row tables of verified managed grids.

Input is the `managed_grid` adapter's typed asset (every cell already passed
`read_verified_attempt`). Two tables come out, one row per metric:

- `managed-grid-rows`: one line per run x checkpoint x cell x metric, with
  mean, population SD, the evaluator's trial CI, valid/requested counts and
  invalid reasons, plus the cell identity hash and condition fingerprint.
- `managed-grid-aggregate`: one line per run x checkpoint x condition x
  metric, the declared-row-weight estimate over the condition's declared
  rows. It refuses (state `refused`, with a reason) when a declared row is
  absent or a row mean is null; it never fills or renormalizes.

No aggregate trial CI is computed: the per-row CIs are the evaluator's own,
and an aggregate interval needs the episode resample the evaluator's compare
operation owns. Runs are never pooled with each other here.
"""

from __future__ import annotations

import json
import math
from typing import Any

from ..errors import UnavailableError
from ..metrics import AdapterResult
from .base import AnalysisContext, AnalysisOutput, TableArtifact, table_payload

SOURCE_KIND = "managed_grid"


def _assets(ctx: AnalysisContext) -> list[tuple[Any, Any, dict[str, Any]]]:
    found = []
    for run in ctx.runs:
        for source in run.sources:
            if source.kind != SOURCE_KIND:
                continue
            result = ctx.prepared.get(run.run_id, {}).get(source.source_id)
            if isinstance(result, AdapterResult) and "managed_grid" in result.typed_assets:
                found.append((run, source, result))
    return found


def row_lines(run, source, asset) -> list[dict[str, Any]]:
    lines = []
    for cell in asset["cells"]:
        for metric, item in cell["metrics"].items():
            ci = item.get("trial_ci_95") or [None, None]
            lines.append(
                {
                    "run_id": run.run_id,
                    "label": run.label,
                    "source_id": source.source_id,
                    "transitions": cell["transitions"],
                    "checkpoint_sha256": cell["checkpoint_sha256"],
                    "condition": cell["condition"],
                    "protocol": cell["protocol"],
                    "terrain_family": cell["terrain_family"],
                    "row": cell["row"],
                    "row_weight": cell["row_weight"],
                    "observation_profile": cell["observation_profile"],
                    "eval_task_id": cell["eval_task_id"],
                    "metric": metric,
                    "unit": item["unit"],
                    "mean": item["mean"],
                    "population_sd": item["population_sd"],
                    "ci95_low": ci[0],
                    "ci95_high": ci[1],
                    "valid_count": item["valid_count"],
                    "requested_count": item["requested_count"],
                    "invalid_reasons": json.dumps(
                        item["invalid_reasons"], sort_keys=True
                    ),
                    "episodes_actual": cell["episodes_actual"],
                    "cell_id": cell["cell_id"],
                    "identity_sha256": cell["identity_sha256"],
                    "condition_fingerprint": cell["condition_fingerprint"],
                }
            )
    return lines


def aggregate_lines(run, source, asset) -> list[dict[str, Any]]:
    groups: dict[tuple[int, str], list[dict[str, Any]]] = {}
    for cell in asset["cells"]:
        groups.setdefault((cell["transitions"], cell["condition"]), []).append(cell)
    lines = []
    for (transitions, condition), cells in sorted(groups.items()):
        declared = cells[0]["declared_rows"]
        weights = cells[0]["declared_row_weights"]
        by_row = {cell["row"]: cell for cell in cells}
        base = {
            "run_id": run.run_id,
            "label": run.label,
            "source_id": source.source_id,
            "transitions": transitions,
            "condition": condition,
            "protocol": cells[0]["protocol"],
            "observation_profile": cells[0]["observation_profile"],
            "rows": json.dumps(declared),
            "row_weights": json.dumps(weights),
            "condition_fingerprint": cells[0]["condition_fingerprint"],
        }
        structural = None
        if (
            len(declared) != len(weights)
            or not declared
            or any(c["declared_rows"] != declared for c in cells)
            or any(c["declared_row_weights"] != weights for c in cells)
        ):
            structural = "cells disagree on the declared rows or weights"
        elif not math.isclose(sum(weights), 1.0, abs_tol=1e-9):
            structural = f"declared row weights sum to {sum(weights)}, not 1"
        elif set(by_row) != set(declared):
            structural = (
                f"declared rows {declared} but scored rows {sorted(by_row)}; "
                "an absent row is never renormalized away"
            )
        for metric in sorted({m for cell in cells for m in cell["metrics"]}):
            items = [by_row[row]["metrics"].get(metric) for row in declared if row in by_row]
            unit = next((item["unit"] for item in items if item), None)
            line = {**base, "metric": metric, "unit": unit}
            reason = structural
            if reason is None and any(item is None for item in items):
                reason = "metric absent from a declared row"
            if reason is None and any(item["mean"] is None for item in items):
                reason = "a declared row has a null mean"
            if reason is None:
                line.update(
                    state="complete",
                    reason=None,
                    equal_row_mean=sum(
                        weight * item["mean"] for weight, item in zip(weights, items)
                    ),
                    valid_count=sum(item["valid_count"] for item in items),
                    requested_count=sum(item["requested_count"] for item in items),
                )
            else:
                line.update(
                    state="refused",
                    reason=reason,
                    equal_row_mean=None,
                    valid_count=None,
                    requested_count=None,
                )
            lines.append(line)
    return lines


def run(ctx: AnalysisContext) -> AnalysisOutput:
    output = AnalysisOutput(analysis="managed_grid_tables")
    found = _assets(ctx)
    if not found:
        raise UnavailableError("no managed_grid source was selected")
    rows: list[dict[str, Any]] = []
    aggregate: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []
    refs: list[dict[str, Any]] = []
    grids = []
    for run_record, source, result in found:
        asset = result.typed_assets["managed_grid"]
        rows.extend(row_lines(run_record, source, asset))
        aggregate.extend(aggregate_lines(run_record, source, asset))
        inputs.extend(result.inputs)
        refs.extend(result.raw_row_refs)
        grids.append(
            {
                "run_id": run_record.run_id,
                "source_id": source.source_id,
                "grid": asset["grid"],
                "training": asset["training"],
                "cells": len(asset["cells"]),
            }
        )
    metadata = {
        "grids": grids,
        "estimate": "declared row weights over the condition's declared rows",
        "uncertainty": "per-row evaluator trial CI only; trial uncertainty, "
        "not training-seed robustness",
    }
    for artifact_id, lines in (
        ("managed-grid-rows", rows),
        ("managed-grid-aggregate", aggregate),
    ):
        payload = table_payload(
            ctx=ctx,
            analysis="managed_grid_tables",
            run_id=None,
            run_ids=sorted({run_record.run_id for run_record, _, _ in found}),
            frames=[],
            metadata={**metadata, "rows": lines},
            inputs=inputs,
            row_refs=refs,
        )
        output.tables.append(
            TableArtifact(artifact_id=artifact_id, payload=payload, csv_rows=lines)
        )
    refused = [line for line in aggregate if line["state"] == "refused"]
    if refused:
        output.warnings.append(
            f"{len(refused)} aggregate line(s) refused; see their reason column"
        )
    output.metadata["grids"] = grids
    return output
