"""T5: the study's protocol map from configs alone (no run data).

One row per (student, cell): arm, λ, seeds, campaign array cells, training
transitions, checkpoint interval and grid points, and the managed-eval
condition with its rows and episodes. The design comes from the campaign env
and its recipes through D7.3's own `load_design`, the suite from its YAML, so
the table cannot drift from what the launcher and λ selection read.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from scaldp.analysis.export import csv_text, write_json
from scaldp.analysis.hashing import file_identity
from scaldp.analysis.lambda_selection import load_design
from scaldp.analysis.provenance import code_state

SCHEMA = "thesis-protocol-map/v1"
STUDENT_ORDER = {"trudi": 0, "gaussian": 1}
ARM_ORDER = {"zero": 0, "kd": 1, "am": 2}


def _load_yaml(path: Path) -> dict[str, Any]:
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: not a mapping")
    return data


def protocol_rows(
    campaign_env: Path, suite: Path, root: Path
) -> tuple[list[dict[str, Any]], list[Path]]:
    design = load_design(campaign_env, root)
    suite_data = _load_yaml(suite)
    groups: dict[tuple[str, str], list[Any]] = {}
    for cell in design.cells:
        groups.setdefault((cell.student, cell.cell), []).append(cell)
    inputs = [campaign_env, suite]
    rows = []
    for (student, cell_name), cells in sorted(
        groups.items(),
        key=lambda item: (
            STUDENT_ORDER[item[0][0]],
            ARM_ORDER[item[1][0].arm],
            item[1][0].lam or 0.0,
        ),
    ):
        first = cells[0]
        recipe = _load_yaml(root / first.recipe)
        inputs.append(root / first.recipe)
        values = (recipe.get("recipe_parameters") or {}).get("campaign_values") or {}
        interval = values.get("checkpoint_interval_transitions")
        total = first.campaign_total_transitions
        condition = (suite_data.get("conditions") or {}).get(first.condition) or {}
        rows.append(
            {
                "student": student,
                "cell": cell_name,
                "arm": first.arm,
                "lambda": 0.0 if first.arm == "zero" else first.lam,
                "run_algorithm": first.run_algorithm,
                "policy_profile": first.profile,
                "seeds": " ".join(
                    str(c.seed) for c in sorted(cells, key=lambda c: c.seed)
                ),
                "n_seeds": len(cells),
                "array_cells": " ".join(
                    str(c.index) for c in sorted(cells, key=lambda c: c.index)
                ),
                "recipe": first.recipe,
                "total_transitions": total,
                "checkpoint_interval_transitions": interval,
                "grid_points": total // interval if total and interval else None,
                "eval_condition": first.condition,
                "eval_protocol": condition.get("protocol"),
                "eval_rows": " ".join(str(r) for r in condition.get("rows") or []),
                "episodes_per_row": condition.get("episodes_per_row"),
                "horizon_steps": condition.get("horizon_steps"),
                "row_weights": condition.get("row_weights"),
            }
        )
    return rows, inputs


def write(campaign_env: Path, suite: Path, root: Path, out_dir: Path) -> dict[str, Any]:
    """Write T5's JSON (with provenance) and CSV twin; return the index entry."""
    rows, inputs = protocol_rows(campaign_env, suite, root)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "thesis-protocol-map"
    json_path = out_dir / f"{stem}.json"
    csv_path = out_dir / f"{stem}.csv"
    identities = []
    for path in inputs:
        identity = file_identity(
            path, declared_path=path.resolve().relative_to(root.resolve()).as_posix()
        )
        identity.pop("resolved_path")
        identities.append(identity)
    payload = {
        "schema_version": SCHEMA,
        "campaign_env": identities[0]["path"],
        "suite": identities[1]["path"],
        "rows": rows,
        "provenance": {"inputs": identities, "code_state": code_state()},
    }
    write_json(json_path, payload)
    csv_path.write_text(csv_text(rows), encoding="utf-8")
    return {"rows": len(rows), "files": [json_path, csv_path], "inputs": identities}
