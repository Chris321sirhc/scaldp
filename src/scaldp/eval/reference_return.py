"""Reduce a complete, verified routed-teacher suite to a thesis reference."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import yaml

from .saved_results import digest, read_verified_attempt
from .spec import expand_cells, load_spec, load_suite


def reduce_reference(spec_path, directories, artifact_map=None):
    """Refuse missing/duplicate/foreign cells; weight the four mixed rows equally."""
    spec = load_spec(spec_path)
    requested = yaml.safe_load(spec.source.path.read_text())
    suite = load_suite(spec.suite.path)
    expected = {cell.id: cell for cell in expand_cells(spec, suite)}
    if len(expected) != 20 or set(suite.conditions) != {
        "mixed", "stairs", "slopes", "rough", "waves"
    }:
        raise ValueError("reference requires the complete five-condition final suite")
    rows = {}
    for directory in directories:
        attempt = read_verified_attempt(directory, artifact_map=artifact_map)
        cell = attempt.resolved["cell"]
        cell_id = cell["id"]
        if cell_id not in expected or cell_id in rows:
            raise ValueError("foreign or duplicate reference cell: " + cell_id)
        declared = expected[cell_id]
        if (
            cell["spec_id"] != spec.id
            or cell["suite_id"] != suite.id
            or cell["row"] != declared.row
            or cell["condition"]["id"] != declared.condition.id
            or cell["policy"]["loader"] != "oracle_ppo"
            or cell["policy"]["checkpoint"]["sha256"] != declared.policy.checkpoint.sha256
            or yaml.safe_load((Path(directory) / "requested-spec.yaml").read_text()) != requested
            or attempt.summary["actual_count"] != declared.episodes
        ):
            raise ValueError("reference cell declaration mismatch: " + cell_id)
        exposure = attempt.resolved.get("provenance", {}).get("terrain_exposure", {})
        if declared.condition.id in {"mixed", "waves"} and (
            exposure.get("spawn_rule", {}).get("id") != "waves_surface_lift_v1"
        ):
            raise ValueError("reference requires waves_surface_lift_v1")
        metrics = attempt.summary["metrics"]
        value = metrics["task_return_v1"]["mean"]
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("non-finite teacher return")
        rows[cell_id] = {
            "condition": declared.condition.id,
            "row": declared.row,
            "episodes": declared.episodes,
            "metrics": metrics,
            "directory": str(directory),
            "summary_sha256": digest(Path(directory) / "summary.json"),
        }
    if set(rows) != set(expected):
        raise ValueError("missing reference cells: " + ", ".join(sorted(set(expected) - set(rows))))
    mixed = [row for row in rows.values() if row["condition"] == "mixed"]
    if {row["row"] for row in mixed} != {0, 3, 6, 9}:
        raise ValueError("reference requires rows 0/3/6/9")
    return {
        "schema_version": "thesis-reference-return/v1",
        "condition": "mixed",
        "unit": "native_reward",
        "reference_return": sum(row["metrics"]["task_return_v1"]["mean"] for row in mixed) / 4,
        "aggregation": "equal_row_mean",
        "role": "routed_teacher_reference",
        "spec_sha256": spec.source.sha256,
        "suite_sha256": suite.source.sha256,
        "cells": [rows[key] for key in expected],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--attempt", required=True, action="append", type=Path)
    parser.add_argument("--artifact-map", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    artifact_map = json.loads(args.artifact_map.read_text()) if args.artifact_map else None
    result = reduce_reference(args.spec, args.attempt, artifact_map)
    # Refuse overwriting a previously harvested reference.
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return 0
