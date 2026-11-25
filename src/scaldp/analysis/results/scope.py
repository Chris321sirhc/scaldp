"""Scope loading and filtering for the results pipeline (H-R2 F2)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from ..hashing import sha256_file
from .schema import RUN_TABLE_SCHEMA, Scope, ScopeError, parse_scope, read_yaml

if TYPE_CHECKING:
    from pandas import DataFrame


FRAMES = ("runs", "evals", "histories")


def load_scope(path: Path) -> Scope:
    """Load a strict scope and attach the hash of the exact YAML bytes."""
    path = Path(path)
    try:
        digest, _ = sha256_file(path)
        data = read_yaml(path)
    except (OSError, ValueError) as error:
        raise ScopeError(f"cannot read scope file {path}: {error}") from error
    return parse_scope(data, digest)


def apply_scope(frames: dict[str, "DataFrame"], scope: Scope) -> dict[str, "DataFrame"]:
    """Filter run-table/v2 frames and attach scope provenance to each frame."""
    if not isinstance(frames, dict) or set(frames) != set(FRAMES):
        keys = sorted(frames) if isinstance(frames, dict) else type(frames).__name__
        raise ScopeError(f"run table frames must be exactly {FRAMES}; got {keys}")

    required_columns = {
        "runs": ("run_id", "cohort", "student", "arm", "train_terrain", "inputs_ablation", "spawn_regime"),
        "evals": ("run_id", "condition", "terrain_row"),
        "histories": ("run_id",),
    }
    for name, columns in required_columns.items():
        frame = frames[name]
        missing = [column for column in columns if column not in frame.columns]
        if missing:
            raise ScopeError(f"run table {name} frame lacks required keys {missing}")
        version = frame.attrs.get("schema_version")
        if version != RUN_TABLE_SCHEMA:
            raise ScopeError(f"run table {name} schema_version {version!r}, expected {RUN_TABLE_SCHEMA!r}")

    runs = frames["runs"]
    cohort = runs["cohort"]
    analysed = (
        cohort.isin(scope.cohorts)
        & runs["student"].isin(scope.students)
        & runs["arm"].isin(scope.arms)
        & runs["train_terrain"].isin(scope.train_terrains)
        & runs["inputs_ablation"].isin(scope.inputs_ablations)
        & runs["spawn_regime"].isin(scope.spawn_regimes)
    )
    kept_runs = runs.loc[analysed | cohort.isin(scope.context_cohorts)].copy()
    if kept_runs.empty:
        raise ScopeError(f"scope {scope.scope_id!r} selects no runs")

    run_ids = set(kept_runs["run_id"])
    evals = frames["evals"]
    kept_evals = evals.loc[
        evals["run_id"].isin(run_ids)
        & evals["condition"].isin(scope.conditions)
        & evals["terrain_row"].isin(scope.rows)
    ].copy()
    observed = set(kept_evals["condition"])
    missing_conditions = [condition for condition in scope.conditions if condition not in observed]
    if missing_conditions:
        raise ScopeError(
            f"scope {scope.scope_id!r} has no eval rows for listed condition(s): "
            + ", ".join(missing_conditions)
        )

    kept_histories = frames["histories"].loc[frames["histories"]["run_id"].isin(run_ids)].copy()
    output = {"runs": kept_runs, "evals": kept_evals, "histories": kept_histories}
    for name, frame in output.items():
        frame.attrs = {
            **frames[name].attrs,
            "scope_id": scope.scope_id,
            "scope_sha256": scope.sha256,
        }
    return output
