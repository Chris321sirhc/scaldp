"""The scoped run table every `results_*` analysis reads (plan §3.3).

The runner loads the pickle once, applies the scope and puts the ScopedTable
into ctx.prepared[RUN_TABLE_KEY]. Analyses reach it through `scoped(ctx)` and
read eval rows only through `corrected_evals(st)`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from ..errors import RequestError, UnavailableError
from ..hashing import sha256_file
from .schema import (
    ANALYSED_NON_NULL_COLUMNS,
    GROUP_KEYS,
    NON_NULL_RUN_COLUMNS,
    RUN_TABLE_KEY,
    RUN_TABLE_SCHEMA,
    Scope,
)

if TYPE_CHECKING:
    from pandas import DataFrame

FRAMES = ("runs", "evals", "histories")


@dataclass(frozen=True)
class ScopedTable:
    runs: "DataFrame"
    evals: "DataFrame"
    histories: "DataFrame"
    scope: Scope
    table_sha256: str
    table_path: str = ""
    scope_path: str = ""


def scoped(ctx: Any) -> ScopedTable:
    """The ScopedTable of a run-table request; UnavailableError otherwise."""
    table = ctx.prepared.get(RUN_TABLE_KEY)
    if not isinstance(table, ScopedTable):
        raise UnavailableError("no run table in this request (results_* analyses need a run-table request)")
    return table


def table_inputs(st: ScopedTable) -> list[dict[str, Any]]:
    """Provenance inputs for TableArtifact payloads: the pickle and the scope file."""
    return [
        {"role": "run-table", "path": st.table_path, "sha256": st.table_sha256},
        {"role": "scope", "path": st.scope_path, "sha256": st.scope.sha256, "scope_id": st.scope.scope_id},
    ]


def group_frame(frame: "DataFrame", keys: Sequence[str] = GROUP_KEYS):
    """groupby(keys, dropna=False, sort=True) after refusing any null key.

    pandas drops None-keyed groups by default, which silently empties a
    grouping (r2 finding 1); a null here is a table defect, never a group.
    """
    keys = list(keys)
    missing = [key for key in keys if key not in frame.columns]
    if missing:
        raise ValueError(f"group keys {missing} are not columns of the frame")
    for key in keys:
        nulls = frame[key].isna()
        if nulls.any():
            runs = sorted(frame.loc[nulls, "run_id"].astype(str).unique()) if "run_id" in frame else []
            raise ValueError(f"group key {key!r} is null for run_ids {runs[:10]}")
    return frame.groupby(keys, dropna=False, sort=True)


def corrected_evals(st: ScopedTable) -> "DataFrame":
    """st.evals without every cell of a condition in scope.required_corrections
    whose correction is not the required id (None included).

    attrs["uncorrected_dropped"] lists the dropped cells once per
    (run_id, transitions, condition, terrain_row). Context cohorts follow the
    same rule.
    """
    evals = st.evals
    required = st.scope.required_corrections
    if not required:
        kept = evals.copy()
        kept.attrs = {**evals.attrs, "uncorrected_dropped": []}
        return kept
    wanted = evals["condition"].map(required)
    bad = wanted.notna() & (evals["correction"].isna() | (evals["correction"] != wanted))
    # H1a's singleton native grid has its own terrain contract. The required
    # mixed-suite spawn correction still gates its mixed transfer cells.
    singleton = st.runs.loc[st.runs.cohort == "h1a-72"].set_index("run_id").train_terrain
    native_h1a = evals["run_id"].map(singleton).eq(evals["condition"])
    bad &= ~native_h1a
    dropped = (
        evals.loc[bad, ["run_id", "transitions", "condition", "terrain_row"]]
        .drop_duplicates()
        .sort_values(["run_id", "transitions", "condition", "terrain_row"])
    )
    kept = evals.loc[~bad].copy()
    kept.attrs = {
        **evals.attrs,
        "uncorrected_dropped": [
            {key: _plain(value) for key, value in row.items()} for row in dropped.to_dict("records")
        ],
    }
    return kept


def _plain(value: Any) -> Any:
    item = getattr(value, "item", None)
    return item() if callable(item) else value


def load_run_table(path: Path, sha256: str) -> dict[str, "DataFrame"]:
    """Hash-check, then unpickle a trusted local run-table/v2 pickle."""
    import pandas as pd

    path = Path(path)
    if not path.is_file():
        raise RequestError(f"run table {path} does not exist")
    digest, _ = sha256_file(path)
    if digest != sha256:
        raise RequestError(f"run table {path}: sha256 {digest} does not match the declared {sha256}")
    frames = pd.read_pickle(path)
    if not isinstance(frames, dict) or set(frames) != set(FRAMES):
        raise RequestError(f"run table {path}: expected frames {FRAMES}")
    versions = {name: frame.attrs.get("schema_version") for name, frame in frames.items()}
    if set(versions.values()) != {RUN_TABLE_SCHEMA}:
        raise RequestError(f"run table {path}: schema_version {versions}, expected {RUN_TABLE_SCHEMA!r}")
    check_run_identity(frames["runs"])
    return frames


def check_run_identity(runs: "DataFrame", analysed_cohorts: Sequence[str] | None = None) -> None:
    """The §3.1 null rule: the four v2 run fields everywhere, student/arm/λ on analysed cohorts."""
    for column in NON_NULL_RUN_COLUMNS:
        if column not in runs.columns:
            raise RequestError(f"run table lacks v2 column {column!r}")
        nulls = runs[column].isna()
        if nulls.any():
            raise RequestError(f"run table: {column!r} is null for {sorted(runs.loc[nulls, 'run_id'])[:10]}")
    if analysed_cohorts is not None:
        rows = runs.loc[runs["cohort"].isin(list(analysed_cohorts))]
        for column in ANALYSED_NON_NULL_COLUMNS:
            nulls = rows[column].isna()
            if nulls.any():
                raise RequestError(f"run table: {column!r} is null for analysed runs {sorted(rows.loc[nulls, 'run_id'])[:10]}")


def _scope_impl():
    # results/scope.py is package F2; until it lands a run-table request cannot run.
    try:
        from . import scope
    except ImportError as error:
        raise RequestError("results.scope is declared, not implemented (package F2)") from error
    return scope.load_scope, scope.apply_scope


def load_scoped_table(path: Path, sha256: str, scope_path: Path) -> ScopedTable:
    """Load the pickle once, apply the scope, check the analysed-cohort null rule."""
    load_scope, apply_scope = _scope_impl()
    frames = load_run_table(path, sha256)
    scope = load_scope(Path(scope_path))
    frames = apply_scope(frames, scope)
    check_run_identity(frames["runs"], scope.cohorts)
    return ScopedTable(
        runs=frames["runs"],
        evals=frames["evals"],
        histories=frames["histories"],
        scope=scope,
        table_sha256=sha256,
        table_path=str(path),
        scope_path=str(scope_path),
    )
