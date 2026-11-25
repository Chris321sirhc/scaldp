"""Exact regression against the 10-27 collection and the 10-28 brief (plan §3.6).

No tolerance exists here by design. A mismatch is a blocker for the
controller. The exact-match reference for seed values is
`scaldp.analysis.run_table.compare_seed_values`; values with an exact target
are reduced the way that path reduces them (equal-row means through
`aggregate_lines`, seed statistics through `seed_statistics` on lists ordered
by seed), never with a vectorised pandas/numpy mean.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from .schema import SCOPE_COLUMN

if TYPE_CHECKING:
    from pandas import DataFrame

RUN_TABLE_ENV = "SCALDP_RUN_TABLE"  # pickle path
BASELINE_ENV = "SCALDP_RESULTS_BASELINE"  # hub planning/reports/
MARKER = "results_regression"
# The only columns §2 lets a target ignore: they name hub or mirror locations.
PATH_COLUMNS = ("source", "summary_paths", "source_line")


def assert_matches_csv(
    actual: "DataFrame",
    expected: Path,
    *,
    keys: Sequence[str],
    ignore: Sequence[str] = (),
    where: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """check_exact equality of `actual` and the CSV at `expected` on every
    remaining column, both sorted by `keys`.

    Reads the CSV with float_precision="round_trip"; drops scope_id and the
    `ignore` columns from both sides; filters `actual` by `where` (column
    equality) and drops those `where` columns that `expected` does not carry;
    filters `expected` by `where` columns it carries. Column order follows
    the expected file.
    """
    import pandas as pd

    stray = sorted(set(ignore) - set(PATH_COLUMNS))
    if stray:
        raise ValueError(f"ignore may name only path columns {PATH_COLUMNS}; got {stray}")
    expected_frame = pd.read_csv(expected, float_precision="round_trip")
    frame = actual
    for column, value in (where or {}).items():
        frame = frame.loc[frame[column] == value]
        if column in expected_frame.columns:
            expected_frame = expected_frame.loc[expected_frame[column] == value]
    drop = {SCOPE_COLUMN, *ignore}
    unmatched_where = {c for c in (where or {}) if c not in expected_frame.columns}
    expected_frame = expected_frame.drop(columns=[c for c in expected_frame.columns if c in drop])
    frame = frame.drop(columns=[c for c in frame.columns if c in drop or c in unmatched_where])
    missing = [c for c in expected_frame.columns if c not in frame.columns]
    extra = [c for c in frame.columns if c not in expected_frame.columns]
    if missing or extra:
        raise AssertionError(f"{expected.name}: columns differ; missing {missing}, extra {extra}")
    keys = list(keys)
    if expected_frame.duplicated(keys).any() or frame.duplicated(keys).any():
        raise AssertionError(f"{expected.name}: keys {keys} are not unique")
    left = frame[list(expected_frame.columns)].sort_values(keys).reset_index(drop=True)
    right = expected_frame.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(left, right, check_dtype=False, check_exact=True)
    return {"rows": len(right), "exact_match": True}


def assert_matches_json(actual: Any, expected: Path, *, ignore: Sequence[str] = ()) -> None:
    """Equality as parsed JSON after dropping top-level `ignore` keys."""
    stray = sorted(set(ignore) - set(PATH_COLUMNS))
    if stray:
        raise ValueError(f"ignore may name only path keys {PATH_COLUMNS}; got {stray}")
    wanted = json.loads(Path(expected).read_text(encoding="utf-8"))
    got = json.loads(json.dumps(actual))
    if isinstance(wanted, dict) and isinstance(got, dict):
        for key in ignore:
            wanted.pop(key, None)
            got.pop(key, None)
    if got != wanted:
        raise AssertionError(f"{Path(expected).name}: JSON differs")


def regression_paths() -> tuple[Path, Path] | None:
    """(run-table pickle, hub planning/reports/) when both env vars are set, else None."""
    table, baseline = os.environ.get(RUN_TABLE_ENV), os.environ.get(BASELINE_ENV)
    if not table or not baseline:
        return None
    return Path(table), Path(baseline)
