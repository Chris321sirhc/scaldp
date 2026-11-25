"""Shared helpers for tests/results (H-R2).

Plain functions, so unittest (the acceptance runner) can import them as
`tests.results.conftest`; pytest also loads the marker hook below.

`scope_module()` returns the real `scaldp.analysis.results.scope` once package
F2 has landed. Until then it installs a test-only stand-in that implements the
§3.2 filter just far enough for F0's runner tests; it is never importable from
src and disappears when the real module exists.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sys
import types
from pathlib import Path
from typing import Iterator

from scaldp.analysis.results.schema import parse_scope, read_yaml

SCOPE_MODULE = "scaldp.analysis.results.scope"

# The 10-27 collection predates H1a and blind-student cohorts. Never infer
# membership from the baseline IDs: a missing final run must still fail.
COLLECTION_COHORTS = ("final-42", "teacher-reference", "fwdscan-experts", "historical-pointer")


def collection_table(table):
    from dataclasses import replace

    runs = table.runs.loc[table.runs.cohort.isin(COLLECTION_COHORTS)]
    ids = set(runs.run_id)
    return replace(
        table,
        runs=runs,
        evals=table.evals.loc[table.evals.run_id.isin(ids)],
        histories=table.histories.loc[table.histories.run_id.isin(ids)],
    )


def collection_rows(path, evals):
    """Resolve relocated summaries by cell identity AND unchanged content hash."""
    import pandas as pd

    expected = pd.read_csv(path, float_precision="round_trip")
    if "summary_path" not in expected:
        return expected
    keys = ["run_id", "transitions", "condition", "terrain_row", "metric", "summary_sha256"]
    locations = evals[keys + ["summary_path"]].drop_duplicates()
    resolved = expected.drop(columns="summary_path").merge(
        locations, on=keys, how="left", validate="one_to_one", indicator=True,
    )
    assert resolved["_merge"].eq("both").all(), "baseline summary content absent from owner table"
    return resolved[expected.columns]


def declared_pending(columns):
    import pandas as pd
    from scaldp.analysis.results.schema import read_status

    owner = Path(__file__).resolve().parents[2] / "configs/results/status.yaml"
    return pd.DataFrame([
        {column: getattr(entry, column) for column in columns}
        for entry in read_status(owner).entries if entry.result
    ], columns=columns)


def pytest_configure(config) -> None:  # pragma: no cover - pytest hook
    config.addinivalue_line(
        "markers",
        "results_regression: exact 10-27/10-28 targets; need SCALDP_RUN_TABLE and SCALDP_RESULTS_BASELINE",
    )


def _load_scope(path: Path):
    path = Path(path)
    return parse_scope(read_yaml(path), hashlib.sha256(path.read_bytes()).hexdigest())


def _apply_scope(frames, scope):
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
    kept = runs.loc[analysed | cohort.isin(scope.context_cohorts)]
    ids = set(kept["run_id"])
    evals = frames["evals"]
    evals = evals.loc[
        evals["run_id"].isin(ids)
        & evals["condition"].isin(scope.conditions)
        & evals["terrain_row"].isin(scope.rows)
    ]
    histories = frames["histories"].loc[frames["histories"]["run_id"].isin(ids)]
    out = {"runs": kept.copy(), "evals": evals.copy(), "histories": histories.copy()}
    for frame in out.values():
        frame.attrs = {**frames["runs"].attrs, "scope_id": scope.scope_id, "scope_sha256": scope.sha256}
    return out


@contextlib.contextmanager
def scope_module() -> Iterator[types.ModuleType]:
    try:
        import importlib

        yield importlib.import_module(SCOPE_MODULE)
        return
    except ImportError:
        pass
    stub = types.ModuleType(SCOPE_MODULE)
    stub.load_scope = _load_scope
    stub.apply_scope = _apply_scope
    sys.modules[SCOPE_MODULE] = stub
    try:
        yield stub
    finally:
        sys.modules.pop(SCOPE_MODULE, None)


def real_scope_exists() -> bool:
    from importlib.util import find_spec

    return SCOPE_MODULE not in sys.modules and find_spec(SCOPE_MODULE) is not None


def write_publishable_synthetic(directory: Path) -> tuple[Path, str, Path]:
    """Write one complete ablation stratum with local evaluator identities.

    Retain the blind run in the input table for scope filtering. The general
    synthetic fixture still selects both strata for group-isolation tests.
    """
    from scaldp.analysis.results.synthetic import (
        synthetic_frames,
        synthetic_scope_data,
        write_synthetic,
    )

    directory = Path(directory).resolve()
    frames = synthetic_frames()
    paths = {}
    for row in frames["evals"].to_dict("records"):
        original = row["summary_path"]
        if original in paths:
            continue
        summary = directory / "evidence" / Path(original).relative_to("/synthetic")
        summary.parent.mkdir(parents=True, exist_ok=True)
        identity = {
            "runtime": {
                "parent_commit": "a" * 40,
                "env_commit": "b" * 40,
                "image_digest": "sha256:" + "c" * 64,
            },
            "world": {"condition": row["condition"], "terrain_row": row["terrain_row"]},
        }
        summary.with_name("identity.json").write_text(
            json.dumps(identity, sort_keys=True) + "\n", encoding="utf-8"
        )
        paths[original] = str(summary)
    frames["evals"]["summary_path"] = frames["evals"]["summary_path"].map(paths)
    return write_synthetic(
        directory, frames=frames,
        scope=synthetic_scope_data(inputs_ablations=["none"]),
    )


SYNTHETIC_DISAGREEMENT = {"stairs": 0.15, "slopes": 0.17, "rough": 0.12, "waves": 0.14}


try:  # pytest only; unittest imports the plain helpers above.
    import pytest
except ImportError:  # pragma: no cover
    pytest = None

if pytest is not None:

    @pytest.fixture(autouse=True)
    def synthetic_disagreement_panel(monkeypatch, tmp_path_factory):
        """Stand in for the 2.26 GB headline panel, which tests never read.

        Tests of the owner path import `h1a2.panel_values` directly; the
        module attribute that `results_verdicts` calls is replaced here.
        """
        from scaldp.analysis.results import h1a2

        root = tmp_path_factory.mktemp("disagreement-panel")
        (root / "manifest.json").write_text("{}", encoding="utf-8")

        def values(declaration, hub_root):
            return dict(
                path=str(root),
                panel_id=declaration.panel_id,
                panel_fingerprint=declaration.panel_fingerprint,
                values=dict(SYNTHETIC_DISAGREEMENT),
            )

        monkeypatch.setattr(h1a2, "panel_values", values)
        return values
