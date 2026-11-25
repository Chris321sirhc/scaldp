"""D7.3 λ selection (H-R2 A8)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from scaldp.analysis.analyses.results_lambda_selection import run
from scaldp.analysis.lambda_selection import LambdaRow, choose
from scaldp.analysis.results import synthetic
from scaldp.analysis.results.regression import regression_paths
from scaldp.analysis.results.schema import RUN_TABLE_KEY, parse_scope
from scaldp.analysis.results.scope import load_scope
from scaldp.analysis.results.table import ScopedTable, load_scoped_table
from scaldp.analysis.hashing import sha256_file
from scaldp.analysis.seed_statistics import INSUFFICIENT_SEEDS

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "tests/results/fixtures/brief-lambda.json"


def _table():
    frames = synthetic.synthetic_frames()
    frames["runs"]["label"] = frames["runs"]["run_id"]
    frames["runs"]["cell"] = "synthetic-cell"
    frames["runs"]["gpu"] = "synthetic-gpu"
    return ScopedTable(
        **frames,
        scope=parse_scope(synthetic.synthetic_scope_data(), "0" * 64),
        table_sha256="f" * 64,
    )


def _context(st):
    return SimpleNamespace(
        parameters={"metrics": ["task_return_v1", "travel_v1/command_progress_efficiency"]},
        prepared={RUN_TABLE_KEY: st},
        req_hash="r",
        generator={},
        helper_hashes={},
        options=None,
    )


def _result(st):
    output = run(_context(st))
    assert [table.artifact_id for table in output.tables] == ["lambda-selection"]
    return pd.DataFrame(output.tables[0].csv_rows)


def test_selection_artifact_has_candidates_and_selection_columns():
    frame = _result(_table())
    assert not frame.empty
    assert set(frame.columns) == {
        "scope_id", "student", "arm", "condition", "metric", "lambda", "iqm",
        "ci95_low", "ci95_high", "best_lambda", "selected_lambda", "reason", "status",
        "headline_lambda", "headline_reason", "headline_as_of",
    }
    assert set(frame.arm) <= {"kd", "am"}
    assert set(frame.status) <= {"available", "refused"}
    assert frame.groupby(["student", "arm", "condition", "metric"]).selected_lambda.nunique().max() <= 1


def test_fewer_than_two_seeds_is_a_refused_selection():
    st = _table()
    runs = st.runs.copy()
    trudi_kd = (runs.student == "trudi") & (runs.arm == "kd")
    minimum_lambda = runs.loc[trudi_kd, "lambda"].min()
    target = trudi_kd & (runs["lambda"] == minimum_lambda)
    kept_seed = runs.loc[target, "seed"].min()
    dropped = target & (runs.seed != kept_seed)
    runs = runs.loc[~dropped]
    result = _result(ScopedTable(
        runs=runs,
        evals=st.evals.loc[st.evals.run_id.isin(runs.run_id)],
        histories=st.histories.loc[st.histories.run_id.isin(runs.run_id)],
        scope=st.scope,
        table_sha256=st.table_sha256,
    ))
    refused = result.loc[
        (result.student == "trudi") & (result.arm == "kd")
        & (result["lambda"] == runs.loc[(runs.student == "trudi") & (runs.arm == "kd"), "lambda"].min())
        & (result.metric == "task_return_v1")
    ]
    assert not refused.empty
    assert set(refused.status) == {"refused"}
    assert refused.selected_lambda.isna().all()
    assert INSUFFICIENT_SEEDS in refused.reason.iloc[0]


@pytest.mark.skipif(regression_paths() is None, reason="results regression env is not set")
@pytest.mark.results_regression
def test_brief_selection_and_hub_d73_match_exactly():
    table_path, baseline = regression_paths()
    table_sha256, _ = sha256_file(table_path)
    scope_path = ROOT / "configs/results/scopes/full.yaml"
    st = load_scoped_table(table_path, table_sha256, scope_path)
    actual = _result(st)
    fixture = json.loads(FIXTURE.read_text())
    mixed = actual.loc[actual.condition == fixture["condition"]]
    picks = mixed[["student", "arm", "metric", "selected_lambda"]].drop_duplicates()
    expected = pd.DataFrame(fixture["selections"])
    pd.testing.assert_frame_equal(
        picks.sort_values(["student", "arm", "metric"]).reset_index(drop=True),
        expected.sort_values(["student", "arm", "metric"]).reset_index(drop=True),
        check_dtype=False,
        check_exact=True,
    )

    build_path = baseline / "2026-10-28-results-brief" / "build.py"
    spec = importlib.util.spec_from_file_location("results_brief_build", build_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for (student, arm, metric), block in mixed.groupby(["student", "arm", "metric"]):
        points = [tuple(row) for row in block[["lambda", "iqm", "ci95_low", "ci95_high"]].itertuples(index=False, name=None)]
        best = max(points, key=lambda point: point[1])
        assert choose([
            LambdaRow(
                lam=float(row[0]), cell="fixture", seeds=[0, 1, 2], values=[0.0, 0.0, 0.0],
                iqm=float(row[1]), ci=(float(row[2]), float(row[3])),
            ) for row in points
        ])[1] == module.d73(points)
        assert block.best_lambda.iloc[0] == best[0]
