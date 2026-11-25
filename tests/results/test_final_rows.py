"""A1 final-value semantics and exact full-scope collection regressions."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from scaldp.analysis.analyses.results_final_rows import run
from scaldp.analysis.results import synthetic
from scaldp.analysis.results.regression import (
    assert_matches_csv,
    assert_matches_json,
    regression_paths,
)
from scaldp.analysis.results.schema import NATIVE_RETURN, RUN_TABLE_KEY, parse_scope
from scaldp.analysis.results.seed_values import final_seed_values, summarize
from scaldp.analysis.results.table import (
    ScopedTable,
    corrected_evals,
    load_scoped_table,
)
from scaldp.analysis.run_table import final_seed_values as reference_final_seed_values
from scaldp.analysis.hashing import sha256_file

from .conftest import collection_rows, collection_table

ROOT = Path(__file__).resolve().parents[2]


def _table():
    frames = synthetic.synthetic_frames()
    # Mirror the manifest metadata retained by the run-table/v2 builder.
    frames["runs"]["label"] = frames["runs"]["run_id"]
    frames["runs"]["cell"] = "synthetic-cell"
    frames["runs"]["gpu"] = "synthetic-gpu"
    return ScopedTable(
        **frames,
        scope=parse_scope(synthetic.synthetic_scope_data(), "0" * 64),
        table_sha256="f" * 64,
    )


def _context(st, metrics=None):
    return SimpleNamespace(
        parameters={"metrics": metrics},
        prepared={RUN_TABLE_KEY: st},
        req_hash="r",
        generator={},
        helper_hashes={},
        options=None,
    )


def _assert_reference(st):
    actual = final_seed_values(st, [NATIVE_RETURN])
    expected = reference_final_seed_values(
        {"runs": st.runs, "evals": corrected_evals(st)}
    )
    expected = expected.loc[expected.run_id.isin(actual.loc[actual.status == "available", "run_id"])]
    keys = ["run_id", "condition", "metric"]
    columns = list(expected.columns)
    pd.testing.assert_frame_equal(
        actual.loc[actual.status == "available", columns]
        .sort_values(keys)
        .reset_index(drop=True),
        expected.sort_values(keys).reset_index(drop=True),
        check_exact=True,
        check_dtype=False,
    )


def test_01_native_values_equal_existing_final_reducer():
    _assert_reference(_table())


def test_final_checkpoint_comes_from_run_transition():
    st = _table()
    # Later evals exist; selecting the earlier run endpoint must not use them.
    runs = st.runs.copy()
    runs.loc[runs.cohort == synthetic.COHORT, "transitions"] = 1000
    result = final_seed_values(replace(st, runs=runs), [NATIVE_RETURN])
    assert set(result.transitions) == {1000}
    gap = result.loc[
        (result.run_id == synthetic.SYNTHETIC_UNCORRECTED_RUN)
        & (result.condition == "mixed")
    ].iloc[0]
    assert gap.status == "refused" and pd.isna(gap.value)


def test_missing_row_refuses_value_and_summary():
    st = _table()
    # Delete an admitted final terrain cell, not an earlier checkpoint.
    from scaldp.analysis.results.table import corrected_evals

    evals = corrected_evals(st)
    bad = (
        (evals.run_id == synthetic.SYNTHETIC_UNCORRECTED_RUN)
        & (evals.transitions == 2000)
        & (evals.condition == "stairs")
        & (evals.terrain_row == 3)
    )
    result = final_seed_values(replace(st, evals=evals.loc[~bad]), [NATIVE_RETURN])
    row = result.loc[
        (result.run_id == synthetic.SYNTHETIC_UNCORRECTED_RUN)
        & (result.condition == "stairs")
    ].iloc[0]
    assert row.status == "refused" and pd.isna(row.value)
    summary = summarize(result)
    row = summary.loc[
        (summary.student == "trudi")
        & (summary.arm == "kd")
        & (summary["lambda"] == 0.005)
        & (summary.condition == "stairs")
    ].iloc[0]
    assert row.status == "refused" and pd.isna(row.iqm)


def test_blind_runs_are_their_own_summary_group():
    summary = summarize(final_seed_values(_table(), [NATIVE_RETURN]))
    rows = summary.loc[
        (summary.student == "gaussian")
        & (summary.arm == "kd")
        & (summary["lambda"] == 0.005)
        & (summary.condition == "stairs")
    ]
    assert dict(zip(rows.inputs_ablation, rows.n)) == {"blind": 1, "none": 3}
    assert not set(summary.cohort) & {"teacher-reference", "historical-pointer"}


def test_artifacts_keep_scope_provenance_and_matrix_refusals():
    st = _table()
    output = run(_context(st, [NATIVE_RETURN]))
    tables = {table.artifact_id: table for table in output.tables}
    assert set(tables) == {
        "seed-values",
        "summaries",
        "row-metrics",
        "difficulty-matrix",
        "combination-matrix",
        "statistics-settings",
    }
    assert not output.metadata.get("blocked_artifacts")
    assert tables["statistics-settings"].csv_rows is None
    for table in tables.values():
        assert table.payload["provenance"]["inputs"][0]["sha256"] == st.table_sha256
        if table.csv_rows:
            assert all(list(row)[-1] == "scope_id" for row in table.csv_rows)
    assert all(r["metric"] == NATIVE_RETURN for r in tables["seed-values"].csv_rows)


def test_duplicate_seed_refused():
    seeds = final_seed_values(_table(), [NATIVE_RETURN])
    with pytest.raises(ValueError, match="duplicate training seeds"):
        summarize(pd.concat([seeds, seeds.iloc[[0]]]))


@pytest.fixture(scope="module")
def real_results():
    paths = regression_paths()
    if paths is None:
        pytest.skip("needs SCALDP_RUN_TABLE and SCALDP_RESULTS_BASELINE")
    path, baseline = paths
    st = load_scoped_table(
        path, sha256_file(path)[0], ROOT / "configs/results/scopes/full.yaml"
    )
    st = collection_table(st)
    # First assert the native-return reference, before comparing any collection target.
    _assert_reference(st)
    tables = {table.artifact_id: table for table in run(_context(st)).tables}
    return st, baseline / "2026-10-27-results-collection", tables


def test_collection_filter_keeps_new_final_runs_but_excludes_later_cohorts():
    table = _table()
    template = table.runs.loc[table.runs.cohort.eq("final-42")].iloc[[0]]
    added = pd.concat([
        template.assign(run_id="new-final", cohort="final-42"),
        template.assign(run_id="later-h1a", cohort="h1a-72"),
        template.assign(run_id="later-blind", cohort="ablation-blind"),
    ])
    ids = added[["run_id"]]
    selected = collection_table(replace(
        table, runs=added, evals=ids, histories=ids,
    ))
    for frame in (selected.runs, selected.evals, selected.histories):
        assert set(frame.run_id) == {"new-final"}


@pytest.mark.parametrize("changed", [None, "summary_sha256", "run_id", "transitions"])
def test_collection_relocation_requires_same_cell_and_content(tmp_path, changed):
    row = dict(
        run_id="student-1", transitions=100, condition="stairs", terrain_row=0,
        metric=NATIVE_RETURN, summary_sha256="a" * 64, summary_path="/old/summary.json",
        mean=1.25,
    )
    baseline = tmp_path / "row-metrics.csv"
    pd.DataFrame([row]).to_csv(baseline, index=False)
    owner = dict(row, summary_path="/relocated/summary.json")
    if changed:
        owner[changed] = 200 if changed == "transitions" else "different"
        with pytest.raises(AssertionError, match="baseline summary content absent"):
            collection_rows(baseline, pd.DataFrame([owner]))
    else:
        expected = pd.DataFrame([dict(row, summary_path=owner["summary_path"])])
        pd.testing.assert_frame_equal(collection_rows(baseline, pd.DataFrame([owner])), expected)


@pytest.mark.results_regression
@pytest.mark.parametrize(
    "target,keys,ignore,count",
    [
        ("seed-values", ["run_id", "condition", "metric"], ["summary_paths"], 2940),
        ("summaries", ["student", "arm", "lambda", "condition", "metric"], [], 980),
        ("row-metrics", ["run_id", "condition", "metric", "terrain_row"], [], 11760),
        (
            "difficulty-matrix",
            ["run_id", "condition", "metric", "terrain_row"],
            ["source"],
            11760,
        ),
        ("combination-matrix", ["run_id", "condition", "metric"], ["source"], 2940),
    ],
)
def test_exact_collection_csv(real_results, target, keys, ignore, count, tmp_path):
    st, baseline, tables = real_results
    actual = pd.DataFrame(tables[target].csv_rows)
    expected = collection_rows(baseline / f"{target}.csv", st.evals)
    reference = tmp_path / f"{target}.csv"
    expected.to_csv(reference, index=False)
    assert assert_matches_csv(
        actual, reference, keys=keys, ignore=ignore
    ) == {"rows": count, "exact_match": True}


@pytest.mark.results_regression
def test_exact_statistics_settings(real_results):
    _, baseline, tables = real_results
    assert_matches_json(
        tables["statistics-settings"].payload["metadata"]["settings"],
        baseline / "statistics-settings.json",
    )


def test_row_metrics_with_required_manifest_metadata():
    st = _table()
    output = run(_context(st, [NATIVE_RETURN]))
    rows = next(t.csv_rows for t in output.tables if t.artifact_id == "row-metrics")
    row = next(r for r in rows if r["condition"] == "mixed")
    assert row["transitions"] == 2000
    assert row["label"] == row["run_id"]
    assert row["cell"] == "synthetic-cell" and row["gpu"] == "synthetic-gpu"
    assert row["spawn_regime"] == "rescore-waves_surface_lift_v1"
    assert row["invalid_reasons"] == "{}"
    assert row["trial_ci95_low"] < row["mean"] < row["trial_ci95_high"]
    uncorrected = next(r for r in rows if r["condition"] == "stairs")
    assert uncorrected["spawn_regime"] == "managed-grid"
    assert not output.metadata.get("blocked_artifacts")


def test_missing_manifest_metadata_refuses_analysis():
    st = _table()
    with pytest.raises(ValueError, match="row-metrics requires runs columns"):
        run(_context(replace(st, runs=st.runs.drop(columns=["label"])), [NATIVE_RETURN]))


def test_nonfinite_cell_refuses_both_matrices_and_seed_value():
    st = _table()
    evals = corrected_evals(st)
    mask = (
        (evals.run_id == synthetic.SYNTHETIC_UNCORRECTED_RUN)
        & (evals.transitions == 2000)
        & (evals.condition == "stairs")
    )
    evals.loc[mask, "value"] = float("inf")
    output = run(_context(replace(st, evals=evals), [NATIVE_RETURN]))
    for name in ("combination-matrix", "difficulty-matrix"):
        rows = next(t.csv_rows for t in output.tables if t.artifact_id == name)
        bad = [
            r
            for r in rows
            if r["run_id"] == synthetic.SYNTHETIC_UNCORRECTED_RUN
            and r["condition"] == "stairs"
        ]
        assert all(r["value"] is None and r["status"] == "refused" for r in bad)
