"""A7 observed-grid rules and exact sample-efficiency regressions."""

import ast
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from scaldp.analysis.analyses import results_threshold_crossings as analysis
from scaldp.analysis.hashing import sha256_file
from scaldp.analysis.results.regression import assert_matches_csv, regression_paths
from scaldp.analysis.results.synthetic import write_synthetic
from scaldp.analysis.results.table import load_scoped_table

ROOT = Path(__file__).resolve().parents[2]


def context(table, **parameters):
    return SimpleNamespace(
        prepared={"__run_table__": table}, parameters=parameters,
        req_hash="a7-test", generator={}, helper_hashes={}, options={},
    )


def test_observed_crossings_and_censoring(tmp_path, monkeypatch):
    st = load_scoped_table(*write_synthetic(tmp_path))
    run_ids = st.runs.loc[st.runs.cohort.isin(st.scope.cohorts), "run_id"].tolist()
    curves = {rid: [(10, 0.0), (30, 1.0)] for rid in run_ids}
    curves[run_ids[0]] = [(10, 0.0), (30, 0.5)]
    monkeypatch.setattr(analysis, "headline_curves", lambda st: curves)
    monkeypatch.setattr(analysis, "reference_means", lambda *args: pd.DataFrame([
        dict(condition=st.scope.headline_condition, value=1.0)
    ]))
    monkeypatch.setattr(analysis, "comparability", lambda rows: dict(
        common_window=[10, 30], mismatched_points=[]
    ))
    output = analysis.run(context(st, fractions=[0.8], headline_fraction=0.8))
    assert [t.artifact_id for t in output.tables] == [
        "crossings", "headline-crossings", "group-summaries"
    ]
    rows = {r["run_id"]: r for r in output.tables[0].csv_rows}
    censored = rows[run_ids[0]]
    assert censored["censored"] is True
    assert censored["censored_at"] == 30
    assert censored["crossing_transitions"] is None
    for rid in run_ids[1:]:
        assert rows[rid]["crossing_transitions"] == 30  # never interpolated to 26
        assert rows[rid]["censored"] is False
        assert rows[rid]["censored_at"] is None
    assert all(r["scope_id"] == st.scope.scope_id for r in rows.values())
    assert all(t.payload["provenance"]["inputs"] for t in output.tables)
    for summary in output.tables[2].csv_rows:
        # Blind and full-input runs must keep separate seed groups.
        assert len(json.loads(summary["seeds"])) == summary["summary_n_seeds"]


def test_group_summary_crosses_return_curve_not_crossing_times(tmp_path, monkeypatch):
    st = load_scoped_table(*write_synthetic(tmp_path))
    runs = st.runs.loc[st.runs.cohort.isin(st.scope.cohorts)]
    # At 10 two seeds exceed 0.8, but their IQM return remains below it.
    curves = {
        r["run_id"]: [(10, 0.0 if r["seed"] == 0 else 0.9), (30, 1.0)]
        for r in runs.to_dict("records")
    }
    monkeypatch.setattr(analysis, "headline_curves", lambda st: curves)
    monkeypatch.setattr(analysis, "reference_means", lambda *args: pd.DataFrame([
        dict(condition=st.scope.headline_condition, value=1.0)
    ]))
    monkeypatch.setattr(analysis, "comparability", lambda rows: dict(
        common_window=[10, 30], mismatched_points=[]
    ))
    output = analysis.run(context(st, fractions=[0.8], headline_fraction=0.8))
    for row in output.tables[2].csv_rows:
        assert row["iqm_return_curve_crossing_transitions"] == 30
        assert row["iqm_return_curve_censored"] is False


def test_imports_are_public():
    tree = ast.parse(inspect.getsource(analysis))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert all(not name.name.startswith("_") for name in node.names)


def test_early_window_flags_and_zero_summary_restriction(tmp_path, monkeypatch):
    st = load_scoped_table(*write_synthetic(tmp_path))
    runs = st.runs.loc[st.runs.cohort.isin(st.scope.cohorts)]
    monkeypatch.setattr(analysis, "headline_curves", lambda st: {
        rid: [(10, 1.0), (30, 0.0)] for rid in runs.run_id
    })
    monkeypatch.setattr(analysis, "reference_means", lambda *args: pd.DataFrame([
        dict(condition=st.scope.headline_condition, value=1.0)
    ]))
    monkeypatch.setattr(analysis, "comparability", lambda rows: dict(
        common_window=[30], mismatched_points=[10]
    ))
    output = analysis.run(context(st, fractions=[0.8], headline_fraction=0.8))
    for row in output.tables[0].csv_rows:
        assert row["early_window_crossing"] == (row["student"] == "gaussian")
        assert row["runtime_mismatch_crossing"] == (
            row["student"] == "gaussian" and row["arm"] == "zero" and row["seed"] == 0
        )
    for row in output.tables[2].csv_rows:
        restricted = row["student"] == "gaussian" and row["arm"] == "zero"
        assert row["iqm_return_curve_censored"] == restricted
        if restricted:
            assert row["summary_first_transitions"] == 30
            assert row["iqm_return_curve_censored_at"] == 30
        else:
            assert row["iqm_return_curve_crossing_transitions"] == 10


def test_registered_analysis_round_trips_through_bundle(tmp_path):
    from scaldp.analysis.request import AnalysisRequest, RunTableInput
    from scaldp.analysis.runner import build_analysis_bundle
    from scaldp.analysis.results.scope import load_scope
    from scaldp.reporting.results import Bundle

    path, sha, scope_path = write_synthetic(tmp_path / "input")
    result = build_analysis_bundle(AnalysisRequest(
        analyses=["results_threshold_crossings"], selector=None,
        output_dir=tmp_path / "output", run_table=RunTableInput(path, sha, scope_path),
    ))
    assert result.exit_code == 0, result.bundle.get("warnings")
    bundle = Bundle.load(result.output_dir, load_scope(scope_path))
    for artifact in ("crossings", "headline-crossings", "group-summaries"):
        frame = bundle.table("results_threshold_crossings", artifact)
        assert not frame.empty
        assert frame.scope_id.eq(bundle.scope.scope_id).all()


@pytest.mark.results_regression
@pytest.mark.skipif(regression_paths() is None, reason="needs real run table and baseline")
def test_exact_sample_efficiency_targets():
    table_path, baseline = regression_paths()
    digest, _ = sha256_file(table_path)
    st = load_scoped_table(table_path, digest, ROOT / "configs/results/scopes/full.yaml")
    output = analysis.run(context(st))
    targets = baseline / "2026-10-27-results-collection/sample-efficiency"
    for artifact, count in zip(output.tables, (126, 42, 42)):
        actual = pd.DataFrame(artifact.csv_rows).replace("", None)
        keys = ["student", "arm", "lambda", "fraction"]
        if artifact.artifact_id != "group-summaries":
            keys.append("seed")
        assert assert_matches_csv(actual, targets / f"{artifact.artifact_id}.csv", keys=keys) == {
            "rows": count, "exact_match": True
        }
    proof = json.loads((targets / "reader-proof.json").read_text())
    metadata = output.tables[2].payload["metadata"]
    for key in ("input_rows", "checkpoints", "runs", "crossing_rows", "group_rows"):
        assert metadata[key] == proof[key]
    crossed_90 = [r for r in output.tables[0].csv_rows if r["fraction"] == 0.9 and not r["censored"]]
    assert len(crossed_90) == 9
    assert {(r["student"], r["arm"]) for r in crossed_90} == {("gaussian", "kd")}
