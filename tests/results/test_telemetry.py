"""A10 telemetry contracts and exact full-scope collection regression."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from scaldp.analysis.analyses.results_telemetry import _frames, run
from scaldp.analysis.errors import RequestError
from scaldp.analysis.hashing import sha256_file
from scaldp.analysis.registry import REGISTRY
from scaldp.analysis.request import AnalysisRequest, Options, RunTableInput
from scaldp.analysis.results import synthetic
from scaldp.analysis.results.regression import assert_matches_csv, regression_paths
from scaldp.analysis.results.schema import RUN_TABLE_KEY, parse_scope
from scaldp.analysis.results.table import ScopedTable, load_scoped_table
from scaldp.analysis.runner import build_analysis_bundle


def _table():
    f = synthetic.synthetic_frames()
    return ScopedTable(
        f["runs"],
        f["evals"],
        f["histories"],
        parse_scope(synthetic.synthetic_scope_data(), "0" * 64),
        "f" * 64,
    )


def _add(st, rid, key, value, transitions=2000, line=20):
    h = st.histories
    h.loc[len(h)] = [
        rid,
        key,
        "transitions",
        transitions,
        transitions,
        transitions // 100,
        value,
        f"/synthetic/{rid}/metrics.jsonl",
        "0" * 64,
        line,
    ]


def _ctx(st, keys=None):
    return SimpleNamespace(
        prepared={RUN_TABLE_KEY: st},
        parameters={"keys": keys},
        req_hash="a" * 64,
        generator={},
        helper_hashes={},
        options=Options(),
    )


def test_missing_timers_and_keys_are_omitted():
    st = _table()
    frames, warnings = _frames(st)
    assert frames["compute"].empty
    assert frames["logged-final-diagnostics"].empty
    assert not warnings
    assert set(frames["diagnostic-histories"].raw_key) == {
        "Train/mean_reward",
        "transitions",
    }
    assert not frames["diagnostic-histories"].run_id.str.contains("teacher").any()
    # Blind/context run with no history gets no invented observations.
    assert synthetic.BLIND_RUN not in set(frames["training-series"].run_id)


def test_partial_timer_is_not_zero_filled():
    st = _table()
    rid = st.runs.iloc[0].run_id
    _add(st, rid, "Perf/collection_time", 2.5)
    frames, warnings = _frames(st)
    row = frames["compute"].iloc[0]
    assert row.collection_seconds == 2.5
    assert row.learning_seconds is None
    assert row.component_seconds is None
    assert row.gpu is None
    assert row.learning_count is None
    assert "GPU identity absent" in warnings[0]


def test_compute_record_order_and_last_record_diagnostics():
    st = _table()
    st.runs["gpu"] = "test GPU"
    rid = st.runs.iloc[0].run_id
    for t, line, collection, learning in [(1000, 10, 1.25, 2.5), (2000, 20, 3.25, 4.5)]:
        _add(st, rid, "Perf/collection_time", collection, t, line)
        _add(st, rid, "Perf/learning_time", learning, t, line)
        _add(st, rid, "trudi/critic_loss", collection, t, line)
    frames, warnings = _frames(st)
    row = frames["compute"].iloc[0]
    assert (row.collection_seconds, row.learning_seconds, row.component_seconds) == (
        4.5,
        7.0,
        11.5,
    )
    assert (row.updates, row.telemetry_rows, row.gpu) == (2, 21, "test GPU")
    assert not warnings
    final = frames["logged-final-diagnostics"]
    assert final[["raw_key", "value", "source_line"]].to_dict("records") == [
        {"raw_key": "trudi/critic_loss", "value": 3.25, "source_line": 21}
    ]


def test_keys_filter_does_not_filter_compute_or_source_proof():
    st = _table()
    rid = st.runs.iloc[0].run_id
    _add(st, rid, "Perf/collection_time", 5.0)
    _add(st, rid, "trudi/eta_min", 0.25)
    frames, _ = _frames(st, ["trudi/eta_min"])
    assert set(frames["diagnostic-histories"].raw_key) == {"trudi/eta_min"}
    assert frames["compute"].iloc[0].collection_seconds == 5.0
    assert len(frames["telemetry-sources"]) == 30
    assert frames["training-series"].key.unique().tolist() == ["trudi/eta_min"]
    assert not _frames(st, [])[0]["diagnostic-histories"].shape[0]


def test_training_mean_uses_shared_clocks_and_keeps_ablations_separate():
    st = _table()
    rid = synthetic.run_id("trudi", "zero", 0.0, 0)
    _add(st, rid, "Train/mean_reward", 99.0, 3000, 30)
    frames, _ = _frames(st)
    group = frames["training-series"].query('student == "trudi" and arm == "zero"')
    means = group.loc[group.seed == "mean"]
    assert means.transitions.tolist() == [1000, 2000]
    assert means.value.tolist() == [16.125, 17.125]
    # A fourth seed in a different ablation must not enter that mean.
    st.runs.loc[st.runs.run_id == synthetic.BLIND_RUN, ["student", "arm", "lambda"]] = [
        "trudi",
        "zero",
        0.0,
    ]
    _add(st, synthetic.BLIND_RUN, "Train/mean_reward", 999.0)
    series = _frames(st)[0]["training-series"]
    normal = series.loc[
        (series.run_id == "three-seed arithmetic mean")
        & (series.student == "trudi")
        & (series.arm == "zero")
    ]
    assert normal.value.tolist() == [16.125, 17.125]


def test_nonfinite_omitted_and_raw_transition_axis_restored_once():
    st = _table()
    rid = st.runs.iloc[0].run_id
    _add(st, rid, "trudi/eta_min", float("nan"))
    _add(st, rid, "trudi/eta_max", float("inf"))
    frame = _frames(st)[0]["diagnostic-histories"]
    assert not frame.raw_key.str.startswith("trudi/eta").any()
    assert len(frame.query('raw_key == "transitions"')) == 60


def test_display_sampling_keeps_endpoints_without_interpolation():
    st = _table()
    rid = st.runs.iloc[0].run_id
    for i in range(1, 401):
        _add(st, rid, "trudi/eta_min", i / 8.0, i * 100, i)
    series = _frames(st)[0]["training-series"]
    values = series.loc[(series.run_id == rid) & (series.key == "trudi/eta_min")]
    assert len(values) <= 181
    assert values.transitions.iloc[[0, -1]].tolist() == [100, 40000]
    assert values.value.tolist() == [x / 800.0 for x in values.transitions]
    # The metric is absent from the other seeds, so there is no mean.
    assert not ((series.key == "trudi/eta_min") & (series.seed == "mean")).any()


def test_analysis_preserves_reader_overlap_decisions():
    st = _table()
    rid = st.runs.iloc[0].run_id
    _add(st, rid, "trudi/eta_min", 0.25, 2000, 19)
    _add(st, rid, "trudi/eta_min", 0.5, 2000, 20)
    h = _frames(st)[0]["diagnostic-histories"]
    # No second deduplication is applied to the frame handed over by the reader.
    assert h.loc[
        (h.run_id == rid) & (h.raw_key == "trudi/eta_min"), "value"
    ].tolist() == [0.25, 0.5]


def test_run_emits_five_artifacts_with_provenance_and_rows():
    out = run(_ctx(_table()))
    assert {t.artifact_id for t in out.tables} == {
        s.artifact_id for s in REGISTRY["results_telemetry"].outputs
    }
    for table in out.tables:
        assert table.payload["metadata"]["rows"] == table.csv_rows
        assert table.payload["metadata"]["scope_id"] == "synthetic"
        assert [i["role"] for i in table.payload["provenance"]["inputs"]] == [
            "run-table",
            "scope",
        ]
    with pytest.raises(RequestError, match="keys must be"):
        run(_ctx(_table(), "bad"))


def test_registered_runner_exports_analysis(tmp_path):
    path, digest, scope = synthetic.write_synthetic(tmp_path / "table")
    request = AnalysisRequest(
        ["results_telemetry"],
        None,
        tmp_path / "out",
        run_table=RunTableInput(path, digest, scope),
    )
    result = build_analysis_bundle(request)
    assert result.exit_code == 0, result.bundle.get("warnings")
    diagnostic_csv = list(
        result.output_dir.rglob("*-diagnostic-histories.csv.gz")
    )
    assert len(diagnostic_csv) == 1
    assert diagnostic_csv[0].read_bytes().startswith(b"\x1f\x8b")
    assert len(list(result.output_dir.rglob("*-telemetry-sources.json"))) == 1


@pytest.fixture(scope="module")
def regression():
    paths = regression_paths()
    if paths is None:
        pytest.skip(
            "set SCALDP_RUN_TABLE and SCALDP_RESULTS_BASELINE for exact regression"
        )
    path, baseline = paths
    st = load_scoped_table(
        path, sha256_file(path)[0], Path("configs/results/scopes/full.yaml")
    )
    frames, warnings = _frames(st)
    return frames, baseline, warnings


@pytest.mark.results_regression
def test_compute_exact(regression):
    frames, base, _ = regression
    assert_matches_csv(
        frames["compute"],
        base / "2026-10-27-results-collection/compute.csv",
        keys=["run_id"],
        ignore=["source"],
    )


@pytest.mark.results_regression
def test_diagnostic_histories_exact(regression):
    frames, base, _ = regression
    h = frames["diagnostic-histories"]
    assert (
        len(h),
        h.run_id.nunique(),
        len(h[["run_id", "transitions"]].drop_duplicates()),
        h.raw_key.nunique(),
    ) == (4319976, 42, 24150, 367)
    assert_matches_csv(
        h,
        base / "2026-10-27-results-collection/diagnostic-histories.csv.gz",
        keys=["run_id", "transitions", "raw_key"],
        ignore=["source", "source_line"],
    )


@pytest.mark.results_regression
def test_logged_final_diagnostics_exact(regression):
    frames, base, _ = regression
    assert len(frames["logged-final-diagnostics"]) == 5874
    assert_matches_csv(
        frames["logged-final-diagnostics"],
        base
        / "2026-10-27-results-collection/pipeline/readiness/logged-final-diagnostics.csv",
        keys=["run_id", "transitions", "raw_key"],
        ignore=["source", "source_line"],
    )


@pytest.mark.results_regression
def test_telemetry_source_hashes_and_lines_exact(regression):
    frames, base, _ = regression
    expected = json.loads(
        (base / "2026-10-27-results-collection/telemetry-sources.json").read_text()
    )
    sources = frames["telemetry-sources"]
    assert len(sources) == len(expected) == 42
    assert set(zip(sources.source_sha256, sources.lines)) == {
        (r["sha256"], r["lines"]) for r in expected
    }


@pytest.mark.results_regression
def test_training_series_exact(regression):
    frames, base, _ = regression
    expected = pd.read_csv(
        base / "2026-10-27-results-render/training-series.csv",
        float_precision="round_trip",
    )
    actual = (
        frames["training-series"]
        .rename(columns={"lambda": "weight", "key": "metric"})
        .drop(columns="scope_id")
    )
    expected = expected.drop(
        columns="axis_value"
    )  # formatted label, not a measurement in the new contract
    keys = ["student", "arm", "weight", "metric", "seed", "transitions"]
    pd.testing.assert_frame_equal(
        actual[expected.columns].sort_values(keys).reset_index(drop=True),
        expected.sort_values(keys).reset_index(drop=True),
        check_dtype=False,
        check_exact=True,
    )
    # The linked baseline has 116 series groups; the plan's 119 is reported
    # as a source discrepancy rather than filled with invented series.
    assert len(actual[["student", "arm", "weight", "metric"]].drop_duplicates()) == 116
