"""A5 unit contracts and exact full-scope collection regressions."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from scaldp.analysis.hashing import sha256_file
from scaldp.analysis.results.curves import (
    _auc_tables,
    _curves,
    comparability,
    curve_rows,
    headline_curves,
    trapezoid_auc,
)
from scaldp.analysis.results.regression import (
    assert_matches_csv,
    assert_matches_json,
    regression_paths,
)
from scaldp.analysis.results.synthetic import (
    CHECKPOINTS,
    SYNTHETIC_UNCORRECTED_RUN,
    synthetic_frames,
    write_synthetic,
)
from scaldp.analysis.results.table import load_scoped_table


@pytest.fixture
def table(tmp_path):
    path, sha, scope = write_synthetic(tmp_path)
    return load_scoped_table(path, sha, scope)


def test_corrected_gap_has_no_raw_fallback(table):
    rows = curve_rows(table)
    assert not (
        (rows.run_id == SYNTHETIC_UNCORRECTED_RUN)
        & (rows.transitions == CHECKPOINTS[0])
    ).any()
    assert [t for t, _ in headline_curves(table)[SYNTHETIC_UNCORRECTED_RUN]] == [
        CHECKPOINTS[-1]
    ]
    assert (
        len(rows) == 122
    )  # 31 analysed runs, two rows/checkpoint, minus the two refused rows
    assert not rows.run_id.str.contains("teacher|historical").any()


def test_partial_checkpoint_is_not_renormalized(tmp_path):
    frames = synthetic_frames()
    rid = SYNTHETIC_UNCORRECTED_RUN
    cells = frames["evals"]
    frames["evals"] = cells.loc[
        ~(
            (cells.run_id == rid)
            & (cells.transitions == CHECKPOINTS[-1])
            & (cells.condition == "mixed")
            & (cells.terrain_row == 3)
        )
    ]
    table = load_scoped_table(*write_synthetic(tmp_path, frames))
    assert rid not in headline_curves(table)


def test_trapezoids_observed_only():
    assert trapezoid_auc([(20, 4), (10, 2), (30, 8)]) == 90
    assert trapezoid_auc([(10, 2), (20, 4), (30, 8)], (0, 20)) == 30
    with pytest.raises(ValueError):
        trapezoid_auc([(10, 2)])
    with pytest.raises(ValueError):
        trapezoid_auc([(10, 2), (10, 3)])


def test_runner_artifacts_and_figures(table, tmp_path):
    from scaldp.analysis.analyses.results_curves import run
    from scaldp.analysis.results.schema import RUN_TABLE_KEY
    from scaldp.analysis.request import Options

    ctx = SimpleNamespace(
        prepared={RUN_TABLE_KEY: table},
        parameters={"metric": "task_return_v1"},
        req_hash="unit",
        generator={},
        helper_hashes={},
        options=Options(),
    )
    output = run(ctx)
    assert len(output.tables) == 7
    assert len(output.figures) == 4
    assert all(t.payload["provenance"]["inputs"] for t in output.tables)
    for fig in output.figures:
        path = tmp_path / f"{fig.artifact_id}.{fig.ext}"
        fig.render(path)
        assert path.stat().st_size > 100


@pytest.fixture(scope="module")
def real_table():
    paths = regression_paths()
    if paths is None:
        pytest.skip("needs SCALDP_RUN_TABLE and SCALDP_RESULTS_BASELINE")
    table, baseline = paths
    return (
        load_scoped_table(
            table, sha256_file(table)[0], Path("configs/results/scopes/full.yaml")
        ),
        baseline / "2026-10-27-results-collection",
    )


@pytest.mark.results_regression
@pytest.mark.parametrize(
    "student,kind",
    [(s, k) for s in ("gaussian", "trudi") for k in ("curve-rows", "curves")],
)
def test_curve_regression(real_table, student, kind):
    st, baseline = real_table
    frame = curve_rows(st) if kind == "curve-rows" else _curves(st)
    keys = ["run_id", "transitions"] + (["terrain_row"] if kind == "curve-rows" else [])
    assert_matches_csv(
        frame,
        baseline / f"{student}-{kind}.csv",
        keys=keys,
        ignore=["source"],
        where={"student": student},
    )


@pytest.mark.results_regression
def test_comparability_regression(real_table):
    st, baseline = real_table
    assert_matches_json(
        comparability(curve_rows(st)), baseline / "curve-comparability.json"
    )


@pytest.mark.results_regression
@pytest.mark.parametrize(
    "common,summary", [(c, s) for c in (False, True) for s in (False, True)]
)
def test_auc_regression(real_table, common, summary):
    st, baseline = real_table
    raw = curve_rows(st)
    tables = _auc_tables(_curves(st), comparability(raw), raw, common=common)
    name = (
        ("common-window-" if common else "") + "auc" + ("-summaries" if summary else "")
    )
    frame = tables[int(summary)]
    assert_matches_csv(
        frame,
        baseline / f"gaussian-{name}.csv",
        keys=["arm", "weight"] if summary else ["run_id"],
        ignore=["source"],
        where={"student": "gaussian"},
    )


def test_segmented_runtime_refuses_only_outlier(tmp_path):
    import json
    import pandas as pd

    rows, points = [], []
    for seed in (0, 1, 2):
        for transitions in (10, 20, 30):
            fingerprint = (
                "early-outlier" if seed == 0 and transitions == 10 else "shared"
            )
            directory = tmp_path / str(seed) / str(transitions)
            directory.mkdir(parents=True)
            (directory / "identity.json").write_text(
                json.dumps({"runtime": {"parent_commit": fingerprint}})
            )
            rows.append(
                dict(
                    student="gaussian",
                    run_id=f"run{seed}",
                    transitions=transitions,
                    terrain_row=0,
                    fingerprint=fingerprint,
                    source=str(directory / "summary.json"),
                )
            )
            points.append(
                dict(
                    scope_id="unit",
                    student="gaussian",
                    run_id=f"run{seed}",
                    arm="zero",
                    weight=0.0,
                    seed=seed,
                    transitions=transitions,
                    value=2.0,
                    source="unit",
                )
            )
    raw = pd.DataFrame(rows)
    info = comparability(raw)
    assert info["common_window"] == [20, 30]
    assert info["mismatched_points"] == [10]
    auc, summary = _auc_tables(pd.DataFrame(points), info, raw)
    assert auc.set_index("run_id").loc["run0", "status"].startswith("unavailable:")
    assert (auc.loc[auc.run_id != "run0", "status"] == "available").all()
    assert summary.status.iloc[0].startswith("not pooled:")
    common, common_summary = _auc_tables(pd.DataFrame(points), info, raw, common=True)
    assert common.normalized_auc.tolist() == [2.0, 2.0, 2.0]
    assert common_summary.iqm.iloc[0] == 2.0
