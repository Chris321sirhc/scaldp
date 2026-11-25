"""A9 ranked clip selection and exact six-run regression."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from scaldp.analysis.analyses import results_clip_selection as analysis
from scaldp.analysis.results import synthetic
from scaldp.analysis.results.regression import regression_paths
from scaldp.analysis.results.scope import apply_scope, load_scope
from scaldp.analysis.results.schema import CPE, NATIVE_RETURN, RUN_TABLE_KEY
from scaldp.analysis.results.table import ScopedTable, load_scoped_table
from scaldp.analysis.hashing import sha256_file

ROOT = Path(__file__).resolve().parents[2]


def _table():
    frames = synthetic.synthetic_frames()
    scope = replace(
        load_scope(ROOT / "configs/results/scopes/full.yaml"),
        headline_condition="mixed",
        conditions=("mixed",),
        required_corrections={},
    )
    scoped_frames = apply_scope(frames, scope)
    return ScopedTable(
        **scoped_frames,
        scope=scope,
        table_sha256="test-table",
        table_path="test-table.pkl",
        scope_path=str(ROOT / "configs/results/scopes/full.yaml"),
    )


def _context(st, clips_dir):
    return SimpleNamespace(
        parameters={"clips_dir": str(clips_dir)},
        prepared={RUN_TABLE_KEY: st},
        req_hash="test-request",
        generator={},
        helper_hashes={},
        options={},
    )


def _clip_inputs(path: Path):
    (path / "selection.json").write_text(json.dumps({"selected": []}))
    (path / "manifest.json").write_text(
        json.dumps({"schema": "variant-clips/v1", "variants": []})
    )


def test_competition_ranks_and_native_return_break_equal_rank_sums():
    candidates = pd.DataFrame(
        [
            {"run_id": "a", NATIVE_RETURN: 10.0, CPE: 0.1},
            {"run_id": "b", NATIVE_RETURN: 9.0, CPE: 0.2},
            {"run_id": "c", NATIVE_RETURN: 8.0, CPE: 0.3},
        ]
    )
    ranked = analysis._rank(candidates).set_index("run_id")
    assert ranked["rank_sum"].tolist() == [4, 4, 4]
    selected = ranked.sort_values(
        ["rank_sum", NATIVE_RETURN, "run_id"],
        ascending=[True, False, True],
        kind="stable",
    ).iloc[0]
    assert selected.name == "a"


def test_analysis_uses_headline_condition_and_nulls_unrendered_clip(tmp_path, monkeypatch):
    st = _table()
    st = replace(st, scope=replace(st.scope, headline_condition="mixed-noslopes"))
    keys = ["student", "arm", "run_id", "lambda", "seed", "transitions"]
    records = []
    for condition, scores in (
        ("mixed", [("run-a", 10.0, 0.1), ("run-b", 9.0, 0.2)]),
        ("mixed-noslopes", [("run-a", 8.0, 0.3), ("run-b", 12.0, 0.1)]),
    ):
        for run_id, native, cpe in scores:
            for metric, value in ((NATIVE_RETURN, native), (CPE, cpe)):
                records.append(
                    dict(
                        student="gaussian",
                        arm="zero",
                        run_id=run_id,
                        **{"lambda": 0.0},
                        seed=0,
                        transitions=100,
                        condition=condition,
                        metric=metric,
                        value=value,
                        status="available",
                    )
                )
    monkeypatch.setattr(analysis, "final_seed_values", lambda *_args: pd.DataFrame(records))
    _clip_inputs(tmp_path)

    output = analysis.run(_context(st, tmp_path))
    table = output.tables[0]
    assert table.artifact_id == "clip-selection"
    assert table.payload["metadata"]["headline_condition"] == "mixed-noslopes"
    assert table.csv_rows[0]["run_id"] == "run-b"
    assert table.csv_rows[0]["clip_path"] is None
    assert table.csv_rows[0]["clip_sha256"] is None
    assert list(table.csv_rows[0]) == list(analysis._COLUMNS)


@pytest.mark.results_regression
def test_exact_six_selected_runs_match_selection_json():
    paths = regression_paths()
    if paths is None:
        pytest.skip("needs SCALDP_RUN_TABLE and SCALDP_RESULTS_BASELINE")
    run_table_path, baseline = paths
    scope_path = ROOT / "configs/results/scopes/full.yaml"
    st = load_scoped_table(run_table_path, sha256_file(run_table_path)[0], scope_path)
    clips_dir = baseline / "2026-10-28-variant-clips"
    output = analysis.run(_context(st, clips_dir))
    actual = pd.DataFrame(output.tables[0].csv_rows)
    target = json.loads((clips_dir / "selection.json").read_text(encoding="utf-8"))
    expected = pd.DataFrame(
        [
            {
                "student": row["student"],
                "arm": row["arm"],
                "run_id": row["run_id"],
                "lambda": row["lambda"],
                "seed": row["training_seed"],
                "transitions": row["transitions"],
                NATIVE_RETURN: row[NATIVE_RETURN],
                "cpe": row[CPE],
                f"{NATIVE_RETURN}_rank": row[f"{NATIVE_RETURN}_rank"],
                "cpe_rank": row[f"{CPE}_rank"],
                "rank_sum": row["rank_sum"],
            }
            for row in target["selected"]
        ]
    )
    columns = expected.columns.tolist()
    pd.testing.assert_frame_equal(
        actual[columns].sort_values(["student", "arm"]).reset_index(drop=True),
        expected.sort_values(["student", "arm"]).reset_index(drop=True),
        check_exact=True,
        check_dtype=False,
    )
    assert len(actual) == 6
    assert actual["clip_path"].notna().all() and actual["clip_sha256"].notna().all()


def test_clip_index_checks_video_hash(tmp_path):
    video = tmp_path / "gaussian-zero.mp4"
    video.write_bytes(b"clip")
    digest = hashlib.sha256(b"clip").hexdigest()
    (tmp_path / "selection.json").write_text(
        json.dumps({"selected": [{"run_id": "run-a"}]})
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "variant-clips/v1",
                "variants": [{"run_id": "run-a", "output": {"path": video.name, "sha256": digest}}],
            }
        )
    )
    clips, inputs = analysis._clip_index(tmp_path)
    assert clips["run-a"] == {"path": str(video.resolve()), "sha256": digest}
    assert len(inputs) == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
