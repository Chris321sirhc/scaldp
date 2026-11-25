"""Evaluation campaigns append verified evidence without changing training cohorts."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from scaldp.analysis.adapters.managed_grid import cell_condition_fingerprint
from scaldp.analysis.run_table import build_table
from scaldp.analysis.selector import Selection
from scaldp.reporting.thesis.run_table_inputs import bind_eval_campaign, prepare_selection
from tests.eval.test_consumers_managed_grid import GridFixture


def campaign_fixture(tmp_path):
    campaign = tmp_path / "campaign"
    fixtures, runs, jobs = [], [], []
    for name in ("bound", "refused"):
        native = GridFixture(tmp_path / "runs" / name, conditions=("mixed",))
        run = native.run(run_id=name)
        run.raw = {"run_table": {
            "cohort": "final-42", "train_terrain": "mixed",
            "inputs_ablation": "none", "spawn_regime": "default",
        }}
        harvested = GridFixture(
            campaign / "harvest" / "final" / name,
            conditions=("mixed-noslopes",), name="eval-mixed-noslopes",
        )
        for attempt in harvested.attempts.values():
            attempt.resolved["provenance"] = {"terrain_exposure": {
                "spawn_rule": {"id": "waves_surface_lift_v1"},
            }}
        for fixture in (native, harvested):
            for directory, attempt in fixture.attempts.items():
                (directory / "summary.json").write_text(json.dumps(attempt.summary))
        fixtures.extend((native, harvested))
        runs.append(run)
        jobs.append({"campaign_slug": "final", "run": name,
                     "run_dir": f"/workspace/logs/final/{name}"})
    # Planned but unharvested work must contribute neither sources nor placeholders.
    jobs.append({"campaign_slug": "final", "run": "pending",
                 "run_dir": "/workspace/logs/final/pending"})
    (campaign / "deployment-plan.json").write_text(json.dumps({"waves": [{"jobs": jobs}]}))
    return campaign, fixtures, Selection(runs)


def test_bound_and_refused_grids_keep_full_scope_and_cell_provenance(tmp_path):
    campaign, fixtures, selection = campaign_fixture(tmp_path)
    attempts = {path: value for fixture in fixtures for path, value in fixture.attempts.items()}

    def verifier(directory, artifact_map=None):
        directory = Path(directory)
        if "/refused/eval-mixed-noslopes/" in str(directory):
            raise ValueError("synthetic runtime receipt mismatch")
        if "/eval-mixed-noslopes/" in str(directory):
            assert artifact_map["/workspace/logs/final/bound"] == str(
                campaign / "harvest/final/bound"
            )
        return attempts[directory]

    with patch("scaldp.eval.saved_results.read_verified_attempt", side_effect=verifier):
        baseline = build_table(selection)
        notes = bind_eval_campaign(selection, tmp_path, campaign, [])
        assert len(notes) == 2
        # A repeated CLI campaign is idempotent, as is direct binding.
        assert bind_eval_campaign(selection, tmp_path, campaign, []) == []
        frames = build_table(selection)

    assert list(frames["runs"].run_id) == ["bound", "refused"]
    rows = frames["evals"].query("condition == 'mixed-noslopes'")
    assert set(rows.run_id) == {"bound"}
    assert len(rows) == 4 * 14  # two checkpoints, two rows, 14 managed metrics
    assert set(rows.source) == {"eval-mixed-noslopes"}
    assert set(rows.correction) == {"waves_surface_lift_v1"}
    expected = {cell_condition_fingerprint(a.identity) for a in fixtures[1].attempts.values()}
    assert set(rows.condition_fingerprint) == expected
    refusals = frames["evals"].attrs["refusals"]
    assert len(refusals) == 2
    assert {r["run_id"] for r in refusals} == {"refused"}
    assert all("runtime receipt mismatch" in r["reason"] for r in refusals)
    full = frames["evals"].query("condition == 'mixed'").reset_index(drop=True)
    # Appending the first non-null correction lets pandas infer a string dtype.
    pd.testing.assert_frame_equal(full, baseline["evals"].astype(full.dtypes))
    pd.testing.assert_frame_equal(frames["histories"], baseline["histories"])


def test_prepare_selection_without_eval_campaign_preserves_sources(tmp_path):
    _, fixtures, selection = campaign_fixture(tmp_path)
    with patch("scaldp.reporting.thesis.run_table_inputs.expert_records", return_value=selection.runs):
        default, notes = prepare_selection(tmp_path, tmp_path / "default.inputs.json")
        explicit_empty, other_notes = prepare_selection(
            tmp_path, tmp_path / "empty.inputs.json", eval_campaigns=[]
        )
    assert default == explicit_empty
    assert notes == other_notes
    assert all(len(run.sources) == 1 for run in default.runs)
    assert all(source.declared_path == "managed-grid" for run in default.runs for source in run.sources)
    attempts = {path: value for fixture in fixtures for path, value in fixture.attempts.items()}
    with patch("scaldp.eval.saved_results.read_verified_attempt",
               side_effect=lambda directory, artifact_map=None: attempts[Path(directory)]):
        expected = build_table(selection)
        for candidate in (default, explicit_empty):
            frames = build_table(candidate)
            for name in expected:
                pd.testing.assert_frame_equal(frames[name], expected[name])


def test_malformed_harvested_grid_becomes_refusal(tmp_path):
    campaign, fixtures, selection = campaign_fixture(tmp_path)
    (fixtures[1].grid / "grid.json").write_text('{"state": "complete"}')
    bind_eval_campaign(selection, tmp_path, campaign, [])
    attempts = {path: value for fixture in fixtures for path, value in fixture.attempts.items()}
    with patch("scaldp.eval.saved_results.read_verified_attempt",
               side_effect=lambda directory, artifact_map=None: attempts[Path(directory)]):
        frames = build_table(selection)
    rows = frames["evals"].query("run_id == 'bound'")
    assert set(rows.condition) == {"mixed"}
    refusal = next(r for r in frames["evals"].attrs["refusals"] if r["run_id"] == "bound")
    assert refusal["source"] == "eval-mixed-noslopes"
    assert "grid lists no checkpoints" in refusal["reason"]


def test_oracle_attempts_bind_to_existing_reference_and_remain_verified(tmp_path):
    from scaldp.analysis.hashing import sha256_file
    from tests.eval.test_consumers_managed_grid import attempt

    campaign = tmp_path / "campaign"
    oracle = campaign / "harvest/2026-10-30-mixed-noslopes-expert-reference"
    directory = oracle / "go2-fwdscan-noslopes-reference--oracle--r0"
    directory.mkdir(parents=True)
    (campaign / "deployment-plan.json").write_text('{"waves": []}')
    receipt = tmp_path / "runtime-evidence.json"
    receipt.write_text('{"receipt": true}')
    (directory / "runtime-verification.json").write_text(json.dumps({
        "evidence_sha256": sha256_file(receipt)[0],
    }))
    verified = attempt(directory, 128, "mixed-noslopes", 0, sensor="scan")
    verified.resolved["provenance"] = {"terrain_exposure": {
        "spawn_rule": {"id": "waves_surface_lift_v1"},
    }}
    (directory / "summary.json").write_text(json.dumps(verified.summary))
    run = GridFixture(tmp_path / "reference").run(run_id="fwdscan_oracle")
    run.sources = []
    selection = Selection([run])
    bind_eval_campaign(selection, tmp_path, campaign, [receipt])
    assert len(run.sources) == 1
    assert run.sources[0].artifact_map["runtime-evidence"] == str(receipt)
    with patch("scaldp.eval.saved_results.read_verified_attempt", return_value=verified):
        rows = build_table(selection)["evals"]
    assert set(rows.run_id) == {"fwdscan_oracle"}
    assert set(rows.condition) == {"mixed-noslopes"}
    assert set(rows.correction) == {"waves_surface_lift_v1"}
    assert set(rows.source) == {f"eval-mixed-noslopes/{directory.name}"}
    with patch("scaldp.eval.saved_results.read_verified_attempt",
               side_effect=ValueError("oracle runtime mismatch")):
        refused = build_table(selection)["evals"]
    assert refused.empty
    assert "oracle runtime mismatch" in refused.attrs["refusals"][0]["reason"]
