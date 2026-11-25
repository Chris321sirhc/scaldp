"""EF6b package 2: managed checkpoint grids feed analysis without hand edits.

The verifier (`read_verified_attempt`) is patched with constructed attempts:
these tests prove the grid reader's admission, naming and table maths, not
saved-byte verification (P1 owns that). `RealSmokeTests` reads the two KIT
depth smokes when their copybacks exist locally.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scaldp.analysis.adapters import read_source
from scaldp.analysis.adapters.managed_grid import (
    cell_condition_fingerprint,
    overlay_rescore,
    rescore_dirs,
)
from scaldp.analysis.errors import AnalysisError, ProfileConflictError
from scaldp.analysis.selector import RunRecord, SourceRef
from scaldp.eval.saved_results import VerifiedAttempt, VerifiedAttemptRefused

SHA = {128: "a" * 64, 256: "b" * 64}
ROWS = (0, 3)


def metric(mean, *, valid=4, reasons=None, sd=0.5):
    return {
        "mean": mean,
        "population_sd": sd,
        "trial_ci_95": None if mean is None else [mean - 0.1, mean + 0.1],
        "valid_count": valid,
        "requested_count": 4,
        "invalid_reasons": reasons or {},
    }


def summary(scale, *, cpe=0.2):
    travel = {
        name: metric(scale * value)
        for name, value in (
            ("path_length", 1.0),
            ("displacement", 0.8),
            ("straightness", 0.9),
            ("commanded_path", 1.2),
            ("path_efficiency", 0.7),
            ("displacement_efficiency", 0.6),
            ("command_progress", 0.5),
        )
    }
    travel["command_progress_efficiency"] = metric(
        cpe, valid=3, reasons={"commanded_path_below_floor": 1}
    )
    return {
        "state": "complete",
        "requested_count": 4,
        "actual_count": 4,
        "analysis": {"analysis_seed": 0, "replicates": 10},
        "metrics": {
            "task_return_v1": metric(10.0 * scale),
            "survival_v1": {
                "survived_to_horizon_fraction": 0.5,
                "survived_to_horizon_trial_ci_95": [0.25, 0.75],
                "survival_seconds_mean": 3.0 * scale,
                "survival_seconds_trial_ci_95": [2.0, 4.0],
                "terminated_count": 2,
                "truncated_count": 2,
                "horizon_censored_count": 2,
                "valid_count": 4,
                "requested_count": 4,
                "invalid_reasons": {},
            },
            "fall_v1": metric(0.25),
            "tracking_xy_v1": metric(0.3),
            "tracking_yaw_v1": metric(0.4),
            "travel_v1": {"fields": travel, "valid_count": 4, "requested_count": 4},
        },
    }


def cell_id(condition, row):
    return f"grid--student--{condition}--r{row}--terrain0-command0-sensor0-actor0"


def attempt(directory, transitions, condition, row, *, sensor="depth", scale=1.0):
    condition_facts = {
        "id": condition,
        "protocol": "terrain_subset_v1",
        "terrain": {"families": [condition]},
        "rows": list(ROWS),
        "row_weights": [0.5, 0.5],
        "observation_profiles": {sensor: {"task_id": "Task-Depth"}},
    }
    identity = {
        "schema": "eval-trial-identity/v1",
        "cell": {"id": cell_id(condition, row)},
        "policy": {"checkpoint": {"sha256": SHA[transitions]}},
        "world": {"terrain": condition, "row": row},
        "observation": {"sensor": sensor},
        "protocol": {"condition": condition, "row": row},
    }
    identity["identity_sha256"] = f"{transitions}-{condition}-{row}"
    return VerifiedAttempt(
        directory=str(directory),
        status={"state": "complete"},
        summary=summary(scale * (1 + row / 10)),
        identity=identity,
        resolved={
            "cell": {
                "id": cell_id(condition, row),
                "row": row,
                "weight": 0.5,
                "condition": condition_facts,
                "policy": {
                    "id": "student",
                    "loader": "go2_depth_trudi",
                    "observation_profile": sensor,
                },
            },
            "policy": {
                "provenance": {
                    "transitions": transitions,
                    "training_task_id": "Task-Depth",
                    "training_seed": 0,
                }
            },
        },
        policy={"architecture": {"profile": "canonical_reverse_base"}},
        records=(),
        runtime_receipt={"verified": True},
        checkpoint={"sha256": SHA[transitions]},
        producer={},
        bindings={},
    )


class GridFixture:
    def __init__(
        self, root: Path, conditions=("stairs",), checkpoints=(128, 256), name="managed-grid", scale=1.0
    ):
        self.root = root
        self.grid = root / name
        self.attempts = {}
        records = []
        for transitions in checkpoints:
            cells = []
            for condition in conditions:
                for row in ROWS:
                    cid = cell_id(condition, row)
                    directory = self.grid / str(transitions) / "out" / cid
                    directory.mkdir(parents=True)
                    self.attempts[directory] = attempt(
                        directory, transitions, condition, row, scale=scale
                    )
                    cells.append(cid)
            records.append(
                {
                    "transitions": transitions,
                    "checkpoint_sha256": SHA[transitions],
                    "cells": cells,
                }
            )
        self.record = {
            "state": "complete",
            "checkpoints": records,
            "requested_interval_transitions": 128,
            "requested_total_transitions": max(checkpoints),
        }
        self.write()

    def write(self):
        (self.grid / "grid.json").write_text(json.dumps(self.record))

    def verifier(self, directory, artifact_map=None):
        return self.attempts[Path(directory)]

    def source(self):
        return SourceRef(
            source_id="grid",
            kind="managed_grid",
            declared_path="managed-grid",
            condition=None,
            schema="managed-checkpoint-grid",
            axis_mapping={},
            run_dir=self.root,
            resolved_path=self.grid,
            artifact_map={"/workspace/logs": str(self.root)},
        )

    def run(self, profile="canonical_reverse_base", run_id="run"):
        return RunRecord(
            run_id,
            self.root,
            run_id,
            "go2_depth_velocity_v2",
            profile,
            "complete",
            "Task-Depth",
            [self.source()],
        )

    def read(self, **run):
        with patch(
            "scaldp.eval.saved_results.read_verified_attempt", side_effect=self.verifier
        ):
            return read_source(self.source(), self.run(**run))


class ManagedGridReaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.fixture = GridFixture(Path(self.temp.name))

    def test_frames_use_versioned_names_and_carry_travel_fields(self):
        result = self.fixture.read()
        keys = {frame.canonical_metric for frame in result.frames}
        self.assertIn("travel_v1/path_length", keys)
        self.assertIn("travel_v1/command_progress_efficiency", keys)
        self.assertIn("task_return_v1", keys)
        # Never a legacy canonical name: wire-name pooling is impossible.
        self.assertFalse(keys & {"return", "path_efficiency", "fall_rate"})
        cpe = [
            f
            for f in result.frames
            if f.canonical_metric == "travel_v1/command_progress_efficiency"
            and f.statistic == "mean"
        ]
        self.assertEqual(len(cpe), 4)
        self.assertEqual(cpe[0].derived["valid_count"], 3)
        self.assertEqual(
            cpe[0].derived["invalid_reasons"], {"commanded_path_below_floor": 1}
        )
        self.assertEqual({f.terrain_row for f in cpe}, set(ROWS))
        self.assertEqual({f.axis_value for f in cpe}, {128, 256})
        self.assertEqual({f.sample_count for f in cpe}, {4})

    def test_condition_fingerprint_is_stable_across_checkpoints_not_sensors(self):
        result = self.fixture.read()
        self.assertEqual(len({f.condition_fingerprint for f in result.frames}), 1)
        first = attempt(Path("x"), 128, "stairs", 0)
        depth = cell_condition_fingerprint(first.identity)
        other = copy.deepcopy(first.identity)
        other["policy"] = {"anything": "else"}
        self.assertEqual(cell_condition_fingerprint(other), depth)
        other["observation"] = {"sensor": "scan"}
        self.assertNotEqual(cell_condition_fingerprint(other), depth)

    def test_null_mean_becomes_a_gap_not_a_frame(self):
        target = next(iter(self.fixture.attempts))
        self.fixture.attempts[target].summary["metrics"]["travel_v1"]["fields"][
            "path_efficiency"
        ] = metric(None, valid=0, reasons={"commanded_path_below_floor": 4})
        result = self.fixture.read()
        self.assertEqual(len(result.coverage), 1)
        self.assertEqual(
            result.coverage[0].canonical_metric, "travel_v1/path_efficiency"
        )
        self.assertIn("commanded_path_below_floor", result.coverage[0].reason)

    def test_incomplete_grid_refuses(self):
        self.fixture.record["state"] = "preview"
        self.fixture.write()
        with self.assertRaisesRegex(AnalysisError, "only complete grids"):
            self.fixture.read()

    def test_missing_and_unlisted_cell_directories_refuse(self):
        self.fixture.record["checkpoints"][0]["cells"].pop()
        self.fixture.write()
        with self.assertRaisesRegex(AnalysisError, "unlisted="):
            self.fixture.read()
        self.fixture.record["checkpoints"][0]["cells"].append("ghost-cell")
        self.fixture.write()
        with self.assertRaisesRegex(AnalysisError, "missing=\\['ghost-cell'\\]"):
            self.fixture.read()

    def test_checkpoint_hash_and_training_run_must_match_the_grid(self):
        self.fixture.record["checkpoints"][1]["checkpoint_sha256"] = "c" * 64
        self.fixture.write()
        with self.assertRaisesRegex(AnalysisError, "differs from the grid record"):
            self.fixture.read()
        self.fixture.record["checkpoints"][1]["checkpoint_sha256"] = SHA[256]
        self.fixture.write()
        last = list(self.fixture.attempts)[-1]
        self.fixture.attempts[last].resolved["policy"]["provenance"]["training_seed"] = 1
        with self.assertRaisesRegex(AnalysisError, "different training runs"):
            self.fixture.read()

    def test_verifier_refusal_names_the_cell(self):
        def refuse(directory, artifact_map=None):
            raise VerifiedAttemptRefused("runtime_evidence_unbound", {"hint": "map"})

        with patch("scaldp.eval.saved_results.read_verified_attempt", side_effect=refuse):
            with self.assertRaisesRegex(AnalysisError, "128/.*runtime_evidence_unbound"):
                read_source(self.fixture.source(), self.fixture.run())

    def test_declared_profile_must_agree_with_the_verified_policy(self):
        with self.assertRaises(ProfileConflictError):
            self.fixture.read(profile="gaussian_reverse_base")


class RescoreOverlayTests(unittest.TestCase):
    """H-E159: re-scored conditions replace whole conditions, never single rows."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.base = GridFixture(root / "base", conditions=("stairs", "waves")).read()
        self.rescore = GridFixture(root / "rescore", conditions=("waves",), checkpoints=(256,)).read()
        self.record = {
            "state": "complete",
            "kind": "rescore",
            "scope": {"conditions": ["waves"], "rows": list(ROWS)},
            "spawn_rule": {"id": "waves_surface_lift_v1"},
        }

    def overlay(self, rescore=None, record=None):
        return overlay_rescore(
            self.base.typed_assets["managed_grid"],
            rescore or self.rescore.typed_assets["managed_grid"],
            record or self.record,
            rescore_label="rescore-waves_surface_lift_v1",
        )

    def test_rescored_condition_replaces_its_rows_and_records_the_source(self):
        asset = self.overlay()
        sources = {
            (c["transitions"], c["condition"], c["row"]): c["source"] for c in asset["cells"]
        }
        self.assertEqual(len(sources), 8)
        for row in ROWS:
            self.assertEqual(sources[(256, "waves", row)], "rescore-waves_surface_lift_v1")
            self.assertEqual(sources[(128, "waves", row)], "managed-grid")
            self.assertEqual(sources[(256, "stairs", row)], "managed-grid")
        self.assertEqual(asset["sources"]["rescored"], [{"transitions": 256, "condition": "waves"}])
        self.assertEqual(asset["sources"]["spawn_rule"], "waves_surface_lift_v1")

    def test_a_partial_row_set_refuses_instead_of_mixing_sources(self):
        rescore = copy.deepcopy(self.rescore.typed_assets["managed_grid"])
        rescore["cells"] = [c for c in rescore["cells"] if c["row"] != 0]
        with self.assertRaisesRegex(AnalysisError, "never takes rows from two sources"):
            self.overlay(rescore=rescore)

    def test_wrong_kind_scope_training_or_checkpoint_refuse(self):
        with self.assertRaisesRegex(AnalysisError, "expected 'rescore'"):
            self.overlay(record={**self.record, "kind": None})
        # A scoped condition the grid does not score at that checkpoint is no gap ...
        self.overlay(record={**self.record, "scope": {"conditions": ["waves", "mixed"], "rows": [0, 3]}})
        # ... but one it scores and the re-score lacks would leave the condition split.
        with self.assertRaisesRegex(AnalysisError, "the managed grid scores"):
            self.overlay(record={**self.record, "scope": {"conditions": ["waves", "stairs"], "rows": [0, 3]}})
        rescore = copy.deepcopy(self.rescore.typed_assets["managed_grid"])
        rescore["training"] = {**rescore["training"], "training_seed": 7}
        with self.assertRaisesRegex(AnalysisError, "training run"):
            self.overlay(rescore=rescore)
        rescore = copy.deepcopy(self.rescore.typed_assets["managed_grid"])
        for cell in rescore["cells"]:
            cell["checkpoint_sha256"] = "c" * 64
        with self.assertRaisesRegex(AnalysisError, "checkpoint hashes differ"):
            self.overlay(rescore=rescore)

    def test_rescore_dirs_lists_only_rescore_siblings(self):
        run = Path(self.temp.name) / "run"
        for name in ("managed-grid", "rescore-b", "rescore-a", "videos"):
            (run / name).mkdir(parents=True)
        (run / "rescore-file").write_text("")
        self.assertEqual([p.name for p in rescore_dirs(run)], ["rescore-a", "rescore-b"])


class AdapterRescoreTests(unittest.TestCase):
    """Reading managed-grid/ overlays the run's rescore-*/ for every consumer."""

    RESCORE = "rescore-waves_surface_lift_v1"

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base = GridFixture(self.root, conditions=("stairs", "waves"))
        self.rescore = GridFixture(
            self.root, conditions=("waves",), name=self.RESCORE, scale=3.0
        )
        self.rescore.record.update(
            kind="rescore",
            scope={"conditions": ["waves", "mixed"], "rows": list(ROWS)},
            spawn_rule={"id": "waves_surface_lift_v1"},
        )
        self.rescore.write()
        self.maps = {}

    def verifier(self, directory, artifact_map=None):
        self.maps[Path(directory)] = dict(artifact_map or {})
        return {**self.base.attempts, **self.rescore.attempts}[Path(directory)]

    def read(self, **extra):
        source = self.base.source()
        source.artifact_map.update(extra)
        with patch("scaldp.eval.saved_results.read_verified_attempt", side_effect=self.verifier):
            return read_source(source, self.base.run())

    def returns(self, result):
        return {
            (f.axis_value, f.condition_id, f.terrain_row): (f.value, f.derived["source"])
            for f in result.frames
            if f.canonical_metric == "task_return_v1" and f.statistic == "mean"
        }

    def test_every_checkpoint_of_a_rescored_condition_reads_the_rescore(self):
        result = self.read()
        values = self.returns(result)
        self.assertEqual(len(values), 8)
        for transitions in (128, 256):
            for row in ROWS:
                waves = values[(transitions, "waves", row)]
                self.assertEqual(waves[1], self.RESCORE)
                self.assertAlmostEqual(waves[0], 30.0 * (1 + row / 10))
                self.assertEqual(values[(transitions, "stairs", row)][1], "managed-grid")
        asset = result.typed_assets["managed_grid"]
        self.assertEqual(
            {(c["transitions"], c["condition"], c["source"]) for c in asset["cells"]},
            {(t, c, self.RESCORE if c == "waves" else "managed-grid")
             for t in (128, 256) for c in ("stairs", "waves")},
        )
        self.assertEqual(len(result.raw_row_refs), 8)
        self.assertEqual(sum(self.RESCORE in r["path"] for r in result.raw_row_refs), 4)

    def test_rescore_off_reads_the_managed_grid_alone(self):
        result = self.read(rescore="off")
        self.assertTrue(all(v[1] == "managed-grid" for v in self.returns(result).values()))
        self.assertNotIn("rescore", next(iter(self.maps.values())))

    def test_two_rescore_dirs_refuse(self):
        (self.root / "rescore-other").mkdir()
        with self.assertRaisesRegex(AnalysisError, "2 re-score directories"):
            self.read()

    def test_each_cell_binds_to_the_receipt_it_recorded(self):
        receipts = {}
        for name in ("train", "rescore"):
            path = self.root / "receipts" / name / "runtime-evidence.json"
            path.parent.mkdir(parents=True)
            path.write_text(name)
            receipts[name] = path
        digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        for fixture, name in ((self.base, "train"), (self.rescore, "rescore")):
            for directory in fixture.attempts:
                (directory / "runtime-verification.json").write_text(
                    json.dumps({"evidence_sha256": digest(receipts[name])})
                )
        candidates = os.pathsep.join(str(p) for p in receipts.values())
        self.read(**{"runtime-evidence-candidates": candidates})
        for directory, mapping in self.maps.items():
            expected = "rescore" if self.RESCORE in str(directory) else "train"
            self.assertEqual(mapping["runtime-evidence"], str(receipts[expected]))
            self.assertNotIn("runtime-evidence-candidates", mapping)
        (directory / "runtime-verification.json").write_text('{"evidence_sha256": "0"}')
        with self.assertRaisesRegex(AnalysisError, "matches none of 2 candidate receipts"):
            self.read(**{"runtime-evidence-candidates": candidates})


class DeclaredRescoreTests(unittest.TestCase):
    """A harvested re-score grid binds through the rescore-dir/root keys."""

    RESCORE = "rescore-waves_surface_lift_v1"

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.run_root = self.root / "run"
        self.base = GridFixture(self.run_root, conditions=("stairs", "waves"))
        run_name = self.run_root.name
        self.harvest = (
            self.root / "harvest" / "kit" / "2026-10-17-c" / run_name / self.RESCORE
        )
        self.rescore = GridFixture(
            self.harvest.parent, conditions=("waves",), name=self.RESCORE, scale=3.0
        )
        self.rescore.record.update(
            kind="rescore",
            scope={"conditions": ["waves", "mixed"], "rows": list(ROWS)},
            spawn_rule={"id": "waves_surface_lift_v1"},
        )
        self.rescore.write()
        self.mirror = self.root / "mirror" / "kit" / run_name
        for transitions in self.rescore.record["checkpoints"]:
            step = self.mirror / self.RESCORE / str(transitions["transitions"])
            step.mkdir(parents=True)
            (step / "producer.json").write_text("{}")
            (self.mirror / f"model_{transitions['transitions']}.pt").write_text("")
        self.maps = {}

    def verifier(self, directory, artifact_map=None):
        self.maps[Path(directory)] = dict(artifact_map or {})
        return {**self.base.attempts, **self.rescore.attempts}[Path(directory)]

    def read(self, **extra):
        source = self.base.source()
        source.artifact_map.update(extra)
        with patch(
            "scaldp.eval.saved_results.read_verified_attempt", side_effect=self.verifier
        ):
            return read_source(source, self.base.run())

    def keys(self):
        return {
            "rescore-dir": str(self.harvest),
            "rescore-root": str(self.mirror),
        }

    def test_declared_re_score_overlays_whole_conditions_from_the_mirror(self):
        result = self.read(**self.keys())
        values = {
            (f.axis_value, f.condition_id, f.terrain_row): (
                f.value,
                f.derived["source"],
            )
            for f in result.frames
            if f.canonical_metric == "task_return_v1" and f.statistic == "mean"
        }
        self.assertEqual(len(values), 8)
        for transitions in (128, 256):
            for row in ROWS:
                waves = values[(transitions, "waves", row)]
                self.assertEqual(waves[1], self.RESCORE)
                self.assertAlmostEqual(waves[0], 30.0 * (1 + row / 10))
                self.assertEqual(
                    values[(transitions, "stairs", row)][1], "managed-grid"
                )
        # The re-score cells relocate through the mirror root; base cells keep
        # the run dir, and the reader keys never reach the verifier.
        for directory, mapping in self.maps.items():
            if self.RESCORE in str(directory):
                self.assertEqual(mapping["/workspace/logs"], str(self.mirror))
                self.assertNotIn("rescore-dir", mapping)
                self.assertNotIn("rescore-root", mapping)
            else:
                self.assertEqual(mapping["/workspace/logs"], str(self.run_root))

    def test_local_and_declared_re_scores_refuse(self):
        (self.run_root / "rescore-local").mkdir()
        with self.assertRaisesRegex(AnalysisError, "both exist"):
            self.read(**self.keys())

    def test_the_two_keys_come_together(self):
        for partial in ({"rescore-dir": str(self.harvest)}, {"rescore-root": str(self.mirror)}):
            with self.assertRaisesRegex(AnalysisError, "together or not at all"):
                self.read(**partial)

    def test_rescore_off_still_reads_the_managed_grid_alone(self):
        result = self.read(rescore="off", **self.keys())
        sources = {f.derived["source"] for f in result.frames}
        self.assertEqual(sources, {"managed-grid"})

    def test_a_missing_declared_directory_refuses(self):
        with self.assertRaisesRegex(AnalysisError, "is not a directory"):
            self.read(**{**self.keys(), "rescore-root": str(self.root / "ghost")})

    def test_each_declared_cell_binds_to_the_receipt_it_recorded(self):
        receipts = {}
        for name in ("train", "campaign"):
            path = self.root / "receipts" / name / "runtime-evidence.json"
            path.parent.mkdir(parents=True)
            path.write_text(name)
            receipts[name] = path
        def digest(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()

        for fixture, name in ((self.base, "train"), (self.rescore, "campaign")):
            for directory in fixture.attempts:
                (directory / "runtime-verification.json").write_text(
                    json.dumps({"evidence_sha256": digest(receipts[name])})
                )
        candidates = os.pathsep.join(str(p) for p in receipts.values())
        self.read(
            **self.keys(), **{"runtime-evidence-candidates": candidates}
        )
        for directory, mapping in self.maps.items():
            expected = "campaign" if self.RESCORE in str(directory) else "train"
            self.assertEqual(mapping["runtime-evidence"], str(receipts[expected]))
            self.assertNotIn("runtime-evidence-candidates", mapping)


class ManagedAnalysisJoinTests(unittest.TestCase):
    """Reader -> runner -> shared_metrics + managed_grid_tables, written to disk."""

    def run_report(self, fixtures, labels, analyses):
        from scaldp.analysis import runner
        from scaldp.analysis.request import AnalysisRequest
        from scaldp.analysis.selector import Selection

        out = Path(self.temp.name) / "out"
        runs = [f.run(run_id=label) for f, label in zip(fixtures, labels)]
        attempts = {k: v for f in fixtures for k, v in f.attempts.items()}
        request = AnalysisRequest(
            analyses=list(analyses),
            selector=Selection(runs=runs),
            output_dir=out,
        )
        with patch(
            "scaldp.eval.saved_results.read_verified_attempt",
            side_effect=lambda d, m=None: attempts[Path(d)],
        ):
            result = runner.build_analysis_bundle(request)
        return result, out

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        os.environ.setdefault("MPLBACKEND", "Agg")

    def test_two_runs_give_row_and_aggregate_tables_and_shared_groups(self):
        a = GridFixture(Path(self.temp.name) / "a", conditions=("stairs", "slopes"))
        b = GridFixture(Path(self.temp.name) / "b", conditions=("stairs",))
        for directory in b.attempts:
            b.attempts[directory].summary["metrics"]["task_return_v1"]["mean"] += 1.0
        result, out = self.run_report(
            [a, b], ["a", "b"], ["managed_grid_tables", "shared_metrics"]
        )
        self.assertEqual(result.exit_code, 0, result.bundle)
        tables = out / "managed_grid_tables" / "tables"
        aggregate = list(
            csv.DictReader(
                (tables / "managed_grid_tables-all-all-managed-grid-aggregate.csv").open()
            )
        )
        stairs = {
            (r["run_id"], r["transitions"]): float(r["equal_row_mean"])
            for r in aggregate
            if r["metric"] == "task_return_v1" and r["condition"] == "stairs"
        }
        # Rows 0 and 3 scale returns by 1.0 and 1.3; weights 0.5/0.5.
        self.assertTrue(math.isclose(stairs[("a", "128")], 11.5))
        self.assertTrue(math.isclose(stairs[("b", "128")], 12.5))
        cpe = [
            r
            for r in aggregate
            if r["metric"] == "travel_v1/command_progress_efficiency"
        ]
        self.assertEqual({r["valid_count"] for r in cpe}, {"6"})
        rows = list(
            csv.DictReader(
                (tables / "managed_grid_tables-all-all-managed-grid-rows.csv").open()
            )
        )
        self.assertEqual(len(rows), (2 * 2 * 2 + 2 * 2) * 14)
        shared = json.loads(
            next((out / "shared_metrics" / "tables").glob("*.json")).read_text()
        )
        groups = shared["metadata"]["groups"]
        by_label = {tuple(g["condition_labels"]): g for g in groups}
        self.assertEqual(by_label[("stairs",)]["run_ids"], ["a", "b"])
        self.assertEqual(by_label[("slopes",)]["run_ids"], ["a"])
        self.assertIn("travel_v1/path_length", by_label[("stairs",)]["panels"])
        self.assertEqual(by_label[("stairs",)]["excluded_metrics"], [])
        statistics = {f["statistic"] for f in shared["frames"]}
        self.assertTrue({"mean", "ci95_low", "ci95_high"} <= statistics)

    def test_missing_declared_row_refuses_the_aggregate(self):
        a = GridFixture(Path(self.temp.name) / "a")
        for record in a.record["checkpoints"]:
            dropped = record["cells"].pop()
            path = a.grid / str(record["transitions"]) / "out" / dropped
            path.rmdir()
        a.write()
        result, out = self.run_report([a], ["a"], ["managed_grid_tables"])
        self.assertEqual(result.exit_code, 0, result.bundle)
        aggregate = list(
            csv.DictReader(
                next((out / "managed_grid_tables" / "tables").glob("*aggregate.csv")).open()
            )
        )
        self.assertEqual({r["state"] for r in aggregate}, {"refused"})
        self.assertIn("never renormalized", aggregate[0]["reason"])


class ManagedBriefTests(unittest.TestCase):
    """Existing brief entry points: extract --managed-runs, then render."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

    def manifest(self, fixtures, labels):
        path = Path(self.temp.name) / "runs.json"
        runs = []
        for fixture, label in zip(fixtures, labels):
            runs.append(
                {
                    "schema_version": "analysis-run/v1",
                    "id": label,
                    "run_dir": str(fixture.root),
                    "label": f"run {label}",
                    "env_profile": "go2_depth_velocity_v2",
                    "policy_profile": "canonical_reverse_base",
                    "state": "complete",
                    "task_id": "Task-Depth",
                    "sources": [
                        {
                            "id": "grid",
                            "kind": "managed_grid",
                            "path": "managed-grid",
                            "condition": None,
                            "schema": "managed-checkpoint-grid",
                            "axis_mapping": {},
                            "artifact_map": {"/workspace/logs": str(fixture.root)},
                        }
                    ],
                }
            )
        path.write_text(json.dumps({"schema_version": "analysis-runs/v1", "runs": runs}))
        return path

    def test_extract_and_render_a_managed_only_brief(self):
        from scaldp.reporting.brief import extract, render

        a = GridFixture(Path(self.temp.name) / "a")
        b = GridFixture(Path(self.temp.name) / "b")
        attempts = {**a.attempts, **b.attempts}
        out = Path(self.temp.name) / "brief-data.json"
        with patch(
            "scaldp.eval.saved_results.read_verified_attempt",
            side_effect=lambda d, m=None: attempts[Path(d)],
        ):
            code = capture_main(
                extract.main,
                ["--managed-runs", str(self.manifest([a, b], ["a", "b"])), "--out", str(out)],
            )
        self.assertEqual(code, 0)
        data = json.loads(out.read_text())
        self.assertIsNone(data["training"])
        self.assertEqual([r["final_transitions"] for r in data["managed"]["runs"]], [256, 256])
        self.assertEqual(
            {line["transitions"] for r in data["managed"]["runs"] for line in r["rows"]},
            {256},
        )
        page = Path(self.temp.name) / "html"
        self.assertEqual(capture_main(render.main, [str(out), "--out", str(page)]), 0)
        text = (page / "index.html").read_text()
        self.assertIn('<section id="managed">', text)
        self.assertIn("travel_v1/path_length", text)
        self.assertIn("travel_v1/command_progress_efficiency", text)
        # Rows 0/3 scale task return 1.0/1.3: equal-row estimate 11.5 over 8 episodes.
        self.assertIn("11.5 (8/8)", text)
        self.assertIn("(6/8)", text)  # CPE keeps its valid count


def capture_main(function, argv):
    import io
    from contextlib import redirect_stderr, redirect_stdout

    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        return function(argv)


KIT = Path("/HOME_PLACEHOLDER/projects/uni/thesis/scaldp/logs/kit")
SMOKES = (
    ("7783281", "2026-10-16-depth-recipes-trudi-smoke", "canonical_reverse_base"),
    ("7783282", "2026-10-16-depth-recipes-gaussian-smoke", "gaussian_reverse_base"),
)


@unittest.skipUnless(
    all((KIT / f"2026-10-17-depth-recipes-{job}").is_dir() for job, _, _ in SMOKES),
    "KIT depth smoke copybacks are local-only",
)
class RealSmokeTests(unittest.TestCase):
    def test_both_depth_smokes_read_without_hand_edits(self):
        for job, campaign, profile in SMOKES:
            base = KIT / f"2026-10-17-depth-recipes-{job}"
            source = SourceRef(
                "grid",
                "managed_grid",
                "managed-grid",
                None,
                "managed-checkpoint-grid",
                {},
                base / campaign,
                resolved_path=base / campaign / "managed-grid",
                artifact_map={
                    "/workspace/logs": str(base),
                    "runtime-evidence": str(
                        base / "kit/2026-10-17-depth-recipes-26daaac/runtime-evidence.json"
                    ),
                },
            )
            run = RunRecord(
                job,
                base / campaign,
                job,
                "go2_depth_velocity_v2",
                profile,
                "complete",
                "Unitree-Go2-Rough-G1Cmd-Depth",
                [source],
            )
            result = read_source(source, run)
            cells = result.typed_assets["managed_grid"]["cells"]
            self.assertEqual(len(cells), 28)
            self.assertEqual(result.coverage, [])
            for cell in cells:
                self.assertEqual(cell["episodes_actual"], 200)
                self.assertIsNotNone(cell["metrics"]["travel_v1/path_length"]["mean"])
                self.assertIn(
                    "travel_v1/command_progress_efficiency", cell["metrics"]
                )


if __name__ == "__main__":
    unittest.main()
