"""Run-table admission, provenance, owner reduction and telemetry clocks."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import pandas as pd
except ImportError:
    pd = None

from scaldp.analysis.adapters.managed_grid import read_managed_grid_source
from scaldp.analysis.errors import AnalysisError
from scaldp.analysis.run_table import (
    RoutesMismatchError,
    build_table,
    final_seed_values,
    run_row,
    save_table,
)
from scaldp.analysis.selector import RunRecord, Selection, SourceRef
from tests.eval.test_consumers_managed_grid import GridFixture, ROWS


@unittest.skipUnless(pd is not None, "install the analysis extra")
class RunTableTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.base = GridFixture(self.root, conditions=("stairs", "waves"))
        for directory, verified in self.base.attempts.items():
            (directory / "summary.json").write_text(json.dumps(verified.summary))
        self.run = self.base.run()
        self.run.raw = {
            "thesis_cell": {
                "student": "trudi",
                "arm": "zero",
                "lambda": 0.0,
                "seed": 0,
                "group": "T-0",
            }
        }
        (self.root / "run_complete.json").write_text(
            json.dumps({"actual_transitions": 256, "seed": 0, "slurm_job_id": "123_4"})
        )

    def test_selected_checkpoint_preserves_default_full_grid_refusal(self):
        def verifier(directory, artifact_map=None):
            if "/128/" in str(directory):
                raise ValueError("early runtime mismatch")
            return self.base.verifier(directory, artifact_map)

        with patch(
            "scaldp.eval.saved_results.read_verified_attempt", side_effect=verifier
        ):
            with self.assertRaisesRegex(AnalysisError, "early runtime mismatch"):
                read_managed_grid_source(self.base.source(), self.run)
            selected = read_managed_grid_source(
                self.base.source(), self.run, checkpoints={256}
            )
            self.assertEqual(
                selected.typed_assets["managed_grid"]["grid"]["checkpoints"], [256]
            )
            with self.assertRaisesRegex(AnalysisError, "absent checkpoint"):
                read_managed_grid_source(
                    self.base.source(), self.run, checkpoints={999}
                )

    def test_selected_checkpoint_keeps_rescore_overlay_atomic(self):
        rescore = GridFixture(
            self.root, conditions=("waves",), name="rescore-rule", scale=3.0
        )
        rescore.record.update(
            kind="rescore", scope={"conditions": ["waves"], "rows": list(ROWS)}
        )
        rescore.write()

        def verifier(directory, artifact_map=None):
            return {**self.base.attempts, **rescore.attempts}[Path(directory)]

        with patch(
            "scaldp.eval.saved_results.read_verified_attempt", side_effect=verifier
        ):
            selected = read_managed_grid_source(
                self.base.source(), self.run, checkpoints={256}
            )
            cells = selected.typed_assets["managed_grid"]["cells"]
            self.assertEqual({c["transitions"] for c in cells}, {256})
            self.assertEqual(
                {c["source"] for c in cells if c["condition"] == "waves"},
                {"rescore-rule"},
            )
            rescore.attempts[next(iter(rescore.attempts))].resolved["policy"][
                "provenance"
            ]["training_seed"] = 9
            # A contradiction in the selected checkpoint still fails closed.
            d = next(d for d in rescore.attempts if "/256/" in str(d))
            rescore.attempts[d].checkpoint["sha256"] = "c" * 64
            with self.assertRaisesRegex(AnalysisError, "differs from the grid"):
                read_managed_grid_source(
                    self.base.source(), self.run, checkpoints={256}
                )

    def test_rows_keep_counts_units_hashes_and_owner_final_reduction(self):
        with patch(
            "scaldp.eval.saved_results.read_verified_attempt",
            side_effect=self.base.verifier,
        ):
            frames = build_table(Selection([self.run]))
        rows = frames["evals"].query("metric == 'task_return_v1'")
        self.assertEqual(len(rows), 8)
        self.assertEqual(set(rows.unit), {"native_reward"})
        self.assertEqual(set(rows.valid_count), {4})
        self.assertTrue(
            rows.summary_sha256.map(lambda x: isinstance(x, str) and len(x) == 64).all()
        )
        self.assertEqual(frames["runs"].iloc[0].job_id, "123_4")
        values = final_seed_values(frames)
        self.assertEqual(set(values.condition), {"stairs", "waves"})
        self.assertEqual(set(values.value), {11.5})
        self.assertEqual(set(values.valid_observations), {8})
        output = self.root / "table.pkl"
        save_table(frames, output)
        restored = pd.read_pickle(output)
        for name in frames:
            pd.testing.assert_frame_equal(restored[name], frames[name])

    def test_one_failed_checkpoint_keeps_other_rows_and_refusal(self):
        def verifier(directory, artifact_map=None):
            if "/128/" in str(directory):
                raise ValueError("runtime mismatch")
            return self.base.verifier(directory, artifact_map)

        with patch(
            "scaldp.eval.saved_results.read_verified_attempt", side_effect=verifier
        ):
            frames = build_table(Selection([self.run]))
        self.assertEqual(set(frames["evals"].transitions), {256})
        self.assertEqual(frames["runs"].iloc[0].evaluation_status, "partial")
        self.assertEqual(len(frames["evals"].attrs["refusals"]), 1)
        self.assertIn(
            "runtime mismatch", frames["evals"].attrs["refusals"][0]["reason"]
        )

    def test_history_preserves_logged_keys_resume_overlap_and_missing_values(self):
        path = self.root / "metrics.jsonl"
        path.write_text(
            "\n".join(
                json.dumps(r)
                for r in [
                    {
                        "transitions": 100,
                        "iteration": 1,
                        "Train/mean_reward": 2,
                        "unknown/raw": 3,
                    },
                    {"transitions": 100, "iteration": 1, "Train/mean_reward": 4},
                    {
                        "transitions": 200,
                        "iteration": 2,
                        "Train/mean_reward": float("nan"),
                    },
                ]
            )
        )
        self.run.sources = [
            SourceRef("metrics", "trainer_log", path.name, None, "jsonl", {}, self.root)
        ]
        frames = build_table(Selection([self.run]))
        history = frames["histories"]
        self.assertEqual(
            history.query("key == 'Train/mean_reward'").value.tolist(), [4]
        )
        self.assertNotIn("unknown/raw", set(history.key))  # overwritten resume row
        self.assertEqual(set(history.axis_kind), {"transitions"})
        self.assertEqual(history.query("key == 'iteration'").iteration.tolist(), [1, 2])
        self.assertEqual(frames["evals"].shape[0], 0)

    def test_verified_rescore_survives_refused_original_checkpoint(self):
        from scaldp.analysis.adapters.managed_grid import read_rescore_checkpoint_source

        corrected = GridFixture(
            self.root, conditions=("waves",), name="rescore-rule", scale=3.0
        )
        corrected.record.update(
            kind="rescore", scope={"conditions": ["waves"], "rows": list(ROWS)}
        )
        corrected.write()
        for directory, verified in corrected.attempts.items():
            (directory / "summary.json").write_text(json.dumps(verified.summary))

        def verifier(directory, artifact_map=None):
            if "/managed-grid/128/" in str(directory):
                raise ValueError("original runtime mismatch")
            return {**self.base.attempts, **corrected.attempts}[Path(directory)]

        with patch(
            "scaldp.eval.saved_results.read_verified_attempt", side_effect=verifier
        ):
            frames = build_table(Selection([self.run]))
            early = frames["evals"].query(
                "transitions == 128 and metric == 'task_return_v1'"
            )
            self.assertEqual(set(early.condition), {"waves"})
            self.assertEqual(set(early.source), {"rescore-rule"})
            self.assertEqual(frames["runs"].iloc[0].evaluation_status, "partial")
            self.assertEqual(len(frames["evals"].attrs["refusals"]), 1)
            corrected.record["scope"]["rows"] = [0, 3, 6]
            corrected.write()
            with self.assertRaisesRegex(AnalysisError, "every declared difficulty row"):
                read_rescore_checkpoint_source(
                    self.base.source(), self.run, checkpoint=128
                )

    def test_csv_check_requires_exact_values_for_every_recorded_identity(self):
        from scaldp.analysis.run_table import compare_seed_values

        with patch(
            "scaldp.eval.saved_results.read_verified_attempt",
            side_effect=self.base.verifier,
        ):
            frames = build_table(Selection([self.run]))
        expected = final_seed_values(frames).query("condition == 'stairs'")
        csv_path = self.root / "seed-values.csv"
        expected.to_csv(csv_path, index=False)
        self.assertEqual(
            compare_seed_values(frames, csv_path),
            {"native_return_rows": 1, "exact_match": True},
        )
        expected.loc[:, "value"] = expected["value"] + 1e-12
        expected.to_csv(csv_path, index=False)
        with self.assertRaises(AssertionError):
            compare_seed_values(frames, csv_path)

    def test_recorded_tensorboard_clocks_take_precedence_over_axis_mapping(self):
        from scaldp.analysis.metrics import AdapterResult
        from scaldp.analysis.run_table import _history

        path = self.root / "events"
        path.write_bytes(b"fixture")
        source = SourceRef(
            "events",
            "tfevents",
            str(path),
            None,
            "tfevents",
            {"iteration_zero_based": True, "transitions_per_iteration": 99},
            self.root,
            resolved_path=path,
        )
        result = AdapterResult(source_id="events")
        result.typed_assets["series"] = {
            "axis": {"kind": "step", "values": [0, 1]},
            "series": {
                "transitions": [123, 456],
                "iteration": [7, 8],
                "Train/reward": [1.0, 2.0],
            },
        }
        frame = _history(self.run, source, result).query("key == 'Train/reward'")
        self.assertEqual(frame.transitions.tolist(), [123, 456])
        self.assertEqual(frame.iteration.tolist(), [7, 8])

    def test_historical_pointer_does_not_duplicate_an_explicit_run_directory(self):
        self.run.sources = []
        frames = build_table(
            Selection([self.run]),
            pointer_rows=[
                {
                    "run_id": "logs/historical-alias",
                    "run_dir": str(self.run.run_dir),
                    "status": "pointer_only",
                }
            ],
        )
        self.assertEqual(frames["runs"].run_id.tolist(), [self.run.run_id])

    def test_duplicate_run_identity_refused(self):
        with self.assertRaisesRegex(ValueError, "duplicate run id"):
            build_table(Selection([self.run, self.run]))


def _sha(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


@unittest.skipUnless(pd is not None, "install the analysis extra")
class LaunchProvenanceTests(unittest.TestCase):
    """Every launch-provenance field is read from the run's own files."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def campaign_run(self, *, slurm_log: str | None, provenance: dict):
        run_dir = self.root / "2026-10-18-go2-depth-h1a" / "production/runs/run-1"
        run_dir.mkdir(parents=True)
        (run_dir / "provenance.json").write_text(json.dumps(provenance))
        if slurm_log is not None:
            logs = run_dir.parent.parent / "slurm-logs"
            logs.mkdir()
            (logs / slurm_log).write_text(self.slurm_text)
        return RunRecord(
            "run-1",
            run_dir,
            "label",
            "",
            "",
            "complete",
            "task",
            [],
            raw={"run_table": {"cohort": "h1a-72"}},
        )

    def test_launch_fields_come_from_provenance_json(self):
        run = self.campaign_run(
            slurm_log=None,
            provenance={
                "campaign": "2026-10-18-go2-depth-h1a",
                "entry_point": "train_trudi_mjlab.py",
                "resolved_config_sha256": "f5a3f6e6",
                "site": "kisski",
                "slurm_array_job_id": "16907762",
                "slurm_array_task_id": "24",
                "slurm_job_id": "16934430",
                "source_commit": "8e988f1f",
            },
        )
        row = run_row(run)
        self.assertEqual(row["source_commit"], "8e988f1f")
        self.assertEqual(row["entry_point"], "train_trudi_mjlab.py")
        self.assertEqual(row["campaign"], "2026-10-18-go2-depth-h1a")
        self.assertEqual(row["slurm_array"], "16907762_24")
        self.assertEqual(row["resolved_config_sha256"], "f5a3f6e6")
        # The h1a harvest layout gives neither manifest nor path a site;
        # the run's own provenance.json does.
        self.assertEqual(row["site"], "kisski")

    def test_wandb_url_comes_from_the_runs_slurm_log(self):
        self.slurm_text = (
            "===== kit/train | campaign=c wandb=online =====\n"
            "wandb: View run at https://wandb.ai/chrismitschmiss/mjlab/runs/9d6ds9lb\n"
        )
        run = self.campaign_run(
            slurm_log="train-c-7840267_12.out",
            provenance={
                "slurm_array_job_id": "7840267",
                "slurm_array_task_id": "12",
            },
        )
        (run.run_dir / "run_complete.json").write_text(
            json.dumps({"wandb_project": "mjlab", "wandb_run_id": "9d6ds9lb"})
        )
        row = run_row(run)
        self.assertEqual(row["wandb_entity"], "chrismitschmiss")
        self.assertEqual(row["wandb_project"], "mjlab")
        self.assertEqual(
            row["wandb_url"],
            "https://wandb.ai/chrismitschmiss/mjlab/runs/9d6ds9lb",
        )
        self.assertIsNone(row["wandb_url_reason"])

    def test_offline_wandb_url_is_null_with_a_reason(self):
        self.slurm_text = (
            "===== kit/train | campaign=c wandb=offline =====\n"
            "wandb: Run data is saved locally in /workspace/logs/wandb\n"
        )
        run = self.campaign_run(
            slurm_log="train-c-16907762_24.out",
            provenance={
                "slurm_array_job_id": "16907762",
                "slurm_array_task_id": "24",
            },
        )
        (run.run_dir / "run_complete.json").write_text(
            json.dumps({"wandb_project": "mjlab", "wandb_run_id": "lu7odxy1"})
        )
        row = run_row(run)
        self.assertIsNone(row["wandb_entity"])
        self.assertEqual(row["wandb_project"], "mjlab")
        self.assertIsNone(row["wandb_url"])
        self.assertEqual(
            row["wandb_url_reason"], "offline at run time (slurm log wandb=offline)"
        )

    def test_online_json_composes_the_url_without_a_slurm_log(self):
        run = self.campaign_run(
            slurm_log=None,
            provenance={},
        )
        (run.run_dir / "run_complete.json").write_text(
            json.dumps({"wandb_run_id": "run-1"})
        )
        (run.run_dir / "online.json").write_text(
            json.dumps(
                {
                    "entity": "chrismitschmiss",
                    "online_mode": "online",
                    "project": "mjlab",
                }
            )
        )
        row = run_row(run)
        self.assertEqual(row["wandb_entity"], "chrismitschmiss")
        self.assertEqual(row["wandb_project"], "mjlab")
        self.assertEqual(
            row["wandb_url"],
            "https://wandb.ai/chrismitschmiss/mjlab/runs/run-1",
        )
        self.assertIsNone(row["wandb_url_reason"])

    def test_wandb_run_without_any_record_carries_a_reason(self):
        run = self.campaign_run(slurm_log=None, provenance={})
        row = run_row(run)
        self.assertIsNone(row["wandb_entity"])
        self.assertIsNone(row["wandb_url"])
        self.assertEqual(row["wandb_url_reason"], "no wandb run id recorded")


@unittest.skipUnless(pd is not None, "install the analysis extra")
class RoutesToTests(unittest.TestCase):
    """Teacher rows carry the sha-checked routed expert set."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write_teacher_records(self):
        bundle = (
            self.root
            / "artifacts/go2_teachers/fwdscan/go2_stairs_g1cmd/model_5086_actor.pt"
        )
        bundle.parent.mkdir(parents=True)
        bundle.write_bytes(b"actor-bundle")
        run_name = "go2.g1cmd.ppo-stairs-fwdscan-uniformnoise-s1-job1-1"
        checkpoint = self.root / "logs/kit/campaign/production/runs" / run_name / "model_5086.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"training-checkpoint")
        artifacts = self.root / "configs/go2_teachers/fwdscan/artifacts.json"
        artifacts.parent.mkdir(parents=True)
        artifacts.write_text(
            json.dumps(
                {
                    "specialists": {
                        "go2_stairs_g1cmd": {
                            "terrain_family": "go2_stairs_g1cmd",
                            "task_id_as_trained": "Unitree-Go2-Stairs-G1Cmd-FwdScan",
                            "seed": 1,
                            "checkpoint": {
                                "path": "go2_stairs_g1cmd/model_5086_actor.pt",
                                "sha256": _sha(bundle),
                            },
                            "source_checkpoint": {
                                "source_checkpoint_sha256": _sha(checkpoint),
                                "source_checkpoint_path": (
                                    f"logs/kit/campaign/production/runs/{run_name}/model_5086.pt"
                                ),
                            },
                            "training_run": {
                                "campaign": "campaign",
                                "kit_job": "job1_1",
                                "run_name": run_name,
                            },
                        }
                    }
                }
            )
        )
        manifest_dir = self.root / "eval/configs/disagreement"
        manifest_dir.mkdir(parents=True)
        manifest = manifest_dir / "fwdscan-oracle.json"
        relative = "../../../artifacts/go2_teachers/fwdscan/go2_stairs_g1cmd/model_5086_actor.pt"
        manifest.write_text(
            json.dumps(
                {
                    "schema": "eval-oracle/v1",
                    "experts": [
                        {
                            "family": "stairs",
                            "checkpoint": {"path": relative, "sha256": _sha(bundle)},
                            "source": {
                                "path": "../../../configs/go2_teachers/fwdscan/artifacts.json",
                                "sha256": _sha(artifacts),
                            },
                            "training_task_id": "Unitree-Go2-Stairs-G1Cmd-FwdScan",
                            "training_seed": 1,
                        }
                    ],
                }
            )
        )
        spec_dir = self.root / "teacher/deployment"
        spec_dir.mkdir(parents=True)
        spec = spec_dir / "deployment-spec.yaml"
        spec.write_text(
            json.dumps(
                {
                    "schema": "eval-spec/v1",
                    "policies": {
                        "fwdscan_oracle": {
                            "loader": "oracle_ppo",
                            "checkpoint": {
                                "path": "/workspace/eval/configs/disagreement/fwdscan-oracle.json",
                                "sha256": _sha(manifest),
                            },
                            "provenance": {
                                "source": {
                                    "path": "/workspace/configs/go2_teachers/fwdscan/artifacts.json",
                                    "sha256": _sha(artifacts),
                                }
                            },
                        }
                    },
                }
            )
        )
        return checkpoint, manifest

    def teacher_run(self):
        return RunRecord(
            "fwdscan_oracle",
            self.root / "teacher",
            "teacher",
            "",
            "",
            "complete",
            "",
            [
                SourceRef(
                    "cell",
                    "path_reference",
                    "cells/x",
                    None,
                    "managed-attempt",
                    {},
                    self.root / "teacher",
                    artifact_map={"/workspace": str(self.root)},
                )
            ],
            raw={"run_table": {"cohort": "teacher-reference"}},
        )

    def expert_run(self):
        run_dir = (
            self.root
            / "logs/kit/campaign/production/runs"
            / "go2.g1cmd.ppo-stairs-fwdscan-uniformnoise-s1-job1-1"
        )
        return RunRecord(
            "go2.g1cmd.ppo-stairs-fwdscan-uniformnoise-s1-job1-1",
            run_dir,
            "expert",
            "",
            "",
            "complete",
            "task",
            [],
            raw={"run_table": {"cohort": "fwdscan-experts", "seed": 1}},
        )

    def test_routes_to_names_the_routed_expert_runs(self):
        self.write_teacher_records()
        teacher, expert = self.teacher_run(), self.expert_run()
        frames = build_table(Selection([teacher, expert]))
        runs = frames["runs"].set_index("run_id")
        self.assertEqual(
            runs.loc["fwdscan_oracle", "routes_to"],
            ["go2.g1cmd.ppo-stairs-fwdscan-uniformnoise-s1-job1-1"],
        )
        self.assertTrue(pd.isna(runs.loc["go2.g1cmd.ppo-stairs-fwdscan-uniformnoise-s1-job1-1", "routes_to"]))

    def test_routes_to_refuses_a_sha_mismatch_and_names_it(self):
        self.write_teacher_records()
        spec = self.root / "teacher/deployment/deployment-spec.yaml"
        spec.write_text(spec.read_text().replace(_sha(self.root / "eval/configs/disagreement/fwdscan-oracle.json"), "0" * 64))
        with self.assertRaisesRegex(RoutesMismatchError, "sha256 differs from the spec"):
            build_table(Selection([self.teacher_run(), self.expert_run()]))
