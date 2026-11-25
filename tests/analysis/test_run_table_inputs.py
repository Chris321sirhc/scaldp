"""Input discovery preserves missing expert records and historical pointers."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scaldp.reporting.thesis.run_table_inputs import (
    EXPERT_CAMPAIGN,
    campaign_records,
    ensure_correction_mirrors,
    expert_records,
    historical_pointers,
)
from tests.thesis_figures import fixtures as fx


class InputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_failed_expert_remains_a_run_with_no_invented_checkpoint(self):
        owner = self.root / "docs/reports" / EXPERT_CAMPAIGN / "production-runs.json"
        owner.parent.mkdir(parents=True)
        owner.write_text(
            json.dumps(
                {
                    "num_envs": 4096,
                    "steps_per_env": 24,
                    "runs": [
                        {
                            "family": "slopes",
                            "seed": 1,
                            "job_id": "123_4",
                            "run_name": "failed",
                            "state": "FAILED",
                            "task_id": "Task",
                            "checkpoint": None,
                        }
                    ],
                }
            )
        )
        runs = expert_records(self.root)
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0].state, "FAILED")
        self.assertEqual(runs[0].sources, [])
        self.assertIsNone(runs[0].raw["run_table"]["transitions"])

    def test_historical_rows_are_only_status_and_owner_pointers(self):
        owner = self.root / "docs/continuous"
        owner.mkdir(parents=True)
        (owner / "run-inventory.csv").write_text(
            "path,run_id,wandb,job_id,notes,lineage,type\n"
            "logs/old,R1,wb,123,,,train\n"
            "logs/deprecated/skip,R2,,,ignore,,\n"
            "logs/replay,E1,,100,,,eval\n"
            "logs/pending-cancel.txt,C1,,101,,,scheduler\n"
        )
        (owner / "run-inventory.md").write_text(
            "| 2026 | — | train | — | — | — | — | — | `logs/other` | — |\n"
            "| 2026 | — | eval | — | — | — | — | — | `logs/replay/out/attempt` | — |\n"
        )
        (owner / "run-overview.md").write_text(
            "| [R1](run-details.md#R1) | PPO | flat | 123 | 1500 | 1h | 42 | ckpt | wb | Done |\n"
        )
        (owner / "run-details.md").write_text("# R1\n")
        rows = historical_pointers(self.root)
        self.assertEqual([r["run_id"] for r in rows], ["logs/old", "logs/other"])
        self.assertEqual(rows[0]["status"], "Done")
        self.assertIn("run-details.md#R1", rows[0]["source_path"])
        self.assertNotIn("value", rows[0])

    def test_campaign_uses_owner_cell_identity(self):
        run = fx.write_run(
            self.root / "runs",
            fx.run_name(),
            identity={"cell": "kd1", "kd_lambda": 0.01},
        )
        data = json.loads((run / "run_identity.json").read_text())
        data["baseline_config"]["managed_checkpoint_grid"]["condition"] = "stairs"
        (run / "run_identity.json").write_text(json.dumps(data))
        records, notes = campaign_records(self.root / "runs", [])
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["thesis_cell"]["lambda"], 0.01)
        self.assertEqual(records[0]["run_table"]["family"], "stairs")

    def test_correction_mirrors_materialize_and_hash_check(self):
        import hashlib

        run = fx.write_run(self.root / "runs", fx.run_name(), identity={"cell": "zero_kd"})
        model = run / "model_128.pt"
        model.write_bytes(b"checkpoint-bytes")
        harvested = (
            self.root / "harvest" / "kit" / "2026-10-17-c" / run.name / "rescore-x"
        )
        (harvested / "128" / "out" / "cell-r0").mkdir(parents=True)
        (harvested / "128" / "producer.json").write_text('{"producer": true}')
        (harvested / "grid.json").write_text(
            json.dumps(
                {
                    "state": "complete",
                    "checkpoints": [
                        {
                            "transitions": 128,
                            "checkpoint_sha256": hashlib.sha256(
                                model.read_bytes()
                            ).hexdigest(),
                            "cells": ["cell-r0"],
                        }
                    ],
                }
            )
        )
        mirror = self.root / "mirror"
        records = [
            {
                "id": run.name,
                "run_dir": str(run),
                "sources": [
                    {
                        "kind": "managed_grid",
                        "artifact_map": {
                            "rescore-dir": str(harvested),
                            "rescore-root": str(mirror / "kit" / run.name),
                        },
                    }
                ],
            }
        ]
        notes = ensure_correction_mirrors(records)
        linked = mirror / "kit" / run.name
        self.assertTrue((linked / "model_128.pt").samefile(model))
        self.assertEqual(
            (linked / "rescore-x" / "128" / "producer.json").read_text(),
            '{"producer": true}',
        )
        self.assertEqual(len(notes), 1)
        self.assertIn("correction bound", notes[0]["reason"])
        # A model whose hash differs from the harvested record refuses.
        model.write_bytes(b"tampered")
        (linked / "model_128.pt").unlink()
        with self.assertRaisesRegex(ValueError, "differs from the harvested"):
            ensure_correction_mirrors(records)
