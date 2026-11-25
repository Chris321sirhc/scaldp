"""Offline unit tests for W&B display name rename script (H-R9, H-R10).

Authority: planning/handoffs/2026-11-02-h1a-names-brief.md (Step 2 requirement 3)
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from scripts.wandb_rename_display_names import (
    build_rename_plan,
    compute_file_sha256,
    load_token_mapping,
    main,
    write_plan_csv,
)

SAMPLE_ROWS = [
    {
        "cohort": "h1a",
        "cell_id": "0",
        "run_id": "go2-depth.g1cmd.trudi-base-stairs-uniformnoise-s0-job8022292-0",
        "wandb_run_id": "ldfx3c0d",
        "wandb_project": "mjlab",
        "current_display_name": "go2-depth.g1cmd.trudi-base-stairs-uniformnoise-s0-job8022292-0",
        "train_terrain": "stairs",
        "student": "trudi",
        "arm": "zero",
        "arm_token": "trudi-base",
        "target_display_name": "go2-depth.g1cmd.trudi-base-stairs-uniformnoise-s0-job8022292-0",
        "terrain_proven": "yes",
    },
    {
        "cohort": "h1a",
        "cell_id": "18",
        "run_id": "go2-depth.g1cmd.trudi-base-mixed-uniformnoise-s0-job8022292-18",
        "wandb_run_id": "k4a6v11i",
        "wandb_project": "mjlab",
        "current_display_name": "go2-depth.g1cmd.trudi-base-mixed-uniformnoise-s0-job8022292-18",
        "train_terrain": "slopes",
        "student": "trudi",
        "arm": "zero",
        "arm_token": "trudi-base",
        "target_display_name": "go2-depth.g1cmd.trudi-base-slopes-uniformnoise-s0-job8022292-18",
        "terrain_proven": "yes",
    },
    {
        "cohort": "final42",
        "cell_id": "0",
        "run_id": "go2-depth.g1cmd.trudi-base-mixed-uniformnoise-s0-job16879794-0",
        "wandb_run_id": "9pmlad92",
        "wandb_project": "mjlab",
        "current_display_name": "go2-depth.g1cmd.trudi-base-mixed-uniformnoise-s0-job16879794-0",
        "train_terrain": "mixed",
        "student": "trudi",
        "arm": "zero",
        "arm_token": "trudi-base",
        "target_display_name": "go2-depth.g1cmd.trudi-base-mixed-uniformnoise-s0-job16879794-0",
        "terrain_proven": "yes",
    },
]


class WandbRenamePlanTests(unittest.TestCase):
    def test_plan_builder_marks_slopes_for_rename_and_stairs_mixed_as_noop(self) -> None:
        plan = build_rename_plan(SAMPLE_ROWS)
        self.assertEqual(len(plan), 3)

        stairs = next(p for p in plan if p["cell_id"] == "0" and p["cohort"] == "h1a")
        self.assertEqual(stairs["action"], "no-op")
        self.assertEqual(stairs["target_display_name"], stairs["current_display_name"])

        slopes = next(p for p in plan if p["cell_id"] == "18")
        self.assertEqual(slopes["action"], "rename")
        self.assertIn("-slopes-", slopes["target_display_name"])
        self.assertIn("-mixed-", slopes["current_display_name"])

        mixed = next(p for p in plan if p["cohort"] == "final42")
        self.assertEqual(mixed["action"], "no-op")
        self.assertEqual(mixed["target_display_name"], mixed["current_display_name"])

    def test_plan_builder_supports_custom_arm_tokens(self) -> None:
        custom_mapping = {"arms": {"zero": "custom-zero"}}
        plan = build_rename_plan(SAMPLE_ROWS, custom_mapping)
        slopes = next(p for p in plan if p["cell_id"] == "18")
        self.assertIn("custom-zero", slopes["target_display_name"])
        self.assertEqual(slopes["action"], "rename")

    def test_write_plan_csv_computes_exact_sha256(self) -> None:
        plan = build_rename_plan(SAMPLE_ROWS)
        with tempfile.TemporaryDirectory() as tmp:
            plan_path = Path(tmp) / "test-plan.csv"
            sha = write_plan_csv(plan, plan_path)
            self.assertTrue(plan_path.is_file())
            self.assertEqual(sha, hashlib.sha256(plan_path.read_bytes()).hexdigest())

            # Verify CSV content
            with plan_path.open("r", encoding="utf-8") as f:
                reader = list(csv.DictReader(f))
                self.assertEqual(len(reader), 3)
                self.assertEqual(reader[1]["action"], "rename")
                self.assertEqual(reader[1]["wandb_run_id"], "k4a6v11i")

    def test_cli_dry_run_and_apply_refusal_and_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            map_path = Path(tmp) / "map.csv"
            plan_path = Path(tmp) / "plan.csv"

            # Write sample map
            fields = list(SAMPLE_ROWS[0].keys())
            with map_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(SAMPLE_ROWS)

            # 1. Dry run
            ret = main(["--map", str(map_path), "--plan", str(plan_path), "--dry-run"])
            self.assertEqual(ret, 0)
            self.assertTrue(plan_path.is_file())
            plan_sha = compute_file_sha256(plan_path)

            # 2. Apply without confirm fails with 2
            ret_no_confirm = main(["--map", str(map_path), "--plan", str(plan_path), "--apply"])
            self.assertEqual(ret_no_confirm, 2)

            # 3. Apply with wrong sha fails with 2
            ret_wrong_sha = main(
                [
                    "--map",
                    str(map_path),
                    "--plan",
                    str(plan_path),
                    "--apply",
                    "--confirm",
                    "deadbeef" * 8,
                ]
            )
            self.assertEqual(ret_wrong_sha, 2)

            # 4. Apply with matching sha hands exactly the plan file's rename rows to W&B (stubbed)
            with mock.patch("scripts.wandb_rename_display_names.apply_plan", return_value=0) as applied:
                ret_confirmed = main(
                    [
                        "--map",
                        str(map_path),
                        "--plan",
                        str(plan_path),
                        "--apply",
                        "--confirm",
                        plan_sha,
                    ]
                )
            self.assertEqual(ret_confirmed, 0)
            rows, entity = applied.call_args.args
            self.assertEqual(entity, "chrismitschmiss")
            self.assertTrue(rows)
            self.assertTrue(all(r["action"] == "rename" for r in rows))
