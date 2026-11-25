"""Replay and identity checks for the slopes progress-curriculum retrain.

Plan 2026-10-27 §4: new runs keep the plain FwdScan name,
`go2.g1cmd.ppo-slopes-fwdscan-uniformnoise-s<seed>-job<id>-<cell>`, with the
campaign tag set; the new job id is what tells them apart from the selected
teachers. A purpose slot would drift the name, so production sets none.
"""

from __future__ import annotations

import os
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SLUG = "2026-10-27-slopes-progress-curriculum"
SITE_PROFILE = ROOT / "containers/site-profile.sh"
SUBMIT = ROOT / "containers/kit/submit.sh"
TASK = "Unitree-Go2-Slopes-G1Cmd-FwdScan"

REPLAY = """
set -euo pipefail
source "$SITE_PROFILE"
SITE=kit
scaldp_job_load kit "$SLUG" "$REPO_ROOT"
read -r -a terrain_arr <<< "$TERRAINS"
read -r -a seed_arr <<< "$SEEDS"
SEED="${seed_arr[$(( SLURM_ARRAY_TASK_ID % ${#seed_arr[@]} ))]}"
RUN_UID="job424242-$SLURM_ARRAY_TASK_ID"
source "$REPO_ROOT/containers/kit-naming.sh"
kit_export_wandb_fields "${terrain_arr[0]}"
printf 'RESULT\\t%s\\t%s\\t%s\\t%s\\t%s\\t%s\\t%s\\t%s\\n' "$TERRAINS" "$SEEDS" \
  "$PARTITION" "$TIME" "$NUM_ENVS" "$ARGS" "$(kit_run_name "${terrain_arr[0]}")" "$WANDB_TAGS"
"""


def _replay(slug: str, cell: str = "0") -> list[str]:
    result = subprocess.run(
        ["bash", "-c", REPLAY],
        cwd=ROOT,
        env={
            "PATH": os.defpath,
            "HOME": "/tmp/slopes-progress-campaign-test",
            "SITE_PROFILE": str(SITE_PROFILE),
            "REPO_ROOT": str(ROOT),
            "SLUG": slug,
            "SLURM_ARRAY_TASK_ID": cell,
            "FWDSCAN_SIF": "/test/native-cu126.sif",
        },
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    if result.returncode != 0:
        raise AssertionError(result.stderr)
    rows = [line for line in result.stdout.splitlines() if line.startswith("RESULT\t")]
    if len(rows) != 1:
        raise AssertionError(result.stdout)
    return rows[0].split("\t")[1:]


class SlopesProgressCampaignTests(unittest.TestCase):
    def test_production_replays_the_ratified_seed_zero_cell(self) -> None:
        terrains, seeds, partition, time, envs, args, name, tags = _replay(SLUG)
        self.assertEqual((terrains, seeds), (TASK, "0"))
        self.assertEqual((partition, time, envs), ("gpu_h100", "05:30:00", "4096"))
        self.assertEqual(
            args,
            "--eval-preflight configs/trudi/managed_go2_fwdscan_slopes_ppo_intent.yaml"
            " --agent.max-iterations=5087 --agent.save-interval=509"
            " --curriculum-audit True",
        )
        self.assertEqual(name, "go2.g1cmd.ppo-slopes-fwdscan-uniformnoise-s0-job424242-0")
        self.assertIn(f"campaign:{SLUG}", tags.split(","))
        self.assertNotIn("purpose:", tags)

    def test_smoke_is_three_short_iterations_with_one_audit_flag(self) -> None:
        terrains, seeds, partition, time, envs, args, name, tags = _replay(f"{SLUG}-smoke")
        self.assertEqual((terrains, seeds), (TASK, "0"))
        self.assertEqual((partition, time), ("gpu_h100_short", "00:30:00"))
        self.assertIn("--agent.max-iterations=3", args)
        self.assertIn("--agent.save-interval=1", args)
        self.assertNotIn("5087", args)
        self.assertEqual(args.split().count("--curriculum-audit"), 1)
        self.assertEqual(
            name, "go2.g1cmd.smoke.ppo-slopes-fwdscan-uniformnoise-s0-job424242-0"
        )
        self.assertIn(f"campaign:{SLUG}", tags.split(","))

    def test_seeds_one_and_two_replay_seed_zero_but_for_seed_and_queue(self) -> None:
        parent = _replay(SLUG)
        for cell, seed in (("0", "1"), ("1", "2")):
            with self.subTest(cell=cell):
                terrains, seeds, partition, time, envs, args, name, tags = _replay(
                    "2026-11-03-slopes-progress-curriculum-s12", cell
                )
                self.assertEqual((terrains, seeds), (TASK, "1 2"))
                self.assertEqual(
                    (partition, time), ("gpu_h100,gpu_h100_il,gpu_a100_il", "06:30:00")
                )
                self.assertEqual((envs, args), (parent[4], parent[5]))
                self.assertEqual(
                    name,
                    f"go2.g1cmd.ppo-slopes-fwdscan-uniformnoise-s{seed}-job424242-{cell}",
                )
                self.assertIn(f"campaign:{SLUG}", tags.split(","))
                self.assertIn(f"seed:{seed}", tags.split(","))
                self.assertNotIn("purpose:", tags)

    def test_seeds_one_and_two_submit_two_cells_on_long_queues(self) -> None:
        result = subprocess.run(
            [str(SUBMIT), "2026-11-03-slopes-progress-curriculum-s12", "ppo", "--dry-run"],
            cwd=ROOT,
            env={"PATH": os.defpath, "HOME": "/tmp/slopes-progress-campaign-test", "SITE": "kit"},
            text=True,
            capture_output=True,
            check=False,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--partition=gpu_h100\\,gpu_h100_il\\,gpu_a100_il ", result.stdout)
        self.assertIn("--array=0-1 ", result.stdout)
        self.assertIn("--time=06:30:00", result.stdout)

    def test_submit_dry_run_targets_one_cell_on_gpu_h100(self) -> None:
        result = subprocess.run(
            [str(SUBMIT), SLUG, "ppo", "--dry-run"],
            cwd=ROOT,
            env={"PATH": os.defpath, "HOME": "/tmp/slopes-progress-campaign-test", "SITE": "kit"},
            text=True,
            capture_output=True,
            check=False,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--partition=gpu_h100 ", result.stdout)
        self.assertIn("--array=0 ", result.stdout)
        self.assertIn("--time=05:30:00", result.stdout)


if __name__ == "__main__":
    unittest.main()
