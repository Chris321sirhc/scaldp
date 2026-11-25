"""Replay and identity checks for the Go2 forward-scan PPO campaign."""

from __future__ import annotations

import os
import shlex
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SLUG = "2026-10-18-go2-fwdscan-experts"
CAMPAIGN = ROOT / "containers/kit/campaigns" / f"{SLUG}.env"
SITE_PROFILE = ROOT / "containers/site-profile.sh"
SUBMIT = ROOT / "containers/kit/submit.sh"
INTENT_ROOT = "configs/trudi/managed_go2_fwdscan"
BASE_ARGS = "--agent.max-iterations=5087 --agent.save-interval=509"
FAMILIES = (
    ("stairs", "Unitree-Go2-Stairs-G1Cmd-FwdScan", "stairs-fwdscan"),
    ("slopes", "Unitree-Go2-Slopes-G1Cmd-FwdScan", "slopes-fwdscan"),
    ("rough", "Unitree-Go2-Rough-G1Cmd-FwdScan", "rough-fwdscan"),
    ("waves", "Unitree-Go2-Waves-G1Cmd-FwdScan", "waves-fwdscan"),
)


def _clean_env(**extra: str) -> dict[str, str]:
    env = {"PATH": os.defpath, "HOME": "/tmp/fwdscan-campaign-test"}
    env.update(extra)
    return env


class ForwardScanCampaignTests(unittest.TestCase):
    def test_selection_pins_all_twenty_four_cells_to_the_submitted_experts(self) -> None:
        replay = '''set -euo pipefail
source "$SITE_PROFILE"
scaldp_job_load kit 2026-10-18-go2-fwdscan-experts-selection "$REPO_ROOT"
[[ "$PARTITION" == gpu_h100_short && "$TIME" == 00:30:00 && "$ARRAY" == 0-23 ]]
for cell in {0..23}; do
  task_var="CELL_${cell}_TASK"
  args_var="CELL_${cell}_ARGS"
  printf 'RESULT\\t%s\\t%s\\t%s\\n' "$cell" "${!task_var}" "${!args_var}"
done
'''
        result = subprocess.run(
            ["bash", "-c", replay], cwd=ROOT, env=_clean_env(
                SITE_PROFILE=str(SITE_PROFILE), REPO_ROOT=str(ROOT),
                SLURM_ARRAY_JOB_ID="777", FWDSCAN_SIF="/test/native-cu126.sif",
            ), capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = [line.split("\t") for line in result.stdout.splitlines() if line.startswith("RESULT\t")]
        self.assertEqual(len(rows), 24)
        outputs = set()
        for _, index, task, command in rows:
            cell = int(index)
            train_cell, mode = divmod(cell, 2)
            family_index, seed = divmod(train_cell, 3)
            family, physical_task, terrain = FAMILIES[family_index]
            args = shlex.split(command)
            with self.subTest(cell=cell):
                self.assertEqual(task, f"go2_{family}_g1cmd_fwdscan")
                self.assertEqual(args[args.index("--task") + 1], physical_task)
                self.assertEqual(args[args.index("--training-seed") + 1], str(seed))
                self.assertEqual(args[args.index("--episodes") + 1], "100")
                self.assertIn("--stratified", args)
                self.assertEqual(args[args.index("--transitions") + 1], "500072448")
                checkpoint = args[args.index("--checkpoint") + 1]
                self.assertTrue(checkpoint.endswith(f"s{seed}-job7822394-{train_cell}/model_5086.pt"))
                self.assertEqual("--clip" in args, mode == 0)
                if mode == 0:
                    self.assertEqual(args[args.index("--clip") + 1], "1.0")
                output = args[args.index("--output") + 1]
                self.assertIn("/job777/", output)
                self.assertNotIn(output, outputs)
                outputs.add(output)

    def test_smoke_replays_first_seed_per_family_on_short_partition(self) -> None:
        for cell in (0, 3, 6, 9):
            with self.subTest(cell=cell):
                code = '''set -euo pipefail
source "$SMOKE_CAMPAIGN"
[[ "$PARTITION" == gpu_h100_short && "$TIME" == 00:30:00 ]]
[[ "$ARRAY" == 0,3,6,9 && "$RUN_PURPOSE" == smoke ]]
[[ "$ARGS" == *--agent.max-iterations=3* && "$ARGS" == *--agent.save-interval=1* ]]
[[ "$ARGS" != *5087* && "$VIDEO_INTERVAL" == 98304 ]]
[[ "$SIF" == /test/native-cu126.sif ]]
'''
                result = subprocess.run(
                    ["bash", "-c", code], env=_clean_env(
                        SMOKE_CAMPAIGN=str(CAMPAIGN.with_name(f"{SLUG}-smoke.env")),
                        SLURM_ARRAY_TASK_ID=str(cell), FWDSCAN_SIF="/test/native-cu126.sif",
                    ), capture_output=True, text=True, check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_submit_dry_run_works_without_array_task_id(self) -> None:
        result = subprocess.run(
            [str(SUBMIT), SLUG, "ppo", "--dry-run"],
            cwd=ROOT,
            env=_clean_env(SITE="kit"),
            text=True,
            capture_output=True,
            check=False,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--array=0-11", result.stdout)
        self.assertIn("--time=05:30:00", result.stdout)
        self.assertIn("ppo-2026-10-18-go2-fwdscan-experts", result.stdout)

    def test_each_array_cell_replays_its_intent_task_seed_and_name(self) -> None:
        replay = """
set -euo pipefail
source "$SITE_PROFILE"
SITE=kit
scaldp_job_load kit 2026-10-18-go2-fwdscan-experts "$REPO_ROOT"
read -r -a terrain_arr <<< "$TERRAINS"
read -r -a seed_arr <<< "$SEEDS"
idx="$SLURM_ARRAY_TASK_ID"
n_seeds="${#seed_arr[@]}"
TASK="${terrain_arr[$((idx / n_seeds))]}"
SEED="${seed_arr[$((idx % n_seeds))]}"
RUN_UID="job424242-${idx}"
source "$REPO_ROOT/containers/kit-naming.sh"
printf 'RESULT\\t%s\\t%s\\t%s\\t%s\\n' "$TASK" "$SEED" "$ARGS" "$(kit_run_name "$TASK")"
"""
        for cell in range(12):
            with self.subTest(cell=cell):
                family_index, seed = divmod(cell, 3)
                family, task, terrain_slug = FAMILIES[family_index]
                expected_args = (
                    f"--eval-preflight {INTENT_ROOT}_{family}_ppo_intent.yaml "
                    f"{BASE_ARGS}"
                )
                expected_name = (
                    f"go2.g1cmd.ppo-{terrain_slug}-uniformnoise-s{seed}-"
                    f"job424242-{cell}"
                )
                result = subprocess.run(
                    ["bash", "-c", replay],
                    cwd=ROOT,
                    env=_clean_env(
                        SITE_PROFILE=str(SITE_PROFILE),
                        REPO_ROOT=str(ROOT),
                        SLURM_ARRAY_TASK_ID=str(cell),
                    ),
                    text=True,
                    capture_output=True,
                    check=False,
                    timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                rows = [line for line in result.stdout.splitlines() if line.startswith("RESULT\t")]
                self.assertEqual(len(rows), 1, result.stdout)
                _, actual_task, actual_seed, actual_args, actual_name = rows[0].split("\t")
                self.assertEqual(actual_task, task)
                self.assertEqual(actual_seed, str(seed))
                self.assertEqual(actual_args, expected_args)
                self.assertEqual(actual_name, expected_name)

    def test_out_of_range_array_cell_fails_closed(self) -> None:
        result = subprocess.run(
            [
                "bash",
                "-c",
                'source "$SITE_PROFILE"; SITE=kit; '
                'scaldp_job_load kit 2026-10-18-go2-fwdscan-experts "$REPO_ROOT"',
            ],
            cwd=ROOT,
            env=_clean_env(
                SITE_PROFILE=str(SITE_PROFILE),
                REPO_ROOT=str(ROOT),
                SLURM_ARRAY_TASK_ID="12",
            ),
            text=True,
            capture_output=True,
            check=False,
            timeout=30,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid SLURM_ARRAY_TASK_ID=12", result.stderr)


if __name__ == "__main__":
    unittest.main()
