"""Replay check for the H-E186 slopes read-out campaign.

Both cells must score under one protocol: same evaluator, task, episode
count, stratified rows, clip and budget; only checkpoint and training seed
differ. That is what makes the retrain-versus-teacher pair comparable.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SITE_PROFILE = ROOT / "containers/site-profile.sh"
REPLAY = '''set -euo pipefail
source "$SITE_PROFILE"
scaldp_job_load kit 2026-10-29-slopes-progress-eval "$REPO_ROOT"
[[ "$PARTITION" == gpu_h100_short && "$TIME" == 00:30:00 && "$ARRAY" == 0-1 ]]
[[ "$ENTRY_POINT" == eval_ppo_reference.py ]]
for cell in 0 1; do
  task_var="CELL_${cell}_TASK"
  args_var="CELL_${cell}_ARGS"
  printf 'RESULT\\t%s\\t%s\\t%s\\n' "$cell" "${!task_var}" "${!args_var}"
done
'''
CELLS = {
    "0": ("go2.g1cmd.ppo-slopes-fwdscan-uniformnoise-s0-job8108307-0", "0", "progress-s0"),
    "1": ("go2.g1cmd.ppo-slopes-fwdscan-uniformnoise-s2-job7822394-5", "2", "teacher-s2"),
}


class SlopesProgressEvalCampaignTests(unittest.TestCase):
    def test_both_cells_share_one_protocol(self) -> None:
        result = subprocess.run(
            ["bash", "-c", REPLAY],
            cwd=ROOT,
            env={
                "PATH": os.defpath,
                "HOME": "/tmp/slopes-progress-eval-test",
                "SITE_PROFILE": str(SITE_PROFILE),
                "REPO_ROOT": str(ROOT),
                "SLURM_ARRAY_JOB_ID": "777",
                "FWDSCAN_SIF": "/test/native-cu126.sif",
            },
            text=True,
            capture_output=True,
            check=False,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = [line.split("\t") for line in result.stdout.splitlines() if line.startswith("RESULT\t")]
        self.assertEqual(len(rows), 2)
        protocols = set()
        for _, cell, task, command in rows:
            run, seed, label = CELLS[cell]
            args = shlex.split(command)
            with self.subTest(cell=cell):
                self.assertEqual(task, "go2_slopes_g1cmd_fwdscan")
                self.assertEqual(
                    args[args.index("--checkpoint") + 1],
                    f"logs/rsl_rl/go2_velocity/{run}/model_5086.pt",
                )
                self.assertEqual(args[args.index("--training-seed") + 1], seed)
                self.assertEqual(
                    args[args.index("--output") + 1],
                    f"logs/2026-10-29-slopes-progress-eval/job777/{label}-clip1.json",
                )
            for flag in ("--checkpoint", "--training-seed", "--output"):
                index = args.index(flag)
                del args[index : index + 2]
            protocols.add(tuple(args))
        self.assertEqual(
            protocols,
            {(
                "--task", "Unitree-Go2-Slopes-G1Cmd-FwdScan", "--episodes", "200",
                "--stratified", "--transitions", "500072448", "--clip", "1.0",
            )},
        )


if __name__ == "__main__":
    unittest.main()
