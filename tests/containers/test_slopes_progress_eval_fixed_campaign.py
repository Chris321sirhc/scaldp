"""Replay check for the H-E186 fixed-protocol slopes evaluation.

The four cells must replay the selection protocol that picked the current
slopes teacher (2026-10-18-go2-fwdscan-experts-selection): 100 episodes,
stratified, clipped at 1.0 and unclipped. Retrain and teacher may differ only
in checkpoint, training seed and output path.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SLUG = "2026-11-03-slopes-progress-eval-fixed"
SITE_PROFILE = ROOT / "containers/site-profile.sh"
SUBMIT = ROOT / "containers/kit/submit.sh"
REPLAY = '''set -euo pipefail
source "$SITE_PROFILE"
scaldp_job_load kit "$SLUG" "$REPO_ROOT"
printf 'META\\t%s\\t%s\\t%s\\t%s\\n' "$PARTITION" "$TIME" "$ARRAY" "$ENTRY_POINT"
for cell in 0 1 2 3; do
  task_var="CELL_${cell}_TASK"
  args_var="CELL_${cell}_ARGS"
  printf 'RESULT\\t%s\\t%s\\t%s\\n' "$cell" "${!task_var}" "${!args_var}"
done
'''
CELLS = {
    "0": ("go2.g1cmd.ppo-slopes-fwdscan-uniformnoise-s0-job8108307-0", "0", "progress-s0-clip1", True),
    "1": ("go2.g1cmd.ppo-slopes-fwdscan-uniformnoise-s0-job8108307-0", "0", "progress-s0-unclipped", False),
    "2": ("go2.g1cmd.ppo-slopes-fwdscan-uniformnoise-s2-job7822394-5", "2", "teacher-s2-clip1", True),
    "3": ("go2.g1cmd.ppo-slopes-fwdscan-uniformnoise-s2-job7822394-5", "2", "teacher-s2-unclipped", False),
}
PROTOCOL = (
    "--task", "Unitree-Go2-Slopes-G1Cmd-FwdScan", "--episodes", "100",
    "--stratified", "--transitions", "500072448",
)


class SlopesProgressEvalFixedCampaignTests(unittest.TestCase):
    def test_four_cells_replay_the_selection_protocol(self) -> None:
        result = subprocess.run(
            ["bash", "-c", REPLAY],
            cwd=ROOT,
            env={
                "PATH": os.defpath,
                "HOME": "/tmp/slopes-progress-eval-fixed-test",
                "SITE_PROFILE": str(SITE_PROFILE),
                "REPO_ROOT": str(ROOT),
                "SLUG": SLUG,
                "SLURM_ARRAY_JOB_ID": "777",
                "FWDSCAN_SIF": "/test/native-cu126.sif",
            },
            text=True,
            capture_output=True,
            check=False,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        meta = [line.split("\t")[1:] for line in lines if line.startswith("META\t")]
        self.assertEqual(meta, [["gpu_h100_short", "00:30:00", "0-3", "eval_ppo_reference.py"]])
        rows = [line.split("\t") for line in lines if line.startswith("RESULT\t")]
        self.assertEqual(len(rows), 4)
        protocols = set()
        for _, cell, task, command in rows:
            run, seed, label, clipped = CELLS[cell]
            args = shlex.split(command)
            with self.subTest(cell=cell):
                self.assertEqual(task, "go2_slopes_g1cmd_fwdscan")
                self.assertEqual(
                    args[args.index("--checkpoint") + 1],
                    f"logs/rsl_rl/go2_velocity/{run}/model_5086.pt",
                )
                self.assertEqual(args[args.index("--training-seed") + 1], seed)
                self.assertEqual(
                    args[args.index("--output") + 1], f"logs/{SLUG}/job777/{label}.json"
                )
                self.assertEqual("--clip" in args, clipped)
                if clipped:
                    self.assertEqual(args[args.index("--clip") + 1], "1.0")
            for flag in ("--checkpoint", "--training-seed", "--output", "--clip"):
                if flag in args:
                    index = args.index(flag)
                    del args[index : index + 2]
            protocols.add(tuple(args))
        self.assertEqual(protocols, {PROTOCOL})

    def test_submit_dry_run_targets_four_short_cells(self) -> None:
        result = subprocess.run(
            [str(SUBMIT), SLUG, "eval", "--dry-run"],
            cwd=ROOT,
            env={"PATH": os.defpath, "HOME": "/tmp/slopes-progress-eval-fixed-test", "SITE": "kit"},
            text=True,
            capture_output=True,
            check=False,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--partition=gpu_h100_short ", result.stdout)
        self.assertIn("--array=0-3 ", result.stdout)
        self.assertIn("--time=00:30:00", result.stdout)


if __name__ == "__main__":
    unittest.main()
