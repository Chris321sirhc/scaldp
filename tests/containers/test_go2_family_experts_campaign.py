"""H-E42: the Go2 family expert campaign resolves to the nine intended cells.

Sources the real `.env` and applies `kit-train.sbatch`'s own cell arithmetic
(task = TERRAINS[idx / n_seeds], seed = SEEDS[idx % n_seeds]), then names each
cell with the real `kit_run_name`. The expected names are frozen literals.
"""

from __future__ import annotations

import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT / "containers/kit/campaigns/2026-09-28-go2-family-experts.env"

FROZEN_CELLS = [
    (0, "Unitree-Go2-Slopes-G1Cmd", "0", "go2.g1cmd.ppo-slopes-uniformnoise-s0-job1-0"),
    (1, "Unitree-Go2-Slopes-G1Cmd", "1", "go2.g1cmd.ppo-slopes-uniformnoise-s1-job1-1"),
    (2, "Unitree-Go2-Slopes-G1Cmd", "2", "go2.g1cmd.ppo-slopes-uniformnoise-s2-job1-2"),
    (
        3,
        "Unitree-Go2-RandomRough-G1Cmd",
        "0",
        "go2.g1cmd.ppo-rough-uniformnoise-s0-job1-3",
    ),
    (
        4,
        "Unitree-Go2-RandomRough-G1Cmd",
        "1",
        "go2.g1cmd.ppo-rough-uniformnoise-s1-job1-4",
    ),
    (
        5,
        "Unitree-Go2-RandomRough-G1Cmd",
        "2",
        "go2.g1cmd.ppo-rough-uniformnoise-s2-job1-5",
    ),
    (6, "Unitree-Go2-Waves-G1Cmd", "0", "go2.g1cmd.ppo-waves-uniformnoise-s0-job1-6"),
    (7, "Unitree-Go2-Waves-G1Cmd", "1", "go2.g1cmd.ppo-waves-uniformnoise-s1-job1-7"),
    (8, "Unitree-Go2-Waves-G1Cmd", "2", "go2.g1cmd.ppo-waves-uniformnoise-s2-job1-8"),
]

# kit-train.sbatch's selection lines, verbatim, then its naming call.
CELL_SCRIPT = """
set -eu
. "$1"
read -r -a terrain_arr <<< "$TERRAINS"
read -r -a seed_arr <<< "$SEEDS"
idx="$SLURM_ARRAY_TASK_ID"
n_seeds="${#seed_arr[@]}"
TASK="${terrain_arr[$(( idx / n_seeds ))]}"
export SEED="${seed_arr[$(( idx % n_seeds ))]}"
export RUN_ALGO=ppo
. "$2/containers/kit-naming.sh"
printf '%s %s %s\\n' "$TASK" "$SEED" "$(kit_run_name "$TASK")"
"""


def cell(idx: int) -> tuple[str, str, str]:
    result = subprocess.run(
        ["bash", "-c", CELL_SCRIPT, "cell", str(ENV_FILE), str(ROOT)],
        capture_output=True,
        text=True,
        env={
            "PATH": "/usr/bin:/bin:/usr/local/bin",
            "SLURM_ARRAY_JOB_ID": "1",
            "SLURM_ARRAY_TASK_ID": str(idx),
        },
    )
    assert (result.returncode, result.stderr) == (0, ""), result.stderr
    task, seed, name = result.stdout.split()
    return task, seed, name


class Go2FamilyExpertCampaignTests(unittest.TestCase):
    def test_the_nine_cells_resolve_to_the_frozen_tasks_seeds_and_names(self) -> None:
        for idx, task, seed, name in FROZEN_CELLS:
            with self.subTest(cell=idx):
                self.assertEqual(cell(idx), (task, seed, name))

    def test_the_array_budget_and_partition_match_the_brief(self) -> None:
        text = ENV_FILE.read_text(encoding="utf-8")
        exports = dict(re.findall(r'^export ([A-Z_]+)="([^"]*)"$', text, flags=re.M))
        self.assertEqual(exports["ARRAY"], "0-8")
        self.assertEqual(exports["PARTITION"], "gpu_h100")
        self.assertEqual(exports["ARGS"], "--agent.max_iterations=10000")
        hours, minutes, _ = (int(part) for part in exports["TIME"].split(":"))
        self.assertGreater(hours * 60 + minutes, 4.75 * 60 * 1.5)
        # A fresh campaign never names its cells: an array-wide RUN_NAME is refused
        # by kit-train.sbatch and would merge cells into one run.
        self.assertNotIn("RUN_NAME", exports)
        for line in text.splitlines():
            if "sbatch " in line or line.startswith("export ARGS"):
                self.assertNotIn("--export", line)


if __name__ == "__main__":
    unittest.main()
