"""O6M (H-E68): the depth-teacher demand campaign resolves to the intended two measurements.

Sources the real `.env`, applies `eval.sbatch`'s cell lookup, then hands each cell's
argv (task first, as eval.sbatch passes it) to the real shim and parser, stopping
before any environment is built.
"""

from __future__ import annotations

import re
import shlex
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[2]
ENV = ROOT / "containers/kit/campaigns/2026-10-10-go2-depth-teacher-demand.env"
SCRIPT = r"""
set -eu
set -a
. "$1"
set +a
cell_id="${SLURM_ARRAY_TASK_ID:-0}"
cell_val() {
  local name="$1" per_cell
  per_cell="CELL_${cell_id}_${name}"
  if [ -n "${!per_cell:-}" ]; then printf '%s\n' "${!per_cell}"; else printf '%s\n' "${!name:-}"; fi
}
printf '%s\t%s\t%s\n' "$(cell_val ENTRY_POINT)" "$(cell_val TASK)" "$(cell_val ARGS)"
"""


def cell(idx: int) -> list[str]:
    result = subprocess.run(
        ["bash", "-c", SCRIPT, "cell", str(ENV)],
        capture_output=True,
        text=True,
        check=True,
        env={
            "PATH": "/usr/bin:/bin",
            "HOME": "/home/u",
            "SLURM_ARRAY_TASK_ID": str(idx),
        },
    )
    return result.stdout.rstrip("\n").split("\t")


class Stop(Exception):
    pass


class DepthTeacherDemandCampaignTests(unittest.TestCase):
    def test_launch_shape_follows_the_eval_route(self) -> None:
        text = ENV.read_text(encoding="utf-8")
        for line in (
            'export PARTITION="gpu_h100_short"',
            'export TIME="00:30:00"',
            'export ARRAY="0-1"',
            'export RUN_PURPOSE="probe"',
            'export REPO="${HOME}/scaldp-depth-stack"',
        ):
            self.assertIn(line, text)
        self.assertRegex(
            text, re.compile(r'^export SIF=".*unitree-rl-mjlab-cu126\.sif"', re.M)
        )
        self.assertIn(
            "eval_*.py) ;;",
            (ROOT / "containers/kit/eval.sbatch").read_text(encoding="utf-8"),
        )

    def test_each_cell_parses_into_one_pinned_unclipped_measurement(self) -> None:
        from scripts import eval_go2_teacher_demand, go2_teacher_demand

        teacher = yaml.safe_load(
            (ROOT / "configs/trudi/candidate_a_go2_depth_stairs_kd001.yaml").read_text()
        )["guided_distillation"]["teacher"]
        seen = []
        for idx, condition in enumerate(("play_headline", "training_bridge")):
            with self.subTest(cell=idx):
                entry, task, args = cell(idx)
                self.assertEqual(
                    (entry, task),
                    ("eval_go2_teacher_demand.py", "Unitree-Go2-Stairs-G1Cmd-Depth"),
                )
                self.assertTrue((ROOT / "scripts" / entry).is_file())
                with (
                    patch.object(
                        go2_teacher_demand, "load_config", side_effect=Stop
                    ) as load,
                    patch(
                        "argparse.ArgumentParser.parse_args",
                        autospec=True,
                        side_effect=lambda parser, argv: seen.append(
                            parser.parse_known_args(argv)[0]
                        )
                        or seen[-1],
                    ),
                ):
                    with self.assertRaises(Stop):
                        eval_go2_teacher_demand.run([task, *shlex.split(args)])
                parsed = seen[-1]
                self.assertEqual(
                    (parsed.task, parsed.condition, parsed.episodes),
                    (task, condition, 100),
                )
                self.assertEqual(
                    load.call_args.args[0], ROOT / go2_teacher_demand.DEPTH_CONFIG
                )
                self.assertEqual(parsed.checkpoint_sha256, teacher["sha256"])
                self.assertEqual(parsed.checkpoint.name, "model_5086.pt")
                self.assertIsNone(parsed.box_record)  # raw, unclipped demand
                self.assertTrue(parsed.save_actions)
                self.assertEqual(
                    parsed.output,
                    Path(
                        f"/workspace/logs/2026-10-10-go2-depth-teacher-demand/{condition}.json"
                    ),
                )


if __name__ == "__main__":
    unittest.main()
