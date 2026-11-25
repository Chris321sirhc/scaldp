"""CY step 1: only family allocation changes; test the proposed KIT identity."""

import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from tests.trudi.test_go2_mixed_ppo_env import HAS_MJLAB, MIXED_TASK
from tests.trudi.test_go2_stairs_envs import _walk
from scaldp.runs.naming import parse_name, run_name, wandb_fields
from scaldp.envs.mixed_recipe import uniform_family_proportions
from scaldp.envs.terrain import family_for_subterrain

TASK = MIXED_TASK + "-Uniform"
ROOT = Path(__file__).resolve().parents[2]
FAMILIES = ("stairs", "slopes", "rough", "waves")


@unittest.skipUnless(HAS_MJLAB, "resolved task configs require mjlab")
class UniformMixedConfigTests(unittest.TestCase):
    def test_only_proportions_change_and_match_student(self):
        from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

        for play in (False, True):
            with self.subTest(play=play):
                old = load_env_cfg(MIXED_TASK, play=play)
                cfg = load_env_cfg(TASK, play=play)
                before = _walk(old)
                terrain = cfg.scene.terrain.terrain_generator.sub_terrains
                expected = uniform_family_proportions(
                    old.scene.terrain.terrain_generator.sub_terrains, FAMILIES
                )
                self.assertEqual(_walk(terrain), _walk(expected))
                for family in FAMILIES:
                    self.assertEqual(
                        sum(
                            t.proportion
                            for n, t in terrain.items()
                            if family_for_subterrain(n) == family
                        ),
                        0.25,
                    )
                # Restore the six proportions, then compare the entire cfg.
                for name, value in terrain.items():
                    value.proportion = old.scene.terrain.terrain_generator.sub_terrains[
                        name
                    ].proportion
                self.assertEqual(_walk(cfg), before)
                self.assertEqual(_walk(load_env_cfg(MIXED_TASK, play=play)), before)
        self.assertEqual(_walk(load_rl_cfg(TASK)), _walk(load_rl_cfg(MIXED_TASK)))
        self.assertIs(load_runner_cls(TASK), load_runner_cls(MIXED_TASK))


class UniformMixedNamingTests(unittest.TestCase):
    def test_proposed_name_parser_shell_and_task_tags(self):
        fields = dict(
            RUN_ALGO="ppo",
            RUN_TERRAIN="mixed",
            RUN_PURPOSE="ablation-uniformalloc",
            SEED="0",
            RUN_UID="job1-0",
        )
        with patch.dict(os.environ, fields, clear=True):
            name = run_name(TASK)
            tags = wandb_fields(TASK)
            old_name = run_name(MIXED_TASK, purpose="")
        self.assertEqual(
            name, "go2.g1cmd.ablation-uniformalloc.ppo-mixed-uniformnoise-s0-job1-0"
        )
        parsed = parse_name(name)
        self.assertEqual(parsed["purpose"], "ablation-uniformalloc")
        self.assertEqual(parsed["terrain"], "mixed")
        self.assertNotEqual(name, old_name)
        self.assertIn("task:" + TASK, tags["tags"])
        self.assertIn("purpose:ablation-uniformalloc", tags["tags"])
        self.assertEqual(tags["group"], "ppo-mixed-uniformnoise")
        shell = subprocess.check_output(
            [
                "/bin/bash",
                "-c",
                'source "$1"; kit_run_name "$2"',
                "cy",
                str(ROOT / "containers/kit-naming.sh"),
                TASK,
            ],
            env=fields,
            text=True,
        )
        self.assertEqual(shell, name)
        shell_tags = subprocess.check_output(
            [
                "/bin/bash",
                "-c",
                'source "$1"; kit_export_wandb_fields "$2"; printf "%s" "$WANDB_TAGS"',
                "cy",
                str(ROOT / "containers/kit-naming.sh"),
                TASK,
            ],
            env=fields,
            text=True,
        )
        self.assertEqual(shell_tags.split(","), tags["tags"])


if __name__ == "__main__":
    unittest.main()
