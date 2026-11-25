"""PF4: the 500M privileged teacher PPO campaign resolves to the intended run.

Same harness as the smoke's test (real `.env`, real kit-naming.sh), plus the
budget arithmetic the campaign comment states and the resume contract of the
PPO route after a time-limit stop.
"""

from __future__ import annotations

import math
import re
import tempfile
import unittest
from pathlib import Path

from tests.containers.test_go2_privileged_teacher_smoke_campaign import (
    DEPTH_TASK,
    INTENT,
    ROOT,
    TASK,
    _WsFindStub,
    cell,
)

ENV = ROOT / "containers/kit/campaigns/2026-10-12-go2-privileged-teacher-ppo.env"
SMOKE_ENV = (
    ROOT / "containers/kit/campaigns/2026-10-12-go2-privileged-teacher-smoke.env"
)
NAME = "go2-depth.g1cmd.ppo-stairs-depth-privileged-uniformnoise-s0-job1-0"
GROUP = "go2-depth-ppo-stairs-depth-privileged-uniformnoise"
NUM_ENVS, STEPS = 4096, 24
PER_ITERATION = NUM_ENVS * STEPS  # 98,304
DEPTH_PPO_ITERATIONS = 5087  # KISSKI 16542297, 500,072,448 transitions
DEPTH_PPO_SAVE_INTERVAL = 509


def exports(path: Path) -> dict[str, str]:
    return dict(
        re.findall(r'^export (\w+)="(.*)"$', path.read_text(encoding="utf-8"), re.M)
    )


class PrivilegedTeacherPpoCampaignTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._temp = tempfile.TemporaryDirectory()
        cls.prefix = _WsFindStub(Path(cls._temp.name) / "ws").__enter__()
        cls.env = exports(ENV)

    @classmethod
    def tearDownClass(cls):
        cls._temp.cleanup()

    def test_cell_resolves_the_task_a_main_run_name_and_group(self) -> None:
        task, name, group, args = cell(ENV, self.prefix)
        self.assertEqual((task, name, group), (TASK, NAME, GROUP))
        self.assertNotIn(".smoke.", name)
        self.assertEqual(self.env["RUN_PURPOSE"], "")
        self.assertIn(
            "--eval-preflight configs/trudi/managed_go2_depth_privileged_ppo_intent.yaml",
            args,
        )

    def test_budget_is_the_depth_ppos_500m(self) -> None:
        iterations = math.ceil(500_000_000 / PER_ITERATION)
        self.assertEqual(iterations, DEPTH_PPO_ITERATIONS)
        self.assertEqual(iterations * PER_ITERATION, 500_072_448)
        args = self.env["ARGS"]
        self.assertIn(f"--agent.max-iterations={iterations}", args)
        self.assertEqual(math.ceil(50_000_000 / PER_ITERATION), DEPTH_PPO_SAVE_INTERVAL)
        self.assertIn(f"--agent.save-interval={DEPTH_PPO_SAVE_INTERVAL}", args)
        self.assertEqual(
            (self.env["NUM_ENVS"], self.env["SEEDS"], self.env["TERRAINS"]),
            ("4096", "0", TASK),
        )

    def test_rollout_length_is_the_runner_cfgs_not_a_guess(self) -> None:
        import mjlab.tasks  # noqa: F401
        import src.tasks  # noqa: F401
        from mjlab.tasks.registry import load_rl_cfg

        for task in (TASK, DEPTH_TASK):
            self.assertEqual(load_rl_cfg(task).num_steps_per_env, STEPS)

    def test_wall_clock_covers_the_smoke_rate_with_margin_under_the_cap(self) -> None:
        hours, minutes, seconds = (int(part) for part in self.env["TIME"].split(":"))
        limit = hours * 3600 + minutes * 60 + seconds
        training = DEPTH_PPO_ITERATIONS * 2.56  # smoke 7637730, s/iteration
        self.assertGreaterEqual(limit, 2 * training)
        self.assertLessEqual(limit, 72 * 3600)
        self.assertEqual(self.env["PARTITION"], "gpu_h100")
        self.assertEqual(self.env["ARRAY"], "0-0")

    def test_logging_matches_the_depth_ppo_and_wandb_is_online(self) -> None:
        self.assertEqual(
            (self.env["VIDEO"], self.env["WANDB_MODE"]), ("True", "online")
        )
        self.assertNotIn(
            "VIDEO_INTERVAL", self.env
        )  # the registry's 50M clock, as the depth PPO
        self.assertEqual(self.env["RUN_ALGO"], "ppo")
        self.assertEqual(self.env["RUN_PROFILE"], "go2-depth")

    def test_everything_but_budget_cell_and_clock_matches_the_smoke(self) -> None:
        smoke = exports(SMOKE_ENV)
        for key in (
            "RUN_ALGO",
            "RUN_PROFILE",
            "RUN_SITE",
            "TERRAINS",
            "SEEDS",
            "NUM_ENVS",
            "WANDB_MODE",
            "REPO",
            "SIF",
            "ARRAY",
        ):
            self.assertEqual(self.env[key], smoke[key], key)

    def test_campaign_text_pins_submit_resume_and_the_post_run_check(self) -> None:
        text = ENV.read_text(encoding="utf-8")
        self.assertIn(
            "containers/kit/submit.sh 2026-10-12-go2-privileged-teacher-ppo ppo", text
        )
        self.assertIn("RUN_NAME=", text)
        self.assertIn("scripts/check_privileged_teacher_stamp.py", text)
        self.assertNotIn("ENTRY_POINT", text)
        self.assertTrue(INTENT.is_file())


class PpoResumeContractTests(unittest.TestCase):
    """What train.py and kit-train.sbatch do when a leg stops on the time limit."""

    @classmethod
    def setUpClass(cls):
        import importlib.util
        import sys

        import mjlab.tasks  # noqa: F401
        import src.tasks  # noqa: F401

        spec = importlib.util.spec_from_file_location(
            "pf4ppo_train", ROOT / "unitree_rl_mjlab/scripts/train.py"
        )
        cls.train = importlib.util.module_from_spec(spec)
        sys.modules["pf4ppo_train"] = cls.train
        spec.loader.exec_module(cls.train)

    def test_a_stopped_leg_extends_to_the_same_target(self) -> None:
        train = self.train
        target = train._target_progress(DEPTH_PPO_ITERATIONS, NUM_ENVS, STEPS)[0]
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "model_2036.pt").write_bytes(
                b"x"
            )  # 4 saves at 509: 0, 509, 1018, 1527, 2036
            checkpoint = train.latest_numbered_checkpoint(run)
            transitions, iterations = train._progress(checkpoint, NUM_ENVS, STEPS)
        self.assertEqual(iterations, 2037)
        self.assertEqual(train._validate_budget(target, transitions, target), "extend")
        # The remaining work the resumed leg schedules.
        self.assertEqual(DEPTH_PPO_ITERATIONS - iterations, 3050)

    def test_a_finished_run_refuses_the_same_target(self) -> None:
        train = self.train
        target = train._target_progress(DEPTH_PPO_ITERATIONS, NUM_ENVS, STEPS)[0]
        transitions, _ = train._progress(Path("model_5086.pt"), NUM_ENVS, STEPS)
        self.assertEqual(train._validate_budget(target, transitions, target), "reached")

    def test_the_launcher_names_the_first_leg_and_refuses_multi_cell_arrays(
        self,
    ) -> None:
        text = (ROOT / "containers/kit-train.sbatch").read_text(encoding="utf-8")
        self.assertIn("RUN_NAME cannot name a multi-cell PPO array", text)
        self.assertIn("export LEGACY_EVAL_RESUME=auto", text)
        self.assertIn("--signal=B:TERM@60", text)
        trainer = (ROOT / "unitree_rl_mjlab/scripts/train.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("signal.signal(signal.SIGTERM, stop_at_last_checkpoint)", trainer)


if __name__ == "__main__":
    unittest.main()
