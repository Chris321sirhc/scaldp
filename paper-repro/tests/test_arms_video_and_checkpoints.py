"""Cover the four gaps campaign 6726574 exposed.

All 40 our-arm cells recorded no video, saved no checkpoint, and wrote `wandb_run:
null`, while the reference arm's five Ant-Flat cells failed because no hydra config
could select the mjlab backend the trainer already had a branch for. The fourth was
found later, on 2026-08-28: the reference arm saved no model either, because upstream
ships `save_final_checkpoint: false` and this arm overrode nothing. These tests are
the guards for each of those, and they run without a GPU: nothing here constructs an
environment or a trainer.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SUBDIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SUBDIR))

from repro import recipe
from repro.registry import get_task


class ReferenceMjlabBackendTests(unittest.TestCase):
    """P6's missing half: the reference arm can now select an mjlab env group."""

    def setUp(self):
        from repro.arms import reference

        self.reference = reference

    def _command(self, task_name: str) -> list[str]:
        task = get_task(task_name)
        plan = recipe.plan(task, seed=1000)
        return self.reference.build_command(
            plan, run_name="t", tags=["a"], wandb_mode="disabled"
        )

    def test_mjlab_task_no_longer_raises(self):
        # The exact failure of array cells 70-74.
        self.assertIn("env=mjlab", self._command("Ant-Flat"))

    def test_dmc_still_selects_upstreams_own_group(self):
        command = self._command("CheetahRun")
        self.assertIn("env=mjx_dmc", command)
        self.assertNotIn("env=mjlab", command)

    def test_the_registry_supplies_the_critic_support_for_both_backends(self):
        # The env group carries defaults; a run must take the registry's values, or
        # tasks.toml and the yaml can drift into two different experiments.
        for name in ("Ant-Flat", "CheetahRun"):
            task = get_task(name)
            command = self._command(name)
            self.assertIn(f"env.vmin={task.vmin}", command, name)
            self.assertIn(f"env.vmax={task.vmax}", command, name)

    def test_an_unknown_backend_still_refuses(self):
        task = get_task("CheetahRun")
        plan = recipe.plan(task, seed=0)
        object.__setattr__(plan.task, "backend", "maniskill")
        with self.assertRaises(NotImplementedError) as raised:
            self.reference.build_command(plan, run_name="t", tags=[], wandb_mode="disabled")
        self.assertIn("maniskill", str(raised.exception))

    def test_the_env_group_the_patch_adds_is_the_one_we_name(self):
        patch = (SUBDIR / "patches" / "0003-mjlab-env-config.patch").read_text()
        self.assertIn("b/config/env/mjlab.yaml", patch)
        self.assertIn("+type: mjlab", patch)
        self.assertEqual(self.reference.ENV_GROUP["mjlab"], "mjlab")

    def test_both_arms_write_the_ratified_clip_key(self):
        """One clip, one pane.

        Our arm wrote `eval/render_video` and the upstream trainer wrote
        `render_video`, so the two arms' clips landed in separate wandb panes and
        the workspace looked like only the reference had video. Both keys stay for
        their existing readers; `media/clip` is what logging-authority.md ratifies
        and what a side-by-side needs.
        """
        patch = (SUBDIR / "patches" / "0004-media-clip-alias.patch").read_text()
        self.assertIn('+' + ' ' * 36 + 'logs["media/clip"] = render_video', patch)
        # Anchored in the mjx branch, the only one the DMC reference arm reaches.
        self.assertIn("if hasattr(renders, 'shape')", patch)

        ours = (SUBDIR / "repro" / "arms" / "ours.py").read_text()
        self.assertIn('logs["media/clip"] = clip', ours)
        self.assertIn('logs["eval/render_video"] = clip', ours)


class ReferenceCheckpointTests(unittest.TestCase):
    """The fourth gap, found 2026-08-28: the reference arm saved no model either.

    `config/reppo_dime_torch.yaml:156` ships `save_final_checkpoint: false`, so all 80
    cells of campaign 6726574 finished with an eval series and no policy on either arm.
    """

    def _command(self, task_name: str, seed: int = 1000) -> list[str]:
        from repro.arms import reference

        plan = recipe.plan(get_task(task_name), seed=seed)
        return reference.build_command(plan, run_name="t", tags=["a"], wandb_mode="disabled")

    def test_the_final_checkpoint_is_switched_on(self):
        self.assertIn("save_final_checkpoint=true", self._command("CheetahRun"))

    def test_the_checkpoint_lands_in_the_cells_own_run_directory(self):
        # Upstream's default is ./checkpoints relative to the vendor tree: outside
        # $LOGS, and shared by all 20 cells of an array.
        from repro.arms import reference

        plan = recipe.plan(get_task("Ant-Flat"), seed=3000)
        command = reference.build_command(plan, run_name="t", tags=[], wandb_mode="disabled")
        expected = reference.run_dir_for(plan)
        self.assertIn(f"checkpoint_dir={expected}", command)
        self.assertTrue(str(expected).endswith("runs/Ant-Flat/reference/seed3000"))
        self.assertNotIn("vendor", str(expected))

    def test_each_seed_gets_its_own_directory(self):
        one, two = self._command("CheetahRun", 1000), self._command("CheetahRun", 2000)
        self.assertNotEqual(
            [a for a in one if a.startswith("checkpoint_dir=")],
            [a for a in two if a.startswith("checkpoint_dir=")],
        )


class CheckpointPayloadTests(unittest.TestCase):
    """The payload we save evaluates; it deliberately does not resume."""

    class FakeTrainer:
        """Stands in for BaseTrainer.checkpoint_payload's shape, not its behaviour."""

        def checkpoint_payload(self, metadata=None):
            return {
                "format_version": 3,
                "profile": "canonical_reverse_base",
                "actor": {"w": 1},
                "critic": {"w": 2},
                "actor_optimizer": {"big": True},
                "critic_optimizer": {"big": True},
                "scaler": {"big": True},
                "storage": {"very": "big"},
                "resolved_config": {"seed": 7},
                "metadata": dict(metadata or {}),
            }

    def test_the_four_training_only_keys_are_dropped(self):
        from repro.checkpoints import TRAINING_ONLY_KEYS, policy_payload

        payload = policy_payload(self.FakeTrainer())
        for key in TRAINING_ONLY_KEYS:
            self.assertNotIn(key, payload)

    def test_what_evaluation_needs_survives(self):
        from repro.checkpoints import policy_payload

        payload = policy_payload(self.FakeTrainer(), {"seed": 2000})
        for key in ("actor", "critic", "resolved_config", "format_version", "profile"):
            self.assertIn(key, payload)
        self.assertEqual(payload["metadata"]["seed"], 2000)

    def test_the_payload_says_it_is_evaluation_only(self):
        from repro.checkpoints import EVAL_ONLY_MARKER, policy_payload

        self.assertIs(policy_payload(self.FakeTrainer())[EVAL_ONLY_MARKER], True)


class RenderTests(unittest.TestCase):
    def test_mjlab_video_refuses_rather_than_writing_an_empty_file(self):
        from repro.render import make_render_env

        # 4, not 1: at 115 iterations a single video would fall on iteration 0 and
        # the recipe rejects the budget before the backend is ever consulted.
        plan = recipe.plan(get_task("Ant-Flat"), seed=0, num_videos=4)
        with self.assertRaises(NotImplementedError) as raised:
            make_render_env(plan, seed=0)
        self.assertIn("mjlab", str(raised.exception))

    def test_frames_are_transposed_into_wandbs_layout(self):
        import numpy as np

        from repro import render

        captured = {}

        class FakeVideo:
            def __init__(self, array, fps, format):
                captured["shape"] = array.shape
                captured["fps"] = fps
                captured["format"] = format

        sys.modules["wandb"] = type(sys)("wandb")
        sys.modules["wandb"].Video = FakeVideo
        try:
            render.as_wandb_video(np.zeros((7, 240, 320, 3), dtype=np.uint8))
        finally:
            del sys.modules["wandb"]
        # (T, H, W, C) -> (T, C, H, W), which is what wandb.Video wants.
        self.assertEqual(captured["shape"], (7, 3, 240, 320))
        self.assertEqual(captured["format"], "mp4")


class ArmIsolationTests(unittest.TestCase):
    """The two arms disagree about what a bare `src` means, so neither may leak.

    Register entry D2. `ours.py` reaches the vendored reference's `src.env_utils`;
    `ours_runner.py` reaches unitree's `src.tasks`. Both used to insert at sys.path[0]
    on import, and `scripts/run_arm.py` imported all three arms at module scope, so the
    last import won for the whole process. Gate `6735236` died on
    `ModuleNotFoundError: No module named 'src.env_utils'` 76 seconds in.
    """

    def test_the_launcher_imports_only_the_selected_arm(self):
        source = (SUBDIR / "scripts" / "run_arm.py").read_text()
        self.assertNotIn("from repro.arms import", source)
        self.assertIn('importlib.import_module(f"repro.arms.{args.arm}")', source)

    def test_the_runner_arm_touches_no_path_at_import_time(self):
        import ast

        tree = ast.parse((SUBDIR / "repro" / "arms" / "ours_runner.py").read_text())
        top_level = [n for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.ClassDef))]
        for node in top_level:
            for child in ast.walk(node):
                if isinstance(child, ast.Attribute) and child.attr == "path":
                    if isinstance(child.value, ast.Name) and child.value.id == "sys":
                        self.fail("ours_runner touches sys.path at module scope")

    def test_importing_the_runner_arm_does_not_repoint_src(self):
        import importlib

        importlib.import_module("repro.arms.ours_runner")
        unitree = str(SUBDIR.parent / "unitree_rl_mjlab")
        self.assertNotIn(unitree, sys.path)


class RunnerScheduleTests(unittest.TestCase):
    """What the runner arm adds to a traced config, and what it must not."""

    def _schedule(self, videos: int) -> dict:
        from repro.arms.ours_runner import _runner_schedule

        plan = recipe.plan(get_task("Ant-Flat"), seed=1000, num_videos=videos)
        config = {"training": {}, "diffusion": {}}
        return _runner_schedule(plan, config)

    def test_the_clip_path_gets_the_sampler_it_reads(self):
        # Without this, record_clip raises KeyError('deployment_sampler'), the runner
        # catches it, and the cell finishes green having recorded nothing.
        self.assertEqual(self._schedule(4)["diffusion"]["deployment_sampler"], "ode")

    def test_videos_off_means_a_stride_longer_than_the_run(self):
        plan_evals = len(recipe.plan(get_task("Ant-Flat"), seed=1000).eval_iterations)
        schedule = self._schedule(0)
        self.assertGreater(schedule["training"]["video_every_n_evaluations"], plan_evals)

    def test_videos_on_strides_to_roughly_that_many_clips(self):
        schedule = self._schedule(4)
        evals = len(recipe.plan(get_task("Ant-Flat"), seed=1000, num_videos=4).eval_iterations)
        self.assertEqual(schedule["training"]["video_every_n_evaluations"], max(1, evals // 4))

    def test_a_traced_value_is_never_overwritten(self):
        from repro.arms.ours_runner import _runner_schedule

        plan = recipe.plan(get_task("Ant-Flat"), seed=1000)
        with self.assertRaises(AssertionError):
            _runner_schedule(plan, {"training": {}, "diffusion": {"deployment_sampler": "sde"}})


class ArmWiringTests(unittest.TestCase):
    """Read the arm's source rather than run it: running it needs a GPU and 30 min."""

    def setUp(self):
        self.source = (SUBDIR / "repro" / "arms" / "ours.py").read_text()

    def test_the_eval_record_carries_the_wandb_run_id(self):
        self.assertIn('"wandb_run": wandb.run.id if wandb.run is not None else None', self.source)

    def test_a_policy_is_saved_before_the_run_ends(self):
        self.assertIn("save_policy(", self.source)

    def test_video_fires_on_the_recipes_own_iterations(self):
        self.assertIn("iteration in plan.video_iterations", self.source)

    def test_eval_and_video_share_one_deterministic_policy(self):
        # If these ever diverge, the clip stops being evidence for the number.
        self.assertIn("def deterministic(normalized):", self.source)
        self.assertIn("act=deterministic", self.source)


if __name__ == "__main__":
    unittest.main()
