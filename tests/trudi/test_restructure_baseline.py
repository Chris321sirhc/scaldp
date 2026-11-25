"""Frozen P0 baseline; no dependency on trudi.registry or new package paths."""

import json
import os
import unittest
from unittest.mock import patch

from tests.trudi.restructure_baseline import (
    ROOT,
    checkpoint_recipes,
    contracts,
    environment_recipes,
)


# Approved additions after P0. Keep all original golden bytes frozen and reject
# any task outside this exact set; forward contracts have separate runtime tests.
ADDED_TASKS = {
    "Unitree-Go2-Stairs-G1Cmd-Depth-Privileged",
    "Unitree-Go2-Stairs-G1Cmd-FwdScan",
    "Unitree-Go2-Slopes-G1Cmd-FwdScan",
    "Unitree-Go2-Rough-G1Cmd-FwdScan",
    "Unitree-Go2-Waves-G1Cmd-FwdScan",
}


class ExistingContractGoldens(unittest.TestCase):
    def test_initialized_checkpoint_states_and_actions(self):
        try:
            import torch  # noqa: F401
        except ModuleNotFoundError:
            self.skipTest("checkpoint goldens require PyTorch in the simulation image")
        expected = json.loads(
            (ROOT / "tests/goldens/restructure_checkpoints.json").read_text()
        )
        self.assertEqual(checkpoint_recipes(), expected)

    def test_tasks_profiles_names_and_condition_hashes(self):
        # Naming has environment fallbacks; make the golden independent of the caller.
        with patch.dict(os.environ, {}, clear=True):
            actual = contracts()
        expected = json.loads(
            (ROOT / "tests/goldens/restructure_contracts.json").read_text()
        )
        # The per-task `action_matching` flag is excluded from the frozen
        # comparison (Chris, 2026-10-17): it is the action-matching allowlist,
        # owned by scaldp/tasks.py and checked off the flag in
        # tests/trudi/test_task_registry.py. Pinning it here would force a
        # golden edit on every task added to the allowlist. Every other task
        # field stays frozen.
        for row in actual["tasks"].values():
            row.pop("action_matching", None)
        for row in expected["tasks"].values():
            row.pop("action_matching", None)
        # Compare every frozen entry while admitting only approved additions;
        # do not regenerate the P0 bytes or remove original tasks.
        self.assertEqual(set(actual["tasks"]) - set(expected["tasks"]), ADDED_TASKS)
        self.assertLessEqual(set(expected["tasks"]), set(actual["tasks"]))
        actual["tasks"] = {task: actual["tasks"][task] for task in expected["tasks"]}
        self.assertEqual(actual, expected)

    def test_full_environment_recipes_and_ppo_configs(self):
        try:
            import mjlab  # noqa: F401
            import src.tasks  # noqa: F401
        except ModuleNotFoundError as error:
            self.skipTest(f"environment recipes require the simulation image: {error}")
        expected = json.loads(
            (ROOT / "tests/goldens/restructure_env_recipes.json").read_text()
        )
        from mjlab.tasks.registry import load_env_cfg
        from src.tasks.velocity import mdp

        def normalize_slopes_progress(task, play, cfg):
            # Native 0599691 (scaldp 97972d3) replaced only these three training terms.
            if play or task not in {"Unitree-Go2-Slopes-G1Cmd", "Unitree-Go2-Slopes-G1Cmd-Clean"}:
                return
            curriculum = cfg.curriculum["terrain_levels"]
            self.assertIs(curriculum.func, mdp.terrain_levels_progress)
            self.assertEqual(
                curriculum.params,
                {"command_name": "twist", "promote_efficiency": 0.83, "demote_efficiency": 0.30},
            )
            metric = cfg.metrics.pop("command_progress_rate")
            self.assertIs(metric.func, mdp.command_progress_rate)
            self.assertEqual(metric.params, {"command_name": "twist"})
            reward = cfg.rewards.pop("command_progress_deficit")
            self.assertIs(reward.func, mdp.command_progress_deficit)
            self.assertEqual((reward.weight, reward.params), (-0.5, {"command_name": "twist"}))
            # Rough retains the original Recipe A displacement curriculum.
            cfg.curriculum["terrain_levels"] = load_env_cfg(
                "Unitree-Go2-RandomRough-G1Cmd", play=False
            ).curriculum["terrain_levels"]

        actual = environment_recipes(normalize_slopes_progress)
        self.assertEqual(
            set(actual) - set(expected), ADDED_TASKS
        )
        self.assertLessEqual(set(expected), set(actual))
        self.assertEqual({task: actual[task] for task in expected}, expected)


if __name__ == "__main__":
    unittest.main()
