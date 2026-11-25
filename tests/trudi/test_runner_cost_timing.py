from __future__ import annotations

import unittest
from unittest.mock import patch

import torch

from scaldp.runs.runner import CTrudiMjlabRunner


class FakeEnv:
    episode_length_buf = torch.zeros(1)

    def step(self, action):
        zeros = torch.zeros(1)
        return zeros, zeros, zeros, zeros.bool(), zeros.bool(), {}


class FakeTrainer:
    def action_and_value(self, actor_obs, critic_obs, *, sampler):
        return torch.zeros(1), torch.zeros(1)

    def normalize_collection(self, actor_raw, critic_raw):
        return actor_raw, critic_raw

    def add_transition(self, *args):
        pass

    def update(self):
        return {"loss": 3.0}


def make_runner(*, timing: bool) -> CTrudiMjlabRunner:
    runner = CTrudiMjlabRunner.__new__(CTrudiMjlabRunner)
    runner.config = {"training": {"rollout_steps": 2, "video_cost_timing": timing}}
    runner.env = FakeEnv()
    runner.trainer = FakeTrainer()
    runner.actor_obs = torch.zeros(1)
    runner.critic_obs = torch.zeros(1)
    runner.actor_raw = torch.zeros(1)
    runner.critic_raw = torch.zeros(1)
    runner.episode_return = torch.zeros(1)
    runner.episode_length = torch.zeros(1)
    runner.curriculum_audit = None
    return runner


class RunnerCostTimingTests(unittest.TestCase):
    def test_opt_in_reports_env_update_and_cpu_memory_metrics(self):
        runner = make_runner(timing=True)
        # Two env.step intervals, followed by the trainer.update interval.
        timestamps = iter((1.0, 1.1, 2.0, 2.2, 3.0, 3.4))
        with (
            patch(
                "scaldp.runs.runner.time.perf_counter",
                side_effect=lambda: next(timestamps),
            ),
            patch("scaldp.runs.runner.torch.cuda.is_available", return_value=False),
        ):
            metrics = runner.collect_and_update()

        self.assertEqual(metrics["loss"], 3.0)
        self.assertAlmostEqual(metrics["env_step_seconds"], 0.3)
        self.assertAlmostEqual(metrics["update_seconds"], 0.4)
        self.assertEqual(metrics["peak_gpu_memory_mb"], 0.0)

    def test_flag_off_adds_no_measurement_keys(self):
        runner = make_runner(timing=False)
        with patch("scaldp.runs.runner.torch.cuda.is_available") as is_available:
            metrics = runner.collect_and_update()

        self.assertEqual(metrics["loss"], 3.0)
        self.assertNotIn("env_step_seconds", metrics)
        self.assertNotIn("update_seconds", metrics)
        self.assertNotIn("peak_gpu_memory_mb", metrics)
        is_available.assert_not_called()


if __name__ == "__main__":
    unittest.main()
