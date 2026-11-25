"""Real inherited PPO collect/update/log path, CPU env and recording writer."""

from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from tensordict import TensorDict

from src.tasks.classic.config.rl_cfg import ant_ppo_runner_cfg
from src.tasks.velocity.rl.runner import VelocityOnPolicyRunner
from tests.logging.contract import Context, assert_keys
from tests.logging.harness import TinyEnv


class RecordingWriter:
    def __init__(self):
        self.scalars, self.videos = {}, []

    def add_scalar(self, key, value, step):
        self.scalars[key] = float(value)

    def save_video(self, path, step):
        self.videos.append((path, step))

    def stop(self):
        pass


class CpuEnv:
    num_envs, num_actions = 4, 8
    device = "cpu"
    cfg = {}

    def __init__(self):
        self.metrics_env = TinyEnv()

    def get_observations(self):
        return TensorDict(
            {"actor": torch.zeros(4, 48), "critic": torch.zeros(4, 48)}, batch_size=[4]
        )

    def step(self, actions):
        *_, extras = self.metrics_env.step(actions)
        return (self.get_observations(), torch.ones(4), torch.ones(4), extras)


def capture(directory):
    cfg = asdict(ant_ppo_runner_cfg())
    cfg["actor"]["hidden_dims"] = [8]
    cfg["critic"]["hidden_dims"] = [8]
    cfg["algorithm"].update(num_learning_epochs=1, num_mini_batches=1)
    cfg.update(
        num_steps_per_env=4,
        logger="wandb",
        obs_groups={"actor": ["actor"], "critic": ["critic"]},
    )
    torch.manual_seed(0)
    writer = RecordingWriter()
    with patch("builtins.print"):
        subject = VelocityOnPolicyRunner(
            CpuEnv(), cfg, log_dir=str(directory), device="cpu"
        )

        # Keep real Logger buffers/process/log. Replace only service initialization
        # and checkpoint export; this test never initializes W&B or writes ONNX.
        def initialize():
            subject.logger.writer = writer
            subject.logger.logger_type = "wandb"

        subject.logger.init_logging_writer = initialize
        subject.save = lambda *args, **kwargs: None
        subject.learn(num_learning_iterations=1)
    return writer


class PpoManifestTests(unittest.TestCase):
    def test_exact_upstream_plus_l0_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = capture(Path(directory))
        assert_keys(
            writer.scalars,
            "ppo",
            context=Context(
                env_keys=(
                    "Episode_Reward/progress",
                    "Episode_Termination/torso_too_low",
                ),
                episode_history=True,
                rollout_completions=True,
            ),
        )

    def test_upstream_losses_and_rolling_task_return_are_actual_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = capture(Path(directory))
        self.assertTrue(
            {
                "Loss/value",
                "Loss/surrogate",
                "Loss/entropy",
                "Loss/learning_rate",
                "Policy/mean_std",
            }
            <= writer.scalars.keys()
        )
        self.assertEqual(writer.scalars["Train/mean_reward"], 1.0)
        self.assertEqual(writer.scalars["Train/mean_episode_length"], 1.0)
        self.assertFalse(any(key.endswith("/time") for key in writer.scalars))
