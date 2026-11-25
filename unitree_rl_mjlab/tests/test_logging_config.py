"""Standalone tests for the fork's logging defaults and PPO cadence helper."""
from types import SimpleNamespace
import os
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from src.envs.logging_config import load_logging, ppo_defaults, resolve_save_interval


class LoggingConfigTests(TestCase):
  def test_missing_shared_defaults_keep_standalone_fallback(self):
    with patch("src.envs.logging_config.Path.exists", return_value=False):
      self.assertEqual(load_logging(), {})
      with self.assertRaisesRegex(ValueError, "shared logging defaults are missing.*shared.yaml"):
        load_logging("custom-logging.yaml")

  def test_shared_and_training_entrypoints_resolve_the_same_save_interval(self):
    for world_size in (1, 2):
      with self.subTest(world_size=world_size):
        from_defaults = SimpleNamespace(num_steps_per_env=3, save_interval=1)
        policy = load_logging()
        policy["checkpoint"]["interval_transitions"] = 101
        ppo_defaults(policy, from_defaults, 8, world_size=world_size)
        from_train = resolve_save_interval(SimpleNamespace(num_steps_per_env=3), 101, 8,
                                           world_size=world_size)
        self.assertEqual(from_defaults.save_interval, from_train)
        self.assertEqual(from_train, 5 if world_size == 1 else 3)

  def test_main_and_run_train_use_the_same_world_size_cadence(self):
    from scripts import train

    class StopAfterInterval(Exception):
      pass

    for world_size in (1, 2):
      with self.subTest(world_size=world_size):
        run_cfg = SimpleNamespace(
          agent=SimpleNamespace(num_steps_per_env=3, save_interval=1, seed=0),
          env=SimpleNamespace(seed=0, scene=SimpleNamespace(num_envs=8)),
          checkpoint_interval_transitions=101,
        )
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "", "WORLD_SIZE": str(world_size)}):
          with patch.object(train, "configure_torch_backends", side_effect=StopAfterInterval):
            with self.assertRaises(StopAfterInterval):
              train.run_train("Unitree-G1-Stairs", run_cfg, Path("/tmp"))
          run_interval = run_cfg.agent.save_interval

          main_cfg = SimpleNamespace(
            agent=SimpleNamespace(num_steps_per_env=3, save_interval=1),
            env=SimpleNamespace(scene=SimpleNamespace(num_envs=8)),
            checkpoint_interval_transitions=101,
          )
          with patch.object(train.tyro, "cli", side_effect=[("Unitree-G1-Stairs", []), main_cfg]), \
               patch.object(train, "launch_training"):
            train.main()
        self.assertEqual(main_cfg.agent.save_interval, run_interval)
        self.assertEqual(run_interval, 5 if world_size == 1 else 3)
