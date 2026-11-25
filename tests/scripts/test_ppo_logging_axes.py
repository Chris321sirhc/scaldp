"""Installed inherited PPO logging, with CPU rollouts and offline writer sinks."""

from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.tasks.registry import load_runner_cls
from rsl_rl.utils.wandb_utils import WandbSummaryWriter
from torch.utils.tensorboard import SummaryWriter

from src.tasks.classic.config.rl_cfg import ant_ppo_runner_cfg
from src.tasks.velocity.rl.runner import VelocityOnPolicyRunner
from tests.scripts.test_ppo_logging_manifest import CpuEnv


class RecordingWriter:
    def __init__(self):
        self.rows = []
        self.videos = []

    def add_scalar(self, tag, value, step):
        self.rows.append((tag, float(value), step))

    def save_video(self, path, step):
        self.videos.append((path, step))

    def stop(self):
        pass


def make_runner(directory):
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
    return VelocityOnPolicyRunner(CpuEnv(), cfg, log_dir=directory, device="cpu")


def replace_init(runner, writer):
    def initialize():
        runner.logger.writer = writer
        runner.logger.logger_type = "wandb"

    runner.logger.init_logging_writer = initialize
    runner.save = lambda *args, **kwargs: None


class PpoLoggingAxesTests(unittest.TestCase):
    def test_real_inherited_two_updates_and_world_sizes(self):
        for world_size in (1, 2):
            with (
                self.subTest(world_size=world_size),
                tempfile.TemporaryDirectory() as directory,
                patch("builtins.print"),
            ):
                runner = make_runner(directory)
                # Exercise the clock's world-size factor without distributed launch.
                runner.gpu_world_size = runner.logger.gpu_world_size = world_size
                writer = RecordingWriter()
                replace_init(runner, writer)
                runner.learn(2)
                axes = [r for r in writer.rows if r[0] in ("iteration", "transitions")]
                self.assertEqual(
                    axes,
                    [
                        ("iteration", 0.0, 0),
                        ("transitions", 16.0 * world_size, 0),
                        ("iteration", 1.0, 1),
                        ("transitions", 32.0 * world_size, 1),
                    ],
                )
                self.assertEqual(runner.current_learning_iteration, 1)
                self.assertTrue(any(r[0] == "Loss/value" for r in writer.rows))

    def test_actual_load_then_existing_launcher_boundary_bump(self):
        with tempfile.TemporaryDirectory() as directory, patch("builtins.print"):
            runner = make_runner(directory)
            checkpoint = Path(directory) / "model_7.pt"
            payload = runner.alg.save()
            payload.update(iter=7, infos={})
            torch.save(payload, checkpoint)
            runner.load(str(checkpoint))
            self.assertEqual(runner.current_learning_iteration, 7)
            runner.current_learning_iteration += 1  # existing scripts/train.py boundary
            writer = RecordingWriter()
            replace_init(runner, writer)
            runner.learn(1)
            self.assertIn(("iteration", 8.0, 8), writer.rows)
            self.assertIn(("transitions", 144.0, 8), writer.rows)
            self.assertEqual(runner.logger.tot_timesteps, 16)

    def test_nonzero_rank_keeps_stock_silence(self):
        with tempfile.TemporaryDirectory() as directory, patch("builtins.print"):
            runner = make_runner(directory)
            runner.logger.disable_logs = True
            writer = RecordingWriter()
            replace_init(runner, writer)
            runner.learn(1)
            self.assertEqual(writer.rows, [])
            self.assertEqual(writer.videos, [])
            self.assertIsNone(runner.logger.writer)

    def test_real_writer_init_scalar_video_axes_and_forwarding(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("builtins.print"),
            patch("rsl_rl.utils.wandb_utils.wandb.init") as init,
            patch("rsl_rl.utils.wandb_utils.wandb.define_metric") as define,
            patch("rsl_rl.utils.wandb_utils.wandb.log") as log,
            patch("rsl_rl.utils.wandb_utils.wandb.Video", return_value="offline-video"),
            patch("rsl_rl.utils.wandb_utils.wandb.finish"),
            patch.object(WandbSummaryWriter, "store_config") as config,
            patch.object(SummaryWriter, "add_scalar") as tensorboard,
        ):
            runner = make_runner(directory)
            runner.logger._store_code_state = lambda: []
            runner.save = lambda *args, **kwargs: None
            runner.learn(2)
            init.assert_called_once()
            define.assert_called_once_with("*", step_metric="transitions")
            config.assert_called_once_with(runner.env.cfg, runner.cfg)
            scalar_calls = list(log.call_args_list)
            self.assertEqual(tensorboard.call_count, len(scalar_calls))
            for call in scalar_calls:
                row = call.args[0]
                self.assertNotIn("step", call.kwargs)
                self.assertEqual(row["transitions"], (row["iteration"] + 1) * 16)
            proxy = runner.logger.writer
            video = Path(directory) / "clip.mp4"
            proxy.save_video(video, 1)
            proxy.save_video(video, 1)
            self.assertEqual(log.call_count, len(scalar_calls) + 1)
            self.assertEqual(
                log.call_args.args[0],
                {"iteration": 1, "transitions": 32, "video": "offline-video"},
            )
            with runner.logging_event_axes(iteration=0, transitions=8):
                proxy.save_video(Path(directory) / "earlier.mp4", 1)
            self.assertEqual(log.call_args.args[0]["transitions"], 8)
            self.assertIsNone(proxy.event_axes)
            for name in ("save_file", "save_model", "flush", "stop"):
                self.assertEqual(getattr(proxy, name), getattr(proxy.writer, name))
            proxy.writer.close()

    def test_real_init_after_resume_defines_metric(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch("builtins.print"),
            patch("rsl_rl.utils.wandb_utils.wandb.init"),
            patch("rsl_rl.utils.wandb_utils.wandb.define_metric") as define,
            patch.object(WandbSummaryWriter, "store_config"),
        ):
            runner = make_runner(directory)
            runner.current_learning_iteration = 8
            runner.logger._store_code_state = lambda: []
            runner.logger.init_logging_writer()
            runner._wrap_logging_writer()
            define.assert_called_once_with("*", step_metric="transitions")
            runner.logger.writer.close()

    def test_ant_registry_and_existing_save_export(self):
        self.assertIs(load_runner_cls("Ant-Flat"), VelocityOnPolicyRunner)
        self.assertIsNot(load_runner_cls("Ant-Ramp"), VelocityOnPolicyRunner)
        with tempfile.TemporaryDirectory() as directory, patch("builtins.print"):
            runner = make_runner(directory)
            runner.logger.logger_type = "tensorboard"
            runner.env.unwrapped = runner.env
            with (
                patch.object(MjlabOnPolicyRunner, "save") as save,
                patch.object(runner, "export_policy_to_onnx") as export,
                patch(
                    "src.tasks.velocity.rl.runner.get_base_metadata", return_value={}
                ),
                patch(
                    "src.tasks.velocity.rl.runner.attach_metadata_to_onnx"
                ) as metadata,
            ):
                runner.save(directory + "/model_7.pt", {"marker": True})
            save.assert_called_once_with(directory + "/model_7.pt", {"marker": True})
            export.assert_called_once_with(directory + "/", "policy.onnx")
            metadata.assert_called_once_with(directory + "/policy.onnx", {})


if __name__ == "__main__":
    unittest.main()
