"""Resolved policy, capture overrides and durable per-emission rows."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scaldp.config import load_config
from scaldp.supervision.action_matching_config import (
    load_action_matching_config,
)
from scaldp.runs.logging import resolve_logging, apply_logging_cli
from scaldp.runs.telemetry import RunLogger

ROOT = Path(__file__).resolve().parents[2]


class LoggingConfigTests(unittest.TestCase):
    def test_both_loaders_resolve_policy_and_legacy_overlays(self):
        for loader, filename in (
            (load_config, "stairs.yaml"),
            (load_action_matching_config, "action_matching_student.yaml"),
        ):
            config = loader(ROOT / "configs/trudi" / filename)
            self.assertEqual(config["logging"]["train"]["return_window_episodes"], 100)
            self.assertEqual(
                config["logging"]["clip"]["every_n_evaluations"],
                config["training"]["video_every_n_evaluations"],
            )
            self.assertEqual(
                config["logging"]["eval"]["conditions"],
                config["evaluation"]["conditions"],
            )

    def test_checkpoint_default_is_50m_with_final_and_slim_preserved(self):
        for loader, name in (
            (load_config, "stairs.yaml"),
            (load_action_matching_config, "action_matching_student.yaml"),
        ):
            config = loader(ROOT / "configs/trudi" / name)
            self.assertEqual(
                config["logging"]["checkpoint"],
                {"interval_transitions": 50000000, "keep_final": True, "slim": True},
            )
            self.assertEqual(
                config["training"]["checkpoint_interval_transitions"], 50000000
            )
        explicit = load_config(ROOT / "configs/trudi/candidate_a_go2_mixed_kd.yaml")
        self.assertEqual(
            explicit["logging"]["checkpoint"]["interval_transitions"], 13107200
        )
        self.assertEqual(
            explicit["training"]["checkpoint_interval_transitions"], 13107200
        )

    def test_explicit_logging_wins_over_legacy_overlay(self):
        config = load_config(ROOT / "configs/trudi/stairs.yaml")
        overlay = {
            "training": {"video_every_n_evaluations": 7},
            "logging": {"clip": {"every_n_evaluations": 0, "perturbed": True}},
        }
        config["logging"]["clip"].update(overlay["logging"]["clip"])
        resolve_logging(config, overlay=overlay)
        self.assertEqual(config["training"]["video_every_n_evaluations"], 0)
        self.assertTrue(config["logging"]["clip"]["perturbed"])

    def test_cli_defaults_defer_to_policy_and_explicit_flags_win(self):
        config = load_config(ROOT / "configs/trudi/stairs.yaml")
        config["logging"]["video"].update(
            enabled=False, interval_transitions=64, length_frames=8
        )
        args = SimpleNamespace(
            training_video=True,
            training_video_interval=50000000,
            training_video_length=200,
            video_seconds=10,
            curriculum_audit=False,
        )
        apply_logging_cli(config, args, [])
        self.assertFalse(args.training_video)
        self.assertEqual(args.training_video_interval, 64)
        args.training_video = True
        args.training_video_length = 16
        apply_logging_cli(
            config, args, ["--training-video", "--training-video-length=16"]
        )
        self.assertTrue(config["logging"]["video"]["enabled"])
        self.assertEqual(config["logging"]["video"]["length_frames"], 16)

    def test_disabled_wandb_still_stamps_and_mirrors_exact_capture_axes_on_resume(self):
        config = load_config(ROOT / "configs/trudi/stairs.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            for _ in range(2):
                logger = RunLogger(
                    False,
                    project="",
                    run_name="",
                    config=config,
                    log_root=Path(tmp),
                    run_dir=Path(tmp),
                )
                logger.set_axes(iteration=4, transitions=256)
                logger.log({"Train/mean_reward": 2.0}, step=256)
                logger.log_video(
                    Path(tmp) / "late.mp4", step=64, iteration=1, transitions=64
                )
                logger.finish()
            rows = [
                json.loads(row)
                for row in (Path(tmp) / "metrics.jsonl").read_text().splitlines()
            ]
            self.assertEqual(len(rows), 4)
            self.assertEqual(
                [(r["iteration"], r["transitions"]) for r in rows],
                [(4, 256), (1, 64)] * 2,
            )
            self.assertEqual(
                json.loads((Path(tmp) / "logging.json").read_text()), config["logging"]
            )

    def test_zero_clip_cadence_skips_both_actual_train_loops(self):
        from tests.logging.harness import runner

        for student in (False, True):
            with self.subTest(student=student), tempfile.TemporaryDirectory() as tmp:
                subject = runner(tmp, student=student)
                subject.config["training"].update(
                    video_every_n_evaluations=0, evaluation_interval_transitions=16
                )
                report = subject.evaluate(0)
                if student:
                    subject.task = SimpleNamespace(gridless=False)
                with (
                    patch.object(subject, "record_clip") as record,
                    patch.object(subject, "evaluate", return_value=report),
                    patch("builtins.print"),
                ):
                    subject.train(max_iterations=1)
                record.assert_not_called()

    def test_invalid_cadence_is_rejected_before_training(self):
        config = load_config(ROOT / "configs/trudi/stairs.yaml")
        config["logging"]["clip"]["every_n_evaluations"] = -1
        with self.assertRaisesRegex(ValueError, "logging.clip.every_n_evaluations"):
            resolve_logging(config)


class PpoPolicyTests(unittest.TestCase):
    def test_missing_shared_defaults_error_and_standalone_fallback(self):
        from src.envs.logging_config import load_logging

        with patch("src.envs.logging_config.Path.exists", return_value=False):
            self.assertEqual(load_logging(), {})
            with self.assertRaisesRegex(
                ValueError, "shared logging defaults are missing.*shared.yaml"
            ):
                load_logging("custom-logging.yaml")

    def test_unsupported_eval_and_checkpoint_rounding(self):
        from src.envs.logging_config import load_logging, ppo_defaults, resolved_logging

        block = load_logging()
        self.assertFalse(block["eval"]["enabled"])
        self.assertIn("post hoc", block["eval"]["reason"])
        agent = SimpleNamespace(num_steps_per_env=3, save_interval=1)
        block["checkpoint"]["interval_transitions"] = 101
        fields = ppo_defaults(block, agent, 8, world_size=2)
        self.assertEqual(agent.save_interval, 3)
        cfg = SimpleNamespace(
            agent=agent,
            env=SimpleNamespace(scene=SimpleNamespace(num_envs=8)),
            logging_config=None,
            **fields,
        )
        resolved = resolved_logging(cfg, world_size=2)
        self.assertEqual(resolved["checkpoint"]["interval_transitions"], 101)
        self.assertEqual(resolved["checkpoint"]["resolved_interval_iterations"], 3)
        self.assertEqual(resolved["checkpoint"]["resolved_interval_transitions"], 144)
        self.assertEqual(resolved["checkpoint"]["keep_final"], "not_applicable")
        self.assertEqual(resolved["checkpoint"]["slim"], "not_applicable")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.yaml"
            path.write_text("logging:\n  eval:\n    enabled: true\n")
            with self.assertRaisesRegex(ValueError, "unsupported for PPO"):
                load_logging(path)

    def test_save_interval_matches_both_training_entrypoints_at_each_world_size(self):
        from src.envs.logging_config import (
            load_logging,
            ppo_defaults,
            resolve_save_interval,
        )

        for world_size in (1, 2):
            with self.subTest(world_size=world_size):
                agent = SimpleNamespace(num_steps_per_env=3, save_interval=1)
                block = load_logging()
                block["checkpoint"]["interval_transitions"] = 101
                ppo_defaults(block, agent, 8, world_size=world_size)
                resolved = resolve_save_interval(
                    SimpleNamespace(num_steps_per_env=3), 101, 8, world_size=world_size
                )
                self.assertEqual(agent.save_interval, resolved)
                self.assertEqual(agent.save_interval, 5 if world_size == 1 else 3)

    def test_ppo_writes_same_payload_to_sdk_and_disk(self):
        from src.tasks.velocity.rl.runner import _PpoAxesWriter

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metrics.jsonl"
            writer = _PpoAxesWriter(SimpleNamespace(), path)
            writer.is_wandb = True
            writer.axes = {"iteration": 3, "transitions": 128}
            with (
                patch("src.tasks.velocity.rl.runner.SummaryWriter.add_scalar"),
                patch("src.tasks.velocity.rl.runner.wandb.log") as sdk,
            ):
                writer.add_scalar("Train/mean_reward", 1.5, 3)
            self.assertEqual(json.loads(path.read_text()), sdk.call_args.args[0])


class UndefinedMirrorTests(unittest.TestCase):
    def test_empty_mask_and_nonfinite_scalars_remain_unknown_without_mutation(self):
        from scaldp.runs.logging import mirror_row
        import math
        import torch

        row = {
            "iteration": 1,
            "transitions": 32,
            "trudi/unmasked_reward_violated": float("nan"),
            "nested": [float("inf"), torch.tensor(float("-inf")), 3.5],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.jsonl"
            mirror_row(path, row)
            value = json.loads(
                path.read_text(), parse_constant=lambda token: self.fail(token)
            )
        self.assertIsNone(value["trudi/unmasked_reward_violated"])
        self.assertEqual(value["nested"], [None, None, 3.5])
        self.assertEqual((value["iteration"], value["transitions"]), (1, 32))
        self.assertTrue(math.isnan(row["trudi/unmasked_reward_violated"]))
