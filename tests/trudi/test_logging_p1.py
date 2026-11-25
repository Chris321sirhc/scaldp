"""P1-only migration, window and read-only live-schedule checks."""

import copy
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from tests.logging.harness import runner, wire
from scaldp.trainers.base import create_base_trainer
from scaldp.runs.telemetry import (
    finished_episode_metrics,
    live_actor_metrics,
    public_update_key,
    public_update_metrics,
)


class PublicMappingTests(unittest.TestCase):
    def test_candidate_exact_suffixes_match_committed_manifest(self):
        from tests.logging.contract import Context, expand, load

        context = Context(families=("stairs", "slopes"))
        mapping = load("l2-candidate-a")["mapping"]
        for source, target in mapping.items():
            for raw, expected in zip(
                sorted(expand([source], context)),
                sorted(expand([target], context)),
                strict=True,
            ):
                if raw.endswith(("eta_min_live", "eta_max_live", "a_min_live")):
                    self.assertIsNone(
                        public_update_key(raw),
                        "pre-update guided eta must not overwrite post-update L1",
                    )
                else:
                    self.assertEqual(public_update_key(raw), expected)
        self.assertEqual(
            public_update_key("guided_kd/route/count/stairs"),
            "trudi/teacher/guided_kd/route/count/stairs",
        )
        self.assertEqual(
            public_update_key("guided_kd/route/invalid_rows"),
            "trudi/teacher/guided_kd/route/invalid_rows",
        )
        self.assertEqual(
            public_update_key("guided_kd/teacher_projection_rate/hip"),
            "trudi/teacher/guided_kd/teacher_projection_rate/hip",
        )
        self.assertEqual(
            public_update_key("guided_kd/route/share/stairs"),
            "trudi/teacher/oracle/share_stairs",
        )

    def test_diagnostic_raw_suffixes_and_environment_names_are_preserved(self):
        cases = {
            "env/Episode_Reward/progress": "Episode_Reward/progress",
            "env/Metrics/twist/error_vel_xy": "Metrics/twist/error_vel_xy",
            "curriculum_audit/resets": "trudi/diag/curriculum_audit/resets",
            "diag_value_task_mse": "trudi/diag/diag_value_task_mse",
            "diag_action_grad_norm_task": "trudi/diag/diag_action_grad_norm_task",
            "critic_truncation_mask_fraction": "trudi/diag/critic_truncation_mask_fraction",
            "actor_loss": "trudi/actor_loss",
            "seconds": "trudi/seconds",
        }
        for source, target in cases.items():
            self.assertEqual(public_update_key(source), target)

    def test_public_mapping_does_not_mutate_internal_metrics_or_duplicate_timers(self):
        raw = {
            "seconds": 10.0,
            "update_seconds": 2.0,
            "env_step_seconds": 1.0,
            "step_seconds": 1.0,
            "transitions_per_second": 99.0,
            "critic_boundary_fraction": 0.0,
            "curriculum_audit/resets": 4.0,
            "episode_return_mean": 3.0,
            "episode_length_mean": 1.0,
            "guided_kd/eta_min_live": 0.01,
            "eta_min": 0.02,
        }
        before = copy.deepcopy(raw)
        public = public_update_metrics(
            raw, student=False, learning_seconds=2.0, rollout_transitions=100
        )
        self.assertEqual(raw, before)
        self.assertEqual(public["Perf/total_fps"], 10.0)
        self.assertEqual(public["Perf/collection_time"], 8.0)
        self.assertEqual(public["Perf/learning_time"], 2.0)
        self.assertEqual(public["trudi/env_step_seconds"], 1.0)
        self.assertEqual(public["trudi/eta_min"], 0.02)
        self.assertNotIn("trudi/update_seconds", public)
        self.assertNotIn("trudi/step_seconds", public)
        self.assertNotIn("trudi/transitions_per_second", public)
        self.assertNotIn("Train/mean_reward", public)
        self.assertFalse(any(key.startswith(("train/", "diag/")) for key in public))


class FinishedWindowTests(unittest.TestCase):
    def test_same_population_empty_history_retention_and_eviction(self):
        owner = SimpleNamespace(
            config={"logging": {"train": {"return_window_episodes": 3}}}
        )
        self.assertEqual(finished_episode_metrics(owner, [], []), {})
        self.assertEqual(
            finished_episode_metrics(owner, [1, 3], [10, 30]),
            {"rolling_task_return_mean": 2, "rolling_episode_length_mean": 20},
        )
        result = finished_episode_metrics(owner, [8, 16], [80, 160])
        self.assertEqual(result["rolling_task_return_mean"], 9)
        self.assertEqual(result["rolling_episode_length_mean"], 90)
        self.assertEqual(finished_episode_metrics(owner, [], []), result)
        history = owner._finished_episode_history
        owner.trainer = object()  # in-process support restart replaces only trainer
        self.assertEqual(finished_episode_metrics(owner, [], []), result)
        self.assertIs(owner._finished_episode_history, history)

    def test_default_is_100_and_invalid_windows_fail(self):
        owner = SimpleNamespace(config={})
        result = finished_episode_metrics(owner, list(range(101)), list(range(101)))
        self.assertEqual(len(owner._finished_episode_history), 100)
        self.assertEqual(result["rolling_task_return_mean"], 50.5)
        for value in (0, -1, True, 1.5):
            owner = SimpleNamespace(
                config={"logging": {"train": {"return_window_episodes": value}}}
            )
            with self.assertRaises(ValueError):
                finished_episode_metrics(owner, [], [])


class ActualRunnerP1Tests(unittest.TestCase):
    def test_zero_lambda_arm_keeps_base_storage_and_live_l1_eta(self):
        from tests.trudi.test_trudi_candidate_a import kd_config
        from scaldp.trainers.storage.rollout import RolloutStorage

        with tempfile.TemporaryDirectory() as directory:
            subject = runner(directory)
            subject.config = kd_config(None, lambda_=0.0)
            subject.config["training"].update(
                epochs=1, minibatches=1, critic_boundary_restart_threshold=2.0
            )
            subject.trainer = create_base_trainer(subject.config, 4, "cpu")
            subject.actor_obs, subject.critic_obs = (
                subject.trainer.normalize_collection(
                    subject.actor_raw, subject.critic_raw
                )
            )
            self.assertIsNone(subject.trainer.guided_kd)
            self.assertIs(type(subject.trainer.storage), RolloutStorage)
            with patch("builtins.print"):
                subject.train(max_iterations=1)
            emitted = wire(subject)
            for key, value in live_actor_metrics(subject.trainer.actor).items():
                self.assertEqual(emitted[f"trudi/{key}"], value)

    def test_canonical_forward_and_kd_updates_have_post_update_eta_and_one_public_wire(
        self,
    ):
        for profile, guided in (
            ("canonical_reverse_base", False),
            ("forward_trajectory_kl_base", False),
            ("canonical_reverse_base", True),
        ):
            with (
                self.subTest(profile=profile, guided=guided),
                tempfile.TemporaryDirectory() as directory,
            ):
                subject = runner(directory, guided=guided)
                if profile != "canonical_reverse_base":
                    subject.config["algorithm_profile"] = profile
                    subject.config["diffusion"]["kl_action_rep"] = 1
                    subject.trainer = create_base_trainer(subject.config, 4, "cpu")
                    subject.actor_obs, subject.critic_obs = (
                        subject.trainer.normalize_collection(
                            subject.actor_raw, subject.critic_raw
                        )
                    )
                with patch("builtins.print"):
                    subject.train(max_iterations=1)
                emitted = wire(subject)
                self.assertEqual(len(subject.logger.run.rows), 1)
                self.assertFalse(
                    any(key.startswith(("train/", "diag/")) for key in emitted)
                )
                expected = live_actor_metrics(subject.trainer.actor)
                for key, value in expected.items():
                    self.assertEqual(emitted[f"trudi/{key}"], value)
                kl = (
                    "reverse_kl"
                    if profile == "canonical_reverse_base"
                    else "forward_kl_surrogate"
                )
                self.assertIn(f"trudi/{kl}", emitted)
                self.assertEqual(emitted["Train/mean_reward"], 1.0)
                self.assertIn("Episode_Reward/progress", emitted)
                self.assertIn("trudi/diag/critic_truncation_mask_enabled", emitted)
                if guided:
                    self.assertEqual(
                        emitted["trudi/teacher/oracle/valid_fraction"], 0.75
                    )
                    self.assertAlmostEqual(
                        emitted["trudi/teacher/oracle/share_stairs"], 2 / 3
                    )
                    self.assertFalse(any("eta_min_live" in key for key in emitted))

    def test_student_task_not_shaped_return_and_no_completion_retains_history(self):
        with tempfile.TemporaryDirectory() as directory:
            subject = runner(directory, student=True)
            with patch("builtins.print"):
                subject.train(max_iterations=1)
            emitted = wire(subject)
            self.assertEqual(emitted["Train/mean_reward"], 1.0)
            self.assertLess(emitted["trudi/teacher/shaped_return_mean"], 1.0)
            self.assertEqual(emitted["trudi/teacher/oracle/valid_fraction"], 0.75)
            self.assertEqual(emitted["trudi/teacher/task_episode_return_mean"], 1.0)
            subject.env.complete = False
            subject.logger.run.rows.clear()
            with patch("builtins.print"):
                subject.train(max_iterations=2)
            emitted = wire(subject)
            self.assertEqual(emitted["Train/mean_reward"], 1.0)
            self.assertNotIn("trudi/teacher/shaped_return_mean", emitted)
            self.assertNotIn("trudi/episodes_finished", emitted)

    def test_live_eta_reads_no_rng_gradients_or_kd_guards_even_beyond_margin(self):
        with tempfile.TemporaryDirectory() as directory:
            subject = runner(directory, guided=True)
            actor = subject.trainer.actor
            with torch.no_grad():
                actor.raw_friction.fill_(-12.0)
            before = {key: value.clone() for key, value in actor.state_dict().items()}
            rng = torch.get_rng_state().clone()
            with (
                patch.object(
                    subject.trainer.guided_kd,
                    "snapshot",
                    side_effect=AssertionError("KD guard invoked"),
                ),
                patch(
                    "scaldp.supervision.denoising_targets.snapshot_schedule",
                    side_effect=AssertionError("schedule guard invoked"),
                ),
            ):
                result = live_actor_metrics(actor)
            eta = torch.stack(
                [actor._coefficients(step)[0].detach() for step in range(actor.steps)]
            )
            self.assertEqual(result["eta_min"], float(eta.min()))
            self.assertEqual(result["eta_max"], float(eta.max()))
            self.assertEqual(
                result["a_min"], float((1 - eta / actor.initial_std**2).min())
            )
            self.assertLess(result["a_min"], 0.0)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertTrue(
                all(
                    torch.equal(value, actor.state_dict()[key])
                    for key, value in before.items()
                )
            )
            self.assertTrue(
                all(parameter.grad is None for parameter in actor.parameters())
            )

    def test_learning_interval_is_measured_even_without_video_cost_flag(self):
        with tempfile.TemporaryDirectory() as directory:
            subject = runner(directory)
            subject.config["training"]["video_cost_timing"] = False
            times = iter((20.0, 23.0))
            with patch(
                "scaldp.runs.runner.time.perf_counter", side_effect=lambda: next(times)
            ):
                raw = subject.collect_and_update()
            self.assertEqual(subject._learning_seconds, 3.0)
            self.assertNotIn("update_seconds", raw)
            raw["seconds"] = 11.0
            emitted = public_update_metrics(
                raw,
                student=False,
                learning_seconds=subject._learning_seconds,
                rollout_transitions=16,
            )
            self.assertEqual(emitted["Perf/collection_time"], 8.0)
            self.assertEqual(emitted["Perf/learning_time"], 3.0)
            self.assertAlmostEqual(emitted["Perf/total_fps"], 16 / 11)

    def test_student_collection_timer_includes_query_policy_and_python_not_only_env_step(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            subject = runner(directory, student=True)
            # Four query intervals and four env intervals each take one second.
            # Trainer update takes three seconds; whole train-loop update takes 25.
            timestamps = iter([0.0, *map(float, range(1, 18)), 20.0, 25.0])
            with (
                patch(
                    "scaldp.runs.action_matching_runner.time.perf_counter",
                    side_effect=lambda: next(timestamps),
                ),
                patch("builtins.print"),
            ):
                subject.train(max_iterations=1)
            emitted = wire(subject)
            self.assertEqual(emitted["trudi/seconds"], 25.0)
            self.assertEqual(emitted["Perf/learning_time"], 3.0)
            self.assertEqual(emitted["Perf/collection_time"], 22.0)
            self.assertEqual(emitted["trudi/env_step_seconds"], 4.0)
            self.assertEqual(emitted["trudi/teacher/teacher_query_seconds"], 4.0)
            self.assertEqual(emitted["Perf/total_fps"], 16 / 25)
