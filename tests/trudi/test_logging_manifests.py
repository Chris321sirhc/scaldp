"""P9.1 red conformance gates against fd079ca's actual producers.

No future API imports, expected failures or metric-rekey adapters. Simulator and
W&B boundaries are fake; collection, trainer updates, train loops and logging are
the installed/current implementations.
"""

import tempfile
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from dataclasses import replace
import torch

from tests.logging.contract import Context, assert_axes, assert_keys, load
from tests.logging.harness import JOINTS, ROOT, TinyEnv, logger, runner, wire


def context(subject):
    valid = tuple(
        family
        for index, family in enumerate(subject.families)
        if bool(((subject.env.labels == index) & subject.env.valid).any())
    )
    return Context(
        families=subject.families,
        joints=JOINTS,
        timesteps=tuple(range(1, 9)),
        actor_parameters=tuple(
            name for name, _ in subject.trainer.actor.named_parameters()
        ),
        env_keys=("Episode_Reward/progress", "Episode_Termination/torso_too_low"),
        valid_families=valid,
        active_families=valid,
        visited_families=valid,
        allow_empty=("valid_family", "active_family", "visited_family")
        if not valid
        else (),
        episode_history=True,
        rollout_completions=True,
        support_bounded=True,
    )


class UpdateManifestTests(unittest.TestCase):
    def test_actual_no_episode_updates_forbid_fabricated_zero_returns(self):
        for student in (False, True):
            with (
                self.subTest(student=student),
                tempfile.TemporaryDirectory() as directory,
            ):
                subject = runner(directory, student=student)
                subject.env.complete = False
                with patch("builtins.print"):
                    subject.train(max_iterations=1)
                cold = replace(
                    context(subject), episode_history=False, rollout_completions=False
                )
                # Before any finish, these keys are forbidden, not optional. The
                # exact row must not fabricate means before the first completion.
                assert_keys(
                    wire(subject),
                    "l2-trudi-student" if student else "l1-trudi-base",
                    context=cold,
                )

    def test_actual_producers_omit_episode_means_before_first_completion(self):
        for student in (False, True):
            with (
                self.subTest(student=student),
                tempfile.TemporaryDirectory() as directory,
            ):
                subject = runner(directory, student=student)
                subject.env.complete = False
                metrics = subject.collect_and_update()
                for field in (
                    "episode_return_mean",
                    "episode_length_mean",
                    "episodes_finished",
                    "terminated_fraction",
                    "task_episode_return_mean",
                    "shaped_return_mean",
                ):
                    self.assertNotIn(field, metrics)
                self.assertNotIn("Train/mean_reward", metrics)
                self.assertNotIn("Train/mean_episode_length", metrics)

    def test_episode_history_survives_a_rollout_without_completions(self):
        for student in (False, True):
            with (
                self.subTest(student=student),
                tempfile.TemporaryDirectory() as directory,
            ):
                subject = runner(directory, student=student)
                with patch("builtins.print"):
                    subject.train(max_iterations=1)
                    subject.env.complete = False
                    subject.logger.run.rows.clear()
                    subject.train(max_iterations=2)
                emitted = wire(subject)
                self.assertIn(
                    "Train/mean_reward", emitted, "finished history was not retained"
                )
                self.assertEqual(emitted["Train/mean_reward"], 1.0)
                self.assertNotIn("trudi/episodes_finished", emitted)
                self.assertNotIn("trudi/terminated_fraction", emitted)
                self.assertNotIn("trudi/teacher/shaped_return_mean", emitted)
                self.assertNotIn("trudi/teacher/task_episode_return_mean", emitted)

    def test_configured_return_window_three_changes_actual_reported_mean(self):
        for student in (False, True):
            with (
                self.subTest(student=student),
                tempfile.TemporaryDirectory() as directory,
            ):
                subject = runner(directory, student=student)
                subject.config.setdefault("logging", {}).setdefault("train", {})[
                    "return_window_episodes"
                ] = 3
                subject.env.reward = torch.tensor([2.0, 4.0, 8.0, 16.0])
                with patch("builtins.print"):
                    subject.train(max_iterations=1)
                emitted = wire(subject)
                # Inspect today's actual task mean as well as the future v2 key;
                # this proves wrong window behavior, not just a missing namespace.
                legacy = (
                    "train/task_episode_return_mean"
                    if student
                    else "train/episode_return_mean"
                )
                actual = emitted.get("Train/mean_reward", emitted.get(legacy))
                self.assertIsNotNone(actual)
                self.assertAlmostEqual(actual, (4 + 8 + 16) / 3)

    def test_zero_valid_candidate_omits_unsampled_family_means(self):
        with tempfile.TemporaryDirectory() as directory:
            subject = runner(directory, guided=True)
            subject.env.valid.zero_()
            metrics = subject.collect_and_update()
            for family in subject.families:
                self.assertEqual(metrics[f"guided_kd/route/count/{family}"], 0.0)
                self.assertEqual(metrics[f"guided_kd/route/share/{family}"], 0.0)
                self.assertEqual(metrics[f"guided_kd/active_rows/{family}"], 0.0)
                for prefix in (
                    "teacher_projection_rate/family",
                    "teacher_outside_box_rate/family",
                    "ell_a_active_mean",
                ):
                    self.assertNotIn(f"guided_kd/{prefix}/{family}", metrics)

    def test_zero_valid_candidate_exact_keys_do_not_demand_family_means(self):
        with tempfile.TemporaryDirectory() as directory:
            subject = runner(directory, guided=True)
            subject.env.valid.zero_()
            with patch("builtins.print"):
                subject.train(max_iterations=1)
            sparse = replace(
                context(subject),
                valid_families=(),
                active_families=(),
                allow_empty=("valid_family", "active_family"),
            )
            assert_keys(
                wire(subject), "l2-candidate-a", context=sparse, diagnostics=("routed",)
            )

    def test_zero_active_kd_family_omits_ell_a_but_keeps_active_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            subject = runner(directory, guided=True)
            trainer = subject.trainer
            _loss, metrics = trainer.guided_kd(
                trainer.actor,
                torch.zeros(4, 48),
                torch.full((4, 8), 0.5),
                torch.ones(4, dtype=torch.bool),
                torch.ones(4, dtype=torch.bool),
                teacher_labels=torch.tensor([0, 0, 1, 1]),
            )
            for family in subject.families:
                self.assertEqual(metrics[f"guided_kd/active_rows/{family}"], 0.0)
                self.assertNotIn(f"guided_kd/ell_a_active_mean/{family}", metrics)

    def test_unvisited_student_family_stats_are_omitted(self):
        with tempfile.TemporaryDirectory() as directory:
            subject = runner(directory, student=True)
            subject.env.labels.zero_()
            subject.env.valid.fill_(True)
            metrics = subject.collect_and_update()
            self.assertIn("family/stairs/distance_mean", metrics)
            self.assertFalse(any(key.startswith("family/slopes/") for key in metrics))
            self.assertEqual(metrics["oracle/share_slopes"], 0.0)

    def test_unvisited_student_exact_keys_do_not_demand_family_stats(self):
        with tempfile.TemporaryDirectory() as directory:
            subject = runner(directory, student=True)
            subject.env.labels.zero_()
            subject.env.valid.fill_(True)
            with patch("builtins.print"):
                subject.train(max_iterations=1)
            sparse = replace(context(subject), visited_families=("stairs",))
            assert_keys(wire(subject), "l2-trudi-student", context=sparse)

    def check_update(self, name, **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            subject = runner(directory, **kwargs)
            with patch("builtins.print"):
                subject.train(max_iterations=1)
            self.assertTrue(subject.logger.run.rows, "real train loop emitted no rows")
            assert_keys(
                wire(subject),
                name,
                context=context(subject),
                diagnostics=("guided", "routed", "term_gradients")
                if kwargs.get("diagnostics")
                else (),
            )

    def test_base_exact_update_keys(self):
        self.check_update("l1-trudi-base")

    def test_student_exact_update_keys(self):
        self.check_update("l2-trudi-student", student=True)

    def test_candidate_routed_update_and_gradient_keys(self):
        self.check_update("l2-candidate-a", guided=True, diagnostics=True)

    def test_axes_on_each_separate_base_train_and_diag_row(self):
        with tempfile.TemporaryDirectory() as directory:
            subject = runner(directory)
            with patch("builtins.print"):
                subject.train(max_iterations=1)
            assert_axes(subject.logger.run.rows, iteration=1, transitions=16)

    def test_axes_on_each_separate_student_train_and_diag_row(self):
        with tempfile.TemporaryDirectory() as directory:
            subject = runner(directory, student=True)
            with patch("builtins.print"):
                subject.train(max_iterations=1)
            assert_axes(subject.logger.run.rows, iteration=1, transitions=16)

    def test_base_without_kd_emits_live_eta(self):
        with tempfile.TemporaryDirectory() as directory:
            subject = runner(directory)
            with patch("builtins.print"):
                subject.train(max_iterations=1)
            emitted = wire(subject)
            self.assertFalse(any("guided_kd" in key for key in emitted))
            self.assertTrue(
                {"trudi/eta_min", "trudi/eta_max", "trudi/a_min"} <= emitted.keys(),
                f"no-KD update has no live eta: {sorted(emitted)}",
            )

    def test_routed_oracle_validity_is_environment_step_fraction(self):
        with tempfile.TemporaryDirectory() as directory:
            subject = runner(directory, guided=True)
            with patch("builtins.print"):
                subject.train(max_iterations=1)
            emitted = wire(subject)
            key = "trudi/teacher/oracle/valid_fraction"
            self.assertIn(
                key, emitted, f"validity remains misplaced: {sorted(emitted)}"
            )
            self.assertEqual(emitted[key], 3 / 4)
            self.assertEqual(emitted["trudi/teacher/oracle/share_stairs"], 2 / 3)
            self.assertEqual(emitted["trudi/teacher/guided_kd/route/invalid_rows"], 4)

    def test_task_return_uses_rolling_100_finished_episodes(self):
        for student in (False, True):
            with (
                self.subTest(student=student),
                tempfile.TemporaryDirectory() as directory,
            ):
                subject = runner(directory, student=student)
                # First rollout: 16 returns of 1. Second: 16 returns of 3.
                # The rolling window must retain both, not report only this rollout.
                with patch("builtins.print"):
                    subject.train(max_iterations=1)
                    subject.env.reward = 3.0
                    subject.train(max_iterations=2)
                emitted = wire(subject)
                self.assertIn(
                    "Train/mean_reward",
                    emitted,
                    "task rolling return still uses legacy key",
                )
                self.assertAlmostEqual(emitted["Train/mean_reward"], 2.0)
                self.assertEqual(emitted["Train/mean_episode_length"], 1.0)
                # 112 finished episodes total; only the last 100 belong in the mean.
                subject.env.reward = 5.0
                with patch("builtins.print"):
                    subject.train(max_iterations=7)
                emitted = wire(subject)
                self.assertAlmostEqual(
                    emitted["Train/mean_reward"], (4 + 16 * 3 + 80 * 5) / 100
                )


class MediaManifestTests(unittest.TestCase):
    def test_real_logger_initializes_transitions_as_default_axis(self):
        from scaldp.runs.telemetry import RunLogger
        from tests.logging.harness import RecordingRun

        definitions = []

        def define(name, **kwargs):
            definitions.append((name, kwargs))

        run = RecordingRun()
        setattr(run, "define_metric", define)
        fake = SimpleNamespace(init=lambda **kwargs: run, define_metric=define)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.dict(sys.modules, {"wandb": fake}),
        ):
            RunLogger(
                True,
                project="test",
                run_name="test",
                config={"task_id": "Ant-Flat"},
                log_root=Path(directory),
            )
        self.assertIn(("*", {"step_metric": "transitions"}), definitions)

    def test_training_video_uses_capture_coordinate_not_final_wandb_step(self):
        from scaldp.media.training import build_training_env, publish_training_videos

        class Recorder:
            def __init__(self, env, **kwargs):
                self.env, self.kwargs = env, kwargs

        with tempfile.TemporaryDirectory() as directory:
            raw = object()
            env = build_training_env(
                lambda **kwargs: SimpleNamespace(env=raw, num_envs=4),
                training_video=True,
                run_dir=Path(directory),
                interval=100,
                length=2,
                recorder_cls=Recorder,
            )
            self.assertIs(env.env.env, raw)
            video_dir = env.env.kwargs["video_folder"]
            video_dir.mkdir(parents=True)
            (video_dir / "rl-video-step-100.mp4").write_bytes(b"mp4")
            (video_dir / "rl-video-step-100.capture.json").write_text(
                '{"iteration": 8, "transitions": 400}'
            )
            log = logger()
            log.run.step = 1200
            publish_training_videos(
                video_dir, log, num_envs=4, final_transition_step=1000
            )
            self.assertIsNone(
                log.run.rows[0][1], "SDK steps must be automatic emission counters"
            )
            self.assertEqual(log.run.rows[0][0]["transitions"], 400)
            assert_keys(log.run.rows[0][0], "l0-common", "video")

    def test_real_log_video_sparse_row_axes(self):
        with tempfile.TemporaryDirectory() as directory:
            log = logger()
            path = Path(directory) / "clip.mp4"
            path.write_bytes(b"mp4")
            log.log_video(path, step=16, key="media/clip")
            assert_keys(log.run.rows[0][0], "l1-trudi-base", "clip")

    def test_video_off_builds_no_recorder(self):
        from scaldp.media.training import build_training_env

        raw = object()
        env = build_training_env(
            lambda **kwargs: SimpleNamespace(env=raw, num_envs=4),
            training_video=False,
            run_dir=Path("/unused"),
            interval=100,
            length=2,
        )
        self.assertIs(env.env, raw)

    def test_base_and_candidate_clip_status_and_axes(self):
        for guided in (False, True):
            with (
                self.subTest(guided=guided),
                tempfile.TemporaryDirectory() as directory,
            ):
                subject = runner(directory, guided=guided)
                subject.video_seconds = 1.0

                def record(trainer, config, device, output, **kwargs):
                    output.parent.mkdir(parents=True, exist_ok=True)
                    output.write_bytes(b"mp4")

                with (
                    patch(
                        "scaldp.media.video.record_deployment_clip", side_effect=record
                    ),
                    patch("builtins.print"),
                ):
                    output = subject.record_clip()
                self.assertIsNotNone(output)
                rows = subject.logger.run.rows
                assert_keys(
                    rows[1][0],
                    "l2-candidate-a" if guided else "l1-trudi-base",
                    "clip_status",
                )
                assert_keys(
                    rows[0][0], "l2-candidate-a" if guided else "l1-trudi-base", "clip"
                )

    def test_student_clip_call_site_status_and_axes(self):
        with tempfile.TemporaryDirectory() as directory:
            subject = runner(directory, student=True)
            subject.video_seconds = 1.0
            checkpoint = Path(directory) / "model_0.pt"
            checkpoint.write_bytes(b"checkpoint")
            output = Path(directory) / "videos/clip_0.mp4"
            occupancy = [[0] * 20 for _ in range(10)]
            occupancy[0][0] = 4

            class Worker:
                pid = 0

                def wait(self, timeout=None):
                    output.write_bytes(b"mp4")
                    return 0

            with (
                patch("scaldp.media.schedule.subprocess.Popen", return_value=Worker()),
                patch(
                    "scaldp.media.schedule.snapshot_monitor_current_occupancy",
                    return_value={"occupancy": occupancy},
                ),
                patch("builtins.print"),
            ):
                result = subject._record_clip(checkpoint)
            self.assertEqual(result, output)
            assert_keys(
                subject.logger.run.rows[-1][0], "l2-trudi-student", "clip_status"
            )

    def test_clean_clip_edit_keeps_joint_reset_and_removes_pushes(self):
        from scaldp.media.video import apply_clean_clip_disturbances

        cfg = SimpleNamespace(
            events={
                name: SimpleNamespace(
                    params={"pose_range": {"x": (1, 2), "y": (1, 2), "yaw": (1, 2)}}
                )
                for name in (
                    "reset_base",
                    "reset_robot_joints",
                    "push_robot",
                    "foot_friction",
                    "encoder_bias",
                    "base_com",
                )
            }
        )
        apply_clean_clip_disturbances(cfg)
        # H-E153: popping the joint reset left the Go2 at qpos0 and reset every step.
        self.assertEqual(set(cfg.events), {"reset_base", "reset_robot_joints"})


class LoggingDefaultsTests(unittest.TestCase):
    def test_existing_config_loader_resolves_eval_enabled_default(self):
        from scaldp.config import load_config
        from scaldp.supervision.action_matching_config import (
            load_action_matching_config,
        )

        defaults = load("l0-common")["defaults"]
        for path in ("stairs.yaml", "action_matching_student.yaml"):
            with self.subTest(path=path):
                loader = (
                    load_action_matching_config
                    if path == "action_matching_student.yaml"
                    else load_config
                )
                cfg = loader(ROOT / "configs/trudi" / path)
                actual = cfg.get("logging", {}).get("eval", {}).get("enabled")
                self.assertEqual(
                    actual,
                    defaults["eval_enabled"],
                    "resolved logging.eval.enabled default is missing/wrong",
                )

    def test_existing_config_loader_resolves_return_window_default(self):
        from scaldp.config import load_config

        cfg = load_config(ROOT / "configs/trudi/stairs.yaml")
        actual = cfg.get("logging", {}).get("train", {}).get("return_window_episodes")
        self.assertEqual(
            actual, load("l0-common")["defaults"]["return_window_episodes"]
        )

    def test_existing_cli_training_video_defaults_on(self):
        from scaldp.runs.launch_base import parser as base_parser
        from scaldp.runs.launch_action_matching import parser as student_parser

        for label, arguments in (
            (
                "base",
                base_parser().parse_args(
                    ["Unitree-G1-Stairs", "--config", "configs/trudi/stairs.yaml"]
                ),
            ),
            ("student", student_parser().parse_args([])),
        ):
            with self.subTest(label=label):
                self.assertEqual(
                    arguments.training_video,
                    load("l0-common")["defaults"]["video_enabled"],
                    "CLI still defaults training-video to opt-in",
                )


class EvaluationManifestTests(unittest.TestCase):
    def subject(self, directory, *, student=False):
        subject = runner(directory, student=student)
        subject._twist_metrics = False
        subject._fix_evaluation_terrain = False
        subject._expected_contract = (48, 48, 8)
        subject._expected_step_dt = 1 / 60
        subject.config["evaluation"].pop("conditions", None)
        if student:
            subject.trainer.base = SimpleNamespace(
                actor=subject.trainer.actor,
                actor_normalizer=subject.trainer.actor_normalizer,
            )
        return subject

    def report(self, subject, episodes):
        if hasattr(subject, "support"):
            return subject.evaluate(episodes, eval_env=TinyEnv() if episodes else None)
        with patch("scaldp.envs.mjlab.build_mjlab_env", return_value=TinyEnv()):
            return subject.evaluate(episodes)

    def test_actual_base_single_evaluation_report_exact_keys(self):
        self.check_scored(student=False)

    def test_actual_student_single_evaluation_report_exact_keys(self):
        self.check_scored(student=True)

    def check_scored(self, *, student):
        with tempfile.TemporaryDirectory() as directory:
            subject = self.subject(directory, student=student)
            report = self.report(subject, 4)
            self.assertEqual(report["return_mean"], 1.0)
            self.assertEqual(report["episode_length_max"], 1.0)
            self.assertIsNone(report["fall_rate"])
            subject._log_evaluation_report(report)
            # Ant has no twist contract: None stays unmeasured, not zero.
            gate = (
                "episodes",
                "transitions",
                "return_mean",
                "return_std",
                "episode_length_mean",
                "episode_length_max",
                "terminated_fraction",
            )
            assert_keys(
                wire(subject),
                "l2-trudi-student" if student else "l1-trudi-base",
                "eval_single",
                context=Context(overrides={"gate_field": gate}),
            )

    def test_zero_episode_reports_only_honest_completeness(self):
        for student in (False, True):
            with (
                self.subTest(student=student),
                tempfile.TemporaryDirectory() as directory,
            ):
                subject = self.subject(directory, student=student)
                report = self.report(subject, 0)
                self.assertIsNone(report.get("return_mean"))
                subject._log_evaluation_report(report)
                assert_keys(
                    wire(subject),
                    "l2-trudi-student" if student else "l1-trudi-base",
                    "eval_zero_single",
                )

    def test_actual_multi_registry_zero_reports_have_no_historical_flat_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            subject = self.subject(directory)
            subject.config["evaluation"]["conditions"] = [
                "play_headline",
                "training_bridge",
            ]
            report = subject.evaluate(0)
            self.assertEqual(report["play_headline/episodes"], 0)
            self.assertEqual(report["training_bridge/episodes"], 0)
            subject._log_evaluation_report(report)
            assert_keys(
                wire(subject),
                "l1-trudi-base",
                "eval_zero_multi",
                context=Context(conditions=("play", "bridge")),
            )

    def test_actual_base_multi_registry_scored_report_exact_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            subject = self.subject(directory)
            subject.config["evaluation"].update(
                conditions=["play_headline", "training_bridge"], max_episode_steps=1000
            )
            with patch(
                "scaldp.envs.mjlab.build_mjlab_env",
                side_effect=lambda *a, **k: TinyEnv(),
            ):
                report = subject.evaluate(4)
            self.assertEqual(report["play_headline/return_mean"], 1.0)
            self.assertEqual(report["training_bridge/return_mean"], 1.0)
            subject._log_evaluation_report(report)
            gate = (
                "episodes",
                "transitions",
                "return_mean",
                "return_std",
                "episode_length_mean",
                "episode_length_max",
                "terminated_fraction",
            )
            assert_keys(
                wire(subject),
                "l1-trudi-base",
                "eval_multi",
                context=Context(
                    conditions=("play", "bridge"), overrides={"gate_field": gate}
                ),
            )

    def test_actual_producers_attach_fingerprints_and_publish_notes(self):
        from scaldp.training_eval.legacy_identity import condition_fingerprint

        for student in (False, True):
            with (
                self.subTest(student=student),
                tempfile.TemporaryDirectory() as directory,
            ):
                subject = self.subject(directory, student=student)
                report = self.report(subject, 4)
                self.assertEqual(
                    report["condition_fingerprint"],
                    condition_fingerprint(report["condition_identity"]),
                )
                subject._log_evaluation_report(report)
                self.assertTrue(
                    any(
                        "condition_fingerprint" in note
                        for note in subject.logger.run.notes.values()
                    )
                )

    def test_single_registry_entry_uses_plain_eval_and_keeps_report(self):
        from copy import deepcopy

        with tempfile.TemporaryDirectory() as directory:
            subject = self.subject(directory)
            subject.config["evaluation"]["conditions"] = ["play_headline"]
            report = subject.evaluate(0)
            before = deepcopy(report)
            subject._log_evaluation_report(report)
            assert_keys(wire(subject), "l1-trudi-base", "eval_zero_single")
            self.assertEqual(report, before)
            self.assertIn("evaluation_conditions/play", subject.logger.run.notes)

    def test_student_slice_train_call_site_uses_registry_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            subject = self.subject(directory, student=True)
            report = self.report(subject, 4)
            subject.stairs_slice.update(
                enabled=True, interval_transitions=16, replaces_mixed=True
            )
            subject.evaluate_stairs_slice = lambda checkpoint: report
            with patch("builtins.print"):
                subject.train(max_iterations=1)
            rows = [
                payload
                for payload, _ in subject.logger.run.rows
                if any(key.startswith("eval/slice/") for key in payload)
            ]
            self.assertEqual(len(rows), 1)
            gate = (
                "episodes",
                "transitions",
                "return_mean",
                "return_std",
                "episode_length_mean",
                "episode_length_max",
                "terminated_fraction",
            )
            assert_keys(
                rows[0],
                "l2-trudi-student",
                "eval_slice",
                context=Context(overrides={"gate_field": gate}),
            )
            self.assertFalse(
                any(key.startswith("stairs_slice/") for key in wire(subject))
            )
            self.assertEqual(rows[0]["transitions"], 16)
            self.assertEqual(rows[0]["eval/slice/transitions"], 0)

    def test_candidate_diagnostics_keep_ode_and_sde_separate_from_gate(self):
        from copy import deepcopy

        with tempfile.TemporaryDirectory() as directory:
            subject = self.subject(directory)
            report = self.report(subject, 4)
            report["teacher_action_distance_mean/stairs"] = 0.2
            report["teacher_action_distance_steps/stairs"] = 4
            report["sde_evaluation"] = {
                "return_mean": 2.0,
                "transitions": 12,
                "teacher_action_distance_mean/stairs": 0.3,
                "sampler": "sde",
                "terrain_curriculum": False,
            }
            before = deepcopy(report)
            subject._log_evaluation_report(report)
            diag = subject.logger.run.rows[-1][0]
            assert_keys(
                diag,
                "l2-candidate-a",
                "eval_guided",
                context=Context(families=("stairs",)),
            )
            self.assertEqual(
                diag[
                    "trudi/teacher/guided_kd/eval_ode/teacher_action_distance_mean/stairs"
                ],
                0.2,
            )
            self.assertEqual(diag["trudi/teacher/guided_kd/eval_sde/return_mean"], 2.0)
            self.assertEqual(diag["transitions"], 0)
            self.assertEqual(report, before)
            self.assertFalse(
                any(key.startswith(("diag/", "evaluation/")) for key in wire(subject))
            )

    def test_eval_disabled_skips_scheduled_evaluation(self):
        for student in (False, True):
            with (
                self.subTest(student=student),
                tempfile.TemporaryDirectory() as directory,
            ):
                subject = self.subject(directory, student=student)
                subject.config["logging"]["eval"]["enabled"] = False
                subject.config["training"]["evaluation_interval_transitions"] = 16
                with (
                    patch.object(subject, "evaluate") as evaluate,
                    patch("builtins.print"),
                ):
                    subject.train(max_iterations=1)
                evaluate.assert_not_called()

    def test_sparse_evaluation_rows_carry_training_axes(self):
        with tempfile.TemporaryDirectory() as directory:
            subject = self.subject(directory)
            report = self.report(subject, 4)
            subject._log_evaluation_report(report)
            assert_axes(subject.logger.run.rows, iteration=0, transitions=0)


if __name__ == "__main__":
    unittest.main()
