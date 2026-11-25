"""P2 TruDi axes at real logger and runner publication boundaries."""

import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from tests.logging.harness import ROOT, TinyEnv, config, logger, runner
from scaldp.runs.telemetry import RunLogger, public_update_key, set_logger_axes


class Table:
    def __init__(self, columns):
        self.columns, self.rows = columns, []

    def add_data(self, *values):
        self.rows.append(values)


def media_logger():
    result = logger()
    result._wandb.Table = Table
    return result


class LoggerAxesTests(unittest.TestCase):
    def assert_rows(self, rows, iteration, transitions):
        self.assertTrue(rows)
        for payload, _step in rows:
            self.assertEqual(payload["iteration"], iteration)
            self.assertEqual(payload["transitions"], transitions)
            self.assertNotIn("trudi/iteration", payload)
            self.assertNotIn("trudi/transitions", payload)

    def test_all_logger_paths_merge_axes_after_prefixes(self):
        log = media_logger()
        log.set_axes(iteration=7, transitions=911)
        log.log({"transitions": 123, "return_mean": 1.0}, prefix="eval", step=911)
        log.log_monitor_current({"transitions": 200, "episodes": 4}, step=911)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clip.mp4"
            path.write_bytes(b"mp4")
            log.log_video(path, step=911)
            log.log_qualitative_video(path, profile="clean-qualitative", step=911)
            log.log_qualitative_videos(
                [{"path": path, "metadata": {"row": 0, "column": 1}}],
                profile="stress-qualitative",
                step=911,
            )
        self.assertEqual(len(log.run.rows), 5)
        self.assert_rows(log.run.rows, 7, 911)
        self.assertEqual(log.run.rows[0][0]["eval/transitions"], 123)
        self.assertEqual(
            log.run.rows[1][0]["trudi/diag/monitor_current/transitions"], 200
        )

    def test_event_overrides_do_not_contaminate_live_scalar_axes(self):
        log = media_logger()
        log.set_axes(iteration=20, transitions=1000)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "recorded.mp4"
            path.write_bytes(b"mp4")
            log.log_video(path, step=400, key="video", iteration=8, transitions=400)
            log.log_qualitative_video(
                path,
                profile="clean-qualitative",
                step=500,
                iteration=9,
                transitions=500,
            )
        log.log({"value": 1.0}, prefix="trudi", step=1000, transitions=700)
        log.log_monitor_current(
            {"episodes": 4}, step=1000, iteration=11, transitions=800
        )
        log.log({"actor_loss": 2.0}, prefix="trudi", step=1000)
        self.assert_rows(log.run.rows[:1], 8, 400)
        self.assert_rows(log.run.rows[1:2], 9, 500)
        self.assert_rows(log.run.rows[2:3], 20, 700)
        self.assert_rows(log.run.rows[3:4], 11, 800)
        self.assert_rows(log.run.rows[4:], 20, 1000)

    def test_unbound_fixture_fallback_does_not_infer_iteration_from_step(self):
        log = logger()
        log.log({"value": 1.0}, prefix="trudi", step=123456)
        self.assert_rows(log.run.rows, 0, 123456)
        log.log({"iteration": 9, "transitions": 777}, step=777)
        self.assert_rows(log.run.rows[1:], 9, 777)
        self.assertEqual(public_update_key("iteration"), "iteration")
        self.assertEqual(public_update_key("transitions"), "transitions")

    def test_actual_init_defines_default_axis_once_fresh_and_resume(self):
        for resume_id in (None, "logging-test"):
            with (
                self.subTest(resume_id=resume_id),
                tempfile.TemporaryDirectory() as directory,
            ):
                recorded = logger().run
                definitions, inits = [], []

                def initialize(**kwargs):
                    inits.append(kwargs)
                    return recorded

                fake = SimpleNamespace(
                    init=initialize,
                    define_metric=lambda *a, **k: definitions.append((a, k)),
                )
                with patch.dict(sys.modules, {"wandb": fake}):
                    log = RunLogger(
                        True,
                        project="p",
                        run_name="n",
                        config={"task_id": "Ant-Flat"},
                        log_root=Path(directory),
                        resume_id=resume_id,
                    )
                set_logger_axes(
                    log, SimpleNamespace(iteration=17, global_transitions=999)
                )
                log.set_axes(iteration=18, transitions=1011)
                log.log({"value": 1.0}, prefix="trudi", step=1011)
                self.assertEqual(
                    definitions, [(("*",), {"step_metric": "transitions"})]
                )
                self.assertEqual(log.run_id, "logging-test")
                if resume_id:
                    self.assertEqual(inits[0]["id"], resume_id)
                    self.assertEqual(inits[0]["resume"], "must")
                else:
                    self.assertNotIn("resume", inits[0])
                self.assert_rows(recorded.rows, 18, 1011)


class RunnerAxesTests(unittest.TestCase):
    assert_rows = LoggerAxesTests.assert_rows

    def subject(self, directory, *, student=False, iteration=7, transitions=911):
        subject = runner(directory, student=student)
        subject.logger = media_logger()
        subject.trainer.iteration = iteration
        subject.trainer.global_transitions = transitions
        subject.logger.set_axes(iteration=999, transitions=999999)  # deliberately stale
        subject.config["evaluation"].pop("conditions", None)
        subject._twist_metrics = False
        subject._fix_evaluation_terrain = False
        subject._expected_contract = (48, 48, 8)
        subject._expected_step_dt = 1 / 60
        if student:
            subject.trainer.base = SimpleNamespace(
                actor=subject.trainer.actor,
                actor_normalizer=subject.trainer.actor_normalizer,
            )
        return subject

    def test_real_constructor_seeds_fresh_axis_state(self):
        from scaldp.runs.runner import CTrudiMjlabRunner

        with tempfile.TemporaryDirectory() as directory:
            log = logger()
            log.set_axes(iteration=99, transitions=999)
            subject = CTrudiMjlabRunner(
                TinyEnv(),
                config(),
                Path(directory),
                ROOT,
                logger=log,
                expected_contract=(48, 48, 8),
                expected_step_dt=1 / 60,
                twist_metrics=False,
                fix_evaluation_terrain=False,
            )
            log.log_video(Path(directory) / "stub.mp4", step=0)
            self.assert_rows(
                log.run.rows,
                subject.trainer.iteration,
                subject.trainer.global_transitions,
            )
            self.assert_rows(log.run.rows, 0, 0)

    def test_real_student_constructor_seeds_fresh_axis_state(self):
        from scaldp.actions.projection import (
            config_action_support,
        )
        from scaldp.supervision.action_matching_config import (
            load_action_matching_config,
        )
        from scaldp.runs.action_matching_runner import (
            ActionMatchingMjlabRunner,
        )

        with tempfile.TemporaryDirectory() as directory:
            cfg = load_action_matching_config(
                ROOT / "configs/trudi/action_matching_ant_flat.yaml"
            )
            cfg["network"].update(
                actor_width=16, critic_width=16, critic_atoms=5, auxiliary_feature_dim=8
            )
            cfg["training"].update(rollout_steps=4, epochs=1, minibatches=1)
            env = TinyEnv()
            setattr(env, "step_dt", 1 / 60)
            log = logger()
            log.set_axes(iteration=99, transitions=999)
            contract = {"joint_order": config_action_support(cfg).joint_names}
            with patch(
                "scaldp.runs.action_matching_runner.resolve_action_contract",
                return_value=contract,
            ):
                subject = ActionMatchingMjlabRunner(
                    env,
                    cfg,
                    Path(directory),
                    ROOT,
                    SimpleNamespace(families=tuple(cfg["student"]["families"])),
                    logger=log,
                )
            log.log_video(Path(directory) / "stub.mp4", step=0)
            self.assert_rows(
                log.run.rows,
                subject.trainer.iteration,
                subject.trainer.global_transitions,
            )
            self.assert_rows(log.run.rows, 0, 0)

    def test_actual_train_rows_refresh_clocks_and_have_no_trudi_axis_alias(self):
        for student in (False, True):
            with (
                self.subTest(student=student),
                tempfile.TemporaryDirectory() as directory,
            ):
                subject = self.subject(directory, student=student)
                with patch("builtins.print"):
                    subject.train(max_iterations=8)
                self.assert_rows(subject.logger.run.rows, 8, 927)

    def test_actual_sparse_evaluation_at_zero_and_nonzero_has_training_axes_only_on_wire(
        self,
    ):
        for student in (False, True):
            for iteration, transitions, episodes in ((0, 0, 0), (7, 911, 4)):
                with (
                    self.subTest(student=student, episodes=episodes),
                    tempfile.TemporaryDirectory() as directory,
                ):
                    subject = self.subject(
                        directory,
                        student=student,
                        iteration=iteration,
                        transitions=transitions,
                    )
                    if student:
                        report = subject.evaluate(
                            episodes, eval_env=TinyEnv() if episodes else None
                        )
                    else:
                        with patch(
                            "scaldp.envs.mjlab.build_mjlab_env", return_value=TinyEnv()
                        ):
                            report = subject.evaluate(episodes)
                    before = copy.deepcopy(report)
                    files_before = {
                        path: path.read_bytes()
                        for path in Path(directory).glob("evaluation_*.json")
                    }
                    self.assertNotIn("iteration", report)
                    subject.logger.set_axes(iteration=999, transitions=999999)
                    subject._log_evaluation_report(report)
                    self.assertEqual(report, before)
                    self.assert_rows(subject.logger.run.rows, iteration, transitions)
                    self.assertEqual(
                        files_before, {path: path.read_bytes() for path in files_before}
                    )
                    if episodes:
                        gate = next(
                            payload
                            for payload, _ in subject.logger.run.rows
                            if "eval/transitions" in payload
                        )
                        self.assertEqual(
                            gate["eval/transitions"], report["transitions"]
                        )

    def test_resume_load_seeds_clocks_before_any_training_row(self):
        for student in (False, True):
            with (
                self.subTest(student=student),
                tempfile.TemporaryDirectory() as directory,
            ):
                subject = self.subject(
                    directory, student=student, iteration=17, transitions=12345
                )
                metadata = {
                    "task_id": subject.config["task_id"],
                    "shaping_contract": {"fixture": True},
                }
                payload = subject.trainer.checkpoint_payload(metadata)
                path = Path(directory) / "resume.pt"
                torch.save(payload, path)
                subject.trainer.iteration = 0
                subject.trainer.global_transitions = 0
                if student:
                    subject.action_contract = {}
                    with patch(
                        "scaldp.runs.action_matching_runner.action_matching_metadata",
                        return_value=metadata,
                    ):
                        subject.load(path)
                else:
                    subject.load(path)
                subject.logger.log_video(Path(directory) / "stub.mp4", step=12345)
                self.assert_rows(subject.logger.run.rows, 17, 12345)

    def test_actual_clip_and_status_boundaries_refresh_standalone_clocks(self):
        for student in (False, True):
            with (
                self.subTest(student=student),
                tempfile.TemporaryDirectory() as directory,
            ):
                subject = self.subject(directory, student=student)
                subject.video_seconds = 1.0
                if student:
                    subject._record_clip(
                        None
                    )  # real missing-snapshot attempt and status
                else:

                    def record(trainer, cfg, device, path, **kwargs):
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_bytes(b"mp4")

                    with (
                        patch(
                            "scaldp.media.video.record_deployment_clip",
                            side_effect=record,
                        ),
                        patch("builtins.print"),
                    ):
                        subject.record_clip()
                self.assert_rows(subject.logger.run.rows, 7, 911)
                self.assertTrue(
                    any(
                        "media/clip_attempts" in payload
                        for payload, _ in subject.logger.run.rows
                    )
                )

    def test_evaluation_status_rows_use_explicit_live_logger_clocks(self):
        from scaldp.training_eval.publish import (
            record_failed_evaluation,
            note_evaluation_status,
        )

        with tempfile.TemporaryDirectory() as directory:
            subject = self.subject(directory)
            set_logger_axes(subject.logger, subject.trainer)
            status = record_failed_evaluation(
                subject.logger,
                None,
                run_dir=Path(directory),
                transitions=911,
                condition="play_headline",
                error="fixture failure",
                wandb_run_id="logging-test",
                step=911,
            )
            note_evaluation_status(subject.logger, status, step=911)
            self.assert_rows(subject.logger.run.rows, 7, 911)
            from tests.logging.contract import assert_keys

            for row, _ in subject.logger.run.rows:
                assert_keys(row, "l1-trudi-base", "evaluation_status")
            native = json.loads(
                (Path(directory) / "evaluation_failed_911.json").read_text()
            )
            self.assertNotIn("iteration", native)

    def test_actual_standalone_monitor_boundaries_refresh_clocks(self):
        from scaldp.envs.mjlab import E3_TWIST_SNAPSHOT_KEY

        class MonitorEnv(TinyEnv):
            def __init__(self):
                super().__init__()
                self.env = SimpleNamespace(step_dt=1 / 60)

            def step(self, action):
                *values, info = super().step(action)
                info[E3_TWIST_SNAPSHOT_KEY] = {
                    "velocity_error_xy": torch.full((4,), 0.2),
                    "velocity_error_yaw": torch.full((4,), 0.3),
                    "fell_over": torch.zeros(4, dtype=torch.bool),
                }
                return (*values, info)

        occupancy = [[0] * 20 for _ in range(10)]
        occupancy[0][0] = 4
        for student in (False, True):
            with (
                self.subTest(student=student),
                tempfile.TemporaryDirectory() as directory,
            ):
                subject = self.subject(directory, student=student)
                subject.config["monitor_current"] = {
                    "enabled": True,
                    "population": 4,
                    "grid_rows": 10,
                    "grid_columns": 20,
                }
                subject.config["terrain"] = {
                    "num_rows": 10,
                    "num_cols": 20,
                    "difficulty_range": [0.0, 1.0],
                    "restrict_to_teacher_subterrains": True,
                }
                module = "scaldp.training_eval.monitor"
                builder = (
                    "scaldp.training_eval.monitor.build_mixed_family_env"
                    if student
                    else "scaldp.envs.mjlab.build_mjlab_env"
                )
                with (
                    patch(
                        f"{module}.snapshot_monitor_current_occupancy",
                        return_value={"occupancy": occupancy, "source": "fixture-grid"},
                    ),
                    patch(builder, return_value=MonitorEnv()),
                    patch("scaldp.training_eval.monitor._pin_terrain_tiles"),
                ):
                    report = (
                        subject._monitor_current()
                        if student
                        else subject.monitor_current()
                    )
                self.assertEqual((report.get("metrics") or report)["episodes"], 4)
                self.assert_rows(subject.logger.run.rows, 7, 911)
                self.assertIn(
                    "trudi/diag/monitor_current/episodes", subject.logger.run.rows[0][0]
                )

    def test_actual_student_successful_clip_video_and_status_refresh_clocks(self):
        occupancy = [[0] * 20 for _ in range(10)]
        occupancy[0][0] = 4
        with tempfile.TemporaryDirectory() as directory:
            subject = self.subject(directory, student=True)
            subject.video_seconds = 1.0
            checkpoint = Path(directory) / "model_911.pt"
            checkpoint.write_bytes(b"snapshot fixture")
            output = Path(directory) / "videos/clip_911.mp4"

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
                self.assertEqual(subject._record_clip(checkpoint), output)
            self.assert_rows(subject.logger.run.rows, 7, 911)
            self.assertEqual(len(subject.logger.run.rows), 2)
            self.assertIn("media/clip", subject.logger.run.rows[0][0])

    def test_actual_qualitative_runner_boundary_refreshes_clocks(self):
        with tempfile.TemporaryDirectory() as directory:
            subject = self.subject(directory)
            output = Path(directory) / "qualitative.mp4"
            with patch(
                "scaldp.media.video.record_qualitative_clip",
                return_value={"path": output},
            ):
                subject.record_qualitative_clip("clean-qualitative", 0, 0, output)
            self.assert_rows(subject.logger.run.rows, 7, 911)
            self.assertIn(
                "media/qualitative_clean_level", subject.logger.run.rows[0][0]
            )
