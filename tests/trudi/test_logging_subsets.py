"""P8 producer checks for Base, action-matching student and Candidate A."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from tests.logging.contract import Context, assert_keys, assert_axes
from tests.logging.harness import TinyEnv, runner, wire, RecordingRun, ROOT
from tests.trudi.test_logging_manifests import context
from scaldp.supervision.action_matching_config import (
    load_action_matching_config,
)
from scaldp.config import load_config
from scaldp.envs.mjlab import E3_TWIST_SNAPSHOT_KEY
from scaldp.runs.telemetry import RunLogger

FAMILIES = (
    ("base", {}),
    ("student", {"student": True}),
    ("candidate", {"guided": True}),
)


def subject_runner(tmp, options):
    subject = runner(tmp, **options)
    if options.get("student"):
        # The shared update fixture holds the Base trainer directly. The live
        # action-matching trainer exposes that same object as .base for evaluation.
        subject.trainer.base = subject.trainer
    return subject


class MonitorEnv(TinyEnv):
    def __init__(self, posture=True):
        super().__init__()
        self.env = SimpleNamespace(step_dt=1 / 60)
        self.ticks = 0
        self.posture = posture

    def step(self, action):
        raw, critic, reward, _, _, info = super().step(action)
        self.ticks += 1
        snapshot = {
            "velocity_error_xy": torch.full((4,), 0.2),
            "velocity_error_yaw": torch.full((4,), 0.3),
            "fell_over": torch.zeros(4, dtype=torch.bool),
        }
        if self.posture:
            snapshot.update(
                pelvis_height=torch.full((4,), float(self.ticks)),
                feet_contact=torch.full((4,), 2.0),
            )
        info[E3_TWIST_SNAPSHOT_KEY] = snapshot
        return (
            raw,
            critic,
            reward,
            torch.zeros(4, dtype=torch.bool),
            self.ticks >= torch.arange(1, 5),
            info,
        )


class SubsetProducerTests(unittest.TestCase):
    def test_monitor_exact_manifest_and_equal_episode_posture_means_for_all_families(
        self,
    ):
        payloads = []
        occupancy = [[0] * 20 for _ in range(10)]
        occupancy[0][0] = 4
        for name, options in FAMILIES:
            with self.subTest(family=name), tempfile.TemporaryDirectory() as tmp:
                subject = subject_runner(tmp, options)
                subject.task = SimpleNamespace(
                    gridless=False, task_id="Unitree-G1-Rough"
                )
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
                subject.trainer.iteration, subject.trainer.global_transitions = 7, 911
                module = "scaldp.training_eval.monitor"
                builder = (
                    "scaldp.training_eval.monitor.build_mixed_family_env"
                    if name == "student"
                    else "scaldp.envs.mjlab.build_mjlab_env"
                )
                with (
                    patch(
                        f"{module}.snapshot_monitor_current_occupancy",
                        return_value={"occupancy": occupancy, "source": "fixture"},
                    ),
                    patch(builder, return_value=MonitorEnv()),
                    patch("scaldp.training_eval.monitor._pin_terrain_tiles"),
                ):
                    report = (
                        subject._monitor_current()
                        if name == "student"
                        else subject.monitor_current()
                    )
                payload = wire(subject)
                layer = (
                    "l2-trudi-student"
                    if name == "student"
                    else "l2-candidate-a"
                    if name == "candidate"
                    else "l1-trudi-base"
                )
                assert_keys(
                    payload,
                    layer,
                    "monitor_current",
                    context=Context(terrain_rows=tuple(range(10))),
                )
                assert_axes(subject.logger.run.rows, iteration=7, transitions=911)
                self.assertAlmostEqual(
                    payload["trudi/diag/monitor_current/pelvis_height_mean"], 1.75
                )
                self.assertEqual(
                    payload["trudi/diag/monitor_current/feet_contact_mean"], 2.0
                )
                self.assertEqual(
                    (report.get("metrics") or report)["episode_length_mean"], 2.5
                )
                payloads.append(payload)
        self.assertEqual(payloads[0], payloads[1])
        self.assertEqual(payloads[0], payloads[2])

    def test_missing_student_posture_is_unknown_and_never_a_fabricated_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            subject = subject_runner(tmp, {"student": True})
            subject.task = SimpleNamespace(gridless=False, task_id="Unitree-G1-Rough")
            report = subject.evaluate(4, eval_env=MonitorEnv(posture=False))
            self.assertIsNone(report["pelvis_height_mean"])
            self.assertIsNone(report["feet_contact_mean"])

    def test_run_algorithm_and_condition_notes_reach_actual_logger_config(self):
        for name, options in FAMILIES:
            with self.subTest(family=name), tempfile.TemporaryDirectory() as tmp:
                cfg = (
                    load_action_matching_config(
                        ROOT / "configs/trudi/action_matching_student.yaml"
                    )
                    if name == "student"
                    else load_config(ROOT / "configs/trudi/stairs.yaml")
                )
                if name != "student":
                    # Base/Candidate entrypoint binds this before opening RunLogger.
                    cfg["run_algorithm"] = "trudi-base"
                captured = {}
                run = RecordingRun()

                def initialize(**kwargs):
                    captured.update(kwargs["config"])
                    return run

                sdk = SimpleNamespace(
                    init=initialize, define_metric=lambda *a, **k: None
                )
                with (
                    patch.dict("sys.modules", {"wandb": sdk}),
                    patch.dict("os.environ", {"WANDB_MODE": "offline"}),
                ):
                    logger = RunLogger(
                        True,
                        project="test",
                        run_name=name,
                        config=cfg,
                        log_root=Path(tmp),
                        run_dir=Path(tmp),
                    )
                subject = subject_runner(tmp, options)
                subject.logger = logger
                report = subject.evaluate(0)
                subject._log_evaluation_report(report)
                notes = {
                    key: value
                    for key, value in run.notes.items()
                    if key.startswith("evaluation_conditions/")
                }
                self.assertTrue(notes)
                self.assertTrue(
                    all("condition_fingerprint" in value for value in notes.values())
                )
                self.assertEqual(
                    captured["run_algorithm"],
                    "trudi-action-matching" if name == "student" else "trudi-base",
                )
                self.assertEqual(
                    captured["logging"],
                    json.loads((Path(tmp) / "logging.json").read_text()),
                )

    def test_real_curriculum_audit_rows_join_each_actual_update_emitter(self):
        from src.tasks.velocity.mdp.curriculums import TerrainCurriculumAudit

        for name, options in FAMILIES:
            with self.subTest(family=name), tempfile.TemporaryDirectory() as tmp:
                subject = subject_runner(tmp, options)
                audit = TerrainCurriculumAudit(
                    Path(tmp) / "curriculum_audit.jsonl", "fixture", "stairs"
                )
                audit.record(
                    env_ids=torch.tensor([0]),
                    row_before=torch.tensor([1]),
                    row_after=torch.tensor([2]),
                    distance=torch.tensor([5.0]),
                    command_distance_threshold=torch.tensor([3.0]),
                    terrain_maximum=10,
                    move_up=torch.tensor([True]),
                    move_down=torch.tensor([False]),
                    episode_steps=torch.tensor([20]),
                    terminated=torch.tensor([False]),
                    truncated=torch.tensor([True]),
                    termination_cause=["time_out"],
                )
                subject.curriculum_audit = audit
                with patch("builtins.print"):
                    subject.train(max_iterations=1)
                emitted = wire(subject)
                layer = (
                    "l2-trudi-student"
                    if name == "student"
                    else "l2-candidate-a"
                    if name == "candidate"
                    else "l1-trudi-base"
                )
                assert_keys(
                    emitted,
                    layer,
                    context=replace(
                        context(subject),
                        terrain_rows=tuple(range(10)),
                        termination_causes=("time_out",),
                    ),
                    diagnostics=("curriculum_audit",),
                )
                self.assertEqual(emitted["trudi/diag/curriculum_audit/resets"], 1.0)
                self.assertEqual(
                    emitted["trudi/diag/curriculum_audit/row_after/2"], 1.0
                )
                audit.close()
                self.assertTrue((Path(tmp) / "curriculum_audit_summary.json").exists())
                self.assertEqual(
                    json.loads((Path(tmp) / "curriculum_audit.jsonl").read_text())[
                        "row_after"
                    ],
                    2,
                )

    def test_failed_clip_status_is_identical_across_all_three_producer_boundaries(self):
        payloads = []
        for name, options in FAMILIES:
            with self.subTest(family=name), tempfile.TemporaryDirectory() as tmp:
                subject = subject_runner(tmp, options)
                subject.trainer.iteration, subject.trainer.global_transitions = 7, 911
                subject.video_seconds = 1.0
                if name == "student":
                    subject._record_media_status(
                        written=False, reason="fixture_failure"
                    )
                else:
                    with (
                        patch(
                            "scaldp.media.video.record_deployment_clip",
                            side_effect=RuntimeError("fixture_failure"),
                        ),
                        patch("builtins.print"),
                    ):
                        subject.record_clip()
                emitted = wire(subject)
                layer = (
                    "l2-trudi-student"
                    if name == "student"
                    else "l2-candidate-a"
                    if name == "candidate"
                    else "l1-trudi-base"
                )
                assert_keys(emitted, layer, "clip_status")
                assert_axes(subject.logger.run.rows, iteration=7, transitions=911)
                self.assertEqual(emitted["media/clip_attempts"], 1)
                self.assertEqual(emitted["media/clip_failed"], 1)
                payloads.append(emitted)
        self.assertEqual(payloads[0], payloads[1])
        self.assertEqual(payloads[0], payloads[2])
