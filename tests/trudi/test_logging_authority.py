"""Logging-authority wiring, and the clip path's task-contract handling.

Everything here runs on the host without a GPU or a wandb server: the authority's
namespace router and gate validation are pure functions, the engine's truncation-mask
diagnostic is a CPU trainer update, and the clip path is exercised through a mocked
environment builder and a fake MP4 writer.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import numpy as np
    import torch
except ImportError as error:  # The simulator container supplies torch.
    raise unittest.SkipTest("PyTorch tests run in the simulation container") from error

from scaldp.runs.telemetry import (
    RunLogger,
    evaluation_gate_view,
    split_metric_namespaces,
)

ROOT = Path(__file__).resolve().parents[2]


class NamespaceRoutingTests(unittest.TestCase):
    def test_environment_and_curriculum_fan_out_go_to_diag(self) -> None:
        metrics = {
            "actor_loss": 1.0,
            "env/Episode_Reward/progress": 0.5,
            "env/Metrics/mean_action_acc": 0.1,
            "env/Termination/time_out": 3.0,
            "curriculum_audit/resets": 12.0,
        }
        train, diag = split_metric_namespaces(metrics)
        self.assertEqual(sorted(train), ["actor_loss"])
        self.assertEqual(
            sorted(diag),
            [
                "curriculum_audit/resets",
                "env/Episode_Reward/progress",
                "env/Metrics/mean_action_acc",
                "env/Termination/time_out",
            ],
        )

    def test_truncation_mask_diagnostics_go_to_diag(self) -> None:
        train, diag = split_metric_namespaces(
            {
                "critic_truncation_mask_fraction": 0.25,
                "critic_truncation_mask_enabled": 1.0,
            }
        )
        self.assertEqual(train, {})
        self.assertEqual(
            sorted(diag),
            ["critic_truncation_mask_enabled", "critic_truncation_mask_fraction"],
        )


class GateViewTests(unittest.TestCase):
    def _report(self) -> dict:
        return {
            "episodes": 100,
            "transitions": 5_000_000,
            "return_mean": 60.0,
            "return_std": 4.0,
            "episode_length_mean": 980.0,
            "episode_length_max": 1000.0,
            "terminated_fraction": 0.01,
            "velocity_tracking_error_mean": 0.4,
            "velocity_tracking_error_yaw_mean": 0.2,
            "fall_rate": 0.05,
        }

    def test_complete_report_passes_and_returns_the_gate_set(self) -> None:
        view = evaluation_gate_view(self._report(), twist_metrics_available=True)
        self.assertEqual(view["return_mean"], 60.0)
        self.assertEqual(view["episodes"], 100)

    def test_task_conditional_fields_may_be_none_only_without_the_twist_contract(
        self,
    ) -> None:
        report = self._report()
        for field in (
            "velocity_tracking_error_mean",
            "velocity_tracking_error_yaw_mean",
            "fall_rate",
        ):
            report[field] = None
        view = evaluation_gate_view(report, twist_metrics_available=False)
        self.assertIsNone(view["fall_rate"])
        with self.assertRaisesRegex(RuntimeError, "None"):
            evaluation_gate_view(report, twist_metrics_available=True)

    def test_missing_gate_field_raises_instead_of_charting_a_hole(self) -> None:
        report = self._report()
        del report["return_mean"]
        with self.assertRaisesRegex(RuntimeError, "return_mean"):
            evaluation_gate_view(report, twist_metrics_available=True)

    def test_inconsistent_task_conditional_none_raises(self) -> None:
        report = self._report()
        report["fall_rate"] = None  # present twist contract, yet a None field
        with self.assertRaisesRegex(RuntimeError, "fall_rate"):
            evaluation_gate_view(report, twist_metrics_available=True)

    def test_non_scalar_gate_field_raises(self) -> None:
        report = self._report()
        report["return_mean"] = "60"
        with self.assertRaisesRegex(RuntimeError, "not a scalar"):
            evaluation_gate_view(report, twist_metrics_available=True)


class _FakeRun:
    def __init__(self):
        self.payloads = []

    def log(self, payload, step=None):
        self.payloads.append((dict(payload), step))


class LoggerBehaviourTests(unittest.TestCase):
    def _logger(self) -> RunLogger:
        logger = object.__new__(RunLogger)
        logger.enabled = True
        logger.run = _FakeRun()
        logger._wandb = SimpleNamespace(Video=lambda path, format: f"video({path})")
        return logger

    def test_empty_prefix_passes_namespaced_keys_through(self) -> None:
        logger = self._logger()
        logger.log({"play/return_mean": 1.0, "note": "text"}, prefix="", step=5)
        payload, step = logger.run.payloads[0]
        self.assertEqual(
            payload, {"play/return_mean": 1.0, "iteration": 0, "transitions": 5}
        )
        self.assertIsNone(step)

    def test_prefixed_log_and_clip_media_alias(self) -> None:
        logger = self._logger()
        logger.log({"return_mean": 1.0}, prefix="eval", step=7)
        payload, _ = logger.run.payloads[0]
        self.assertEqual(
            payload, {"eval/return_mean": 1.0, "iteration": 0, "transitions": 7}
        )
        with tempfile.TemporaryDirectory() as directory:
            clip = Path(directory) / "c.mp4"
            clip.write_bytes(b"x")
            logger.log_video(clip, step=7)
        payload, _ = logger.run.payloads[1]
        # Retired dual emit (docs/stale/clip-key-retirement.md): media/clip only.
        self.assertEqual(set(payload), {"media/clip", "iteration", "transitions"})

    def test_enabled_logger_refuses_the_image_pinned_disabled_mode(self) -> None:
        with patch.dict(os.environ, {"WANDB_MODE": "disabled"}):
            with self.assertRaisesRegex(RuntimeError, "WANDB_MODE"):
                RunLogger(
                    True,
                    project="p",
                    run_name="n",
                    config={"task_id": "t"},
                    log_root=Path(tempfile.gettempdir()),
                )

    def test_disabled_logger_stays_inert(self) -> None:
        logger = RunLogger(
            False,
            project="p",
            run_name="n",
            config={"task_id": "t"},
            log_root=Path(tempfile.gettempdir()),
        )
        self.assertIsNone(logger.run_id)
        logger.log({"a": 1.0}, prefix="train", step=1)  # must not raise


def _tiny_config() -> dict:
    from scaldp.config import load_config

    config = load_config(ROOT / "configs/trudi/stairs.yaml")
    config["network"].update(
        actor_width=8, critic_width=8, critic_atoms=5, auxiliary_feature_dim=4
    )
    config["training"].update(rollout_steps=4, epochs=1, minibatches=1)
    return config


def _fill_storage(trainer, truncated) -> None:
    for step in range(4):
        trainer.add_transition(
            torch.zeros(1, 285),
            torch.zeros(1, 300),
            torch.zeros(1, 285),
            torch.zeros(1, 300),
            torch.zeros(1, 29),
            torch.tensor([float(step + 1)]),
            terminated=torch.tensor([False]),
            truncated=torch.tensor([truncated[step]]),
            value=torch.zeros(1),
            bootstrap_value=torch.zeros(1),
            episode_length=torch.zeros(1, dtype=torch.long),
        )


class TruncationMaskDiagnosticTests(unittest.TestCase):
    def _update(self, enabled: bool) -> dict:
        from scaldp.trainers.base.reverse import (
            ReverseBaseTrainer as CTrudiTrainer,
        )

        config = _tiny_config()
        config["training"]["critic_truncation_mask"] = enabled
        torch.manual_seed(0)
        trainer = CTrudiTrainer(copy.deepcopy(config), 1, "cpu")
        # Rows 0 and 1 truncated: mask = [F, F, T, T], then the forced final row
        # drops row 3 -> [F, F, T, F], so 3 of 4 rows are excluded.
        _fill_storage(trainer, truncated=[True, True, False, False])
        return trainer.update()

    def test_fraction_counts_excluded_rows_including_the_forced_final_row(self) -> None:
        metrics = self._update(enabled=True)
        self.assertEqual(metrics["critic_truncation_mask_enabled"], 1.0)
        self.assertAlmostEqual(metrics["critic_truncation_mask_fraction"], 0.75)

    def test_disabled_policy_emits_the_flag_but_never_the_fraction(self) -> None:
        metrics = self._update(enabled=False)
        self.assertEqual(metrics["critic_truncation_mask_enabled"], 0.0)
        self.assertNotIn("critic_truncation_mask_fraction", metrics)


class _FakeImageio:
    class _Writer:
        def __init__(self, frames):
            self.frames = frames

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def append_data(self, array):
            self.frames.append(array)

    def __init__(self):
        self.frames = []

    def get_writer(self, output, fps=None, macro_block_size=None):
        del output, fps, macro_block_size
        return _FakeImageio._Writer(self.frames)


class DeploymentClipWiringTests(unittest.TestCase):
    """The clip path must honour a declared contract and a generatorless task."""

    def _record(self, config, **kwargs) -> tuple[dict, dict]:
        from scaldp.media.video import record_deployment_clip

        recorded = {}

        def fake_build_mjlab_env(task_id, num_envs, device, seed, **build_kwargs):
            recorded["task_id"] = task_id
            recorded["seed"] = seed
            recorded.update(build_kwargs)
            frame = np.zeros((4, 4, 3), dtype=np.uint8)
            env = SimpleNamespace(
                step_dt=0.5,
                reset=lambda: (torch.zeros(1, 285), None),
                step=lambda action: (torch.zeros(1, 285), None, None, None, None, None),
                render=lambda: frame,
                close=lambda: None,
            )
            return SimpleNamespace(
                env=env, device=device, reset=env.reset, step=env.step, close=env.close
            )

        trainer = SimpleNamespace(
            actor=SimpleNamespace(
                sample=lambda obs, sampler, generator=None: torch.zeros(1, 29)
            ),
            actor_normalizer=lambda obs: obs,
        )
        with patch("scaldp.envs.mjlab.build_mjlab_env", fake_build_mjlab_env):
            with tempfile.TemporaryDirectory() as directory:
                record_deployment_clip(
                    trainer,
                    config,
                    "cpu",
                    Path(directory) / "clip.mp4",
                    seconds=1.0,
                    **kwargs,
                )
        return recorded, {}

    def _config(self) -> dict:
        return {
            "task_id": "Unitree-G1-Stairs",
            "diffusion": {"deployment_sampler": "ode", "deployment_seed": 7},
        }

    def test_g1_default_call_keeps_the_historical_env_shape(self) -> None:
        recorded, _ = self._record(self._config())
        self.assertNotIn("expected_contract", recorded)
        self.assertNotIn("expected_step_dt", recorded)
        self.assertIs(recorded["curriculum"], False)
        self.assertEqual(recorded["difficulty"], 0.8)
        self.assertEqual(recorded["seed"], 7)

    def test_declared_ant_contract_is_honoured_and_flat_terrain_left_alone(
        self,
    ) -> None:
        config = {
            "task_id": "Ant-Flat",
            "diffusion": {
                "deployment_sampler": "ode"
            },  # no deployment_seed: repro shape
        }
        recorded, _ = self._record(
            config,
            expected_contract=(48, 48, 8),
            expected_step_dt=1.0 / 60.0,
            fix_terrain=False,
        )
        self.assertEqual(recorded["expected_contract"], (48, 48, 8))
        self.assertAlmostEqual(recorded["expected_step_dt"], 1.0 / 60.0)
        self.assertIsNone(recorded["curriculum"])
        self.assertIsNone(recorded["difficulty"])
        self.assertEqual(recorded["seed"], 0)

    def test_explicit_curriculum_false_still_pins_the_difficulty(self) -> None:
        recorded, _ = self._record(self._config(), curriculum=False)
        self.assertIs(recorded["curriculum"], False)
        self.assertEqual(recorded["difficulty"], 0.8)


class _RecordingRun:
    """A stand-in for wandb.run that records exactly what reaches the wire."""

    def __init__(self):
        self.payloads = []
        self.notes = []
        self.config = SimpleNamespace(
            update=lambda payload, allow_val_change=False: self.notes.append(
                dict(payload)
            )
        )

    def log(self, payload, step=None):
        self.payloads.append((dict(payload), step))


class EvaluationEmissionTests(unittest.TestCase):
    """The runner's evaluation emission under the authority namespaces."""

    def _runner(self, *, with_note: bool = False):
        from scaldp.runs.runner import CTrudiMjlabRunner

        runner = object.__new__(CTrudiMjlabRunner)
        runner.trainer = SimpleNamespace(global_transitions=42)
        payloads = []
        notes = []

        def fake_log(metrics, *, prefix="", step=0):
            payloads.append((prefix, dict(metrics), step))

        fields = {"log": fake_log}
        if with_note:
            fields["note"] = lambda name, payload: notes.append((name, dict(payload)))
        runner.logger = SimpleNamespace(enabled=True, **fields)
        return runner, payloads, notes

    def _wire_runner(self):
        """A runner whose logger is the real RunLogger over a recording run, so the
        scalar filter that keeps config metadata out of metric keys is exercised."""
        from scaldp.runs.runner import CTrudiMjlabRunner
        from scaldp.runs.telemetry import RunLogger

        runner = object.__new__(CTrudiMjlabRunner)
        runner.trainer = SimpleNamespace(global_transitions=42)
        run = _RecordingRun()
        logger = RunLogger.__new__(RunLogger)
        logger.enabled = True
        logger.run = run
        runner.logger = logger
        return runner, run

    def _canonical_report(self) -> dict:
        return {
            "episodes": 8,
            "transitions": 1024,
            "return_mean": 1.0,
            "return_std": 0.2,
            "episode_length_mean": 500.0,
            "episode_length_max": 1000.0,
            "terminated_fraction": 0.0,
            "velocity_tracking_error_mean": None,
            "velocity_tracking_error_yaw_mean": None,
            "fall_rate": None,
        }

    def test_early_zero_episode_report_logs_completeness(self) -> None:
        runner, payloads, _notes = self._runner()
        runner._log_evaluation_report({"episodes": 0, "sampler": "ode"})
        self.assertEqual([prefix for prefix, _payload, _step in payloads], ["eval"])
        self.assertEqual(payloads[0][1], {"episodes": 0, "transitions": 42})

    def test_canonical_report_logs_registry_names(self) -> None:
        from scaldp.runs.telemetry import (
            COMPLETENESS_FIELDS,
            GATE_METRIC_FIELDS,
            OPTIONAL_GATE_FIELDS,
        )

        runner, payloads, _notes = self._runner()
        report = self._canonical_report()
        runner._log_evaluation_report(report)
        prefixes = [prefix for prefix, _payload, _step in payloads]
        self.assertEqual(prefixes, ["eval"])
        ratified = payloads[0][1]
        # AZ WP6: the gate view also returns episode_length_max when the report
        # measures it, which this fixture's report does.
        self.assertEqual(
            sorted(ratified),
            sorted((*GATE_METRIC_FIELDS, *COMPLETENESS_FIELDS, *OPTIONAL_GATE_FIELDS)),
        )
        self.assertIsNone(ratified["fall_rate"])
        self.assertEqual(ratified["return_mean"], 1.0)

    def test_both_configs_report_passes_through_unprefixed(self) -> None:
        runner, payloads, _notes = self._runner()
        runner._log_evaluation_report(
            {"play/return_mean": 1.0, "training/return_mean": 2.0}
        )
        self.assertEqual(payloads[0][0], "")
        self.assertEqual(payloads[0][1]["play/return_mean"], 1.0)

    def test_bridged_report_emits_only_registry_gate_keys(self) -> None:
        """Publish both registry conditions and keep their metadata out of history."""
        from scaldp.runs.telemetry import GATE_METRIC_FIELDS, COMPLETENESS_FIELDS

        runner, run = self._wire_runner()
        metadata = {
            "sampler": "ode",
            "grid_shape": [5, 5],
            "difficulty_range": [0.0, 1.0],
            "terrain_curriculum": False,
            "evaluation_config": "play_headline",
        }
        report = {
            "episodes": 8,
            "evaluation_config": "bridged",
            "evaluation_configs": ["play_headline", "training_bridge"],
        }
        for condition in ("play_headline", "training_bridge"):
            for field in (*GATE_METRIC_FIELDS, *COMPLETENESS_FIELDS):
                report[f"{condition}/{field}"] = 1.0
            report[f"{condition}/return_mean"] = 50.0
            report[f"{condition}/fall_rate"] = 0.05
            report[f"{condition}/transitions"] = 1024
            report[f"{condition}/episodes"] = 8
            report[f"{condition}/condition_metadata"] = dict(metadata)
        runner._log_evaluation_report(report)

        self.assertFalse(
            any(
                key.startswith(("play_headline/", "training_bridge/"))
                for payload, _ in run.payloads
                for key in payload
            )
        )
        self.assertIsNone(run.payloads[0][1])
        for namespace in ("eval/play", "eval/bridge"):
            emitted = next(
                payload
                for payload, _step in run.payloads
                if any(key.startswith(f"{namespace}/") for key in payload)
            )
            wire = {
                key[len(namespace) + 1 :]: value
                for key, value in emitted.items()
                if key.startswith(f"{namespace}/")
            }
            self.assertEqual(wire["return_mean"], 50.0)
            self.assertEqual(wire["fall_rate"], 0.05)
            # The gate view validated the full set before anything was charted.
            for field in (*GATE_METRIC_FIELDS, *COMPLETENESS_FIELDS):
                self.assertIn(field, wire)
            # Config metadata never enters metric keys: the scalar filter dropped it.
            self.assertNotIn("condition_metadata", wire)
            self.assertNotIn("sampler", wire)
            self.assertNotIn("terrain_curriculum", wire)
        noted: dict[str, dict] = {}
        for entry in run.notes:
            noted.update(entry)
        self.assertEqual(
            sorted(noted),
            ["evaluation_conditions/bridge", "evaluation_conditions/play"],
        )
        play_note = noted["evaluation_conditions/play"]
        self.assertEqual(play_note["sampler"], "ode")
        self.assertEqual(play_note["grid_shape"], [5, 5])
        self.assertFalse(play_note["terrain_curriculum"])

    def test_single_registry_entry_emits_once_at_the_training_step(self) -> None:
        runner, payloads, _notes = self._runner()
        report = {"play_headline/return_mean": 50.0, "play_headline/episodes": 8}
        for field in (
            "return_std",
            "episode_length_mean",
            "terminated_fraction",
            "velocity_tracking_error_mean",
            "velocity_tracking_error_yaw_mean",
            "fall_rate",
            "transitions",
        ):
            report[f"play_headline/{field}"] = 1.0
        report["play_headline/fall_rate"] = 0.0
        runner._log_evaluation_report(report)
        self.assertEqual(len(payloads), 1)
        self.assertEqual(payloads[0][0], "eval")
        self.assertEqual(payloads[0][1]["return_mean"], 50.0)
        self.assertEqual(payloads[0][2], 42)

    def test_unscored_registry_report_notes_metadata_and_completeness(self) -> None:
        """The zero-episode smoke path emits completeness without a scored gate."""
        runner, payloads, notes = self._runner(with_note=True)
        report = {
            "play_headline/episodes": 0,
            "play_headline/sampler": "ode",
            "play_headline/condition_metadata": {
                "sampler": "ode",
                "grid_shape": [5, 5],
            },
        }
        runner._log_evaluation_report(report)
        self.assertEqual(payloads, [("eval", {"episodes": 0, "transitions": 42}, 42)])
        self.assertEqual(
            [name for name, _payload in notes], ["evaluation_conditions/play"]
        )

    def test_bridged_promotion_without_a_note_capable_logger_is_inert(self) -> None:
        runner, payloads, _notes = self._runner(with_note=False)
        report = {
            "play_headline/episodes": 0,
            "play_headline/condition_metadata": {"sampler": "ode"},
        }
        runner._log_evaluation_report(report)  # must not raise
        self.assertEqual(len(payloads), 1)

    def test_bridged_promotion_covers_the_dropped_config_keys(self) -> None:
        """The ~11 keys the scalar filter drops must land in the config payload."""
        runner, _payloads, notes = self._runner(with_note=True)
        report = {
            "play_headline/episodes": 0,
            "play_headline/condition_metadata": {"sampler": "ode"},
        }
        report["play_headline/episode_sampling"] = {"rule": "one_episode_per_env"}
        runner._log_evaluation_report(report)
        payload = notes[0][1]
        for key in ("sampler", "episode_sampling"):
            self.assertIn(key, payload)


class RunnerClipPassthroughTests(unittest.TestCase):
    """The runner carries its declared contract and terrain policy into the clip."""

    def _runner(self, **contract_attrs):
        from scaldp.runs.runner import CTrudiMjlabRunner

        runner = object.__new__(CTrudiMjlabRunner)
        runner.trainer = SimpleNamespace(global_transitions=0)
        runner.config = {"task_id": "Ant-Flat"}
        runner.env = SimpleNamespace(device="cpu")
        runner.video_seconds = 2.0
        runner.log_dir = Path(tempfile.gettempdir()) / "clip-passthrough-test"
        runner.logger = SimpleNamespace(enabled=True, log_video=lambda *a, **k: None)
        for name, value in contract_attrs.items():
            setattr(runner, name, value)
        return runner

    def test_declared_attributes_reach_the_clip_recorder(self) -> None:
        runner = self._runner(
            _expected_contract=(48, 48, 8),
            _expected_step_dt=1.0 / 60.0,
            _fix_evaluation_terrain=False,
        )
        received = {}

        def fake_record(trainer, config, device, output, **kwargs):
            received.update(kwargs)

        with patch("scaldp.media.video.record_deployment_clip", fake_record):
            runner.record_clip()
        self.assertEqual(received["expected_contract"], (48, 48, 8))
        self.assertAlmostEqual(received["expected_step_dt"], 1.0 / 60.0)
        self.assertIs(received["fix_terrain"], False)

    def test_g1_runner_without_the_attributes_falls_back_to_g1(self) -> None:
        runner = self._runner()
        received = {}

        def fake_record(trainer, config, device, output, **kwargs):
            received.update(kwargs)

        with patch("scaldp.media.video.record_deployment_clip", fake_record):
            runner.record_clip()
        self.assertIsNone(received["expected_contract"])
        self.assertIsNone(received["expected_step_dt"])
        self.assertIs(received["fix_terrain"], True)


# The action-matching lane. `trudi/runs/action_matching_runner.py` predates the authority
# (7aaacd6) and was never wired when 78ba38e wired the base runner; nothing here named it,
# so nothing failed. These tests hold it to the same contract.


def _action_matching_runner(**fields):
    from scaldp.runs.action_matching_runner import (
        ActionMatchingMjlabRunner,
    )

    runner = object.__new__(ActionMatchingMjlabRunner)
    runner.trainer = SimpleNamespace(global_transitions=42, iteration=0)
    for name, value in fields.items():
        setattr(runner, name, value)
    return runner


def _prefix_logger(payloads: list) -> SimpleNamespace:
    def fake_log(metrics, *, prefix="", step=0):
        payloads.append((prefix, dict(metrics), step))

    return SimpleNamespace(enabled=True, log=fake_log)


def _recording_run_logger() -> tuple[RunLogger, "_RecordingRun"]:
    run = _RecordingRun()
    logger = RunLogger.__new__(RunLogger)
    logger.enabled = True
    logger.run = run
    return logger, run


class ActionMatchingUpdateNamespaceTests(unittest.TestCase):
    def test_update_payload_splits_into_train_and_diag_at_one_step(self) -> None:
        payloads: list = []
        with tempfile.TemporaryDirectory() as directory:
            log_dir = Path(directory)
            runner = _action_matching_runner(
                config={
                    "training": {
                        "total_transitions": 10**9,
                        "checkpoint_interval_transitions": 10**9,
                        "evaluation_interval_transitions": 10**9,
                        "critic_boundary_restart_threshold": 0.5,
                    },
                    "monitor_current": {"enabled": False},
                },
                stairs_slice={
                    "enabled": False,
                    "interval_transitions": 0,
                    "replaces_mixed": False,
                },
                logger=_prefix_logger(payloads),
                _stop_requested=False,
                log_dir=log_dir,
            )
            runner.trainer.global_transitions = 0

            def collect_and_update():
                runner.trainer.iteration += 1
                runner.trainer.global_transitions += 4096
                return {
                    "actor_loss": 0.1,
                    "critic_boundary_fraction": 0.0,
                    "distance_mean": 0.3,
                    "oracle/share_stairs": 1.0,
                    "family/stairs/distance_mean": 0.3,
                    "env/Episode_Reward/track_lin_vel": 0.5,
                    "env/Metrics/mean_action_acc": 1.2,
                    "curriculum_audit/move_up": 3.0,
                    "critic_truncation_mask_enabled": 0.0,
                }

            def save(name=None):
                checkpoint = log_dir / (
                    name or f"model_{runner.trainer.global_transitions}.pt"
                )
                with checkpoint.open("xb") as stream:
                    torch.save(
                        {"transitions": runner.trainer.global_transitions}, stream
                    )
                return checkpoint

            runner.collect_and_update = collect_and_update
            runner.save = save
            with patch("builtins.print"):
                result = runner.train(max_iterations=1)
            self.assertEqual(result, log_dir / "model_4096.pt")
            self.assertTrue(result.is_file())

        self.assertEqual([prefix for prefix, _payload, _step in payloads], [""])
        ((_, public, step),) = payloads
        self.assertEqual(step, 4096)
        self.assertEqual(
            sorted(key for key in public if key.startswith("trudi/diag/")),
            [
                "trudi/diag/critic_truncation_mask_enabled",
                "trudi/diag/curriculum_audit/move_up",
            ],
        )
        for key in (
            "trudi/actor_loss",
            "trudi/teacher/distance_mean",
            "trudi/teacher/oracle/share_stairs",
            "trudi/teacher/family/stairs/distance_mean",
            "iteration",
            "transitions",
            "Episode_Reward/track_lin_vel",
            "Metrics/mean_action_acc",
        ):
            self.assertIn(key, public)
        self.assertFalse(
            any(
                key.startswith(("train/", "diag/", "env/", "curriculum_audit/"))
                for key in public
            )
        )


class ActionMatchingEvaluationEmissionTests(unittest.TestCase):
    REAL_REPORT = (
        ROOT / "logs/kit/action_matching_overnight_6708830/evaluation_250085376.json"
    )

    def _scored_report(self) -> dict:
        # The shape `ActionMatchingMjlabRunner.evaluate` returns for a scored population.
        return {
            "episodes": 100,
            "evaluation_objective": "task_only",
            "teacher_queries": 0,
            "sampler": "ode",
            "episode_sampling": {
                "rule": "one_episode_per_env",
                "num_envs": 100,
                "length_bias": "none",
            },
            "terrain_curriculum": False,
            "return_mean": 45.0,
            "return_std": 11.0,
            "episode_length_mean": 975.0,
            "episode_length_max": 1000.0,
            "terminated_fraction": 0.05,
            "fall_rate": 0.05,
            "velocity_tracking_error_mean": 0.35,
            "velocity_tracking_error_yaw_mean": 0.43,
            "transitions": 42,
            "wandb_run_id": "abc123",
            "episodes_detail": {"env_id": [0], "return": [45.0]},
        }

    def test_scored_evaluation_reaches_eval_with_the_full_gate_set(self) -> None:
        from scaldp.runs.telemetry import (
            COMPLETENESS_FIELDS,
            GATE_METRIC_FIELDS,
            OPTIONAL_GATE_FIELDS,
        )

        payloads: list = []
        runner = _action_matching_runner(logger=_prefix_logger(payloads))
        runner._log_evaluation_report(self._scored_report())
        self.assertEqual([prefix for prefix, _payload, _step in payloads], ["eval"])
        self.assertEqual({step for _prefix, _payload, step in payloads}, {42})
        ratified = payloads[0][1]
        # AZ WP6: the gate view returns episode_length_max when the report
        # measures it, which the scored student report does.
        self.assertEqual(
            sorted(ratified),
            sorted(
                (
                    *GATE_METRIC_FIELDS,
                    *COMPLETENESS_FIELDS,
                    *OPTIONAL_GATE_FIELDS,
                    "teacher_queries",
                )
            ),
        )
        self.assertEqual(ratified["fall_rate"], 0.05)

    def test_scored_evaluation_reaches_the_wire_once(self) -> None:
        logger, run = _recording_run_logger()
        runner = _action_matching_runner(logger=logger)
        runner._log_evaluation_report(self._scored_report())
        wire: dict = {}
        for payload, step in run.payloads:
            self.assertIsNone(step)
            wire.update(payload)
        self.assertNotIn("evaluation/return_mean", wire)
        self.assertEqual(wire["eval/return_mean"], 45.0)
        self.assertEqual(wire["eval/velocity_tracking_error_yaw_mean"], 0.43)
        # AZ WP6 fixed G7: the student's single-condition run charts
        # eval/episode_length_max through the gate view.
        self.assertEqual(wire["eval/episode_length_max"], 1000.0)
        self.assertNotIn("eval/sampler", wire)

    def test_zero_episode_report_emits_only_completeness(self) -> None:
        payloads: list = []
        runner = _action_matching_runner(logger=_prefix_logger(payloads))
        report = runner.evaluate(0)
        # The student spells "unscored" as a None value, not a missing key.
        self.assertIn("return_mean", report)
        self.assertIsNone(report["return_mean"])
        runner._log_evaluation_report(report)
        self.assertEqual([prefix for prefix, _payload, _step in payloads], ["eval"])

    @unittest.skipUnless(
        REAL_REPORT.is_file(), "the evacuated 6708830 report is not on this checkout"
    )
    def test_an_evacuated_student_report_passes_the_gate_view(self) -> None:
        payloads: list = []
        runner = _action_matching_runner(logger=_prefix_logger(payloads))
        runner._log_evaluation_report(
            json.loads(self.REAL_REPORT.read_text(encoding="utf-8"))
        )
        self.assertEqual([prefix for prefix, _payload, _step in payloads], ["eval"])


class ActionMatchingMonitorEmissionTests(unittest.TestCase):
    def test_monitor_payload_carries_both_namespaces_and_flattened_row_fractions(
        self,
    ) -> None:
        logger, run = _recording_run_logger()
        occupancy = [[0] * 20 for _ in range(10)]
        for row, column in ((1, 2), (3, 4), (5, 6), (7, 8)):
            occupancy[row][column] = 1
        allocation = {"pairs": [(1, 2), (3, 4), (5, 6), (7, 8)], "occupancy": occupancy}
        monitor_env = SimpleNamespace(env=object(), close=lambda: None)
        with tempfile.TemporaryDirectory() as directory:
            runner = _action_matching_runner(
                env=SimpleNamespace(device="cpu"),
                config={
                    "monitor_current": {
                        "enabled": True,
                        "population": 4,
                        "grid_rows": 10,
                        "grid_columns": 20,
                        "seed": 3,
                    },
                    "terrain": {
                        "num_rows": 10,
                        "num_cols": 20,
                        "difficulty_range": [0.0, 1.0],
                        "restrict_to_teacher_subterrains": True,
                    },
                    "evaluation": {"terrain_seed": 17},
                },
                families=("stairs",),
                log_dir=Path(directory),
                logger=logger,
            )
            runner.evaluate = lambda episodes, *, eval_env, report_filename: {
                "episodes": episodes,
                "return_mean": 1.0,
                "fall_rate": 0.0,
            }
            with (
                patch(
                    "scaldp.training_eval.monitor.snapshot_monitor_current_occupancy",
                    return_value={"occupancy": occupancy},
                ),
                patch(
                    "scaldp.training_eval.monitor.allocate_monitor_current_pairs",
                    return_value=allocation,
                ),
                patch(
                    "scaldp.training_eval.monitor.build_mixed_family_env",
                    return_value=monitor_env,
                ),
                patch("scaldp.training_eval.monitor._pin_terrain_tiles"),
            ):
                runner._monitor_current()

        self.assertEqual(len(run.payloads), 1)
        payload, step = run.payloads[0]
        self.assertIsNone(step)
        for key in (
            "transitions",
            "episodes",
            "return_mean",
            "source_row_fraction_0",
            "source_row_fraction_1",
            "sampled_row_fraction_0",
            "sampled_row_fraction_1",
        ):
            self.assertIn(f"trudi/diag/monitor_current/{key}", payload)
        self.assertEqual(payload["trudi/diag/monitor_current/transitions"], 42)
        self.assertEqual(
            payload["trudi/diag/monitor_current/sampled_row_fraction_1"], 0.25
        )
        self.assertEqual(
            payload["trudi/diag/monitor_current/sampled_row_fraction_0"], 0.0
        )
        self.assertFalse(
            any(
                key.endswith(("row_fractions", "occupancy", "sampled_pairs"))
                for key in payload
            )
        )


CLEAN_REMOVED = [
    "push_robot",
    "foot_friction",
    "encoder_bias",
    "base_com",
    "reset_base_xy_yaw",
]


def _task_events() -> dict:
    """The velocity task's disturbance terms, as far as the clean edit reads them."""
    return {
        "reset_base": SimpleNamespace(
            mode="reset",
            interval_range_s=None,
            params={
                "pose_range": {
                    "x": (-0.5, 0.5),
                    "y": (-0.5, 0.5),
                    "z": (0.0, 0.0),
                    "yaw": (-3.14, 3.14),
                },
                "velocity_range": {},
            },
        ),
        "reset_robot_joints": SimpleNamespace(
            mode="reset", interval_range_s=None, params={}
        ),
        "push_robot": SimpleNamespace(
            mode="interval", interval_range_s=(5.0, 6.0), params={}
        ),
        "foot_friction": SimpleNamespace(
            mode="startup", interval_range_s=None, params={}
        ),
        "encoder_bias": SimpleNamespace(
            mode="startup", interval_range_s=None, params={}
        ),
        "base_com": SimpleNamespace(mode="startup", interval_range_s=None, params={}),
    }


class ActionMatchingClipDisturbanceTests(unittest.TestCase):
    def test_clean_set_mirrors_the_clean_qualitative_profile(self) -> None:
        from scaldp.config import qualitative_profile_spec
        from scaldp.media.video import (
            ACTION_MATCHING_CLIP_REMOVED_DISTURBANCES,
            ACTION_MATCHING_CLIP_RETAINED_DISTURBANCES,
        )

        spec = qualitative_profile_spec(
            "clean-qualitative", "Unitree-G1-Stairs", (0.5, 0.0, 0.0)
        )
        self.assertEqual(
            list(ACTION_MATCHING_CLIP_REMOVED_DISTURBANCES),
            spec["removed_disturbances"],
        )
        self.assertEqual(
            list(ACTION_MATCHING_CLIP_RETAINED_DISTURBANCES),
            spec["retained_disturbances"],
        )
        self.assertEqual(list(ACTION_MATCHING_CLIP_REMOVED_DISTURBANCES), CLEAN_REMOVED)

    def test_clean_edit_removes_four_terms_and_pins_the_base_pose(self) -> None:
        from scaldp.media.video import apply_clean_clip_disturbances

        config = SimpleNamespace(events=_task_events())
        apply_clean_clip_disturbances(config)
        # H-E153: the joint reset stays; without it the Go2 starts at qpos0.
        self.assertEqual(sorted(config.events), ["reset_base", "reset_robot_joints"])
        pose = config.events["reset_base"].params["pose_range"]
        for axis in ("x", "y", "yaw"):
            self.assertEqual(pose[axis], (0.0, 0.0))

    def test_clip_builds_through_the_clean_hook_and_records_the_manifest_first(
        self,
    ) -> None:
        from scaldp.media.video import (
            action_matching_clip_disturbances_path,
            apply_clean_clip_disturbances,
            record_action_matching_clip,
        )

        built: dict = {}

        def fake_build(num_envs, device, seed, **kwargs):
            config = SimpleNamespace(events=_task_events())
            built.update(kwargs)
            kwargs["configure_env_cfg"](config)
            return SimpleNamespace(env=SimpleNamespace(cfg=config), close=lambda: None)

        config = {
            "diffusion": {"deployment_seed": 7},
            "terrain": {
                "num_rows": 10,
                "num_cols": 20,
                "difficulty_range": [0.0, 1.0],
                "restrict_to_teacher_subterrains": True,
            },
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "videos" / "clip_8.partial.mp4"
            with (
                patch(
                    "scaldp.runs.environments.build_mixed_family_env",
                    side_effect=fake_build,
                ),
                patch("scaldp.media.video._patch_large_renderer"),
                patch(
                    "scaldp.media.video._pin_terrain_tiles",
                    side_effect=RuntimeError("stop before recording"),
                ),
                patch("builtins.print"),
            ):
                with self.assertRaisesRegex(RuntimeError, "stop before recording"):
                    record_action_matching_clip(
                        SimpleNamespace(),
                        config,
                        "cpu",
                        output,
                        families=("stairs",),
                        terrain_row=0,
                        terrain_column=0,
                    )
            record = json.loads(
                action_matching_clip_disturbances_path(output).read_text(
                    encoding="utf-8"
                )
            )

        self.assertIs(built["configure_env_cfg"], apply_clean_clip_disturbances)
        self.assertEqual(record["removed_disturbances"], CLEAN_REMOVED)
        self.assertEqual(record["retained_disturbances"], ["reset_robot_joints"])
        self.assertEqual(
            sorted(record["disturbances"]), ["reset_base", "reset_robot_joints"]
        )

    def test_status_sidecar_names_the_removed_set_and_carries_the_worker_manifest(
        self,
    ) -> None:
        from scaldp.media.video import action_matching_clip_disturbances_path

        manifest = {
            "reset_base": {"enabled": True, "mode": "reset"},
            "reset_robot_joints": {"enabled": True, "mode": "reset"},
        }
        logged: list = []
        with tempfile.TemporaryDirectory() as directory:
            log_dir = Path(directory)
            checkpoint = log_dir / "model_8.pt"
            checkpoint.write_bytes(b"checkpoint")
            runner = _action_matching_runner(
                env=SimpleNamespace(device="cpu"),
                log_dir=log_dir,
                repo_root=ROOT,
                video_seconds=1.0,
                config={},
                logger=SimpleNamespace(
                    enabled=True,
                    log_video=lambda path, step, **kwargs: logged.append(step),
                ),
            )
            runner.trainer.global_transitions = 8
            output = log_dir / "videos" / "clip_8.mp4"
            record_path = action_matching_clip_disturbances_path(
                output.with_name("clip_8.partial.mp4")
            )

            class FakeWorker:
                pid = 0

                def wait(self, timeout=None):
                    record_path.write_text(
                        json.dumps({"disturbances": manifest}), encoding="utf-8"
                    )
                    output.write_bytes(b"mp4")
                    return 0

            occupancy = [[0] * 20 for _ in range(10)]
            occupancy[2][3] = 5
            with (
                patch(
                    "scaldp.media.schedule.subprocess.Popen", return_value=FakeWorker()
                ),
                patch("scaldp.media.schedule.release_cached_memory"),
                patch(
                    "scaldp.media.schedule.snapshot_monitor_current_occupancy",
                    return_value={"occupancy": occupancy},
                ),
                patch("builtins.print"),
            ):
                result = runner._record_clip(checkpoint)
            status = json.loads(
                output.with_suffix(".status.json").read_text(encoding="utf-8")
            )
            record_left_behind = record_path.exists()

        self.assertEqual(result, output)
        self.assertEqual(logged, [8])
        self.assertEqual(
            status["schema_version"], "trudi-action-matching-clip-status/v2"
        )
        self.assertEqual(status["status"], "success")
        self.assertEqual(status["removed_disturbances"], CLEAN_REMOVED)
        self.assertEqual(status["retained_disturbances"], ["reset_robot_joints"])
        self.assertEqual(status["disturbances"], manifest)
        self.assertFalse(record_left_behind)

    @unittest.skipUnless(
        importlib.util.find_spec("mjlab") is not None,
        "resolving the mixed-family config needs mjlab",
    )
    def test_default_build_leaves_the_event_set_untouched_and_the_hook_removes_five(
        self,
    ) -> None:
        import mjlab.envs
        from mjlab.tasks.registry import load_env_cfg

        from scaldp.envs.mixed_recipe import MIXED_FAMILY_TASK_ID
        from scaldp.runs.environments import build_mixed_family_env
        from scaldp.media.video import apply_clean_clip_disturbances

        captured: list = []

        class RecordingEnv:
            def __init__(self, cfg, device=None, render_mode=None):
                captured.append(cfg)

        with (
            patch.object(mjlab.envs, "ManagerBasedRlEnv", RecordingEnv),
            patch(
                "scaldp.envs.mixed.MixedFamilyEnv",
                lambda env, recipe, *, actor_reads_camera, training_spawn_lift: (
                    SimpleNamespace(recipe=recipe)
                ),
            ),
            patch("scaldp.envs.oracle.OracleLabelEnv", lambda adapter, oracle: adapter),
        ):
            build_mixed_family_env(1, "cpu", 0, terrain_levels_curriculum=False)
            build_mixed_family_env(
                1,
                "cpu",
                0,
                terrain_levels_curriculum=False,
                configure_env_cfg=apply_clean_clip_disturbances,
            )
        default, clean = captured
        reference = load_env_cfg(MIXED_FAMILY_TASK_ID, play=False)
        # No hook: the event set is exactly the registered task's.
        self.assertEqual(repr(default.events), repr(reference.events))
        self.assertIn("push_robot", default.events)
        # The clip hook: four terms gone, the joint reset kept, the base pose pinned.
        self.assertEqual(
            sorted(set(reference.events) - set(clean.events)),
            ["base_com", "encoder_bias", "foot_friction", "push_robot"],
        )
        self.assertIn("reset_robot_joints", clean.events)
        pose = clean.events["reset_base"].params["pose_range"]
        for axis in ("x", "y", "yaw"):
            self.assertEqual(pose[axis], (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
