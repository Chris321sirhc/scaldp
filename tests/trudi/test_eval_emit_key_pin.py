"""Pin the v2 evaluation wire while preserving report contents and metadata."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

try:
    from scaldp.runs.runner import CTrudiMjlabRunner
    from scaldp.runs.telemetry import evaluation_gate_view
except (
    ImportError
) as error:  # Simulator dependencies are available in the sim container.
    raise unittest.SkipTest(
        "key-set pin tests run in unitree-rl-mjlab:latest"
    ) from error


CONDITIONS = ("play_headline", "training_bridge", "sde_headline")


def _scored_sub(condition: str) -> dict:
    """One condition's report, with the three constants present (pre-WP6 shape)."""
    return {
        "episodes": 4,
        "sampler": "ode",
        "evaluation_config": condition,
        "max_episode_steps": 1000,
        "step_dt": 0.02,
        "control_frequency_hz": 50.0,
        "episode_sampling": {
            "rule": "one_episode_per_env",
            "num_envs": 4,
            "length_bias": "none",
        },
        "terrain_curriculum": False,
        "difficulty_range": [0.0, 1.0],
        "return_mean": 1.0,
        "return_std": 0.5,
        "episode_length_mean": 900.0,
        "episode_length_max": 1000.0,
        "terminated_fraction": 0.25,
        "velocity_tracking_error_mean": 0.4,
        "velocity_tracking_error_yaw_mean": 0.3,
        "fall_rate": 0.25,
        "pelvis_height_mean": 0.75,
        "feet_contact_mean": 1.1,
        "transitions": 128,
        "wandb_run_id": None,
        "condition_metadata": {
            "evaluation_config": condition,
            "control_frequency_hz": 50.0,
            "step_dt": 0.02,
            "max_episode_steps": 1000,
        },
    }


def _stub_runner(conditions, logger):
    runner = CTrudiMjlabRunner.__new__(CTrudiMjlabRunner)
    runner.env = SimpleNamespace(device="cpu")
    runner.config = {
        "task_id": "Unitree-G1-Stairs",
        "evaluation": {"terrain_seed": 0, "command_seed": 0, "sampler": "ode"},
    }
    if conditions is not None:
        runner.config["evaluation"]["conditions"] = list(conditions)
    runner.log_dir = Path("/tmp")
    runner.logger = logger
    runner.trainer = SimpleNamespace(global_transitions=0)
    return runner


class _CapturingLogger:
    """The scalar filter and the config surface of `RunLogger`, and nothing else."""

    run_id = None

    def __init__(self) -> None:
        self.payload: dict = {}

    def log(self, metrics, *, prefix="", step):
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                self.payload[f"{prefix}/{key}" if prefix else key] = value

    def note(self, name, body):
        self.payload[f"CONFIG:{name}"] = json.loads(
            json.dumps(body, sort_keys=True, default=str)
        )


class BridgedEmitKeyPinTests(unittest.TestCase):
    def test_the_aliased_series_drops_the_constants_and_keeps_everything_else(
        self,
    ) -> None:
        logger = _CapturingLogger()
        bridged = {
            "episodes": 4,
            "evaluation_config": "bridged",
            "evaluation_configs": list(CONDITIONS),
        }
        for condition in CONDITIONS:
            bridged.update(
                {f"{condition}/{k}": v for k, v in _scored_sub(condition).items()}
            )
        _stub_runner(CONDITIONS, logger)._log_evaluation_report(bridged)

        for namespace in ("play", "bridge", "sde"):
            eval_keys = {
                k for k in logger.payload if k.startswith(f"eval/{namespace}/")
            }
            self.assertEqual(
                {k.split("/", 2)[2] for k in eval_keys},
                {
                    "episodes",
                    "return_mean",
                    "return_std",
                    "episode_length_mean",
                    "episode_length_max",
                    "terminated_fraction",
                    "velocity_tracking_error_mean",
                    "velocity_tracking_error_yaw_mean",
                    "fall_rate",
                    "pelvis_height_mean",
                    "feet_contact_mean",
                    "transitions",
                },
                namespace,
            )
        for namespace in ("play", "bridge", "sde"):
            for constant in ("control_frequency_hz", "step_dt", "max_episode_steps"):
                self.assertNotIn(f"eval/{namespace}/{constant}", logger.payload)

    def test_historical_keys_are_retired(self) -> None:
        logger = _CapturingLogger()
        report = {
            f"{condition}/{key}": value
            for condition in CONDITIONS
            for key, value in _scored_sub(condition).items()
        }
        _stub_runner(CONDITIONS, logger)._log_evaluation_report(report)
        self.assertTrue(
            all(key.startswith(("eval/", "CONFIG:")) for key in logger.payload)
        )

    def test_the_config_surface_still_carries_the_constants(self) -> None:
        logger = _CapturingLogger()
        bridged = {
            "episodes": 4,
            "evaluation_config": "bridged",
            "evaluation_configs": list(CONDITIONS),
        }
        for condition in CONDITIONS:
            sub = _scored_sub(condition)
            bridged.update({f"{condition}/{k}": v for k, v in sub.items()})
        _stub_runner(CONDITIONS, logger)._log_evaluation_report(bridged)
        for namespace in ("play", "bridge", "sde"):
            noted = logger.payload[f"CONFIG:evaluation_conditions/{namespace}"]
            self.assertIn("control_frequency_hz", noted)


class SingleConditionEmitKeyPinTests(unittest.TestCase):
    def test_the_single_condition_eval_view_is_exactly_the_gate_set_plus_max(
        self,
    ) -> None:
        logger = _CapturingLogger()
        report = _scored_sub("training")
        del report["sampler"], report["evaluation_config"], report["condition_metadata"]
        report["evaluation_config"] = "training"
        _stub_runner(None, logger)._log_evaluation_report(report)
        eval_keys = {k for k in logger.payload if k.startswith("eval/")}
        self.assertEqual(
            eval_keys,
            {
                "eval/pelvis_height_mean",
                "eval/feet_contact_mean",
                "eval/return_mean",
                "eval/return_std",
                "eval/episode_length_mean",
                "eval/episode_length_max",
                "eval/terminated_fraction",
                "eval/velocity_tracking_error_mean",
                "eval/velocity_tracking_error_yaw_mean",
                "eval/fall_rate",
                "eval/episodes",
                "eval/transitions",
            },
        )
        self.assertNotIn("evaluation/pelvis_height_mean", logger.payload)
        self.assertIn("eval/pelvis_height_mean", logger.payload)


class OptionalGateFieldTests(unittest.TestCase):
    def _report(self) -> dict:
        return {
            "episodes": 100,
            "transitions": 5_000_000,
            "return_mean": 60.0,
            "return_std": 4.0,
            "episode_length_mean": 980.0,
            "terminated_fraction": 0.01,
            "velocity_tracking_error_mean": 0.4,
            "velocity_tracking_error_yaw_mean": 0.2,
            "fall_rate": 0.05,
        }

    def test_present_max_is_returned(self) -> None:
        report = self._report()
        report["episode_length_max"] = 1000.0
        view = evaluation_gate_view(report, twist_metrics_available=True)
        self.assertEqual(view["episode_length_max"], 1000.0)

    def test_absent_max_stays_absent_and_is_never_zero(self) -> None:
        view = evaluation_gate_view(self._report(), twist_metrics_available=True)
        self.assertNotIn("episode_length_max", view)

    def test_none_max_is_treated_as_absence(self) -> None:
        report = self._report()
        report["episode_length_max"] = None
        view = evaluation_gate_view(report, twist_metrics_available=True)
        self.assertNotIn("episode_length_max", view)

    def test_non_scalar_max_raises(self) -> None:
        report = self._report()
        report["episode_length_max"] = [1000]
        with self.assertRaisesRegex(RuntimeError, "not a scalar"):
            evaluation_gate_view(report, twist_metrics_available=True)


if __name__ == "__main__":
    unittest.main()
