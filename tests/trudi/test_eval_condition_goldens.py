"""The three pre-2026-09-08 evaluation conditions preserve their recorded values.

`stratified_v2` was added as an ADDITIVE fourth condition. Chris's constraint on it was
explicit: `play_headline` and `training_bridge` must keep producing byte-identical
numbers, so every claim already made from them stays citable and the protocol stays
comparable to the reference. `sde_headline` is held to the same line.

`tests/goldens/eval_conditions_pre_stratified_v2.json` was captured by running the four
surfaces below against `fba0731` -- the commit before the condition existed -- and is
committed unedited. This test regenerates them and compares. It is a regression barrier,
not a description: if it fails, the additive promise is broken, and the fix is the code,
never the golden.

The four surfaces are the four places a condition's output can reach evidence:

* `_fallback_condition_metadata`, the zero-episode/stub metadata;
* `_resolved_evaluation_metadata`, what a real build records about the environment;
* the zero-episode `evaluate()` report, i.e. the on-disk record's shape;
* the exact W&B payload `_log_evaluation_report` publishes for a scored bridged run,
  metric keys and config entries together.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests/goldens/eval_conditions_pre_stratified_v2.json"

try:
    from scaldp.envs.mjlab import _resolved_evaluation_metadata
    from scaldp.runs.runner import CTrudiMjlabRunner
    from scaldp.training_eval.common import _fallback_condition_metadata
    from scaldp.tasks import get_task_spec
except ImportError as error:  # pragma: no cover - host runs without torch
    raise unittest.SkipTest("PyTorch tests run in the simulation container") from error


# Deliberately a literal, not `EVALUATION_PROFILES`. The point is the set that existed
# before the change; reading it from the live tuple would make the test agree with
# whatever the code does next.
FROZEN_CONDITIONS = ("play_headline", "training_bridge", "sde_headline")


def _fake_env(condition: str):
    grid = (10, 20) if condition == "training_bridge" else (5, 5)
    generator = SimpleNamespace(curriculum=False, difficulty_range=(0.0, 1.0))
    cfg = SimpleNamespace(
        observations={
            "actor": SimpleNamespace(
                enable_corruption=True,
                terms={
                    "height_scan": SimpleNamespace(
                        noise=SimpleNamespace(n_min=-0.1, n_max=0.1)
                    )
                },
            )
        },
        commands={
            "twist": SimpleNamespace(ranges=SimpleNamespace(lin_vel_y=(0.0, 0.0)))
        },
        scene=SimpleNamespace(terrain=SimpleNamespace(terrain_generator=generator)),
        curriculum={},
        episode_length_s=20.0,
    )
    return SimpleNamespace(
        cfg=cfg,
        step_dt=0.02,
        scene=SimpleNamespace(
            terrain=SimpleNamespace(terrain_origins=SimpleNamespace(shape=grid))
        ),
    )


def _stub_runner(conditions, logger=None):
    runner = CTrudiMjlabRunner.__new__(CTrudiMjlabRunner)
    runner.env = SimpleNamespace(device="cpu")
    runner.config = {
        "task_id": "Unitree-G1-Stairs",
        "evaluation": {
            "terrain_seed": 0,
            "command_seed": 0,
            "sampler": "ode",
            "conditions": list(conditions),
        },
    }
    runner.log_dir = Path("/tmp")
    runner.logger = logger or SimpleNamespace(run_id=None)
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


def _scored(condition: str) -> dict:
    return {
        "episodes": 4,
        "sampler": "ode",
        "evaluation_config": condition,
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
        "condition_metadata": _fallback_condition_metadata(condition),
        "episode_sampling": {
            "rule": "one_episode_per_env",
            "num_envs": 4,
            "length_bias": "none",
        },
    }


def _regenerate() -> dict:
    logger = _CapturingLogger()
    bridged = {
        "episodes": 4,
        "evaluation_config": "bridged",
        "evaluation_configs": list(FROZEN_CONDITIONS),
    }
    for condition in FROZEN_CONDITIONS:
        bridged.update({f"{condition}/{k}": v for k, v in _scored(condition).items()})
    _stub_runner(FROZEN_CONDITIONS, logger)._log_evaluation_report(bridged)
    return {
        "profiles": list(FROZEN_CONDITIONS),
        "fallback_metadata": {
            c: _fallback_condition_metadata(c) for c in FROZEN_CONDITIONS
        },
        "resolved_metadata": {
            # The metadata source is the task's registry row (H-E27 Phase C);
            # these are all G1 conditions, so the golden payload is unchanged.
            c: _resolved_evaluation_metadata(
                _fake_env(c),
                c,
                spec=get_task_spec("Unitree-G1-Stairs"),
                expected_step_dt=0.02,
            )
            for c in FROZEN_CONDITIONS
        },
        "zero_episode_report": _stub_runner(FROZEN_CONDITIONS).evaluate(0),
        "bridged_wandb_payload": logger.payload,
    }


class FrozenConditionGoldenTests(unittest.TestCase):
    def setUp(self) -> None:
        self.golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
        self.actual = json.loads(json.dumps(_regenerate(), sort_keys=True, default=str))

    def assert_additive(self, golden: object, actual: object, path: str) -> None:
        """Every golden key must survive unchanged; the report may only grow.

        AZ WP1 adds `condition_identity` and `condition_fingerprint` to every
        native evaluation report. The additive comparison is the review rule the
        brief states: new keys are allowed, a changed existing value is not.
        """
        if isinstance(golden, dict):
            if not isinstance(actual, dict):
                raise AssertionError(f"{path} is no longer a mapping")
            for key, value in golden.items():
                self.assertIn(key, actual, f"{path}.{key} disappeared")
                self.assert_additive(value, actual[key], f"{path}.{key}")
        else:
            self.assertEqual(golden, actual, path)

    def test_condition_metadata_is_unchanged(self) -> None:
        for condition in FROZEN_CONDITIONS:
            with self.subTest(condition=condition):
                self.assertEqual(
                    self.actual["fallback_metadata"][condition],
                    self.golden["fallback_metadata"][condition],
                )
                self.assertEqual(
                    self.actual["resolved_metadata"][condition],
                    self.golden["resolved_metadata"][condition],
                )

    def test_the_on_disk_report_shape_is_unchanged(self) -> None:
        # Additive since AZ WP1: the golden keys compare exactly, the identity
        # block arrives as new keys beside them.
        self.assert_additive(
            self.golden["zero_episode_report"],
            self.actual["zero_episode_report"],
            "zero_episode_report",
        )

    def test_v2_wire_preserves_frozen_values_without_historical_keys(self) -> None:
        # P4 retires the historical wire only. Keep the golden bytes and compare
        # every surviving registry metric and config entry against the old capture.
        expected = {
            key: value
            for key, value in self.golden["bridged_wandb_payload"].items()
            if key.startswith(("eval/", "CONFIG:"))
        }
        self.assertEqual(self.actual["bridged_wandb_payload"], expected)

    def test_no_stratified_key_leaks_into_the_frozen_payload(self) -> None:
        # The stratified condition emits under `eval/stratified/row_<n>/` only. A run
        # that did not ask for it must carry no trace of it at all.
        for key in self.actual["bridged_wandb_payload"]:
            self.assertNotIn("stratified", key)


if __name__ == "__main__":
    unittest.main()
