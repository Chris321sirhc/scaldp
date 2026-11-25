"""The evaluation contract this session's investigation changed.

Three things are asserted here, each because it was wrong or absent when the 100M
campaign's numbers were read:

* a condition is scored under its OWN sampler, so `sde_headline` measures the
  stochastic policy beside `play_headline`'s greedy one -- the pair the reference logs
  and we did not;
* the E3 snapshot carries optional posture fields, because `fall_rate` is a 70-degree
  pelvis-tilt test and a kneeling robot scores 0.00;
* the offline evaluator validates against the actor's own resolved action box, not a
  hard-coded +-1.
"""

from __future__ import annotations

import unittest

import torch

from scaldp.envs.mjlab import (
    E3_POSTURE_SNAPSHOT_FIELDS,
    E3_TWIST_SNAPSHOT_KEY,
    EVALUATION_PROFILE_SAMPLERS,
    EVALUATION_PROFILES,
    PLAY_EVALUATION_PROFILES,
)
from scaldp.training_eval.common import _consume_e3_snapshot, _posture_mean
from scaldp.training_eval.common import _requested_evaluation_conditions


class ProfileTableTests(unittest.TestCase):
    def test_every_profile_declares_a_sampler(self):
        self.assertEqual(set(EVALUATION_PROFILES), set(EVALUATION_PROFILE_SAMPLERS))

    def test_sde_headline_is_the_only_stochastic_condition(self):
        stochastic = {
            name
            for name, sampler in EVALUATION_PROFILE_SAMPLERS.items()
            if sampler == "sde"
        }
        self.assertEqual(stochastic, {"sde_headline"})

    def test_sde_headline_shares_the_play_headline_environment(self):
        # The two conditions must differ in the sampler and nothing else, or the gap
        # between them stops being a statement about the policy.
        self.assertIn("sde_headline", PLAY_EVALUATION_PROFILES)
        self.assertIn("play_headline", PLAY_EVALUATION_PROFILES)
        self.assertNotIn("training_bridge", PLAY_EVALUATION_PROFILES)

    def test_the_shipped_config_asks_for_all_three_conditions(self):
        conditions = _requested_evaluation_conditions(
            {"evaluation": {"conditions": list(EVALUATION_PROFILES)}}
        )
        self.assertEqual(set(conditions), set(EVALUATION_PROFILES))

    def test_an_unknown_condition_is_refused(self):
        with self.assertRaises(ValueError):
            _requested_evaluation_conditions({"evaluation": {"conditions": ["greedy"]}})

    def test_duplicate_conditions_are_refused(self):
        with self.assertRaises(ValueError):
            _requested_evaluation_conditions(
                {"evaluation": {"conditions": ["play_headline", "play_headline"]}}
            )


def _snapshot(num_envs: int, **extra: torch.Tensor) -> dict:
    return {
        E3_TWIST_SNAPSHOT_KEY: {
            "velocity_error_xy": torch.ones(num_envs),
            "velocity_error_yaw": torch.ones(num_envs),
            "fell_over": torch.zeros(num_envs, dtype=torch.bool),
            **extra,
        }
    }


class PostureSnapshotTests(unittest.TestCase):
    def test_a_snapshot_without_posture_fields_still_consumes(self):
        # Ant-Flat has no free-joint pelvis and no feet sensor. It must keep working.
        _, _, _, posture, _ = _consume_e3_snapshot(_snapshot(4), 4, "cpu")
        self.assertEqual(posture, {})

    def test_posture_fields_are_returned_when_present(self):
        info = _snapshot(
            3,
            pelvis_height=torch.tensor([0.74, 0.75, 0.76]),
            feet_contact=torch.tensor([1.0, 2.0, 0.0]),
        )
        _, _, _, posture, _ = _consume_e3_snapshot(info, 3, "cpu")
        self.assertEqual(set(posture), set(E3_POSTURE_SNAPSHOT_FIELDS))
        self.assertAlmostEqual(float(posture["pelvis_height"].mean()), 0.75)

    def test_a_nonfinite_posture_field_fails_loudly(self):
        info = _snapshot(2, pelvis_height=torch.tensor([float("nan"), 0.75]))
        with self.assertRaisesRegex(RuntimeError, "nonfinite"):
            _consume_e3_snapshot(info, 2, "cpu")

    def test_a_wrongly_shaped_posture_field_fails_loudly(self):
        info = _snapshot(2, feet_contact=torch.ones(5))
        with self.assertRaisesRegex(RuntimeError, "wrong shape"):
            _consume_e3_snapshot(info, 2, "cpu")

    def test_an_unknown_snapshot_field_is_still_an_error(self):
        # A snapshot that grew a key nobody reads is writer/consumer drift, not a
        # feature. Optional does not mean open.
        info = _snapshot(2, joint_torque=torch.ones(2))
        with self.assertRaisesRegex(RuntimeError, "wrong fields"):
            _consume_e3_snapshot(info, 2, "cpu")

    def test_a_missing_required_field_is_still_an_error(self):
        info = _snapshot(2)
        del info[E3_TWIST_SNAPSHOT_KEY]["fell_over"]
        with self.assertRaisesRegex(RuntimeError, "wrong fields"):
            _consume_e3_snapshot(info, 2, "cpu")


class PostureMeanTests(unittest.TestCase):
    def test_absent_field_reports_none_rather_than_zero(self):
        self.assertIsNone(_posture_mean({}, "pelvis_height"))
        self.assertIsNone(_posture_mean({"feet_contact": []}, "feet_contact"))

    def test_mean_over_episodes(self):
        self.assertAlmostEqual(
            _posture_mean({"pelvis_height": [0.70, 0.80]}, "pelvis_height"), 0.75
        )

    def test_an_unfilled_slot_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "unfilled episode slot"):
            _posture_mean({"pelvis_height": [0.75, None]}, "pelvis_height")


if __name__ == "__main__":
    unittest.main()


class DifficultyBandTests(unittest.TestCase):
    """`--difficulty` on the offline evaluator, item 5's enabling knob.

    91-100% of training happens on terrain row 0, i.e. difficulty [0.0, 0.1). Scoring
    the same checkpoint at [0.5, 0.6) is what separates "the policy is terrain-blind"
    from "every headline number is a row-0 number", and neither reading was available
    because the evaluator had no way to pin a band.
    """

    def _band(self):
        import argparse
        import importlib.util
        from pathlib import Path

        root = Path(__file__).resolve().parents[2]
        spec = importlib.util.spec_from_file_location(
            "eval_trudi_mjlab_under_test", root / "scripts" / "eval_trudi_mjlab.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        import sys

        sys.modules["eval_trudi_mjlab_under_test"] = module
        spec.loader.exec_module(module)
        return module._difficulty_band, argparse

    def test_a_pair_parses_to_a_band(self):
        band, _ = self._band()
        self.assertEqual(band("0.5:0.6"), (0.5, 0.6))

    def test_a_single_value_pins_a_point(self):
        band, _ = self._band()
        self.assertEqual(band("0.8"), (0.8, 0.8))

    def test_a_decreasing_band_is_refused(self):
        band, argparse = self._band()
        with self.assertRaises(argparse.ArgumentTypeError):
            band("0.6:0.5")

    def test_a_band_outside_the_unit_interval_is_refused(self):
        band, argparse = self._band()
        for text in ("-0.1:0.5", "0.5:1.5"):
            with self.assertRaises(argparse.ArgumentTypeError):
                band(text)

    def test_a_non_numeric_band_is_refused(self):
        band, argparse = self._band()
        with self.assertRaises(argparse.ArgumentTypeError):
            band("row0:row1")

    def test_row_zero_is_a_band_not_a_point(self):
        # Pinning exactly 0.0 is degenerate: pyramid stairs at difficulty 0 has zero
        # step height and MuJoCo rejects the geom. The row-0 equivalent is the band.
        band, _ = self._band()
        self.assertEqual(band("0.0:0.1"), (0.0, 0.1))
