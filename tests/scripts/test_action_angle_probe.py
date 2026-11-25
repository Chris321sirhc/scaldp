import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.action_angle_probe import (
    ACTION_DIM,
    RAW_VALUES,
    ProbeGeometry,
    ConstantRawSource,
    action_from_source,
    command_delta,
    target_angle,
    raw_action,
    settled,
    soft_limit_margins,
    limit_status,
    inspector_record_path,
    BEYOND_CTRLRANGE_UNITS,
    endpoint_demands,
    hard_limit_margins,
    zero_velocity_force,
)

# Left knee, from the G1 MJCF and g1_constants: q0 0.3, scale 0.3507 rad/unit, hard stop
# -0.087267 .. 2.8798, soft factor 0.9, ctrlrange = hard -+ 4 action units.
KNEE_Q0 = 0.3
KNEE_SCALE = 0.35066145658493043
KNEE_HARD = (-0.087267, 2.8798)
_centre, _half = (
    0.5 * (KNEE_HARD[0] + KNEE_HARD[1]),
    0.5 * (KNEE_HARD[1] - KNEE_HARD[0]) * 0.9,
)
KNEE_SOFT = (_centre - _half, _centre + _half)
KNEE_CTRL = (KNEE_HARD[0] - 4 * KNEE_SCALE, KNEE_HARD[1] + 4 * KNEE_SCALE)


class ActionAngleProbeTests(unittest.TestCase):
    def test_sparse_raw_action(self):
        action = raw_action(7, 0.4)
        self.assertEqual(len(action), ACTION_DIM)
        self.assertEqual(action[7], 0.4)
        self.assertEqual(sum(value != 0 for value in action), 1)

    def test_command_delta_and_absolute_target_arithmetic(self):
        self.assertAlmostEqual(
            command_delta(0.0745, 1.0), 0.0745, places=4
        )  # wrist_pitch
        self.assertAlmostEqual(command_delta(0.3507, 1.0), 0.3507, places=4)  # knee
        self.assertAlmostEqual(
            command_delta(0.3507, 3.33), 1.1678, places=4
        )  # knee teacher demand
        self.assertAlmostEqual(target_angle(0.3, 0.3507, 3.33), 1.4678, places=4)

    def test_soft_limit_margin_sign(self):
        self.assertEqual(soft_limit_margins(0.5, (-1.0, 1.0)), (1.5, 0.5))
        self.assertLess(soft_limit_margins(1.2, (-1.0, 1.0))[1], 0.0)

    def test_settle_requires_two_samples_and_velocity(self):
        self.assertFalse(
            settled([1.0, 1.0005], [[0.001]], tolerance=1e-3, velocity_tolerance=1e-2)
        )
        positions = [1.0, 1.0001, 1.0002, 1.0003, 1.0004]
        velocities = [[0.001]] * 4
        self.assertTrue(
            settled(positions, velocities, tolerance=1e-3, velocity_tolerance=1e-2)
        )
        self.assertFalse(
            settled(positions, [[0.02]] * 4, tolerance=1e-3, velocity_tolerance=1e-2)
        )

    def test_limit_status_is_explicit(self):
        self.assertEqual(limit_status(0.0, 0.0, (-1.0, 1.0)), "inside limits")
        self.assertEqual(limit_status(1.0, 0.9, (-1.0, 1.0)), "AT LIMIT")
        self.assertEqual(limit_status(1.1, 0.9, (-1.0, 1.0)), "PAST LIMIT")

    def test_inspector_record_path_is_scoped_and_non_overwriting(self):
        with TemporaryDirectory() as directory:
            output = Path(directory)
            first = inspector_record_path(
                output, "left_knee_joint", 0.3, "Physics-settle"
            )
            first.touch()
            second = inspector_record_path(
                output, "left_knee_joint", 0.3, "Physics-settle"
            )
            self.assertEqual(first.parent, output)
            self.assertNotEqual(first, second)
            self.assertIn("left_knee_joint", second.name)
            self.assertIn("physics_settle", second.name)

    def test_sweep_has_exact_slider_values(self):
        self.assertEqual(RAW_VALUES, tuple(round(-1 + i / 10, 1) for i in range(21)))

    def test_programmatic_source_can_exceed_slider_box(self):
        action = [0.0] * ACTION_DIM
        action[3] = 3.33
        self.assertEqual(action_from_source(ConstantRawSource(action), 3, 1.0)[3], 3.33)

    def test_knee_endpoints_match_the_bounds_rules(self):
        demands = dict(
            endpoint_demands(KNEE_Q0, KNEE_SCALE, KNEE_HARD, KNEE_SOFT, KNEE_CTRL)
        )
        self.assertEqual(
            [
                label
                for label, _ in endpoint_demands(
                    KNEE_Q0, KNEE_SCALE, KNEE_HARD, KNEE_SOFT, KNEE_CTRL
                )
            ],
            [
                "rom_lower",
                "hard_lower",
                "mid_lower",
                "ctrlrange_lower",
                "beyond_lower",
                "rom_upper",
                "hard_upper",
                "mid_upper",
                "ctrlrange_upper",
                "beyond_upper",
            ],
        )
        # The rom and ctrlrange rows in docs/reports/2026-09-14-teacher-demand-vs-action-box/README.md.
        self.assertAlmostEqual(demands["rom_lower"], -0.68, places=2)
        self.assertAlmostEqual(demands["rom_upper"], 6.93, places=2)
        self.assertAlmostEqual(demands["ctrlrange_lower"], -5.10, places=2)
        self.assertAlmostEqual(demands["ctrlrange_upper"], 11.36, places=2)
        for side, sign in (("lower", -1.0), ("upper", 1.0)):
            self.assertAlmostEqual(
                demands[f"ctrlrange_{side}"] - demands[f"hard_{side}"],
                4.0 * sign,
                places=9,
            )
            self.assertAlmostEqual(
                demands[f"mid_{side}"] - demands[f"hard_{side}"], 2.0 * sign, places=9
            )
            self.assertAlmostEqual(
                demands[f"beyond_{side}"] - demands[f"ctrlrange_{side}"],
                BEYOND_CTRLRANGE_UNITS * sign,
                places=9,
            )
            self.assertAlmostEqual(
                target_angle(KNEE_Q0, KNEE_SCALE, demands[f"hard_{side}"]),
                KNEE_HARD[0 if side == "lower" else 1],
                places=9,
            )

    def test_zero_velocity_force_saturates_at_ctrlrange(self):
        stiffness, effort = 100.0, 139.0
        stop = 2.8798
        self.assertAlmostEqual(
            zero_velocity_force(stiffness, effort, stop + effort / stiffness, stop),
            effort,
        )
        self.assertEqual(
            zero_velocity_force(stiffness, effort, stop + 2 * effort / stiffness, stop),
            effort,
        )
        self.assertAlmostEqual(
            zero_velocity_force(
                stiffness, effort, stop + 0.5 * effort / stiffness, stop
            ),
            69.5,
        )
        self.assertEqual(zero_velocity_force(stiffness, effort, -10.0, stop), -effort)

    def test_hard_limit_margin_sign(self):
        self.assertEqual(hard_limit_margins(0.0, (-1.0, 2.0)), (1.0, 2.0))
        self.assertLess(hard_limit_margins(2.1, (-1.0, 2.0))[1], 0.0)


if __name__ == "__main__":
    unittest.main()
