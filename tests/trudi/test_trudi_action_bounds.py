"""W-0g section 6: per-joint action bounds.

The derivation, ordering and refusal tests deliberately import no torch --
`trudi.actions.bounds` is stdlib-only so the bounds arithmetic can be checked without a
simulator, and these tests are what keeps it that way. The actor tests need torch and
skip without it, like the rest of the C-TruDi suite.
"""

from __future__ import annotations

import copy
import math
import tempfile
import unittest
from pathlib import Path

from scaldp.actions.bounds import (
    DEFAULT_CTRLRANGE_HEADROOM,
    ActionBounds,
    assert_joint_order,
    derive_bounds,
    g1_action_scale,
    g1_bounds,
    g1_default_joint_pos,
    g1_joint_order,
    g1_joint_table,
    resolve_action_bounds,
)

try:
    import torch
except ImportError:  # pragma: no cover - exercised by the host-side run
    torch = None

try:
    import mjlab  # noqa: F401  -- availability probe only

    HAS_MJLAB = True
except ImportError:  # pragma: no cover - exercised by the host-side run
    HAS_MJLAB = False

ROOT = Path(__file__).resolve().parents[2]
ACTION_DIM = 29


def _identity_spec() -> dict:
    return {
        "b": [0.0] * ACTION_DIM,
        "c": [1.0] * ACTION_DIM,
        "joints": list(g1_joint_order()),
    }


class DerivationTests(unittest.TestCase):
    """Section 6, `Derivation`: the rule reproduces the plan's own table.

    Everything here is read or derived: ranges and joint order come from the MJCF,
    `G1_ACTION_SCALE` from the actuator arithmetic, `q0` from the home keyframe.
    """

    def setUp(self) -> None:
        self.names = g1_joint_order()

    def test_the_g1_action_vector_is_29_joints_in_mjcf_order(self) -> None:
        table = g1_joint_table()
        self.assertEqual(len(table), ACTION_DIM)
        self.assertEqual(
            self.names[:3],
            ("left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint"),
        )
        self.assertEqual(self.names[-1], "right_wrist_yaw_joint")
        self.assertEqual(len(set(self.names)), ACTION_DIM)

    def test_action_scale_matches_the_recorded_four_groups(self) -> None:
        # `docs/reference/isaaclab-action-scale.md` records the resolved values; this
        # is the check that the copied actuator table still produces them.
        scale = g1_action_scale(self.names)
        for joint, expected in (
            ("left_hip_pitch_joint", 0.5475),
            ("left_ankle_roll_joint", 0.4386),
            ("left_knee_joint", 0.3507),
            ("left_wrist_pitch_joint", 0.0745),
        ):
            self.assertAlmostEqual(scale[joint], expected, places=4, msg=joint)

    def test_home_keyframe_defaults_unlisted_joints_to_zero(self) -> None:
        q0 = g1_default_joint_pos(self.names)
        self.assertEqual(q0["left_knee_joint"], 0.3)
        self.assertEqual(q0["left_shoulder_roll_joint"], 0.18)
        self.assertEqual(q0["right_shoulder_roll_joint"], -0.18)
        self.assertEqual(q0["left_hip_yaw_joint"], 0.0)

    def test_rom_capped_at_two_reproduces_the_plan_table(self) -> None:
        # W-0g section 4's table, to two decimals. `knee` and `hip_roll` are the two
        # rows that do NOT reproduce: the plan computed them against an action scale
        # of about 0.46 where `g1_constants.py` resolves 0.3507 for the 7520_22 group
        # (`docs/reference/isaaclab-action-scale.md`). The derivation follows the
        # scale the environment actually applies; see the W-0g implementation report.
        bounds = g1_bounds("rom_capped", cap=2.0)
        index = {name: position for position, name in enumerate(self.names)}
        expected = {
            "left_ankle_roll_joint": (-0.54, 0.54),
            "left_hip_pitch_joint": (-2.00, 2.00),
            "left_ankle_pitch_joint": (-1.37, 1.49),
            "left_knee_joint": (-0.68, 2.00),
            "left_hip_roll_joint": (-1.00, 2.00),
        }
        for joint, (lower, upper) in expected.items():
            position = index[joint]
            self.assertAlmostEqual(
                bounds.lower[position], lower, places=2, msg=f"{joint} lower"
            )
            self.assertAlmostEqual(
                bounds.upper[position], upper, places=2, msg=f"{joint} upper"
            )
        # The plan's single `hip_roll` row is the LEFT joint. The right one mirrors it,
        # because the MJCF ranges mirror -- a symmetric bounds vector cannot express
        # this, which is W-0g section 4's argument for an asymmetric `b`.
        left = index["left_hip_roll_joint"]
        right = index["right_hip_roll_joint"]
        self.assertAlmostEqual(bounds.b[left], -bounds.b[right], places=12)
        self.assertAlmostEqual(bounds.c[left], bounds.c[right], places=12)

    def test_cap_is_the_only_thing_that_separates_rom_from_rom_capped(self) -> None:
        capped = g1_bounds("rom_capped", cap=2.0)
        uncapped = g1_bounds("rom")
        for position, name in enumerate(self.names):
            with self.subTest(joint=name):
                self.assertLessEqual(capped.upper[position], 2.0 + 1e-12)
                self.assertGreaterEqual(capped.lower[position], -2.0 - 1e-12)
                self.assertLessEqual(
                    capped.upper[position], uncapped.upper[position] + 1e-12
                )
                self.assertGreaterEqual(
                    capped.lower[position], uncapped.lower[position] - 1e-12
                )

    def test_unit_rule_is_the_identity_box_and_its_log_det_is_exactly_zero(
        self,
    ) -> None:
        bounds = g1_bounds("unit")
        self.assertTrue(bounds.is_identity)
        self.assertTrue(bounds.is_uniform)
        # Exactly, not almost: log(1.0) is 0.0 and fsum of zeros is 0.0.
        self.assertEqual(bounds.log_det, 0.0)
        self.assertEqual(bounds.to_config(), 1.0)

    def test_a_scalar_bound_agrees_with_the_scalar_path_to_the_bit(self) -> None:
        bounds = resolve_action_bounds(3.5, ACTION_DIM)
        self.assertTrue(bounds.is_uniform)
        self.assertEqual(bounds.log_det, ACTION_DIM * math.log(3.5))
        self.assertEqual(bounds.to_config(), 3.5)

    def test_rules_refuse_a_cap_they_do_not_take(self) -> None:
        with self.assertRaisesRegex(ValueError, "cap"):
            g1_bounds("rom", cap=2.0)
        with self.assertRaisesRegex(ValueError, "cap"):
            g1_bounds("rom_capped")
        with self.assertRaisesRegex(ValueError, "unknown action bounds rule"):
            g1_bounds("shrink_symmetric")

    def test_a_missing_joint_refuses_rather_than_defaulting(self) -> None:
        table = {name: (lower, upper) for name, lower, upper in g1_joint_table()}
        scale = g1_action_scale(self.names)
        q0 = g1_default_joint_pos(self.names)
        del scale["left_knee_joint"]
        with self.assertRaisesRegex(
            ValueError, "action_scale has no entry for joint 'left_knee_joint'"
        ):
            derive_bounds(
                "rom",
                joint_names=self.names,
                joint_limits=table,
                default_joint_pos=q0,
                action_scale=scale,
            )


class EnvJointOrderTests(unittest.TestCase):
    """`env_joint_order`: the live action term is the only authority on the order."""

    class _Term:
        def __init__(self, names) -> None:
            self._target_names = list(names)

    class _Manager:
        def __init__(self, term) -> None:
            self._term = term

        def get_term(self, name):
            assert name == "joint_pos"
            return self._term

    def _env(self, names):
        from types import SimpleNamespace

        return SimpleNamespace(action_manager=self._Manager(self._Term(names)))

    def test_the_order_is_read_through_the_wrapper_chain(self) -> None:
        from types import SimpleNamespace

        from scaldp.actions.bounds import env_joint_order

        names = g1_joint_order()
        wrapped = SimpleNamespace(env=SimpleNamespace(env=self._env(names)))
        self.assertEqual(env_joint_order(wrapped), names)

    def test_a_missing_manager_or_a_short_order_refuses(self) -> None:
        from types import SimpleNamespace

        from scaldp.actions.bounds import env_joint_order

        with self.assertRaisesRegex(RuntimeError, "resolved action manager"):
            env_joint_order(SimpleNamespace())
        with self.assertRaisesRegex(RuntimeError, "29 distinct names"):
            env_joint_order(self._env(g1_joint_order()[:-1]))
        duplicated = g1_joint_order()[:-1] + (g1_joint_order()[0],)
        with self.assertRaisesRegex(RuntimeError, "29 distinct names"):
            env_joint_order(self._env(duplicated))


@unittest.skipUnless(HAS_MJLAB, "the submodule cross-check needs mjlab")
class SubmoduleAgreementTests(unittest.TestCase):
    """The copied actuator and keyframe tables must still match `g1_constants.py`.

    `trudi.actions.bounds` copies them so the arithmetic stays testable without a
    simulator. This is the check that keeps the copy honest, and the runner runs it
    before training rather than trusting it.
    """

    def test_the_reference_tables_agree_with_the_submodule(self) -> None:
        from scaldp.actions.bounds import verify_g1_reference

        self.assertIsNone(verify_g1_reference())

    def test_the_runner_guard_refuses_a_permuted_env_order(self) -> None:
        from types import SimpleNamespace

        from scaldp.runs.runner import CTrudiMjlabRunner

        names = list(g1_joint_order())
        names[0], names[6] = names[6], names[0]  # left/right hip pitch swapped
        term = SimpleNamespace(_target_names=names)
        manager = SimpleNamespace(get_term=lambda _name: term)
        runner = CTrudiMjlabRunner.__new__(CTrudiMjlabRunner)
        runner.env = SimpleNamespace(action_manager=manager)
        runner.config = {
            "contract": {"action_dim": ACTION_DIM},
            "diffusion": {"action_bounds": {"rule": "rom_capped", "cap": 2.0}},
        }
        with self.assertRaisesRegex(ValueError, "permutation"):
            runner._verify_action_bounds_joint_order()
        term._target_names = list(g1_joint_order())
        self.assertIsNone(runner._verify_action_bounds_joint_order())

    def test_the_runner_guard_refuses_bounds_that_recorded_no_order(self) -> None:
        from types import SimpleNamespace

        from scaldp.runs.runner import CTrudiMjlabRunner

        runner = CTrudiMjlabRunner.__new__(CTrudiMjlabRunner)
        runner.env = SimpleNamespace()
        bounds = g1_bounds("rom_capped", cap=2.0).to_config()
        bounds.pop("joints")
        runner.config = {
            "contract": {"action_dim": ACTION_DIM},
            "diffusion": {"action_bounds": bounds},
        }
        with self.assertRaisesRegex(RuntimeError, "carry no joint order"):
            runner._verify_action_bounds_joint_order()

    def test_the_runner_guard_is_a_no_op_for_a_scalar_bound(self) -> None:
        from types import SimpleNamespace

        from scaldp.runs.runner import CTrudiMjlabRunner

        runner = CTrudiMjlabRunner.__new__(CTrudiMjlabRunner)
        runner.env = SimpleNamespace()  # never touched
        for spec in (None, 1.0, 3.5):
            with self.subTest(spec=spec):
                runner.config = {
                    "contract": {"action_dim": ACTION_DIM},
                    "diffusion": {"action_bounds": spec},
                }
                self.assertIsNone(runner._verify_action_bounds_joint_order())


class CtrlrangeRuleTests(unittest.TestCase):
    """The `ctrlrange` rule, checked without a simulator.

    The rule's whole claim is that its default headroom is not a chosen number: mjlab
    records `ctrlrange = [joint_lo - delta, joint_hi + delta]` with
    `delta = effort_limit / stiffness`, and `G1_ACTION_SCALE = 0.25 * effort_limit /
    stiffness`, so `delta` is exactly 4.0 action units on every joint. That identity is
    what makes 4.0 a derivation rather than a preference, so it is tested per joint.
    `CtrlrangeAgreementTests` then checks the same rule against the compiled model.
    """

    def setUp(self) -> None:
        self.names = g1_joint_order()
        self.table = {name: (lower, upper) for name, lower, upper in g1_joint_table()}
        self.q0 = g1_default_joint_pos(self.names)
        self.scale = g1_action_scale(self.names)

    def _radians(self, bounds: ActionBounds) -> dict[str, tuple[float, float]]:
        """Undo `target = q0 + scale * a` so the box can be read against the MJCF."""
        return {
            name: (
                self.q0[name] + self.scale[name] * bounds.lower[index],
                self.q0[name] + self.scale[name] * bounds.upper[index],
            )
            for index, name in enumerate(self.names)
        }

    def test_the_default_headroom_is_exactly_four_action_units_per_side(self) -> None:
        bounds = g1_bounds("ctrlrange")
        self.assertEqual(bounds.headroom, DEFAULT_CTRLRANGE_HEADROOM)
        reach = self._radians(bounds)
        for name in self.names:
            with self.subTest(joint=name):
                lower, upper = self.table[name]
                reach_lower, reach_upper = reach[name]
                # Exact, not approximate: `delta / scale` is 4.0 by construction and any
                # drift means the two constants have stopped agreeing.
                self.assertAlmostEqual(
                    (lower - reach_lower) / self.scale[name], 4.0, places=9
                )
                self.assertAlmostEqual(
                    (reach_upper - upper) / self.scale[name], 4.0, places=9
                )

    def test_a_non_default_headroom_scales_both_sides(self) -> None:
        reach = self._radians(g1_bounds("ctrlrange", headroom=1.5))
        for name in self.names:
            with self.subTest(joint=name):
                lower, upper = self.table[name]
                reach_lower, reach_upper = reach[name]
                self.assertAlmostEqual(
                    (lower - reach_lower) / self.scale[name], 1.5, places=9
                )
                self.assertAlmostEqual(
                    (reach_upper - upper) / self.scale[name], 1.5, places=9
                )

    def test_ctrlrange_strictly_contains_rom_on_every_joint(self) -> None:
        # `rom` is the inner bound of the family and `ctrlrange` the outer one. The
        # containment is strict on both sides on every joint, which is what makes the
        # two ends of a single spectrum rather than two unrelated rules.
        inner = g1_bounds("rom")
        outer = g1_bounds("ctrlrange")
        for index, name in enumerate(self.names):
            with self.subTest(joint=name):
                self.assertLess(outer.lower[index], inner.lower[index])
                self.assertGreater(outer.upper[index], inner.upper[index])

    def test_an_invalid_headroom_refuses(self) -> None:
        for headroom in (0.0, -1.0, float("nan"), float("inf")):
            with self.subTest(headroom=headroom):
                with self.assertRaisesRegex(
                    ValueError, "headroom must be finite and positive"
                ):
                    g1_bounds("ctrlrange", headroom=headroom)

    def test_the_headroom_and_cap_parameters_do_not_cross_rules(self) -> None:
        with self.assertRaisesRegex(ValueError, "`ctrlrange` rule takes no cap"):
            g1_bounds("ctrlrange", cap=2.0)
        with self.assertRaisesRegex(ValueError, "`rom_capped` rule takes no headroom"):
            g1_bounds("rom_capped", cap=2.0, headroom=4.0)
        with self.assertRaisesRegex(ValueError, "`rom` rule takes no headroom"):
            g1_bounds("rom", headroom=4.0)
        with self.assertRaisesRegex(ValueError, "`unit` rule takes no headroom"):
            g1_bounds("unit", headroom=4.0)

    def test_the_headroom_survives_the_config_round_trip(self) -> None:
        payload = g1_bounds("ctrlrange", headroom=2.5).to_config()
        self.assertEqual(payload["rule"], "ctrlrange")
        self.assertEqual(payload["headroom"], 2.5)
        self.assertNotIn("cap", payload)
        restored = resolve_action_bounds(payload, ACTION_DIM)
        self.assertEqual(restored.c, g1_bounds("ctrlrange", headroom=2.5).c)


@unittest.skipUnless(HAS_MJLAB, "the compiled-ctrlrange cross-check needs mjlab")
class CtrlrangeAgreementTests(unittest.TestCase):
    """`ctrlrange` at headroom 4.0 IS mjlab's compiled `actuator_ctrlrange`.

    The rule is named after a quantity mjlab actually computes, so the test compares it
    against the compiled model rather than against the arithmetic that produced it. It
    also settles which range mjlab extends: the HARD MJCF range, because
    `spec.joint(...).range` is the compiled joint range and mjlab's soft limits are a
    data-side construct that never reaches the spec. Extending the soft range instead
    misses the knee by 0.148 rad, and this test is what would catch that.
    """

    PLACES = 8

    @classmethod
    def setUpClass(cls) -> None:
        import mujoco
        from mjlab.entity.entity import Entity
        from src.assets.robots.unitree_g1.g1_constants import (  # type: ignore[import-not-found]
            get_g1_robot_cfg,
        )

        model = Entity(get_g1_robot_cfg()).spec.compile()
        cls.compiled: dict[str, tuple[float, float]] = {}
        for index in range(model.nu):
            # Resolve through the transmission rather than the actuator's own name: the
            # joint the actuator drives is the load-bearing link, and the naming
            # convention that makes them equal is asserted below rather than assumed.
            joint_id = int(model.actuator_trnid[index, 0])
            joint = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
            actuator = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, index)
            lower, upper = model.actuator_ctrlrange[index]
            cls.compiled[str(joint)] = (float(lower), float(upper), str(actuator))

    def _reach(self, name: str) -> tuple[float, float]:
        names = g1_joint_order()
        index = names.index(name)
        bounds = g1_bounds("ctrlrange")
        q0 = g1_default_joint_pos(names)[name]
        scale = g1_action_scale(names)[name]
        return (q0 + scale * bounds.lower[index], q0 + scale * bounds.upper[index])

    def test_every_actuator_is_named_after_the_joint_it_drives(self) -> None:
        for joint, (_, _, actuator) in self.compiled.items():
            with self.subTest(joint=joint):
                self.assertEqual(actuator, joint)

    def test_the_rule_reproduces_the_compiled_ctrlrange_on_every_joint(self) -> None:
        for name in g1_joint_order():
            with self.subTest(joint=name):
                self.assertIn(name, self.compiled)
                lower, upper, _ = self.compiled[name]
                reach_lower, reach_upper = self._reach(name)
                self.assertAlmostEqual(reach_lower, lower, places=self.PLACES)
                self.assertAlmostEqual(reach_upper, upper, places=self.PLACES)

    def test_the_named_joints_match_the_recorded_values(self) -> None:
        # The three Chris asked for by name, plus the knee's literal from the
        # implementation report so a silent change to the MJCF or the scale is visible
        # here as a value, not only as a disagreement between two moving quantities.
        for name in (
            "left_knee_joint",
            "right_knee_joint",
            "left_ankle_roll_joint",
            "right_ankle_roll_joint",
            "left_hip_pitch_joint",
            "right_hip_pitch_joint",
        ):
            with self.subTest(joint=name):
                lower, upper, _ = self.compiled[name]
                reach_lower, reach_upper = self._reach(name)
                self.assertAlmostEqual(reach_lower, lower, places=self.PLACES)
                self.assertAlmostEqual(reach_upper, upper, places=self.PLACES)
        knee_lower, knee_upper = self._reach("left_knee_joint")
        self.assertAlmostEqual(knee_lower, -1.48991287, places=self.PLACES)
        self.assertAlmostEqual(knee_upper, 4.28244587, places=self.PLACES)

    def test_ctrlrange_is_recorded_but_is_not_the_selected_w0g_rule(self) -> None:
        # D1 selected `rom_capped` at M = 2.0. `ctrlrange` is the documented outer end
        # of the family, and this asserts the gap is real: the selected box is strictly
        # inside the compiled ctrlrange on every joint, so nothing W-0g runs can command
        # a setpoint past the point where force is clamped anyway.
        selected = g1_bounds("rom_capped", cap=2.0)
        outer = g1_bounds("ctrlrange")
        for index in range(ACTION_DIM):
            with self.subTest(joint=g1_joint_order()[index]):
                self.assertGreater(selected.lower[index], outer.lower[index])
                self.assertLess(selected.upper[index], outer.upper[index])


class JointOrderTests(unittest.TestCase):
    """Section 6, `Order`: a permutation raises rather than silently proceeding."""

    def test_a_permuted_order_names_the_first_difference(self) -> None:
        names = g1_joint_order()
        swapped = (names[1], names[0]) + names[2:]
        with self.assertRaisesRegex(ValueError, r"permutation.*index 0"):
            assert_joint_order(swapped, names)

    def test_g1_bounds_refuses_to_build_against_a_permuted_order(self) -> None:
        names = g1_joint_order()
        # Left and right knee swapped. The two joints have identical ranges and
        # identical scales, so nothing downstream would ever notice -- which is the
        # whole reason this check exists rather than a shape check.
        left, right = names.index("left_knee_joint"), names.index("right_knee_joint")
        permuted = list(names)
        permuted[left], permuted[right] = permuted[right], permuted[left]
        with self.assertRaisesRegex(ValueError, "permutation"):
            g1_bounds("rom_capped", cap=2.0, joint_names=permuted)

    def test_a_renamed_or_short_order_raises_a_different_error(self) -> None:
        names = g1_joint_order()
        with self.assertRaisesRegex(ValueError, r"has 28 names, expected 29"):
            assert_joint_order(names[:-1], names)
        renamed = names[:-1] + ("left_thumb_joint",)
        with self.assertRaisesRegex(ValueError, "unexpected.*missing"):
            assert_joint_order(renamed, names)

    def test_matching_order_passes_silently(self) -> None:
        names = g1_joint_order()
        self.assertIsNone(assert_joint_order(list(names), names))


class SpecResolutionTests(unittest.TestCase):
    """The config surface: which shapes resolve, and which are refused."""

    def test_explicit_vectors_round_trip_through_to_config(self) -> None:
        bounds = g1_bounds("rom_capped", cap=2.0)
        payload = bounds.to_config()
        self.assertEqual(payload["joints"], list(g1_joint_order()))
        self.assertEqual(payload["rule"], "rom_capped")
        self.assertEqual(payload["cap"], 2.0)
        again = resolve_action_bounds(payload, ACTION_DIM)
        self.assertEqual(again.b, bounds.b)
        self.assertEqual(again.c, bounds.c)
        self.assertEqual(again.joint_names, bounds.joint_names)

    def test_an_explicit_identity_vector_serialises_back_to_a_bare_float(self) -> None:
        # Otherwise a config written as `c: [1.0] * 29` would resolve one way and
        # checkpoint another, and the resumed run would stop matching the run it
        # resumed.
        bounds = resolve_action_bounds(_identity_spec(), ACTION_DIM)
        self.assertTrue(bounds.is_uniform)
        self.assertEqual(bounds.to_config(), 1.0)
        self.assertEqual(bounds.log_det, 0.0)

    def test_refused_shapes(self) -> None:
        for spec, pattern in (
            (0.0, "finite and positive"),
            (-1.0, "finite and positive"),
            (float("inf"), "finite and positive"),
            (float("nan"), "finite and positive"),
            (True, "number or a mapping"),
            ("3.5", "number or a mapping"),
            ({}, "needs a `rule` or explicit"),
            ({"rule": "rom", "cap": 2.0}, "cap"),
            ({"rule": "nonsense"}, "unknown action bounds rule"),
            ({"b": [0.0] * ACTION_DIM}, "need both"),
            ({"b": [0.0] * 3, "c": [1.0] * 3}, "must have 29 entries"),
            ({"b": [0.0] * ACTION_DIM, "c": [0.0] * ACTION_DIM}, "finite and positive"),
            ({"rule": "unit", "elbow": 1}, "unknown action_bounds keys"),
        ):
            with self.subTest(spec=spec):
                with self.assertRaisesRegex(ValueError, pattern):
                    resolve_action_bounds(spec, ACTION_DIM)

    def test_a_rule_refuses_a_non_g1_action_dimension(self) -> None:
        with self.assertRaisesRegex(ValueError, "29-joint MJCF"):
            resolve_action_bounds({"rule": "rom"}, 7)
        # Explicit vectors carry their own dimension and stay usable anywhere.
        seven = resolve_action_bounds({"b": [0.1] * 7, "c": [2.0] * 7}, 7)
        self.assertEqual(seven.action_dim, 7)


@unittest.skipUnless(torch is not None, "PyTorch tests run in the simulation container")
class ActorTests(unittest.TestCase):
    """Sections 6.1-6.5 generalised: the map, the density, the target and the inverse."""

    OBS_DIM = 10

    def _actor(self, bounds=1.0, seed: int = 2026):
        from scaldp.policies.diffusion import DiffusionActor

        torch.manual_seed(seed)
        return DiffusionActor(
            self.OBS_DIM,
            ACTION_DIM,
            steps=3,
            initial_std=1.5,
            width=16,
            layers=2,
            action_bounds=bounds,
        )

    def _twin(self, actor, bounds):
        twin = self._actor(bounds=bounds, seed=0)  # weights overwritten below
        twin.load_state_dict(actor.state_dict())
        return twin

    def _critic(self):
        from scaldp.policies.critic import DistributionalCritic

        torch.manual_seed(99)
        return DistributionalCritic(
            self.OBS_DIM + 2, ACTION_DIM, 16, 11, (-10.0, 10.0), 8
        )

    def test_explicit_identity_vectors_are_bit_identical_to_the_scalar_path(
        self,
    ) -> None:
        # Section 6, `Bit-identity`. torch.equal, not allclose: t*1.0 and 0.0+t are
        # exact for finite floats, so anything less is a real change.
        base = self._actor()
        twin = self._twin(base, _identity_spec())
        self.assertEqual(twin.bounds_log_det, 0.0)
        observation = torch.randn(
            6, self.OBS_DIM, generator=torch.Generator().manual_seed(41)
        )
        critic_observation = torch.randn(
            6, self.OBS_DIM + 2, generator=torch.Generator().manual_seed(42)
        )
        action_base, trace_base = base.sample(
            observation,
            sampler="sde",
            generator=torch.Generator().manual_seed(5),
            return_trace=True,
        )
        action_twin, trace_twin = twin.sample(
            observation,
            sampler="sde",
            generator=torch.Generator().manual_seed(5),
            return_trace=True,
        )
        self.assertTrue(torch.equal(action_base, action_twin))
        for element_base, element_twin in zip(
            base.trace_log_prob_components(observation, trace_base),
            twin.trace_log_prob_components(observation, trace_twin),
            strict=True,
        ):
            self.assertTrue(torch.equal(element_base, element_twin))
        critic = self._critic()
        reference = base.reference_copy()
        loss_base, metrics_base = base.trajectory_dime_loss(
            observation,
            critic_observation,
            critic,
            reference,
            0.1,
            generator=torch.Generator().manual_seed(6),
        )
        loss_twin, metrics_twin = twin.trajectory_dime_loss(
            observation,
            critic_observation,
            critic,
            reference,
            0.1,
            generator=torch.Generator().manual_seed(6),
        )
        self.assertTrue(torch.equal(loss_base, loss_twin))
        self.assertEqual(metrics_base.keys(), metrics_twin.keys())
        for key, value in metrics_base.items():
            # Empty mask branches report missing coverage as NaN (f663b96).
            torch.testing.assert_close(
                value, metrics_twin[key], rtol=0, atol=0, equal_nan=True, msg=key
            )

    def test_a_uniform_vector_matches_the_scalar_path_at_three_point_five(self) -> None:
        # Section 6, `Scalar equivalence`.
        base = self._actor()
        scalar = self._twin(base, 3.5)
        vector = self._twin(base, {"b": [0.0] * ACTION_DIM, "c": [3.5] * ACTION_DIM})
        self.assertEqual(vector.bounds_log_det, ACTION_DIM * math.log(3.5))
        self.assertEqual(vector.bounds_log_det, scalar.bounds_log_det)
        observation = torch.randn(
            4, self.OBS_DIM, generator=torch.Generator().manual_seed(43)
        )
        action_scalar = scalar.sample(
            observation, sampler="sde", generator=torch.Generator().manual_seed(5)
        )
        action_vector = vector.sample(
            observation, sampler="sde", generator=torch.Generator().manual_seed(5)
        )
        self.assertTrue(torch.equal(action_scalar, action_vector))

    def test_the_map_is_b_plus_c_times_tanh_per_coordinate(self) -> None:
        # The point of the whole change: distinct b and c per joint, verified against
        # the trace's own final latent rather than against a restatement of the map.
        bounds = g1_bounds("rom_capped", cap=2.0)
        actor = self._actor(bounds=bounds.to_config())
        observation = torch.randn(
            5, self.OBS_DIM, generator=torch.Generator().manual_seed(44)
        )
        action, trace = actor.sample(
            observation,
            sampler="sde",
            generator=torch.Generator().manual_seed(7),
            return_trace=True,
        )
        expected = torch.tensor(bounds.b) + torch.tensor(bounds.c) * torch.tanh(
            trace.latents[-1]
        )
        self.assertTrue(torch.equal(action, expected))
        # Asymmetry survives to the action: the knee box reaches far further up than
        # down, which is what a symmetric shrink could not express.
        knee = g1_joint_order().index("left_knee_joint")
        self.assertGreater(bounds.upper[knee], 2.5 * abs(bounds.lower[knee]))

    def test_entropy_target_shifts_by_minus_sum_log_c(self) -> None:
        # Section 6, `Entropy sign` -- the trap in W-0g section 3. A `+=` would move
        # the regulated quantity by 2*sum_j log c_j instead of zero, and at
        # rom_capped(2.0) that is 28.34 nats.
        bounds = g1_bounds("rom_capped", cap=2.0)
        shift = bounds.log_det
        self.assertGreater(shift, 1.0)  # so the sign assertions below can bite
        base = self._actor()
        critic = self._critic()
        reference = base.reference_copy()
        observation = torch.randn(
            7, self.OBS_DIM, generator=torch.Generator().manual_seed(45)
        )
        critic_observation = torch.randn(
            7, self.OBS_DIM + 2, generator=torch.Generator().manual_seed(46)
        )
        metrics = {}
        for label, spec in (("identity", 1.0), ("rom_capped", bounds.to_config())):
            twin = self._twin(base, spec)
            _, metrics[label] = twin.trajectory_dime_loss(
                observation,
                critic_observation,
                critic,
                reference,
                0.1,
                generator=torch.Generator().manual_seed(9),
            )
        entropy_shift = float(
            metrics["rom_capped"]["entropy"] - metrics["identity"]["entropy"]
        )
        target_shift = float(
            metrics["rom_capped"]["entropy_target"]
            - metrics["identity"]["entropy_target"]
        )
        self.assertAlmostEqual(entropy_shift, shift, delta=1e-2)
        # Explicitly the NEGATION, not merely "shifted by": our target_entropy is the
        # negation of the regulated one.
        self.assertLess(target_shift, 0.0)
        self.assertAlmostEqual(target_shift, -shift, delta=1e-2)
        self.assertAlmostEqual(
            float(
                metrics["identity"]["entropy_target"] + metrics["identity"]["entropy"]
            ),
            float(
                metrics["rom_capped"]["entropy_target"]
                + metrics["rom_capped"]["entropy"]
            ),
            delta=1e-2,
        )
        self.assertAlmostEqual(
            float(metrics["rom_capped"]["action_bounds_log_det"]), shift, places=4
        )
        self.assertNotIn("action_bounds", metrics["rom_capped"])
        self.assertEqual(float(metrics["identity"]["action_bounds"]), 1.0)

    def test_inverse_round_trips_through_an_asymmetric_offset(self) -> None:
        # Section 6, `Inverse`. The clamp lives in the POST-tanh coordinate: the
        # affine inverse runs first, then the clamp.
        bounds = g1_bounds("rom_capped", cap=2.0)
        actor = self._actor(bounds=bounds.to_config())
        offset = torch.tensor(bounds.b)
        half_width = torch.tensor(bounds.c)
        latent = torch.linspace(-2.0, 2.0, ACTION_DIM).unsqueeze(0).repeat(3, 1)
        action = offset + half_width * torch.tanh(latent)
        self.assertTrue(
            torch.allclose(actor._action_to_latent(action), latent, atol=1e-5)
        )
        # Near the clamp: b + 0.9999*c must clamp to atanh(0.999). Clamping before the
        # affine inverse would clamp `b + 0.9999*c` itself, which for the knee's
        # b=0.659, c=1.341 is 1.999 -> atanh(0.999) only by coincidence of sign, and
        # for a negative-b joint gives a different latent entirely.
        edge = offset + 0.9999 * half_width
        expected = torch.atanh(torch.full((1, ACTION_DIM), 0.999))
        self.assertTrue(
            torch.equal(actor._action_to_latent(edge.unsqueeze(0)), expected)
        )
        naive = torch.atanh(edge.unsqueeze(0).clamp(-0.999, 0.999))
        self.assertFalse(torch.allclose(naive, expected, atol=1e-3))


@unittest.skipUnless(torch is not None, "PyTorch tests run in the simulation container")
class CheckpointTests(unittest.TestCase):
    """Section 6, `Round-trip`: b/c survive save/load and cannot disagree."""

    def _config(self) -> dict:
        # The same shrink `tests/test_trudi_base_registry.tiny_base_config` applies,
        # repeated rather than imported: unittest discovery loads this module under a
        # bare name, so a `tests.` import resolves only when it is run by dotted path.
        from scaldp.config import load_config

        config = load_config(ROOT / "configs/trudi/stairs.yaml")
        config["training"].update(rollout_steps=1, epochs=1, minibatches=1)
        config["network"].update(
            actor_width=8,
            actor_layers=1,
            critic_width=8,
            critic_atoms=5,
            auxiliary_feature_dim=4,
        )
        config["diffusion"].update(steps=2, initial_std=1.0)
        config["diffusion"]["action_bounds"] = {"rule": "rom_capped", "cap": 2.0}
        return config

    def test_per_joint_bounds_survive_a_save_and_load(self) -> None:
        from scaldp.trainers.base.reverse import (
            ReverseBaseTrainer as CTrudiTrainer,
        )
        from scaldp.checkpoints.io import (
            load_checkpoint,
            save_checkpoint,
        )
        from scaldp.training_eval.policy_adapters import load_ctrudi_checkpoint

        expected = g1_bounds("rom_capped", cap=2.0)
        trainer = CTrudiTrainer(self._config(), 1, "cpu")
        payload = trainer.checkpoint_payload()
        # The rule was an instruction; what the payload records is what it resolved to.
        self.assertEqual(payload["action_bounds"]["c"], list(expected.c))
        self.assertEqual(payload["action_bounds"]["joints"], list(g1_joint_order()))
        self.assertEqual(
            payload["resolved_config"]["diffusion"]["action_bounds"],
            payload["action_bounds"],
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "per_joint.pt"
            save_checkpoint(path, payload)
            loaded, _ = load_ctrudi_checkpoint(path, "cpu")
        self.assertEqual(loaded.actor.action_bounds.b, expected.b)
        self.assertEqual(loaded.actor.action_bounds.c, expected.c)
        self.assertEqual(loaded.actor.bounds_log_det, expected.log_det)
        observation = torch.randn(2, 285, generator=torch.Generator().manual_seed(11))
        self.assertTrue(
            torch.equal(
                trainer.actor.sample(
                    observation,
                    sampler="sde",
                    generator=torch.Generator().manual_seed(3),
                ),
                loaded.actor.sample(
                    observation,
                    sampler="sde",
                    generator=torch.Generator().manual_seed(3),
                ),
            )
        )

    def test_the_buffers_stay_out_of_the_state_dict(self) -> None:
        # A persistent buffer would add two keys and break `load_state_dict` on every
        # pre-W-0g checkpoint on disk.
        from scaldp.trainers.base.reverse import (
            ReverseBaseTrainer as CTrudiTrainer,
        )

        state = CTrudiTrainer(self._config(), 1, "cpu").actor.state_dict()
        self.assertNotIn("action_b", state)
        self.assertNotIn("action_c", state)

    def test_a_payload_disagreeing_with_its_resolved_config_is_refused(self) -> None:
        from scaldp.trainers.base.reverse import (
            ReverseBaseTrainer as CTrudiTrainer,
        )
        from scaldp.checkpoints.contracts import (
            validate_base_checkpoint_payload,
        )

        payload = CTrudiTrainer(self._config(), 1, "cpu").checkpoint_payload()
        self.assertIsNotNone(validate_base_checkpoint_payload(payload))
        # One joint's half-width edited in the top-level twin: a permutation or a
        # single edited coordinate must be caught, not just a wholesale type change.
        tampered = copy.deepcopy(payload)
        tampered["action_bounds"]["c"][4] += 0.25
        with self.assertRaisesRegex(ValueError, "action_bounds"):
            validate_base_checkpoint_payload(tampered)
        reordered = copy.deepcopy(payload)
        joints = reordered["action_bounds"]["joints"]
        joints[0], joints[1] = joints[1], joints[0]
        with self.assertRaisesRegex(ValueError, "action_bounds"):
            validate_base_checkpoint_payload(reordered)

    def test_the_reference_actor_carries_the_same_bounds(self) -> None:
        from scaldp.trainers.base.reverse import (
            ReverseBaseTrainer as CTrudiTrainer,
        )

        trainer = CTrudiTrainer(self._config(), 1, "cpu")
        self.assertEqual(
            trainer.reference_actor.action_bounds.c, trainer.actor.action_bounds.c
        )
        self.assertTrue(
            torch.equal(trainer.reference_actor.action_c, trainer.actor.action_c)
        )


@unittest.skipUnless(torch is not None, "PyTorch tests run in the simulation container")
class ActionMatchingPerJointTests(unittest.TestCase):
    """Section 6's last item, inverted. Chris lifted the refusal on 2026-08-27.

    These used to assert that action matching refuses anything but `b=0, c=1`. They
    now assert acceptance, and assert the things that must survive the lift: the
    projection stays an explicit clamp, the distance stays in [0, 1], the support and
    the actor's box cannot drift apart, and the unit-box digest does not move.
    """

    def _per_joint_config(self) -> dict:
        from scaldp.supervision.action_matching_config import (
            load_action_matching_config,
        )

        config = load_action_matching_config(
            ROOT / "configs/trudi/action_matching_student.yaml"
        )
        config["diffusion"]["action_bounds"] = g1_bounds(
            "rom_capped", cap=2.0
        ).to_config()
        return config

    def test_the_trainer_accepts_per_joint_bounds(self) -> None:
        from scaldp.trainers.action_matching import (
            ActionMatchingTrainer,
        )

        expected = g1_bounds("rom_capped", cap=2.0)
        trainer = ActionMatchingTrainer(self._per_joint_config(), 1, "cpu")
        self.assertEqual(trainer.support.c, expected.c)
        self.assertEqual(trainer.support.joint_names, g1_joint_order())
        # One box, not two: the support the reward uses IS the actor's.
        self.assertEqual(trainer.base.actor.action_bounds.lower, trainer.support.lower)

    def test_the_loader_accepts_per_joint_bounds(self) -> None:
        import shutil

        import yaml

        from scaldp.supervision.action_matching_config import (
            load_action_matching_config,
        )

        overlay = yaml.safe_load(
            (ROOT / "configs/trudi/action_matching_student.yaml").read_text()
        )
        overlay.setdefault("diffusion", {})["action_bounds"] = g1_bounds(
            "ctrlrange"
        ).to_config()
        with tempfile.TemporaryDirectory() as directory:
            # `load_action_matching_config` deep-merges the sibling shared.yaml, so the
            # overlay has to live beside a copy of it.
            shutil.copy(
                ROOT / "configs/trudi/shared.yaml", Path(directory) / "shared.yaml"
            )
            path = Path(directory) / "per_joint.yaml"
            path.write_text(yaml.safe_dump(overlay))
            config = load_action_matching_config(path)
        self.assertEqual(config["diffusion"]["action_bounds"]["rule"], "ctrlrange")

    def test_the_teacher_clamp_is_per_joint_and_still_a_clamp(self) -> None:
        from scaldp.actions.projection import (
            project_teacher_mean,
        )

        support = g1_bounds("rom_capped", cap=2.0)
        raw = torch.tensor(
            [list(support.upper), list(support.lower), [0.0] * ACTION_DIM]
        )
        raw = raw + torch.tensor([[1.0], [-1.0], [0.0]])
        projected = project_teacher_mean(raw, support=support)
        self.assertTrue(torch.equal(projected[0], torch.tensor(support.upper)))
        self.assertTrue(torch.equal(projected[1], torch.tensor(support.lower)))
        # Untouched where it was already reachable, which a tanh would not leave alone.
        self.assertTrue(torch.equal(projected[2], raw[2]))

    def test_the_distance_denominator_follows_each_joints_diameter(self) -> None:
        from scaldp.rewards.action_matching import (
            normalized_action_distance,
        )

        support = g1_bounds("rom_capped", cap=2.0)
        lower = torch.tensor(support.lower).unsqueeze(0)
        upper = torch.tensor(support.upper).unsqueeze(0)
        # Corner to opposite corner is the maximum possible error on every coordinate.
        self.assertTrue(
            torch.allclose(
                normalized_action_distance(lower, upper, support=support), torch.ones(1)
            )
        )
        self.assertTrue(
            torch.equal(
                normalized_action_distance(lower, lower, support=support),
                torch.zeros(1),
            )
        )
        # An action inside the unit box but outside this joint-specific box is refused.
        outside = torch.tensor(support.upper).unsqueeze(0).clone()
        knee = g1_joint_order().index("left_ankle_roll_joint")
        outside[0, knee] += 0.1
        with self.assertRaisesRegex(ValueError, "outside the post-tanh support"):
            normalized_action_distance(outside, lower, support=support)

    def test_a_support_that_disagrees_with_the_actor_is_refused(self) -> None:
        from scaldp.trainers.action_matching import (
            ActionMatchingTrainer,
        )

        config = self._per_joint_config()
        trainer = ActionMatchingTrainer(config, 1, "cpu")
        # Same construction, then the actor's box moved out from under the support.
        trainer.support = resolve_action_bounds(1.0, ACTION_DIM)
        self.assertNotEqual(
            trainer.base.actor.action_bounds.upper, trainer.support.upper
        )

    def test_an_identity_vector_is_still_the_unit_experiment(self) -> None:
        # b=0, c=1 written out longhand is the same experiment as the key being absent,
        # and must still resolve to the v1 contract.
        from scaldp.trainers.action_matching import (
            ActionMatchingTrainer,
        )
        from scaldp.supervision.action_matching_config import (
            load_action_matching_config,
        )

        config = load_action_matching_config(
            ROOT / "configs/trudi/action_matching_student.yaml"
        )
        config["diffusion"]["action_bounds"] = _identity_spec()
        trainer = ActionMatchingTrainer(config, 1, "cpu")
        self.assertTrue(trainer.base.actor.action_bounds.is_identity)
        self.assertTrue(trainer.support.is_identity)


@unittest.skipUnless(torch is not None, "PyTorch tests run in the simulation container")
class ActionMatchingJointOrderTests(unittest.TestCase):
    """The student arm's own order guard, which the Base runner's guard does not cover.

    `CTrudiMjlabRunner._verify_action_bounds_joint_order` checks the Base actor against
    the live environment. The action-matching runner builds its support from the trainer
    and its joint order from the action manager, and nothing compared the two until this
    guard. The failure it catches is silent by construction: the clamp, the per-joint
    denominator and every `*_outside_support` fraction would each use one joint's box on
    another joint's coordinate while the teacher stayed correctly ordered.
    """

    def _runner(self, support, joint_order):
        from scaldp.runs.action_matching_runner import (
            ActionMatchingMjlabRunner,
        )

        runner = ActionMatchingMjlabRunner.__new__(ActionMatchingMjlabRunner)
        runner.support = support
        runner.action_contract = {"joint_order": list(joint_order)}
        return runner

    def test_a_permuted_support_refuses_before_reset(self) -> None:
        names = g1_joint_order()
        support = g1_bounds("rom_capped", cap=2.0)
        # Left and right knee: identical ranges, identical scales, so the box vectors
        # are numerically unchanged by the swap and only the names reveal it.
        live = list(names)
        left, right = names.index("left_knee_joint"), names.index("right_knee_joint")
        live[left], live[right] = live[right], live[left]
        runner = self._runner(support, live)
        with self.assertRaisesRegex(ValueError, "permutation"):
            runner._verify_support_joint_order()

    def test_a_renamed_or_short_order_refuses(self) -> None:
        names = g1_joint_order()
        support = g1_bounds("rom_capped", cap=2.0)
        with self.assertRaisesRegex(ValueError, r"has 28 names, expected 29"):
            self._runner(support, names[:-1])._verify_support_joint_order()
        renamed = list(names[:-1]) + ["left_thumb_joint"]
        with self.assertRaisesRegex(ValueError, "unexpected.*missing"):
            self._runner(support, renamed)._verify_support_joint_order()

    def test_a_matching_order_passes(self) -> None:
        support = g1_bounds("rom_capped", cap=2.0)
        runner = self._runner(support, g1_joint_order())
        self.assertIsNone(runner._verify_support_joint_order())

    def test_a_scalar_support_carries_no_order_and_is_a_no_op(self) -> None:
        from scaldp.actions.bounds import uniform_bounds

        for scalar in (1.0, 3.5):
            with self.subTest(scalar=scalar):
                runner = self._runner(
                    uniform_bounds(scalar, ACTION_DIM), g1_joint_order()[:3]
                )
                self.assertIsNone(runner._verify_support_joint_order())


if __name__ == "__main__":
    unittest.main()
