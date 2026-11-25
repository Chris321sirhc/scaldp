"""Go2 env-side teacherbox (H-E32): the ratified rule on Go2 demand, with G1 pinned.

Three things are pinned here. The G1 derivation still reproduces byte-identically
after the robot-generic refactor (with one recorded exception: the `source`
provenance strings of the env-side record, whose inputs moved and one of which was
replaced after the record was generated on 2026-09-21 -- the derived payload is
identical to the bit). The Go2 records obey Chris's ratified rule exactly as
arithmetically re-derived from their own pooled demand. And the Go2 env-side map
reproduces the policy-side box to float64 round-off, the property arm C exists for.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
import yaml

from scripts.tools.envside_box import build_record
from scripts.tools.teacher_box import derive, teacher_box
from scaldp.actions.bounds import (
    go2_action_scale,
    go2_bounds,
    go2_ctrlrange_headroom,
    go2_default_joint_pos,
    go2_joint_order,
)
from scaldp.tasks import get_robot_spec, get_task_spec

ROOT = Path(__file__).resolve().parents[2]
G1_BOX = ROOT / "configs/campaigns/derived/stairs_teacher_box_2026-09-14.json"
G1_ENVSIDE = (
    ROOT / "configs/campaigns/derived/stairs_teacher_box_envside_2026-09-21.json"
)
GO2_BOX = (
    ROOT / "configs/campaigns/derived/go2_stairs_g1cmd_teacher_box_2026-09-25.json"
)
GO2_ENVSIDE = (
    ROOT
    / "configs/campaigns/derived/go2_stairs_g1cmd_teacher_box_envside_2026-09-25.json"
)

# The three source strings the 2026-09-21 G1 record carries about inputs that have
# since moved or been replaced. Every derived field is byte-identical; see the
# lane report. The box input itself still hashes to its recorded digest.
G1_SOURCE_DRIFT = {"box", "arm_b_overlay", "arm_b_overlay_sha256"}


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _reports_from_demand(demand: dict, names: list) -> list:
    """One synthetic measurement report carrying the record's pooled p1/p99.

    The pooled demand is what the derivation consumes (min p1, max p99 over the
    conditions has already been taken), so a single report of those values
    re-derives the record exactly -- and does it without the raw rollouts, which
    are gitignored local evidence.
    """
    return [
        {
            "action_statistics": {
                "per_joint": [
                    {"joint": name, "p1": demand[name][0], "p99": demand[name][1]}
                    for name in names
                ]
            }
        }
    ]


class G1OutputPinTests(unittest.TestCase):
    """The robot-generic refactor must not move any G1 output."""

    def test_the_g1_box_regenerates_from_its_pooled_demand(self) -> None:
        record = _load(G1_BOX)
        names = list(record["action_bounds"]["joints"])
        regenerated = derive(_reports_from_demand(record["demand"], names), robot="g1")
        self.assertEqual(regenerated["action_bounds"], record["action_bounds"])
        self.assertEqual(regenerated["log_det"], record["log_det"])
        self.assertEqual(regenerated["demand"], record["demand"])

    def test_the_g1_envside_record_regenerates_except_the_moved_input_strings(
        self,
    ) -> None:
        record = build_record("g1")
        on_disk = _load(G1_ENVSIDE)
        self.assertEqual(list(record.keys()), list(on_disk.keys()))
        for key in on_disk:
            if key == "source":
                self.assertEqual(set(on_disk[key]) - set(record[key]), set())
                differing = {
                    k for k in on_disk[key] if record[key][k] != on_disk[key][k]
                }
                self.assertEqual(differing, G1_SOURCE_DRIFT, differing)
            else:
                self.assertEqual(record[key], on_disk[key], key)

    def test_the_g1_box_input_still_hashes_to_its_recorded_digest(self) -> None:
        on_disk = _load(G1_ENVSIDE)
        digest = hashlib.sha256(G1_BOX.read_bytes()).hexdigest()
        self.assertEqual(on_disk["source"]["box_sha256"], digest)
        self.assertEqual(build_record("g1")["source"]["box_sha256"], digest)


class Go2RatifiedRuleTests(unittest.TestCase):
    """Chris's rule, unchanged: pool, widen 0.2 x span per side, floor at 1, cap at ctrlrange."""

    def setUp(self) -> None:
        self.record = _load(GO2_BOX)
        self.names = list(self.record["action_bounds"]["joints"])
        self.ctrl = go2_bounds("ctrlrange")

    def test_the_go2_box_regenerates_from_its_pooled_demand(self) -> None:
        regenerated = derive(
            _reports_from_demand(self.record["demand"], self.names), robot="go2"
        )
        self.assertEqual(regenerated["action_bounds"], self.record["action_bounds"])
        self.assertEqual(regenerated["log_det"], self.record["log_det"])
        self.assertEqual(regenerated["demand"], self.record["demand"])

    def test_the_rule_parameters_are_the_ratified_ones(self) -> None:
        self.assertEqual(
            self.record["rule"],
            {
                "margin": 0.2,
                "floor": 1.0,
                "cap": "ctrlrange",
                "pool": "min p1, max p99",
            },
        )

    def test_every_joint_matches_the_ratified_formula(self) -> None:
        for index, name in enumerate(self.names):
            p1, p99 = self.record["demand"][name]
            low, high = teacher_box(
                p1, p99, self.ctrl.lower[index], self.ctrl.upper[index]
            )
            half = self.record["action_bounds"]["c"][index]
            centre = self.record["action_bounds"]["b"][index]
            # The record stores (b, c) = the box half-sum and half-difference; the
            # reconstruction b-c, b+c is subject to one rounding, so the pin is on
            # the stored representation, exactly as `derive` computes it.
            self.assertEqual(centre, 0.5 * (high + low), name)
            self.assertEqual(half, 0.5 * (high - low), name)

    def test_the_box_never_passes_the_ctrlrange_and_never_narrows_below_identity(
        self,
    ) -> None:
        for index in range(len(self.names)):
            half = self.record["action_bounds"]["c"][index]
            centre = self.record["action_bounds"]["b"][index]
            self.assertGreaterEqual(centre - half, self.ctrl.lower[index] - 1e-12)
            self.assertLessEqual(centre + half, self.ctrl.upper[index] + 1e-12)
            self.assertLessEqual(centre - half, -1.0 + 1e-12)
            self.assertGreaterEqual(centre + half, 1.0 - 1e-12)

    def test_log_det_is_the_sum_of_log_half_widths(self) -> None:
        self.assertEqual(
            self.record["log_det"],
            math.fsum(math.log(value) for value in self.record["action_bounds"]["c"]),
        )


class Go2RecordShapeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.record = _load(GO2_BOX)

    def test_joints_are_the_go2_mjcf_order(self) -> None:
        self.assertEqual(
            self.record["action_bounds"]["joints"], list(go2_joint_order())
        )
        self.assertEqual(
            self.record["action_bounds"]["joints"],
            list(get_robot_spec("go2").leg_joints),
        )

    def test_measurements_are_the_two_condition_rollouts_with_hashes(self) -> None:
        self.assertEqual(
            sorted(self.record["measurements"]),
            [
                "logs/action-distribution/2026-09-25-go2-stairs-teacher/play_headline.json",
                "logs/action-distribution/2026-09-25-go2-stairs-teacher/training_bridge.json",
            ],
        )
        for digest in self.record["measurements"].values():
            self.assertEqual(len(digest), 64)
            int(digest, 16)


class Go2EnvSideTests(unittest.TestCase):
    def setUp(self) -> None:
        self.record = _load(GO2_ENVSIDE)
        self.box = _load(GO2_BOX)

    def test_the_envside_record_is_the_go2_teacherbox(self) -> None:
        self.assertEqual(self.record["task_id"], "Unitree-Go2-Stairs-G1Cmd-TeacherBox")
        self.assertEqual(self.record["policy_log_det"], 0.0)
        self.assertEqual(self.record["action_scale"], 0.25)
        self.assertEqual(self.record["joints"], self.box["action_bounds"]["joints"])
        self.assertEqual(self.record["b"], self.box["action_bounds"]["b"])
        self.assertEqual(self.record["c"], self.box["action_bounds"]["c"])
        self.assertEqual(
            self.record["source"]["policy_side_log_det"], self.box["log_det"]
        )

    def test_envside_equals_policy_side_to_1e_12(self) -> None:
        base_scale = dict(zip(self.record["joints"], self.record["base_scale"]))
        q0 = dict(zip(self.record["joints"], self.record["q0"]))
        samples = [-1.0 + 2.0 * i / 20000 for i in range(20001)]
        worst = 0.0
        for name, b_j, c_j in zip(
            self.record["joints"], self.record["b"], self.record["c"]
        ):
            for t in samples:
                policy_side = q0[name] + base_scale[name] * (b_j + c_j * t)
                env_side = self.record["offset"][name] + self.record["scale"][name] * t
                worst = max(worst, abs(policy_side - env_side))
        self.assertLessEqual(worst, 1e-12, worst)

    def test_envside_equals_policy_side_to_float64_round_off(self) -> None:
        # The same identity as above, stated as the target equality the task must
        # deliver: the deepest deviation over the tanh range is float64 round-off.
        self.assertLessEqual(self.record["identity_check"]["max_abs_error"], 1e-15)

    def test_the_record_reads_the_generated_box_file(self) -> None:
        self.assertEqual(self.record["generator"], "scripts/derive_envside_box.py")
        self.assertEqual(
            self.record["source"]["box"],
            "configs/campaigns/derived/go2_stairs_g1cmd_teacher_box_2026-09-25.json",
        )
        digest = hashlib.sha256(GO2_BOX.read_bytes()).hexdigest()
        self.assertEqual(self.record["source"]["box_sha256"], digest)

    def test_generator_is_reproducible_byte_identically(self) -> None:
        regenerated = json.dumps(build_record("go2"), indent=2) + "\n"
        self.assertEqual(regenerated, GO2_ENVSIDE.read_text(encoding="utf-8"))

    def test_base_scale_and_q0_are_the_go2_robot_facts(self) -> None:
        names = go2_joint_order()
        self.assertEqual(
            dict(zip(self.record["joints"], self.record["base_scale"])),
            go2_action_scale(names),
        )
        self.assertEqual(
            dict(zip(self.record["joints"], self.record["q0"])),
            go2_default_joint_pos(names),
        )


class Go2RobotFactsTests(unittest.TestCase):
    def test_the_action_scale_is_the_flat_quarter_radian(self) -> None:
        self.assertEqual(set(go2_action_scale(go2_joint_order()).values()), {0.25})

    def test_the_ctrlrange_headroom_is_effort_over_stiffness_in_action_units(
        self,
    ) -> None:
        headroom = go2_ctrlrange_headroom(go2_joint_order())
        for name, value in headroom.items():
            expected = 4.5 if name.endswith("calf_joint") else 4.7
            self.assertEqual(value, expected, name)

    def test_the_ctrlrange_reach_is_the_hard_range_plus_effort_over_stiffness(
        self,
    ) -> None:
        from scaldp.actions.bounds import go2_joint_table

        bounds = go2_bounds("ctrlrange")
        for index, (name, lower, upper) in enumerate(go2_joint_table()):
            head = go2_ctrlrange_headroom((name,))[name]
            scale = go2_action_scale((name,))[name]
            q0 = go2_default_joint_pos((name,))[name]
            self.assertAlmostEqual(
                bounds.lower[index], ((lower - head * scale) - q0) / scale, places=12
            )
            self.assertAlmostEqual(
                bounds.upper[index], ((upper + head * scale) - q0) / scale, places=12
            )


class Go2TaskRowTests(unittest.TestCase):
    """The registry row: the measured contract, and action_matching as on the bare row."""

    def test_the_row_carries_the_measured_contract(self) -> None:
        spec = get_task_spec("Unitree-Go2-Stairs-G1Cmd-TeacherBox")
        self.assertEqual(spec.contract, (234, 261, 12))
        self.assertEqual(spec.control_frequency_hz, 50)
        self.assertEqual(spec.robot, "go2")
        self.assertEqual(spec.family, "stairs")
        self.assertEqual(spec.mode, "")

    def test_action_matching_is_enabled_as_on_the_bare_row(self) -> None:
        variant = get_task_spec("Unitree-Go2-Stairs-G1Cmd-TeacherBox")
        bare = get_task_spec("Unitree-Go2-Stairs-G1Cmd")
        self.assertTrue(variant.action_matching)
        self.assertEqual(variant.action_matching, bare.action_matching)
        self.assertEqual(variant.supports_bridged_eval, bare.supports_bridged_eval)
        self.assertEqual(variant.eval_lateral_command, bare.eval_lateral_command)
        self.assertEqual(variant.eval_actor_scan_unoise, bare.eval_actor_scan_unoise)

    def test_it_is_an_action_variant_of_stairs(self) -> None:
        from scaldp.tasks import ACTION_VARIANT_TASKS

        self.assertEqual(
            ACTION_VARIANT_TASKS["Unitree-Go2-Stairs-G1Cmd-TeacherBox"], "stairs"
        )

    def test_the_base_overlay_is_identity_in_policy_space(self) -> None:
        overlay = yaml.safe_load(
            (ROOT / "configs/trudi/go2/stairs_g1cmd_teacherbox.yaml").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(overlay["task_id"], "Unitree-Go2-Stairs-G1Cmd-TeacherBox")
        self.assertEqual(overlay["diffusion"]["action_bounds"], 1.0)
        self.assertEqual(overlay["terrain_family"], "stairs")

    def test_the_smoke_campaigns_repeat_their_overlays(self) -> None:
        pairs = (
            (
                ROOT / "configs/trudi/go2/stairs_g1cmd_teacherbox.yaml",
                ROOT / "configs/campaigns/2026-09-25-go2-teacherbox-base-smoke.yaml",
                (
                    "task_id",
                    "terrain_family",
                    "contract",
                    "diffusion",
                    "monitor_current",
                ),
            ),
            (
                ROOT / "configs/trudi/go2/action_matching_stairs_g1cmd_teacherbox.yaml",
                ROOT / "configs/campaigns/2026-09-25-go2-teacherbox-student-smoke.yaml",
                (
                    "task_id",
                    "algorithm_profile",
                    "teacher_manifest",
                    "contract",
                    "action_matching",
                    "terrain",
                    "student",
                    "monitor_current",
                ),
            ),
        )
        for overlay_path, smoke_path, keys in pairs:
            overlay = yaml.safe_load(overlay_path.read_text(encoding="utf-8"))
            smoke = yaml.safe_load(smoke_path.read_text(encoding="utf-8"))
            for key in keys:
                with self.subTest(overlay=overlay_path.name, key=key):
                    self.assertEqual(smoke[key], overlay[key])

    def test_the_student_slice_runs_the_task_it_was_trained_in(self) -> None:
        overlay = yaml.safe_load(
            (
                ROOT / "configs/trudi/go2/action_matching_stairs_g1cmd_teacherbox.yaml"
            ).read_text(encoding="utf-8")
        )
        self.assertEqual(
            overlay["evaluation"]["stairs_slice"]["task_id"],
            "Unitree-Go2-Stairs-G1Cmd-TeacherBox",
        )


@unittest.skipIf(
    importlib.util.find_spec("mjlab") is None, "resolving task configs needs mjlab"
)
class Go2TeacherBoxTaskTests(unittest.TestCase):
    """The submodule task: the box in the action term, and the refusal contract."""

    TASK_ID = "Unitree-Go2-Stairs-G1Cmd-TeacherBox"

    def setUp(self) -> None:
        self.record = _load(GO2_ENVSIDE)

    def test_the_task_registers_with_the_box_in_the_action_term(self) -> None:
        import src.tasks  # noqa: F401  registers every Go2 task, arm C included
        from mjlab.tasks.registry import list_tasks, load_env_cfg

        self.assertIn(self.TASK_ID, list_tasks())
        action = load_env_cfg(self.TASK_ID).actions["joint_pos"]
        self.assertIs(action.use_default_offset, False)
        self.assertAlmostEqual(
            action.scale["FL_calf_joint"], self.record["scale"]["FL_calf_joint"]
        )
        self.assertAlmostEqual(
            action.offset["FL_calf_joint"], self.record["offset"]["FL_calf_joint"]
        )
        base = load_env_cfg("Unitree-Go2-Stairs-G1Cmd").actions["joint_pos"]
        self.assertIs(base.use_default_offset, True)
        self.assertEqual(base.offset, 0.0)

    def test_the_record_refuses_a_scale_or_keyframe_drift(self) -> None:
        from src.tasks.velocity.config.go2 import envside_box

        for field in ("base_scale", "q0"):
            doctored = dict(self.record)
            changed = list(self.record[field])
            changed[3] = changed[3] + 0.3
            doctored[field] = changed
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "box.json"
                path.write_text(json.dumps(doctored), encoding="utf-8")
                with self.assertRaises(ValueError):
                    envside_box.load_box(path)

    def test_the_record_refuses_a_foreign_task_id(self) -> None:
        from src.tasks.velocity.config.go2 import envside_box

        doctored = dict(self.record)
        doctored["task_id"] = "Unitree-Go2-Stairs-G1Cmd"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "box.json"
            path.write_text(json.dumps(doctored), encoding="utf-8")
            with self.assertRaises(ValueError):
                envside_box.load_box(path)

    def test_go2_reference_facts_match_the_submodule(self) -> None:
        from scaldp.actions.bounds import verify_go2_reference

        self.assertIsNone(verify_go2_reference())


class TeacherBoxMatchingTargetTests(unittest.TestCase):
    """H-E32 (the control plane's choice): matching targets in box coordinates.

    On an env-side teacherbox task the frozen teacher emits bare-unit means while
    the student matches in the env's box coordinates, so the raw mean is mapped
    `a_box = (a_bare - b) / c` from the task's generated record before the
    clamp projection. Bare tasks and the identity box must be byte-identical to
    the targets every G1 path always had.
    """

    RAW = (
        (0.0, 1.0, -1.0, 0.5),
        (3.7, -2.2, 0.125, -0.75),
        (10.0, -8.5, 2.46875, -1.0),
        (0.99999994, -0.99999994, 123.456, -321.0),
    )

    def _raw(self) -> "torch.Tensor":
        return torch.tensor(self.RAW, dtype=torch.float32)

    def test_a_bare_task_passes_the_targets_through_unchanged(self) -> None:
        from scaldp.actions.projection import (
            teacher_box_coordinates,
        )

        for task_id in (
            "Unitree-G1-Rough",
            "Unitree-G1-Stairs",
            "Unitree-Go2-Stairs-G1Cmd",
        ):
            raw = self._raw()
            mapped = teacher_box_coordinates(raw, box=None)
            self.assertIs(mapped, raw, task_id)

    def test_an_identity_box_targets_are_byte_identical(self) -> None:
        from scaldp.actions.projection import (
            teacher_box_coordinates,
        )

        raw = self._raw()
        identity = (
            torch.zeros(raw.shape[-1], dtype=torch.float64),
            torch.ones(raw.shape[-1], dtype=torch.float64),
        )
        mapped = teacher_box_coordinates(raw, box=identity)
        self.assertEqual(mapped.dtype, raw.dtype)
        self.assertTrue(torch.equal(mapped, raw), (mapped, raw))

    def test_the_teacherbox_target_equals_the_in_box_teacher_action(self) -> None:
        from scaldp.actions.projection import (
            envside_box_coefficients,
            teacher_box_coordinates,
        )

        record = _load(GO2_BOX)
        box = envside_box_coefficients(
            "Unitree-Go2-Stairs-G1Cmd-TeacherBox", action_dim=12, repo_root=ROOT
        )
        self.assertIsNotNone(box)
        raw = torch.linspace(-8.0, 8.0, 12, dtype=torch.float32).reshape(1, 12)
        mapped = teacher_box_coordinates(raw, box=box)
        # Step 5's --box-record mapping: the same inverse box, read from the same
        # committed record, float64 then cast (scripts/go2_teacher_demand.py).
        b = torch.tensor(record["action_bounds"]["b"], dtype=torch.float64)
        c = torch.tensor(record["action_bounds"]["c"], dtype=torch.float64)
        expected = ((raw.to(torch.float64) - b) / c).to(torch.float32)
        self.assertTrue(torch.equal(mapped, expected), (mapped, expected))
        self.assertFalse(torch.equal(mapped, raw))

    def test_the_g1_teacherbox_record_maps_the_same_way(self) -> None:
        from scaldp.actions.projection import (
            ENVSIDE_BOX_RECORDS,
        )
        from scaldp.actions.projection import (
            envside_box_coefficients,
        )

        for task_id, record_path in ENVSIDE_BOX_RECORDS.items():
            with self.subTest(task_id=task_id):
                record = _load(ROOT / record_path)
                self.assertEqual(record["task_id"], task_id)
                action_dim = len(record["joints"])
                box = envside_box_coefficients(
                    task_id, action_dim=action_dim, repo_root=ROOT
                )
                assert box is not None
                b, c = box
                self.assertEqual(tuple(b.shape), (action_dim,))
                self.assertTrue(bool((c > 0).all()))
                with self.assertRaises(ValueError):
                    envside_box_coefficients(
                        task_id, action_dim=action_dim + 1, repo_root=ROOT
                    )

    def test_the_runner_maps_before_the_projection(self) -> None:
        source = (ROOT / "src/scaldp/runs/action_matching_runner.py").read_text(
            encoding="utf-8"
        )
        self.assertIn(
            "teacher_box_coordinates(raw_teacher, box=self.teacher_box)", source
        )
        self.assertLess(
            source.index("teacher_box_coordinates(raw_teacher, box=self.teacher_box)"),
            source.index("project_teacher_mean(raw_teacher"),
        )


if __name__ == "__main__":
    unittest.main()
