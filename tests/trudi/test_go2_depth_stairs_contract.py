"""Single-family admission and contract for the stairs depth Base task."""

import copy
import unittest
from pathlib import Path

from scaldp.config import (
    NON_G1_TASKS,
    ROUTED_MIXED_TASKS,
    TASKS,
    load_config,
    validate_config,
)
from scaldp.tasks import TASK_SPECS, get_task_spec

ROOT = Path(__file__).resolve().parents[2]
TASK = "Unitree-Go2-Stairs-G1Cmd-Depth"
MIXED = "Unitree-Go2-Rough-G1Cmd-Depth"


def depth_stairs_config():
    config = load_config(ROOT / "configs/trudi/candidate_a_go2_stairs_kd.yaml")
    config["task_id"] = TASK
    config["contract"].update(
        actor_observation_dim=47,
        critic_observation_dim=1222,
        observation_schema_version=2,
        teacher_observation_dim=5093,
        teacher_kind="actor_camera",
        forward_scan_rays=961,
        camera_shape=[1, 58, 87],
    )
    config["perception"] = {
        "sensor": "front_depth",
        "near": 0.3,
        "far": 3.0,
        "fovy": 58.0,
        "latency_steps": 7,
        "parent_body": "robot/base_link",
        "pos": [0.350, 0.0, 0.100],
        "quat": [0.6472, 0.2848, -0.2848, -0.6472],
        "storage_dtype": "float32",
        "camera_noise": {
            "kind": "gaussian",
            "units": "normalized",
            "mean": 0.0,
            "std": 0.0115470054,
        },
        "camera_clip": [-0.5, 0.5],
    }
    return config


class DepthStairsContractTests(unittest.TestCase):
    def test_exact_task_spec_and_single_family_training_view(self):
        spec = get_task_spec(TASK)
        self.assertEqual(
            (spec.robot, spec.family, spec.mode, spec.contract),
            ("go2", "stairs", "", (47, 1222, 12)),
        )
        self.assertEqual(
            (
                spec.control_frequency_hz,
                spec.analysis_profile,
                spec.camera_shape,
                spec.teacher_obs_dim,
                spec.actor_transport_dim,
                spec.observation_schema_version,
                spec.teacher_kind,
            ),
            (50, "go2_depth_velocity_v2", (1, 58, 87), 5093, 5093, 2, "actor_camera"),
        )
        self.assertTrue(spec.campaign_task)
        # Admitted for H1a stairs action matching (Chris, 2026-10-17, Q2 option A).
        self.assertTrue(spec.action_matching)
        self.assertTrue(spec.supports_bridged_eval)
        self.assertEqual(
            (
                spec.action_term,
                spec.eval_lateral_command,
                spec.eval_actor_scan_unoise,
                spec.play_grid,
                spec.train_grid,
            ),
            ("joint_pos", (0.0, 0.0), None, (5, 5), (10, 20)),
        )
        self.assertEqual((TASKS[TASK], NON_G1_TASKS[TASK]), ("stairs", "stairs"))
        self.assertNotIn(TASK, ROUTED_MIXED_TASKS)
        self.assertEqual(
            {key for key, row in TASK_SPECS.items() if row.camera_shape is not None},
            {MIXED, TASK, "Unitree-Go2-Stairs-G1Cmd-Depth-Privileged"},
        )

    def test_single_family_base_config_is_admitted_and_contract_is_strict(self):
        config = depth_stairs_config()
        validate_config(config)
        for path, value, message in (
            (("terrain_family",), "mixed", "task_id and terrain_family disagree"),
            (
                ("contract", "actor_observation_dim"),
                48,
                "depth contract.actor_observation_dim",
            ),
            (("contract", "camera_shape"), [1, 58, 86], "depth contract.camera_shape"),
            (
                ("contract", "observation_schema_version"),
                1,
                "observation_schema_version",
            ),
            (("contract", "teacher_kind"), "scan", "teacher_kind"),
            (("contract", "forward_scan_rays"), 960, "forward_scan_rays"),
        ):
            invalid = copy.deepcopy(config)
            target = invalid
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, message):
                validate_config(invalid)

    def test_depth_only_diagnostic_and_monitor_guards_apply(self):
        for block, value in (
            ("training", True),
            ("monitor_current", {"enabled": True}),
        ):
            invalid = depth_stairs_config()
            if block == "training":
                invalid[block]["diagnostic_value_heads"] = value
            else:
                invalid[block] = value
            with (
                self.subTest(block=block),
                self.assertRaisesRegex(ValueError, "depth tasks"),
            ):
                validate_config(invalid)

    def test_mixed_depth_requires_an_explicit_teacher_free_recipe(self):
        config = load_config(
            ROOT / "configs/trudi/candidate_a_go2_depth_mixed_zero_kd.yaml"
        )
        config["terrain"].pop("families")
        with self.assertRaisesRegex(
            ValueError, "teacher-free mixed runs require terrain.families"
        ):
            validate_config(config)
