"""Arm C env-side teacherbox: the env action term reproduces the policy-side box.

The whole point of arm C is that `q0 + scale*(b + c*t)` and `(q0 + scale*b) + (scale*c)*t`
are the same joint target. These tests pin that identity to 1e-12 against the arm-B overlay,
pin the generated file, and (where mjlab imports) check the sibling task registers with the
box in the action term while `Unitree-G1-Stairs` stays untouched.
"""

from __future__ import annotations

import importlib.util
import json
import unittest
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
BOX_JSON = (
    REPO_ROOT / "configs/campaigns/derived/stairs_teacher_box_envside_2026-09-21.json"
)
ARM_B_OVERLAY = (
    REPO_ROOT / "configs/campaigns/2026-09-14-box-arms-250m-teacherbox-tanhrate.yaml"
)
ARM_C_OVERLAY = REPO_ROOT / "configs/trudi/stairs_teacherbox_envside500m.yaml"
TASK_ID = "Unitree-G1-Stairs-TeacherBox"


def _load_box() -> dict:
    return json.loads(BOX_JSON.read_text(encoding="utf-8"))


class EnvSideBoxTests(unittest.TestCase):
    def test_generated_file_is_the_teacherbox(self) -> None:
        box = _load_box()
        self.assertEqual(box["task_id"], TASK_ID)
        self.assertEqual(box["policy_log_det"], 0.0)
        arm_b = yaml.safe_load(ARM_B_OVERLAY.read_text(encoding="utf-8"))["diffusion"][
            "action_bounds"
        ]
        self.assertEqual(box["joints"], list(arm_b["joints"]))
        self.assertEqual(box["b"], list(arm_b["b"]))
        self.assertEqual(box["c"], list(arm_b["c"]))

    def test_envside_equals_policy_side_to_1e_12(self) -> None:
        box = _load_box()
        base_scale = dict(zip(box["joints"], box["base_scale"]))
        q0 = dict(zip(box["joints"], box["q0"]))
        samples = [-1.0 + 2.0 * i / 20000 for i in range(20001)]
        worst = 0.0
        for name, b_j, c_j in zip(box["joints"], box["b"], box["c"]):
            for t in samples:
                policy_side = q0[name] + base_scale[name] * (b_j + c_j * t)
                env_side = box["offset"][name] + box["scale"][name] * t
                worst = max(worst, abs(policy_side - env_side))
        self.assertLessEqual(worst, 1e-12, worst)

    def test_generator_is_reproducible(self) -> None:
        from scripts.tools.envside_box import build_record

        record = build_record()
        on_disk = _load_box()
        self.assertEqual(record["scale"], on_disk["scale"])
        self.assertEqual(record["offset"], on_disk["offset"])
        self.assertLessEqual(record["identity_check"]["max_abs_error"], 1e-12)

    def test_arm_c_overlay_is_identity_in_policy_space(self) -> None:
        overlay = yaml.safe_load(ARM_C_OVERLAY.read_text(encoding="utf-8"))
        self.assertEqual(overlay["task_id"], TASK_ID)
        self.assertEqual(overlay["diffusion"]["action_bounds"], 1.0)
        self.assertEqual(overlay["terrain_family"], "stairs")
        self.assertNotIn("action_rate_space", overlay.get("rewards") or {})

    def test_arm_c_config_validates(self) -> None:
        from scaldp.config import load_config

        config = load_config(str(ARM_C_OVERLAY))
        self.assertEqual(config["task_id"], TASK_ID)
        self.assertEqual(config["diffusion"]["action_bounds"], 1.0)

    def test_policy_side_box_resolves_to_log_det_zero(self) -> None:
        from scaldp.actions.bounds import resolve_action_bounds

        self.assertEqual(resolve_action_bounds(1.0, 29).log_det, 0.0)

    @unittest.skipIf(importlib.util.find_spec("mjlab") is None, "mjlab not importable")
    def test_task_registers_with_box_in_action_term(self) -> None:
        import src.tasks  # noqa: F401  registers every G1 task, arm C included
        from mjlab.tasks.registry import list_tasks, load_env_cfg

        self.assertIn(TASK_ID, list_tasks())
        box = _load_box()
        action = load_env_cfg(TASK_ID).actions["joint_pos"]
        self.assertIs(action.use_default_offset, False)
        self.assertAlmostEqual(
            action.scale["left_knee_joint"], box["scale"]["left_knee_joint"]
        )
        self.assertAlmostEqual(
            action.offset["left_knee_joint"], box["offset"]["left_knee_joint"]
        )
        base = load_env_cfg("Unitree-G1-Stairs").actions["joint_pos"]
        self.assertIs(base.use_default_offset, True)
        self.assertEqual(base.offset, 0.0)


if __name__ == "__main__":
    unittest.main()
