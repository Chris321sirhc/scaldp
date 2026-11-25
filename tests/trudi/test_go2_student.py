"""The action-matching student on Go2 recipe A (S-T-GO2-STUDENT-AM, lane AT).

Two halves. The G1 half pins every student path, constant and contract to the
literal it carried before this lane: the robot-keyed lookups must resolve G1
exactly as the hard-coded values did. Never derive those expectations from the
registry -- the comparison is the point. The Go2 half checks the four gaps AR
listed (go2-complete report §7) are closed.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

from tests.trudi.test_task_registry import fake_env
from scaldp.supervision.action_matching_config import (
    ACTION_MATCHING_TASK_CONTRACTS,
    load_action_matching_config,
)
from scaldp.training_eval.common import STAIRS_SLICE_TASK_ID, stairs_slice_task_for
from scaldp.runs.action_matching_runner import (
    ActionMatchingMjlabRunner,
    stairs_slice_settings,
)
from scaldp.supervision.manifests import (
    DEFAULT_TEACHER_MANIFEST,
    GO2_TEACHER_MANIFEST,
    ManifestError,
    TeacherRecord,
    load_teacher_records,
    student_family_records,
)
from scaldp.envs.mixed_recipe import MIXED_FAMILY_TASK_ID
from scaldp.envs.mjlab import MjlabAdapter
from scaldp.envs.mixed_recipe import mixed_task_for
from scaldp.tasks import ROBOT_SPECS, TASK_SPECS

ROOT = Path(__file__).resolve().parents[2]
GO2_OVERLAY = ROOT / "configs/trudi/go2/action_matching_stairs_g1cmd.yaml"
GO2_SMOKE = ROOT / "configs/campaigns/2026-09-25-go2-student-smoke.yaml"

# Today's G1 literals, copied from the code as it stood before this lane
# (oracle_env.MIXED_FAMILY_TASK_ID, action_matching_runner.STAIRS_SLICE_TASK_ID,
# MixedFamilyEnv's `expected` default, the runner's contract fallback key).
FROZEN_G1_MIXED_TASK = "Unitree-G1-Rough"
FROZEN_G1_STAIRS_SLICE_TASK = "Unitree-G1-Stairs"
FROZEN_G1_MIXED_CONTRACT = (285, 300, 29)
FROZEN_G1_STUDENT_FAMILIES = {
    "stairs": "Unitree-G1-Stairs",
    "slopes": "Unitree-G1-Slopes",
    "rough": "Unitree-G1-RandomRough",
    "waves": "Unitree-G1-Waves",
}


class G1StaysIdenticalTests(unittest.TestCase):
    def test_the_mixed_grid_default_is_the_g1_literal(self) -> None:
        self.assertEqual(MIXED_FAMILY_TASK_ID, FROZEN_G1_MIXED_TASK)
        self.assertEqual(mixed_task_for("g1"), FROZEN_G1_MIXED_TASK)

    def test_the_stairs_slice_task_is_the_g1_literal(self) -> None:
        self.assertEqual(STAIRS_SLICE_TASK_ID, FROZEN_G1_STAIRS_SLICE_TASK)
        self.assertEqual(
            ROBOT_SPECS["g1"].stairs_slice_task_id, FROZEN_G1_STAIRS_SLICE_TASK
        )
        for task_id in (
            "Unitree-G1-Rough",
            "Unitree-G1-Stairs",
            "Unitree-G1-Waves-Clean",
        ):
            with self.subTest(task_id=task_id):
                self.assertEqual(
                    stairs_slice_task_for(task_id), FROZEN_G1_STAIRS_SLICE_TASK
                )

    def test_an_absent_slice_block_still_resolves_the_g1_stairs_task(self) -> None:
        config = {
            "task_id": "Unitree-G1-Rough",
            "training": {"evaluation_interval_transitions": 5_000_000},
            "evaluation": {},
        }
        self.assertEqual(
            stairs_slice_settings(config)["task_id"], FROZEN_G1_STAIRS_SLICE_TASK
        )

    def test_the_stub_runner_contract_fallback_is_the_g1_mixed_row(self) -> None:
        runner = ActionMatchingMjlabRunner.__new__(ActionMatchingMjlabRunner)
        runner.config = {}
        self.assertIs(
            runner.task_contract, ACTION_MATCHING_TASK_CONTRACTS[FROZEN_G1_MIXED_TASK]
        )

    def test_the_mixed_adapter_still_gates_the_g1_contract(self) -> None:
        oracle = SimpleNamespace(column_map=())
        adapter = MjlabAdapter(fake_env(285, 300, 29, 0.02), FROZEN_G1_MIXED_TASK)
        self.assertEqual(adapter.task_id, FROZEN_G1_MIXED_TASK)
        with self.assertRaisesRegex(ValueError, "contract is"):
            MjlabAdapter(fake_env(234, 261, 12, 0.02), FROZEN_G1_MIXED_TASK)
        self.assertEqual(
            TASK_SPECS[FROZEN_G1_MIXED_TASK].contract, FROZEN_G1_MIXED_CONTRACT
        )

    def test_the_g1_manifest_keys_its_teachers_exactly_as_before(self) -> None:
        raw = load_teacher_records(ROOT / DEFAULT_TEACHER_MANIFEST)
        keyed = student_family_records(raw)
        self.assertEqual(
            {family: record.task_id for family, record in keyed.items()},
            FROZEN_G1_STUDENT_FAMILIES,
        )
        # Same records, same family field: the re-key is the identity on G1.
        self.assertEqual(keyed, raw)


class Go2StudentTests(unittest.TestCase):
    def test_the_go2_row_answers_to_the_students_stairs_family(self) -> None:
        raw = load_teacher_records(
            ROOT / GO2_TEACHER_MANIFEST, require_all_families=False
        )
        # The evaluator's keys, unchanged; slopes, rough and waves since H-E45.
        self.assertEqual(
            set(raw),
            {
                "go2_stairs_g1cmd",
                "go2_slopes_g1cmd",
                "go2_rough_g1cmd",
                "go2_waves_g1cmd",
            },
        )
        keyed = student_family_records(raw)
        self.assertEqual(set(keyed), {"stairs", "slopes", "rough", "waves"})
        record = keyed["stairs"]
        self.assertEqual(record.task_id, "Unitree-Go2-Stairs-G1Cmd")
        self.assertEqual(
            dataclasses.replace(record, family="go2_stairs_g1cmd"),
            raw["go2_stairs_g1cmd"],
        )

    def test_two_records_on_one_family_are_refused(self) -> None:
        def record(task_id: str) -> TeacherRecord:
            return TeacherRecord(task_id, task_id, "x.pt", "0" * 64, "artifacts/x")

        with self.assertRaisesRegex(ManifestError, "stairs"):
            student_family_records(
                {
                    "go2_stairs": record("Unitree-Go2-Stairs"),
                    "go2_stairs_g1cmd": record("Unitree-Go2-Stairs-G1Cmd"),
                }
            )

    def test_an_unregistered_teacher_task_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown task"):
            student_family_records(
                {"x": TeacherRecord("x", "Not-A-Task", "x.pt", "0" * 64, "artifacts/x")}
            )

    def test_the_go2_overlay_loads_under_the_go2_contract_row(self) -> None:
        config = load_action_matching_config(GO2_OVERLAY)
        task = ACTION_MATCHING_TASK_CONTRACTS[config["task_id"]]
        self.assertEqual(
            (
                task.task_id,
                task.actor_obs_dim,
                task.critic_obs_dim,
                task.action_dim,
                task.dt,
                task.gridless,
            ),
            ("Unitree-Go2-Stairs-G1Cmd", 234, 261, 12, 0.02, False),
        )
        self.assertEqual(
            config["teacher_manifest"], ROBOT_SPECS["go2"].teacher_manifest
        )
        self.assertEqual(config["student"]["families"], ["stairs"])
        self.assertFalse(config["monitor_current"]["enabled"])

    def test_the_go2_slice_resolves_recipe_a_by_robot(self) -> None:
        self.assertEqual(
            stairs_slice_task_for("Unitree-Go2-Stairs-G1Cmd"),
            "Unitree-Go2-Stairs-G1Cmd",
        )
        self.assertEqual(
            stairs_slice_task_for("Unitree-Go2-Rough"), "Unitree-Go2-Stairs-G1Cmd"
        )
        self.assertIsNone(stairs_slice_task_for("Ant-Flat"))
        config = {
            "task_id": "Unitree-Go2-Stairs-G1Cmd",
            "training": {"evaluation_interval_transitions": 256},
            "evaluation": {},
        }
        self.assertEqual(
            stairs_slice_settings(config)["task_id"], "Unitree-Go2-Stairs-G1Cmd"
        )

    def test_a_robot_without_a_slice_task_refuses_an_enabled_slice(self) -> None:
        config = {
            "task_id": "Ant-Flat",
            "training": {"evaluation_interval_transitions": 256},
            "evaluation": {},
        }
        with self.assertRaisesRegex(ValueError, "not a registered stairs task"):
            stairs_slice_settings(config)
        disabled = dict(config, evaluation={"stairs_slice": {"enabled": False}})
        self.assertFalse(stairs_slice_settings(disabled)["enabled"])

    def test_the_mixed_adapter_gates_the_go2_contract_from_the_registry(self) -> None:
        oracle = SimpleNamespace(column_map=())
        for task_id in ("Unitree-Go2-Stairs-G1Cmd", mixed_task_for("go2")):
            with self.subTest(task_id=task_id):
                MjlabAdapter(fake_env(234, 261, 12, 0.02), task_id)
                with self.assertRaisesRegex(ValueError, "contract is"):
                    MjlabAdapter(fake_env(285, 300, 29, 0.02), task_id)

    def test_the_smoke_campaign_repeats_the_overlay(self) -> None:
        # The campaign file merges onto shared.yaml, not onto the overlay, so it
        # restates the overlay's student keys; they must not drift apart.
        overlay = yaml.safe_load(GO2_OVERLAY.read_text(encoding="utf-8"))
        smoke = yaml.safe_load(GO2_SMOKE.read_text(encoding="utf-8"))
        for key in (
            "task_id",
            "algorithm_profile",
            "teacher_manifest",
            "contract",
            "action_matching",
            "terrain",
            "student",
            "monitor_current",
        ):
            with self.subTest(key=key):
                self.assertEqual(smoke[key], overlay[key])

    def test_the_trainer_builds_the_configs_own_grid(self) -> None:
        source = (ROOT / "src/scaldp/runs/launch_action_matching.py").read_text(
            encoding="utf-8"
        )
        calls = [
            node
            for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "build_training_env"
            and node.args
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == "build_mixed_family_env"
        ]
        self.assertTrue(calls, "missing mixed-family environment construction")
        for node in calls:
            keywords = {
                keyword.arg: ast.dump(keyword.value) for keyword in node.keywords
            }
            self.assertEqual(
                keywords.get("task_id"),
                ast.dump(ast.parse("task.task_id", mode="eval").body),
            )
            self.assertEqual(
                keywords.get("families"),
                ast.dump(ast.parse("families", mode="eval").body),
            )


@unittest.skipUnless(
    importlib.util.find_spec("mjlab") is not None, "resolving task configs needs mjlab"
)
class BuildMixedFamilyEnvTests(unittest.TestCase):
    """What the builder resolves, with the simulator replaced by a recorder."""

    def _build(self, **kwargs):
        import mjlab.envs

        from scaldp.runs.environments import build_mixed_family_env

        captured: list = []

        class RecordingEnv:
            def __init__(self, cfg, device=None, render_mode=None):
                captured.append(cfg)

        with (
            patch.object(mjlab.envs, "ManagerBasedRlEnv", RecordingEnv),
            patch(
                "scaldp.envs.mixed.MixedFamilyEnv",
                lambda env, recipe, *, actor_reads_camera, training_spawn_lift: SimpleNamespace(recipe=recipe),
            ),
            patch(
                "scaldp.envs.oracle.OracleLabelEnv",
                lambda adapter, oracle: adapter.recipe.task_id,
            ),
        ):
            task_id = build_mixed_family_env(1, "cpu", 0, **kwargs)
        return task_id, captured[0]

    def test_no_task_builds_the_g1_mixed_grid(self) -> None:
        task_id, config = self._build(terrain_levels_curriculum=False)
        self.assertEqual(task_id, FROZEN_G1_MIXED_TASK)
        self.assertEqual(config.scene.num_envs, 1)

    def test_the_go2_student_builds_recipe_a_stairs(self) -> None:
        task_id, config = self._build(
            task_id="Unitree-Go2-Stairs-G1Cmd", families=("stairs",)
        )
        self.assertEqual(task_id, "Unitree-Go2-Stairs-G1Cmd")
        generator = config.scene.terrain.terrain_generator
        self.assertEqual(
            sorted(generator.sub_terrains), ["pyramid_stairs", "pyramid_stairs_inv"]
        )
        self.assertEqual((generator.num_rows, generator.num_cols), (10, 20))
        # Recipe A: forward-only commands, the ones the teacher trained on.
        self.assertEqual(config.commands["twist"].ranges.lin_vel_y, (0.0, 0.0))
        self.assertEqual(config.commands["twist"].ranges.lin_vel_x, (0.0, 1.0))

    def test_the_go2_mixed_grid_builds_and_is_recipe_c(self) -> None:
        task_id, config = self._build(
            task_id=mixed_task_for("go2"), families=("stairs",)
        )
        self.assertEqual(task_id, "Unitree-Go2-Rough")
        # Why the student does NOT train here: omnidirectional recipe C commands.
        self.assertEqual(config.commands["twist"].ranges.lin_vel_y, (-1.0, 1.0))


if __name__ == "__main__":
    unittest.main()
