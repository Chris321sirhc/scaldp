"""Admission contracts for the final mixed Go2 depth student recipes."""

from __future__ import annotations

import copy
import unittest
from pathlib import Path

import torch
import yaml

from scaldp.config import load_config, validate_config
from scaldp.config import require_recipe_launch_parameters
from scaldp.checkpoints.contracts import depth_checkpoint_schemas
from scaldp.observations.history import history_stamp
from scaldp.envs.terrain import CANONICAL_FAMILIES
from scaldp.observations.extract import (
    extract_depth_observation_groups,
    extract_scan_teacher_observation,
)

ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = ROOT / "configs/trudi"
TASK_ID = "Unitree-Go2-Rough-G1Cmd-Depth"
TEACHER_MANIFEST = "configs/go2_teachers/fwdscan/artifacts.json"

RECIPES = tuple(
    (student, cell)
    for student in ("trudi", "gaussian")
    for cell in ("zero_kd", "kd1", "kd2", "kd3", "am1", "am2", "am3")
)
FAMILIES = tuple(CANONICAL_FAMILIES)
KD_LAMBDAS = {"kd1": 0.005, "kd2": 0.01, "kd3": 0.02}
AM_LAMBDAS = {"am1": 0.1, "am2": 1.0, "am3": 10.0}


def recipe_path(student: str, cell: str) -> Path:
    return CONFIG_ROOT / f"final_go2_depth_mixed_{student}_{cell}.yaml"


def raw_campaign_values(student: str, cell: str) -> dict:
    with recipe_path(student, cell).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)["recipe_parameters"]["campaign_values"]


def smoke_recipe_path(student: str, mode: str) -> Path:
    return CONFIG_ROOT / f"smoke_go2_depth_mixed_{student}_{mode}.yaml"


class Go2DepthMixedRecipeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.configs = {
            (student, cell): load_config(recipe_path(student, cell))
            for student, cell in RECIPES
        }

    def test_all_fourteen_recipes_admit_the_ratified_depth_and_grid_contract(self) -> None:
        for (student, cell), config in self.configs.items():
            with self.subTest(recipe=(student, cell)):
                self.assertEqual(config["task_id"], TASK_ID)
                contract = config["contract"]
                self.assertEqual(
                    (
                        contract["actor_observation_dim"],
                        contract["critic_observation_dim"],
                        contract["action_dim"],
                    ),
                    (47, 1222, 12),
                )
                self.assertEqual(contract["camera_shape"], [1, 58, 87])
                if cell in {"zero_kd"}:
                    self.assertEqual(contract["teacher_kind"], "actor_camera")
                    self.assertEqual(contract["teacher_observation_dim"], 5093)
                else:
                    self.assertEqual(contract["teacher_kind"], "fwdscan_actor")
                    self.assertEqual(contract["teacher_observation_dim"], 388)
                self.assertEqual(config["network"]["depth_encoder"], "php_small_v1")
                self.assertIsNone(history_stamp(config))
                require_recipe_launch_parameters(config)
                depth_checkpoint_schemas(config)
                self.assertEqual(config["terrain"]["families"], list(FAMILIES))
                terrain = config["terrain"]
                self.assertEqual(
                    (
                        terrain["num_rows"],
                        terrain["num_cols"],
                        terrain["seed"],
                        terrain["difficulty_range"],
                        terrain["family_allocation"],
                        terrain["restrict_to_teacher_subterrains"],
                    ),
                    (10, 20, 0, [0.0, 1.0], "uniform", True),
                )
                self.assertTrue(config["evaluation"]["conditions"] == [])

    def test_campaign_parameters_and_managed_checkpoint_grid_are_explicit(self) -> None:
        for (student, cell), config in self.configs.items():
            with self.subTest(recipe=(student, cell)):
                parameters = config["recipe_parameters"]
                self.assertEqual(parameters["scope"], "campaign")
                self.assertIs(parameters["observations_ratified_for_real_run"], True)
                campaign = raw_campaign_values(student, cell)
                self.assertEqual(campaign["total_transitions"], 150_000_000)
                self.assertEqual(campaign["checkpoint_interval_transitions"], 15_000_000)
                self.assertEqual(campaign["seed_ids"], [0, 1, 2])
                self.assertEqual(campaign["selection_protocol"], {
                    "id": "best_final_seed_iqm",
                    "condition": "mixed",
                    "checkpoint": "final",
                    "metric": "native_task_return",
                    "per_arm": True,
                    "tie_break": "smaller_lambda_when_confidence_intervals_overlap",
                    "show_all_three_lambdas": True,
                    "headline_label": "selected on the same seeds",
                    "fresh_seed_confirmation": False,
                })
                if cell in KD_LAMBDAS:
                    self.assertEqual(campaign["lambda"], KD_LAMBDAS[cell])
                elif cell in AM_LAMBDAS:
                    self.assertEqual(campaign["lambda"], AM_LAMBDAS[cell])

                training = config["training"]
                self.assertEqual(training["total_transitions"], 150_000_000)
                self.assertEqual(training["checkpoint_interval_transitions"], 15_000_000)
                self.assertEqual(config["logging"]["checkpoint"]["interval_transitions"], 15_000_000)
                self.assertLessEqual(
                    training["checkpoint_interval_transitions"],
                    training["total_transitions"],
                )
                grid = config["managed_checkpoint_grid"]
                self.assertEqual(grid["condition"], "mixed")
                self.assertEqual(grid["intent"], config["eval_preflight"])
                self.assertIs(grid["enabled"], True)
                self.assertIs(grid["final_suite"], True)

    def test_smoke_overlays_retain_their_384_transition_budget(self) -> None:
        for student in ("trudi", "gaussian"):
            for mode in ("kd", "am"):
                with self.subTest(student=student, mode=mode):
                    config = load_config(smoke_recipe_path(student, mode))
                    self.assertEqual(config["training"]["total_transitions"], 384)

    def test_baselines_are_teacher_free_and_positive_kd_cells_share_scan_teachers(self) -> None:
        for student in ("trudi", "gaussian"):
            baseline = self.configs[(student, "zero_kd")]
            with self.subTest(student=student, cell="zero_kd"):
                self.assertIsNone(baseline.get("teacher"))
                self.assertIsNone(baseline.get("teacher_manifest"))
                self.assertIsNone(baseline.get("guided_distillation"))
                self.assertIsNone(baseline.get("action_matching"))

            for cell in ("kd1", "kd2", "kd3"):
                config = self.configs[(student, cell)]
                teacher = config["guided_distillation"]["teacher"]
                with self.subTest(student=student, cell=cell):
                    self.assertEqual(teacher["loader"], "ppo_mlp")
                    self.assertEqual(teacher["manifest"], TEACHER_MANIFEST)
                    self.assertEqual(teacher["observation_dim"], 388)
                    self.assertEqual(teacher["action_dim"], 12)
                    self.assertEqual(tuple(teacher["families"]), FAMILIES)
                    self.assertGreater(config["guided_distillation"]["lambda"], 0)
                    self.assertIsNone(config.get("action_matching"))

    def test_am_teacher_specs_match_kd_and_use_only_the_reward_objective(self) -> None:
        from scaldp.config_action_matching import load_action_matching_config

        for student in ("trudi", "gaussian"):
            source = self.configs[(student, "kd1")]["guided_distillation"]["teacher"]
            for cell, expected_lambda in AM_LAMBDAS.items():
                merged = self.configs[(student, cell)]
                am_config = load_action_matching_config(recipe_path(student, cell))
                with self.subTest(student=student, cell=cell):
                    teacher = merged["action_matching"]["teacher"]
                    for key in ("loader", "manifest", "observation_dim", "action_dim", "families"):
                        self.assertEqual(teacher[key], source[key])
                    self.assertEqual(merged["teacher_manifest"], TEACHER_MANIFEST)
                    self.assertEqual(tuple(merged["student"]["families"]), FAMILIES)
                    self.assertIsNone(merged.get("guided_distillation"))
                    self.assertEqual(am_config["task_id"], TASK_ID)
                    self.assertEqual(am_config["action_matching"]["teacher"], teacher)
                    self.assertEqual(am_config["action_matching"]["lambda"], expected_lambda)
                    self.assertIsNone(am_config.get("guided_distillation"))

    def test_depth_teacher_contract_rejects_kind_and_dimension_mismatches(self) -> None:
        base = copy.deepcopy(self.configs[("trudi", "kd1")])
        wrong_kind = copy.deepcopy(base)
        wrong_kind["contract"]["teacher_kind"] = "actor_camera"
        wrong_dim = copy.deepcopy(base)
        wrong_dim["contract"]["teacher_observation_dim"] = 5093

        for name, invalid in (("kind", wrong_kind), ("dimension", wrong_dim)):
            with self.subTest(mismatch=name):
                with self.assertRaises(ValueError):
                    validate_config(invalid)

    def test_teacher_families_must_match_the_mixed_geometry(self) -> None:
        cases = []
        for student in ("trudi", "gaussian"):
            kd = copy.deepcopy(self.configs[(student, "kd1")])
            kd["terrain"]["families"] = list(FAMILIES[:-1])
            cases.append((f"{student}-kd", kd))
            am = copy.deepcopy(self.configs[(student, "am1")])
            am["terrain"]["families"] = list(FAMILIES[:-1])
            cases.append((f"{student}-am", am))

        for name, invalid in cases:
            with self.subTest(recipe=name):
                with self.assertRaises(ValueError):
                    validate_config(invalid)

    def test_action_matching_and_guided_kd_cannot_be_enabled_together(self) -> None:
        for student in ("trudi", "gaussian"):
            invalid = copy.deepcopy(self.configs[(student, "am1")])
            invalid["guided_distillation"] = copy.deepcopy(
                self.configs[(student, "kd1")]["guided_distillation"]
            )
            with self.subTest(student=student):
                with self.assertRaises(ValueError):
                    validate_config(invalid)


class ScanTeacherObservationTests(unittest.TestCase):
    def test_extracts_a_finite_batched_234_dim_scan_group(self) -> None:
        scan = torch.arange(3 * 234, dtype=torch.float64).reshape(3, 234)
        result = extract_scan_teacher_observation({"teacher_scan": scan})
        self.assertEqual(result.shape, (3, 234))
        self.assertEqual(result.dtype, torch.float32)
        self.assertTrue(torch.isfinite(result).all())
        torch.testing.assert_close(result, scan.float())

    def test_reads_scan_group_from_info_and_rejects_bad_shape_or_nonfinite_rows(self) -> None:
        scan = torch.zeros(2, 234)
        result = extract_scan_teacher_observation({}, {"observations": {"teacher_scan": scan}})
        self.assertEqual(result.shape, (2, 234))
        for invalid in (
            torch.zeros(234),
            torch.zeros(2, 233),
            torch.full((2, 234), float("nan")),
        ):
            with self.subTest(shape=tuple(invalid.shape)):
                with self.assertRaises(ValueError):
                    extract_scan_teacher_observation({"teacher_scan": invalid})

    def test_schema_two_depth_observation_still_refuses_a_separate_teacher_group(self) -> None:
        batch = 2
        observation = {
            "actor": torch.zeros(batch, 47),
            "camera": torch.zeros(batch, 1, 58, 87),
            "critic": torch.zeros(batch, 1222),
            "teacher": torch.zeros(batch, 234),
        }
        with self.assertRaises(ValueError):
            extract_depth_observation_groups(
                observation, task_id=TASK_ID, observation_schema_version=2
            )


if __name__ == "__main__":
    unittest.main()
