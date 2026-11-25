"""Teacher-free mixed Go2 depth geometry is an explicit run recipe."""

from __future__ import annotations

import copy
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from scaldp.config import load_config, validate_config
from scaldp.registry import resolve_family
from scaldp.supervision.guided_kd import resolve_guided_config

ROOT = Path(__file__).resolve().parents[2]
TASK = "Unitree-Go2-Rough-G1Cmd-Depth"
FAMILIES = ["stairs", "slopes", "rough", "waves"]


class MixedDepthGeometryTests(unittest.TestCase):
    def test_base_and_gaussian_configs_declare_identical_teacher_free_geometry(self):
        configs = [
            load_config(
                ROOT / "configs/trudi/candidate_a_go2_depth_mixed_zero_kd.yaml"
            ),
            load_config(
                ROOT / "configs/trudi/candidate_a_go2_depth_mixed_gaussian_zero_kd.yaml"
            ),
        ]
        self.assertEqual(
            [config["algorithm_profile"] for config in configs],
            [
                "canonical_reverse_base",
                "gaussian_reverse_base",
            ],
        )
        for config in configs:
            self.assertEqual(config["task_id"], TASK)
            self.assertEqual(config["terrain"]["families"], FAMILIES)
            self.assertEqual(config["terrain"]["family_allocation"], "uniform")
            self.assertNotIn("guided_distillation", config)
            self.assertEqual(config["evaluation"]["conditions"], [])
            self.assertEqual(config["contract"]["camera_shape"], [1, 58, 87])
            self.assertEqual(
                (
                    config["contract"]["actor_observation_dim"],
                    config["contract"]["critic_observation_dim"],
                    config["contract"]["action_dim"],
                ),
                (47, 1222, 12),
            )

    def test_registry_admits_only_zero_kd_with_no_teacher_owner(self):
        for family, config_path in (
            ("candidate_a", "configs/trudi/candidate_a_go2_depth_mixed_zero_kd.yaml"),
            (
                "gaussian",
                "configs/trudi/candidate_a_go2_depth_mixed_gaussian_zero_kd.yaml",
            ),
        ):
            descriptor = resolve_family(family, TASK)
            self.assertEqual(descriptor.supervision, "zero_kd")
            self.assertEqual(descriptor.launch_config, config_path)
            self.assertEqual(
                descriptor.env_builder.qualified_name,
                "scaldp.runs.environments.build_mixed_run_env",
            )
            self.assertIsNone(descriptor.teacher_factory)
            self.assertEqual(descriptor.observations.teacher_groups, ())
            self.assertIsNone(descriptor.observations.teacher_dim)
            self.assertIsNone(descriptor.as_dict()["override_owners"]["supervision"])
            with self.assertRaisesRegex(ValueError, "teacher-free zero_kd only"):
                resolve_family(family, TASK, supervision="guided_kd")

    def test_active_guided_depth_and_other_profiles_remain_refused(self):
        config = load_config(
            ROOT / "configs/trudi/candidate_a_go2_depth_mixed_zero_kd.yaml"
        )
        smoke = yaml.safe_load(
            (
                ROOT / "configs/trudi/candidate_a_go2_depth_smoke_schema2.yaml"
            ).read_text()
        )
        config["guided_distillation"] = smoke["guided_distillation"]
        with self.assertRaisesRegex(
            ValueError, "active guided_distillation is unsupported"
        ):
            validate_config(config)
        with patch(
            "scaldp.supervision.guided_kd._resolve_routed",
            side_effect=AssertionError("active teacher resolver called"),
        ):
            with self.assertRaisesRegex(
                ValueError, "does not support active guided_distillation"
            ):
                resolve_guided_config(config, None, ROOT)
        config.pop("guided_distillation")
        config["algorithm_profile"] = "forward_trajectory_kl_base"
        with self.assertRaisesRegex(ValueError, "only for Base or Gaussian"):
            validate_config(config)

    def test_teacher_dependent_diagnostics_and_smoothing_are_refused(self):
        from scaldp.runs.metadata import checkpoint_metadata

        config = load_config(
            ROOT / "configs/trudi/candidate_a_go2_depth_mixed_zero_kd.yaml"
        )
        single = yaml.safe_load(
            (ROOT / "configs/trudi/candidate_a_go2_depth_stairs_kd0.yaml").read_text()
        )
        block = single["guided_distillation"]
        block["lambda"] = 0.0
        block["teacher"]["family"] = "mixed"
        block["teacher"]["path"] = "/unreadable/teacher.pt"
        block["evaluation"]["teacher_action_distance"] = True
        config["guided_distillation"] = block
        with self.assertRaisesRegex(ValueError, "cannot query or resolve a teacher"):
            validate_config(config)
        with self.assertRaisesRegex(
            ValueError, "cannot record teacher diagnostics or smoothing"
        ):
            checkpoint_metadata(config, ROOT, "ode")
        block["evaluation"]["teacher_action_distance"] = False
        block["smoothing_std"] = "teacher_std_centre"
        with self.assertRaisesRegex(ValueError, "cannot query or resolve a teacher"):
            validate_config(config)
        with self.assertRaisesRegex(
            ValueError, "cannot record teacher diagnostics or smoothing"
        ):
            checkpoint_metadata(config, ROOT, "ode")

    def test_explicit_depth_recipe_does_not_derive_families_from_teacher_routing(self):
        config = load_config(
            ROOT / "configs/trudi/candidate_a_go2_depth_mixed_zero_kd.yaml"
        )
        config["guided_distillation"] = yaml.safe_load(
            (ROOT / "configs/trudi/candidate_a_go2_mixed_zero_kd.yaml").read_text()
        )["guided_distillation"]
        with self.assertRaisesRegex(
            ValueError, "requires terrain.families, not teacher routing"
        ):
            validate_config(config)

    def test_explicit_recipe_is_validated_and_cannot_spread_to_other_tasks(self):
        config = load_config(
            ROOT / "configs/trudi/candidate_a_go2_depth_mixed_zero_kd.yaml"
        )
        mutations = (
            (
                lambda value: value["terrain"].update(families=["slopes", "stairs"]),
                "locked geometry order",
            ),
            (
                lambda value: value["terrain"].update(families=["stairs"]),
                "at least two terrain families",
            ),
            (
                lambda value: value["terrain"].update(num_cols=3),
                "at least one column per declared family",
            ),
            (
                lambda value: value["terrain"].update(difficulty_range=[0.8, 0.2]),
                "increasing range",
            ),
            (
                lambda value: value["terrain"].update(family_allocation="skewed"),
                "family_allocation",
            ),
            (
                lambda value: value["evaluation"].update(conditions=["stairs"]),
                "evaluates on its mixed grid",
            ),
        )
        for mutate, error in mutations:
            invalid = copy.deepcopy(config)
            mutate(invalid)
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                validate_config(invalid)
        unrelated = copy.deepcopy(
            load_config(ROOT / "configs/trudi/candidate_a_go2_mixed_zero_kd.yaml")
        )
        unrelated["terrain"]["families"] = ["stairs", "slopes", "rough"]
        with self.assertRaisesRegex(ValueError, "conflicts with guided_distillation"):
            validate_config(unrelated)

    def test_inactive_teacher_block_does_not_resolve_checkpoint(self):
        config = load_config(
            ROOT / "configs/trudi/candidate_a_go2_depth_mixed_zero_kd.yaml"
        )
        source = yaml.safe_load(
            (ROOT / "configs/trudi/candidate_a_go2_depth_stairs_kd0.yaml").read_text()
        )
        block = source["guided_distillation"]
        block["lambda"] = 0.0
        block.pop("smoothing_std", None)
        block["teacher"]["path"] = "/missing/teacher.pt"
        block["teacher"]["family"] = "mixed"
        block["evaluation"]["teacher_action_distance"] = False
        config["guided_distillation"] = block
        with patch(
            "scaldp.supervision.guided_kd.sha256",
            side_effect=AssertionError("checkpoint read"),
        ):
            self.assertEqual(
                resolve_guided_config(config, None, ROOT), {"teacher": None}
            )

    def test_no_guidance_or_inactive_unreadable_teacher_skips_queries_and_metadata(
        self,
    ):
        from scaldp.runs.metadata import checkpoint_metadata

        config = load_config(
            ROOT / "configs/trudi/candidate_a_go2_depth_mixed_zero_kd.yaml"
        )
        self.assertIsNone(resolve_guided_config(config, None, ROOT))
        with (
            patch(
                "scaldp.supervision.manifests.load_teacher_records_for_robot",
                side_effect=AssertionError("teacher records read"),
            ),
            patch(
                "scaldp.supervision.manifests.teacher_manifest_for",
                side_effect=AssertionError("teacher manifest resolved"),
            ),
        ):
            metadata = checkpoint_metadata(config, ROOT, "ode")
        self.assertIsNone(metadata["teacher_manifest"])
        self.assertEqual(metadata["input_artifact_hashes"]["teachers"], {})

        source = yaml.safe_load(
            (ROOT / "configs/trudi/candidate_a_go2_depth_stairs_kd0.yaml").read_text()
        )
        block = source["guided_distillation"]
        block["lambda"] = 0.0
        block.pop("smoothing_std", None)
        block["teacher"]["path"] = "/unreadable/teacher.pt"
        block["teacher"]["family"] = "mixed"
        block["evaluation"]["teacher_action_distance"] = False
        config["guided_distillation"] = block
        config.pop("smoothing_std_source", None)
        with patch(
            "scaldp.supervision.guided_kd.sha256",
            side_effect=AssertionError("checkpoint read"),
        ):
            self.assertEqual(
                resolve_guided_config(config, None, ROOT), {"teacher": None}
            )
        with (
            patch(
                "scaldp.supervision.manifests.load_teacher_records_for_robot",
                side_effect=AssertionError("teacher records read"),
            ),
            patch(
                "scaldp.supervision.manifests.teacher_manifest_for",
                side_effect=AssertionError("teacher manifest resolved"),
            ),
        ):
            metadata = checkpoint_metadata(config, ROOT, "ode")
        self.assertIsNone(metadata["teacher_manifest"])
        self.assertEqual(metadata["input_artifact_hashes"]["teachers"], {})

    def test_run_builder_uses_recipe_for_training_and_eval(self):
        from scaldp.runs.environments import build_mixed_run_env, build_run_env

        config = load_config(
            ROOT / "configs/trudi/candidate_a_go2_depth_mixed_zero_kd.yaml"
        )
        marker = object()
        calls = []

        def fake_build(*args, **kwargs):
            calls.append((args, kwargs))
            return marker

        with patch(
            "scaldp.runs.environments.build_mixed_family_env", side_effect=fake_build
        ):
            self.assertIs(build_run_env(config, 2, "cpu"), marker)
            self.assertIs(
                build_mixed_run_env(
                    config, 2, "cpu", config["seed"], terrain_levels_curriculum=False
                ),
                marker,
            )
        self.assertEqual(len(calls), 2)
        for args, kwargs in calls:
            self.assertEqual(args[:3], (2, "cpu", config["seed"]))
            self.assertEqual(kwargs["task_id"], TASK)
            self.assertEqual(tuple(kwargs["families"]), tuple(FAMILIES))
            self.assertEqual((kwargs["num_rows"], kwargs["num_cols"]), (10, 20))
            self.assertEqual(kwargs["difficulty_range"], (0.0, 1.0))
            self.assertEqual(kwargs["family_allocation"], "uniform")
            self.assertEqual(kwargs["restrict_to_teacher_subterrains"], True)
        self.assertTrue(calls[0][1]["terrain_levels_curriculum"])
        self.assertFalse(calls[1][1]["terrain_levels_curriculum"])

    def test_in_training_evaluator_uses_same_mixed_world_builder(self):
        from types import SimpleNamespace
        import torch
        from scaldp.training_eval.training import base_evaluate_single

        config = load_config(
            ROOT / "configs/trudi/candidate_a_go2_depth_mixed_zero_kd.yaml"
        )
        runner = SimpleNamespace(
            config=config,
            trainer=SimpleNamespace(guided_settings=None),
            env=SimpleNamespace(device=torch.device("cpu")),
            _twist_metrics=False,
            _fix_evaluation_terrain=True,
            _expected_contract=(47, 1222, 12),
            _expected_step_dt=0.02,
        )
        env = object()

        class StopAfterBuild(RuntimeError):
            pass

        with (
            patch(
                "scaldp.runs.environments.build_mixed_run_env", return_value=env
            ) as build,
            patch(
                "scaldp.training_eval.training.resolved_env_facts",
                side_effect=StopAfterBuild,
            ),
        ):
            with self.assertRaises(StopAfterBuild):
                base_evaluate_single(runner, 2, play_env=False)
        args, kwargs = build.call_args
        self.assertEqual(args[:3], (config, 2, "cpu"))
        self.assertEqual(args[3], config["evaluation"]["terrain_seed"])
        self.assertFalse(kwargs["terrain_levels_curriculum"])
        self.assertFalse(kwargs["capture_twist_snapshot"])


if __name__ == "__main__":
    unittest.main()
