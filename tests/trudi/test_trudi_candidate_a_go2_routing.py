"""Routed Candidate A on Go2 (hub H-E47, brief BI; settings: ADR 2026-09-29, H-E43).

* `Go2RoutedConfigTests`   -- the KD/no-KD pair, the smoke overlays, the box and the manifest
* `Go2ExpertManifestTests` -- the three rows Chris ratified on 2026-09-29 (H-E45)
* `Go2MixedTaskTests`      -- the recipe A mixed-grid task row, its validation and its run name
* `UniformAllocationTests` -- equal columns per family on the Go2 rough sub-terrains
* `Go2MixedGridEnvTests`   -- the registered grid in the image: recipe A commands, 5 columns each
"""

from __future__ import annotations

import copy
import unittest
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from scaldp.config import load_config, validate_config
from scaldp.supervision.config import parse_guided_settings
from scaldp.runs.naming import recipe_prefix, terrain_slug
from scaldp.envs.mixed_recipe import restrict_sub_terrains, uniform_family_proportions
from scaldp.tasks import get_task_spec
from scaldp.envs.terrain import build_column_map

ROOT = Path(__file__).resolve().parents[2]
TASK = "Unitree-Go2-Rough-G1Cmd"
KD = ROOT / "configs/trudi/candidate_a_go2_mixed_kd.yaml"
ZERO_KD = ROOT / "configs/trudi/candidate_a_go2_mixed_zero_kd.yaml"
SMOKES = {
    KD: ROOT / "configs/campaigns/2026-09-29-candidate-a-go2-mixed-smoke-kd.yaml",
    ZERO_KD: ROOT
    / "configs/campaigns/2026-09-29-candidate-a-go2-mixed-smoke-zero-kd.yaml",
}
STAIRS_KD = ROOT / "configs/trudi/candidate_a_go2_stairs_kd.yaml"
FAMILIES = ("stairs", "slopes", "rough", "waves")


@dataclass(frozen=True)
class FakeSubTerrain:
    proportion: float


# The Go2 rough grid's sub-terrains and proportions, measured in the image 2026-09-29.
GO2_ROUGH_SUB_TERRAINS = {
    "flat": FakeSubTerrain(0.2),
    "pyramid_stairs": FakeSubTerrain(0.2),
    "pyramid_stairs_inv": FakeSubTerrain(0.2),
    "hf_pyramid_slope": FakeSubTerrain(0.1),
    "hf_pyramid_slope_inv": FakeSubTerrain(0.1),
    "random_rough": FakeSubTerrain(0.1),
    "wave_terrain": FakeSubTerrain(0.1),
}


def family_columns(sub_terrains, num_cols: int = 20) -> Counter:
    return Counter(column.family for column in build_column_map(sub_terrains, num_cols))


class Go2RoutedConfigTests(unittest.TestCase):
    def test_the_pair_is_routed_over_the_go2_manifest_and_differs_only_in_lambda(
        self,
    ) -> None:
        kd, zero = load_config(KD), load_config(ZERO_KD)
        for config in (kd, zero):
            validate_config(config)
            settings = parse_guided_settings(config)
            self.assertEqual(settings.routing.families, FAMILIES)
            self.assertEqual(
                settings.routing.manifest, "configs/go2_teachers/artifacts.json"
            )
            self.assertEqual(config["task_id"], TASK)
            self.assertEqual(config["terrain"]["family_allocation"], "uniform")
            self.assertEqual(config["training"]["total_transitions"], 262_144_000)
        self.assertEqual(kd["guided_distillation"]["lambda"], 0.01)
        self.assertEqual(zero["guided_distillation"]["lambda"], 0.0)
        zero["guided_distillation"]["lambda"] = 0.01
        self.assertEqual(kd, zero)

    def test_box_units_and_kd_settings_are_the_go2_stairs_pairs(self) -> None:
        import json

        mixed, stairs = load_config(KD), load_config(STAIRS_KD)
        # H-E54 (hub brief BS, 2026-09-30): the mixed pair alone moved from the H-E32
        # stairs box to the union box pooled over all four experts' own-task demand.
        union = json.loads(
            (
                ROOT
                / "configs/campaigns/derived/go2_mixed_g1cmd_teacher_box_union_2026-09-30.json"
            ).read_text(encoding="utf-8")
        )["action_bounds"]
        self.assertEqual(mixed["diffusion"]["action_bounds"], union)
        self.assertEqual(mixed["rewards"], stairs["rewards"])
        routed, single = mixed["guided_distillation"], stairs["guided_distillation"]
        for key in (
            "action_scale",
            "action_offset",
            "joint_order",
            "observation_dim",
            "action_dim",
            "action_term",
        ):
            self.assertEqual(routed["teacher"][key], single["teacher"][key], key)
        # H-E47 (hub ADR 2026-09-30): the mixed pair alone raised a_min to 0.8 for its
        # eta bound; the stairs pair keeps 0.5.
        for key in set(single) - {"teacher", "a_min"}:
            self.assertEqual(routed[key], single[key], key)
        self.assertEqual((routed["a_min"], single["a_min"]), (0.8, 0.5))

    def test_smoke_overlays_differ_from_their_configs_only_in_smoke_shape(self) -> None:
        for full_path, smoke_path in SMOKES.items():
            with self.subTest(smoke=smoke_path.name):
                smoke, full = load_config(smoke_path), load_config(full_path)
                validate_config(smoke)
                for cfg in (smoke, full):
                    for section, keys in (
                        ("checkpoint", ("interval_transitions",)),
                        ("clip", ("every_n_evaluations",)),
                        ("eval", ("interval_transitions", "episodes", "conditions")),
                    ):
                        for key in keys:
                            cfg["logging"][section].pop(key)
                for block in ("training", "evaluation"):
                    smoke.pop(block)
                    full.pop(block)
                self.assertEqual(smoke, full)


class Go2ExpertManifestTests(unittest.TestCase):
    RATIFIED = {
        "slopes": (
            "Unitree-Go2-Slopes-G1Cmd",
            2,
            "7353279_2",
            "bef6eda9ad0f931b07cbb13196ffd358304aa1ba1962e0969b02cb0f612f9cb0",
        ),
        "rough": (
            "Unitree-Go2-RandomRough-G1Cmd",
            0,
            "7353279_3",
            "a995735670ca7c0829bdbe3c5e0938e3f21263b142234ce602a9043fca20407c",
        ),
        "waves": (
            "Unitree-Go2-Waves-G1Cmd",
            1,
            "7353279_7",
            "81a0738ee02fcdee045a7c7066e6d95c6306580acb160d7fceda11e135a34437",
        ),
    }

    def test_every_family_resolves_to_its_ratified_expert(self) -> None:
        import json

        from scaldp.supervision.manifests import (
            load_teacher_records,
            student_family_records,
        )

        manifest_path = ROOT / "configs/go2_teachers/artifacts.json"
        records = student_family_records(
            load_teacher_records(manifest_path, require_all_families=False)
        )
        self.assertEqual(set(records), set(FAMILIES))
        rows = json.loads(manifest_path.read_text(encoding="utf-8"))["specialists"]
        for family, (task_id, seed, job, digest) in self.RATIFIED.items():
            with self.subTest(family=family):
                record = records[family]
                self.assertEqual((record.task_id, record.sha256), (task_id, digest))
                row = rows[f"go2_{family}_g1cmd"]
                self.assertEqual(
                    (row["seed"], row["training_run"]["kit_job"]), (seed, job)
                )
                self.assertEqual(
                    row["checkpoint"]["path"], f"go2_{family}_g1cmd/model_9999.pt"
                )
                self.assertIn(
                    "Ratified by Chris 2026-09-29", row["evaluation"]["selection_rule"]
                )


class Go2MixedTaskTests(unittest.TestCase):
    def test_task_row_is_recipe_a_mixed_and_not_a_campaign_task(self) -> None:
        spec = get_task_spec(TASK)
        self.assertEqual((spec.robot, spec.family), ("go2", "mixed"))
        self.assertEqual(
            (spec.actor_obs_dim, spec.critic_obs_dim, spec.action_dim), (234, 261, 12)
        )
        self.assertEqual(spec.eval_lateral_command, (0.0, 0.0))
        self.assertFalse(spec.campaign_task)

    def test_the_task_trains_only_a_routed_run_with_a_known_allocation(self) -> None:
        config = load_config(KD)
        for name, mutate in {
            "no block": lambda c: c.pop("guided_distillation"),
            "conditions": lambda c: c["evaluation"].update(
                conditions=["play_headline"]
            ),
            "allocation": lambda c: c["terrain"].update(family_allocation="skewed"),
        }.items():
            with self.subTest(case=name):
                broken = copy.deepcopy(config)
                mutate(broken)
                with self.assertRaises(ValueError):
                    validate_config(broken)

    def test_run_name_carries_the_recipe_and_the_mixed_terrain(self) -> None:
        self.assertEqual(recipe_prefix(TASK), "g1cmd")
        self.assertEqual(terrain_slug(TASK), "mixed")


class UniformAllocationTests(unittest.TestCase):
    def test_restricted_go2_grid_is_skewed_until_reweighted(self) -> None:
        restricted = restrict_sub_terrains(dict(GO2_ROUGH_SUB_TERRAINS), FAMILIES)
        self.assertEqual(
            family_columns(restricted), Counter(stairs=10, slopes=5, rough=3, waves=2)
        )
        uniform = uniform_family_proportions(restricted, FAMILIES)
        self.assertEqual(
            family_columns(uniform), Counter(stairs=5, slopes=5, rough=5, waves=5)
        )

    def test_reweighting_copies_and_refuses_unrestricted_grids(self) -> None:
        restricted = restrict_sub_terrains(dict(GO2_ROUGH_SUB_TERRAINS), FAMILIES)
        uniform_family_proportions(restricted, FAMILIES)
        self.assertEqual(restricted["random_rough"].proportion, 0.1)
        with self.assertRaises(ValueError):
            uniform_family_proportions(
                dict(GO2_ROUGH_SUB_TERRAINS), ("stairs", "slopes")
            )


class Go2MixedGridEnvTests(unittest.TestCase):
    def setUp(self) -> None:
        try:
            import mjlab.tasks  # noqa: F401
            import src.tasks  # noqa: F401
        except ImportError:  # pragma: no cover - the simulation image supplies both
            self.skipTest(
                "mjlab and the unitree_rl_mjlab tasks run in the simulation image"
            )

    def test_registered_grid_has_recipe_a_commands_and_uniform_columns(self) -> None:
        from mjlab.tasks.registry import load_env_cfg

        from scaldp.envs.mixed_recipe import configure_mixed_family_terrain

        config = load_env_cfg(TASK, play=False)
        twist = config.commands["twist"].ranges
        self.assertEqual(
            (twist.lin_vel_x, twist.lin_vel_y, twist.ang_vel_z),
            ((0.0, 1.0), (0.0, 0.0), (-1.0, 1.0)),
        )
        self.assertNotIn("command_vel", config.curriculum)
        self.assertEqual(config.scene.terrain.max_init_terrain_level, 2)
        generator = config.scene.terrain.terrain_generator
        columns = configure_mixed_family_terrain(
            generator,
            families=FAMILIES,
            num_rows=10,
            num_cols=20,
            seed=0,
            family_allocation="uniform",
        )
        self.assertEqual(
            Counter(c.family for c in columns),
            Counter(stairs=5, slopes=5, rough=5, waves=5),
        )


if __name__ == "__main__":
    unittest.main()
