"""Training-side waves spawn lift (H-E155): opt-in read, reset hook, naming."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from scaldp.envs.spawn_lift import (
    TRAINING_SPAWN_LIFT_SCOPE,
    TrainingWavesSpawnLift,
    spawn_lift_requested,
    spawn_lift_rule,
    waves_columns,
)
from scaldp.envs.terrain import TerrainColumn
from scaldp.runs.naming import recipe_terrain

# One 2 m x 2 m heightfield, 0.2 m tall, centred at (3, 0, -0.1) like mjlab's
# wave tile (geom at -max_height/2). Elevation rises linearly along +x.
NODES = 21
MJCF = f"""
<mujoco>
  <asset>
    <hfield name="wave" nrow="{NODES}" ncol="{NODES}" size="1 1 0.2 0.05"/>
  </asset>
  <worldbody>
    <body name="terrain" pos="3 0 0">
      <geom type="hfield" hfield="wave" pos="0 0 -0.1"/>
    </body>
  </worldbody>
</mujoco>
"""


def ramp_model():
    model = mujoco.MjModel.from_xml_string(MJCF)
    ramp = np.tile(np.linspace(0.0, 1.0, NODES), (NODES, 1))  # columns run along x
    model.hfield_data[:] = ramp.reshape(-1)
    return model


class RequestTests(unittest.TestCase):
    def test_absent_false_and_non_bool_refused(self):
        self.assertFalse(spawn_lift_requested({}))
        self.assertFalse(spawn_lift_requested({"terrain": {}}))
        self.assertFalse(spawn_lift_requested(None))
        self.assertFalse(spawn_lift_requested({"terrain": {"spawn_lift": False}}))
        self.assertTrue(spawn_lift_requested({"terrain": {"spawn_lift": True}}))
        with self.assertRaisesRegex(ValueError, "must be a boolean"):
            spawn_lift_requested({"terrain": {"spawn_lift": "yes"}})

    def test_rule_record_keeps_the_evaluator_fields_and_names_the_training_scope(self):
        from scaldp.eval.protocols.spawn import SPAWN_RULE

        rule = spawn_lift_rule()
        self.assertEqual(rule["id"], SPAWN_RULE["id"])
        self.assertEqual(rule["scope"], TRAINING_SPAWN_LIFT_SCOPE)
        self.assertEqual(
            {k: v for k, v in rule.items() if k != "scope"},
            {k: v for k, v in SPAWN_RULE.items() if k != "scope"},
        )


class LiftTests(unittest.TestCase):
    """Every training reset (initial and auto-resets), pre-reset origins, waves only."""

    def env_double(self, terrain_types, roots, origins_z):
        n = len(roots)
        qpos = torch.zeros(n, 7)
        qpos[:, 3] = 1.0
        origins = torch.zeros(n, 3)
        origins[:, 2] = torch.tensor(origins_z)
        robot = SimpleNamespace(
            data=SimpleNamespace(data=SimpleNamespace(qpos=qpos)),
            indexing=SimpleNamespace(free_joint_q_adr=torch.arange(7)),
        )

        def write_root_link_pose_to_sim(pose, env_ids):
            qpos[env_ids] = pose

        robot.write_root_link_pose_to_sim = write_root_link_pose_to_sim
        terrain = SimpleNamespace(
            env_origins=origins,
            terrain_types=torch.tensor(terrain_types, dtype=torch.long),
        )
        scene_type = type("Scene", (dict,), {"terrain": terrain})
        env = SimpleNamespace(
            device="cpu",
            num_envs=n,
            sim=SimpleNamespace(mj_model=ramp_model()),
            scene=scene_type({"robot": robot}),
        )
        native_calls = []

        def native_reset_idx(env_ids=None):
            # reset_base: root over the CURRENT origin, 0.32 m up.
            ids = (
                list(range(n)) if env_ids is None else torch.as_tensor(env_ids).tolist()
            )
            native_calls.append(ids)
            for i in ids:
                qpos[i, :2] = torch.tensor(roots[i])
                qpos[i, 2] = origins[i, 2] + 0.32
            # randomize_terrain / curriculum: the origin now names the next tile.
            for i in ids:
                origins[i, 2] = 5.0

        env._reset_idx = native_reset_idx
        return env, qpos, native_calls

    def test_full_reset_lifts_only_waves_column_envs_from_the_pre_reset_origin(self):
        # env 1's column is waves (column 1 of the grid); 0 and 2 are not.
        env, qpos, calls = self.env_double(
            [0, 1, 2], [(3.5, 0.0), (3.5, 0.0), (2.3, 0.0)], [0.0, 0.0, 0.0]
        )
        lift = TrainingWavesSpawnLift(env, [1])
        lift.install()
        env._reset_idx(None)
        self.assertEqual(calls, [[0, 1, 2]])
        # The waves env is lifted by its footprint maximum (0.075 m above the
        # origin at x = 3.75); the others keep the native reset height.
        self.assertAlmostEqual(qpos[1, 2].item(), 0.395, places=5)
        self.assertAlmostEqual(qpos[0, 2].item(), 0.32, places=6)
        self.assertAlmostEqual(qpos[2, 2].item(), 0.32, places=6)
        self.assertEqual((lift.resets, lift.lifted), (1, 1))
        self.assertAlmostEqual(lift.max_lift_m, 0.075, places=5)

    def test_selection_follows_the_column_the_reset_names_not_a_frozen_id_list(self):
        # The probe pins whole grids per family: the same env id can sit on a
        # stairs column in one reset and a waves column in the next. A frozen
        # construction-time id list lifts the wrong environments (H-E155 smoke).
        env, qpos, _ = self.env_double([0], [(3.5, 0.0)], [0.0])
        lift = TrainingWavesSpawnLift(env, [1])
        lift.install()
        env._reset_idx(None)  # env 0 on column 0 (not waves): untouched, no lookup.
        self.assertAlmostEqual(qpos[0, 2].item(), 0.32, places=6)
        self.assertEqual((lift.resets, lift.lifted), (0, 0))
        env.scene.terrain.terrain_types = torch.tensor([1], dtype=torch.long)
        env.scene.terrain.env_origins[0, 2] = 0.0  # pinned back to a row-0 tile.
        env._reset_idx(None)  # same env, now on the waves column: lifted.
        self.assertAlmostEqual(qpos[0, 2].item(), 0.395, places=5)
        self.assertEqual((lift.resets, lift.lifted), (1, 1))

    def test_waves_only_grid_lifts_every_requested_env_without_a_column_lookup(self):
        env, qpos, _ = self.env_double([], [(3.5, 0.0)], [0.0])
        env.scene.terrain = SimpleNamespace(env_origins=env.scene.terrain.env_origins)
        lift = TrainingWavesSpawnLift(env, None)
        lift.install()
        env._reset_idx(None)
        self.assertAlmostEqual(qpos[0, 2].item(), 0.395, places=5)
        self.assertEqual((lift.resets, lift.lifted), (1, 1))

    def test_auto_reset_lifts_the_waves_subset_of_the_ended_envs(self):
        # envs 0 and 2 sit on the waves column, env 1 does not.
        env, qpos, calls = self.env_double(
            [1, 2, 1], [(3.5, 0.0), (3.5, 0.0), (3.5, 0.0)], [0.0, 0.0, 0.0]
        )
        lift = TrainingWavesSpawnLift(env, [1])
        lift.install()
        env._reset_idx(torch.tensor([0, 1]))
        self.assertEqual(calls, [[0, 1]])
        # env 0 (waves, ended): native reset plus footprint lift. env 1 (rough,
        # ended): the native reset alone. env 2 (waves, mid-episode): untouched.
        self.assertAlmostEqual(qpos[0, 2].item(), 0.395, places=5)
        self.assertAlmostEqual(qpos[1, 2].item(), 0.32, places=6)
        self.assertAlmostEqual(qpos[2, 2].item(), 0.0, places=6)
        self.assertEqual((lift.resets, lift.lifted), (1, 1))
        # An auto-reset that names no waves env lifts nothing and counts nothing.
        env._reset_idx(torch.tensor([1]))
        self.assertEqual(calls, [[0, 1], [1]])
        self.assertEqual((lift.resets, lift.lifted), (1, 1))

    def test_spawn_below_the_surface_is_never_lowered_and_still_counted(self):
        env, qpos, _ = self.env_double([1], [(2.3, 0.0)], [0.0])
        lift = TrainingWavesSpawnLift(env, [1])
        lift.install()
        env._reset_idx(None)
        # The footprint stays under the tile origin: lift 0, reset still counted.
        self.assertAlmostEqual(qpos[0, 2].item(), 0.32, places=6)
        self.assertEqual((lift.resets, lift.lifted), (1, 0))
        self.assertEqual(lift.max_lift_m, 0.0)

    def test_record_names_the_rule_its_scope_and_its_columns(self):
        env, _, _ = self.env_double([1], [(3.5, 0.0)], [0.0])
        lift = TrainingWavesSpawnLift(env, [0, 1])
        record = lift.record()
        self.assertEqual(record["rule"], spawn_lift_rule())
        self.assertEqual(record["waves_columns"], [0, 1])
        self.assertEqual((record["resets"], record["lifted_resets"]), (0, 0))

    def test_empty_column_list_is_refused_and_none_means_every_env(self):
        env, _, _ = self.env_double([], [], [])
        with self.assertRaisesRegex(ValueError, "at least one waves column"):
            TrainingWavesSpawnLift(env, [])
        self.assertIsNone(TrainingWavesSpawnLift(env, None).columns)


class WavesColumnTests(unittest.TestCase):
    def test_columns_follow_the_column_map_families(self):
        columns = (
            TerrainColumn(0, "pyramid_stairs", "stairs"),
            TerrainColumn(1, "waves_0", "waves"),
            TerrainColumn(2, "random_rough", "rough"),
            TerrainColumn(3, "waves_1", "waves"),
        )
        self.assertEqual(waves_columns(columns), [1, 3])

    def test_grid_without_waves_column_is_refused(self):
        columns = (TerrainColumn(0, "pyramid_stairs", "stairs"),)
        with self.assertRaisesRegex(ValueError, "no waves column"):
            waves_columns(columns)


class NamingTests(unittest.TestCase):
    def test_h1a_family_token_carries_the_variant_only_when_lifted(self):
        h1a = {"recipe_parameters": {"scope": "h1a", "family": "waves"}}
        self.assertEqual(recipe_terrain(h1a), "waves")
        lifted = {"recipe_parameters": {"scope": "h1a", "family": "waves"},
                  "terrain": {"spawn_lift": True}}
        self.assertEqual(recipe_terrain(lifted), "waves-spawnlift")
        stairs = {"recipe_parameters": {"scope": "h1a", "family": "stairs"},
                  "terrain": {"spawn_lift": True}}
        self.assertEqual(recipe_terrain(stairs), "stairs-spawnlift")

    def test_flat_waves_task_keeps_its_slug_and_takes_the_variant(self):
        flat = {"task_id": "Unitree-Go2-Waves-G1Cmd-FwdScan",
                "terrain": {"spawn_lift": True}}
        self.assertEqual(recipe_terrain(flat), "waves-fwdscan-spawnlift")
        self.assertIsNone(recipe_terrain({"task_id": "Unitree-Go2-Waves-G1Cmd-FwdScan"}))

    def test_mixed_final_task_takes_the_variant_over_mixed(self):
        final = {"task_id": "Unitree-Go2-Rough-G1Cmd-Depth",
                 "terrain": {"spawn_lift": True}}
        self.assertEqual(recipe_terrain(final), "mixed-spawnlift")


class ValidationTests(unittest.TestCase):
    def test_mixed_terrain_refuses_a_non_bool_lift(self):
        from scaldp.config import _validate_mixed_terrain

        terrain = {
            "num_rows": 10, "num_cols": 20, "seed": 0,
            "difficulty_range": [0.0, 1.0], "restrict_to_teacher_subterrains": True,
            "families": ["stairs", "slopes", "rough", "waves"],
        }
        _validate_mixed_terrain({"terrain": terrain}, require_families=True)
        terrain["spawn_lift"] = "on"
        with self.assertRaisesRegex(ValueError, "terrain.spawn_lift must be a boolean"):
            _validate_mixed_terrain({"terrain": terrain}, require_families=True)

    def test_validate_config_refuses_the_lift_off_the_waves_family(self):
        from scaldp.config import validate_config

        config = {
            "task_id": "Unitree-G1-Stairs", "terrain_family": "stairs",
            "terrain": {"spawn_lift": True},
        }
        with self.assertRaisesRegex(ValueError, "waves-family training"):
            validate_config(config)


class BuilderScopeTests(unittest.TestCase):
    """Option (a): mixed builders take waves_spawn_lift=False by default.

    Direct callers (in-training eval, routed stratified eval, qualitative media,
    routed playback, expert disagreement diagnostic) keep native resets. Only the
    training env path (build_run_env) passes the opt-in flag.
    """

    def test_mixed_builders_default_to_unlifted_even_with_lifted_config(self):
        from unittest.mock import patch
        from scaldp.envs.builders import (
            build_mixed_run_env,
            build_routed_mixed_env,
            build_run_env,
        )

        config = {
            "task_id": "Unitree-Go2-Rough-G1Cmd-Depth",
            "seed": 0,
            "contract": {
                "actor_observation_dim": 47,
                "critic_observation_dim": 1222,
                "action_dim": 12,
                "control_frequency_hz": 50,
            },
            "terrain": {
                "num_rows": 10,
                "num_cols": 20,
                "seed": 0,
                "difficulty_range": [0.0, 1.0],
                "restrict_to_teacher_subterrains": True,
                "families": ["stairs", "slopes", "rough", "waves"],
                "spawn_lift": True,
            },
        }

        captured_kwargs = []

        def fake_build(*args, **kwargs):
            captured_kwargs.append(kwargs)
            return object()

        fake_settings = SimpleNamespace(
            routing=SimpleNamespace(families=("stairs", "slopes", "rough", "waves"))
        )

        def fake_parse(cfg):
            if cfg.get("task_id") == "Candidate-A-Go2-Mixed":
                return fake_settings
            return None

        with (
            patch(
                "scaldp.envs.builders.build_mixed_family_env", side_effect=fake_build
            ),
            patch(
                "scaldp.envs.builders.parse_guided_settings", side_effect=fake_parse
            ),
        ):
            # Direct build for eval/media/playback defaults to False
            build_mixed_run_env(config, 2, "cpu", 0)
            self.assertFalse(captured_kwargs[-1]["waves_spawn_lift"])

            # Explicit caller override is respected
            build_mixed_run_env(config, 2, "cpu", 0, waves_spawn_lift=True)
            self.assertTrue(captured_kwargs[-1]["waves_spawn_lift"])

            # build_run_env (training path) forwards the opt-in lift
            build_run_env(config, 2, "cpu")
            self.assertTrue(captured_kwargs[-1]["waves_spawn_lift"])

            # Unlifted config passes False through build_run_env
            unlifted = dict(config, terrain=dict(config["terrain"], spawn_lift=False))
            build_run_env(unlifted, 2, "cpu")
            self.assertFalse(captured_kwargs[-1]["waves_spawn_lift"])

            # Routed builder also defaults to False when called directly
            routed_mixed = dict(
                config,
                task_id="Candidate-A-Go2-Mixed",
            )
            build_routed_mixed_env(routed_mixed, 2, "cpu", 0)
            self.assertFalse(captured_kwargs[-1]["waves_spawn_lift"])

            # And forwards True through build_run_env when guided settings match
            build_run_env(routed_mixed, 2, "cpu")
            self.assertTrue(captured_kwargs[-1]["waves_spawn_lift"])


if __name__ == "__main__":
    unittest.main()
