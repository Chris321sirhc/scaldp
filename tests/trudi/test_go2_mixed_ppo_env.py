"""CR (2026-10-03): resolved mixed PPO config on Go2; the 2-iteration train gate
checks the live dimensions on top of these structural assertions."""

import unittest

try:
    import mjlab.tasks
    import src.tasks
    from mjlab.tasks.registry import load_env_cfg

    HAS_MJLAB = True
except ImportError:
    HAS_MJLAB = False

from tests.trudi.test_go2_stairs_envs import _walk

MIXED_TASK = "Unitree-Go2-Rough-G1Cmd-Mixed"
FAMILIES = ("Stairs", "Slopes", "RandomRough", "Waves")
# The six cells the keyword union keeps, verbatim from the shared generator
# (mjlab.terrains.config.ROUGH_TERRAINS_CFG.sub_terrains minus "flat").
TEACHER_CELLS = {
    "hf_pyramid_slope",
    "hf_pyramid_slope_inv",
    "pyramid_stairs",
    "pyramid_stairs_inv",
    "random_rough",
    "wave_terrain",
}


@unittest.skipUnless(HAS_MJLAB, "resolved task configs require mjlab")
class MixedPpoConfigTests(unittest.TestCase):
    def test_teacher_union_and_three_lifts(self):
        for play in (False, True):
            with self.subTest(play=play):
                cfg = load_env_cfg(MIXED_TASK, play=play)
                generator = cfg.scene.terrain.terrain_generator
                union = set()
                for family in FAMILIES:
                    specialist = load_env_cfg(f"Unitree-Go2-{family}-G1Cmd", play=play)
                    union.update(
                        specialist.scene.terrain.terrain_generator.sub_terrains
                    )
                self.assertEqual(set(generator.sub_terrains), union)
                self.assertEqual(set(generator.sub_terrains), TEACHER_CELLS)
                self.assertNotIn("flat", generator.sub_terrains)
                self.assertEqual(generator.difficulty_range, (0.0, 1.0))
                self.assertEqual(cfg.sim.nconmax, 140)
                self.assertEqual(cfg.sim.mujoco.ccd_iterations, 500)
                if not play:
                    self.assertEqual((generator.num_rows, generator.num_cols), (10, 20))

    def test_recipe_a_commands_survive(self):
        cfg = load_env_cfg(MIXED_TASK)
        twist = cfg.commands["twist"]
        self.assertEqual(twist.ranges.lin_vel_x, (0.0, 1.0))
        self.assertEqual(twist.ranges.lin_vel_y, (0.0, 0.0))
        self.assertEqual(twist.ranges.ang_vel_z, (-1.0, 1.0))
        self.assertNotIn("command_vel", cfg.curriculum)
        self.assertEqual(cfg.scene.terrain.max_init_terrain_level, 2)

    def test_bare_scan_observation_and_action_contract(self):
        cfg = load_env_cfg(MIXED_TASK)
        specialist = load_env_cfg("Unitree-Go2-Stairs-G1Cmd")
        self.assertEqual(_walk(cfg.observations), _walk(specialist.observations))
        self.assertEqual(_walk(cfg.actions), _walk(specialist.actions))
        self.assertEqual(_walk(cfg.scene.entities), _walk(specialist.scene.entities))
        self.assertEqual(_walk(cfg.scene.sensors), _walk(specialist.scene.sensors))
        scan = cfg.observations["actor"].terms["height_scan"]
        self.assertIsNotNone(scan.noise)
        self.assertEqual((scan.noise.n_min, scan.noise.n_max), (-0.1, 0.1))
        self.assertTrue(cfg.observations["actor"].enable_corruption)
        self.assertFalse(cfg.observations["critic"].enable_corruption)
        # Widths of the Go2 terms: 12 actions, 187 scan rays, 4 feet.
        widths = {
            "base_ang_vel": 3,
            "projected_gravity": 3,
            "command": 3,
            "phase": 2,
            "joint_pos": 12,
            "joint_vel": 12,
            "actions": 12,
            "height_scan": 187,
            "base_lin_vel": 3,
            "foot_height": 4,
            "foot_air_time": 4,
            "foot_contact": 4,
            "foot_contact_forces": 12,
        }
        actor = sum(widths[name] for name in cfg.observations["actor"].terms)
        critic = sum(widths[name] for name in cfg.observations["critic"].terms)
        self.assertEqual((actor, critic, widths["actions"]), (234, 261, 12))

    def test_parent_and_clean_grids_are_unchanged_and_configs_independent(self):
        cfg = load_env_cfg(MIXED_TASK)
        cfg.scene.terrain.terrain_generator.sub_terrains.clear()
        parent = load_env_cfg("Unitree-Go2-Rough-G1Cmd")
        self.assertIn("flat", parent.scene.terrain.terrain_generator.sub_terrains)
        self.assertEqual(parent.sim.nconmax, 35)
        self.assertEqual(
            len(parent.scene.terrain.terrain_generator.sub_terrains),
            len(TEACHER_CELLS) + 1,
        )
        clean = load_env_cfg("Unitree-Go2-Stairs-G1Cmd-Clean")
        self.assertIsNone(clean.observations["actor"].terms["height_scan"].noise)
        self.assertTrue(
            load_env_cfg(MIXED_TASK).scene.terrain.terrain_generator.sub_terrains
        )


if __name__ == "__main__":
    unittest.main()
