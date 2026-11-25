"""Contracts for the Go2 forward-scan expert tasks."""

import unittest


TASKS = {
    "Unitree-Go2-Stairs-G1Cmd-FwdScan": {"pyramid_stairs", "pyramid_stairs_inv"},
    "Unitree-Go2-Slopes-G1Cmd-FwdScan": {"hf_pyramid_slope", "hf_pyramid_slope_inv"},
    "Unitree-Go2-Rough-G1Cmd-FwdScan": {"random_rough"},
    "Unitree-Go2-Waves-G1Cmd-FwdScan": {"wave_terrain"},
}


class Go2ForwardScanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import src.tasks  # noqa: F401

        from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg

        cls.list_tasks = staticmethod(list_tasks)
        cls.load_env_cfg = staticmethod(load_env_cfg)
        cls.load_rl_cfg = staticmethod(load_rl_cfg)

    def test_registered_configs_preserve_recipe_a_and_use_clean_matched_scan(self):
        from src.tasks.velocity.config.go2.env_cfgs import (
            unitree_go2_random_rough_g1cmd_env_cfg,
            unitree_go2_slopes_g1cmd_env_cfg,
            unitree_go2_stairs_g1cmd_env_cfg,
            unitree_go2_waves_g1cmd_env_cfg,
        )
        from src.tasks.velocity.config.go2.rl_cfg import unitree_go2_ppo_runner_cfg

        baselines = {
            "Unitree-Go2-Stairs-G1Cmd-FwdScan": unitree_go2_stairs_g1cmd_env_cfg,
            "Unitree-Go2-Slopes-G1Cmd-FwdScan": unitree_go2_slopes_g1cmd_env_cfg,
            "Unitree-Go2-Rough-G1Cmd-FwdScan": unitree_go2_random_rough_g1cmd_env_cfg,
            "Unitree-Go2-Waves-G1Cmd-FwdScan": unitree_go2_waves_g1cmd_env_cfg,
        }
        self.assertEqual(set(TASKS), set(baselines))
        self.assertEqual(
            {task_id for task_id in self.list_tasks() if task_id.endswith("-FwdScan")},
            set(TASKS),
        )

        for task_id, baseline_cfg_fn in baselines.items():
            with self.subTest(task_id=task_id):
                cfg = self.load_env_cfg(task_id)
                play_cfg = self.load_env_cfg(task_id, play=True)
                baseline = baseline_cfg_fn()
                self.assertEqual(cfg.commands, baseline.commands)
                self.assertEqual(cfg.rewards, baseline.rewards)
                self.assertEqual(cfg.terminations, baseline.terminations)
                self.assertEqual(self.load_rl_cfg(task_id), unitree_go2_ppo_runner_cfg())
                terrain_cfg = cfg.scene.terrain.terrain_generator
                self.assertEqual(set(terrain_cfg.sub_terrains), TASKS[task_id])

                scans = [sensor for sensor in cfg.scene.sensors if sensor.name == "forward_terrain_scan"]
                self.assertEqual(len(scans), 1)
                scan = scans[0]
                self.assertEqual(scan.pattern.size, (3.0, 1.0))
                self.assertEqual(scan.pattern.resolution, 0.1)
                self.assertEqual(scan.pattern.x_offset, 0.7)
                self.assertEqual(scan.max_distance, 5.0)
                self.assertFalse(any(sensor.name == "terrain_scan" for sensor in cfg.scene.sensors))

                actor_scan = cfg.observations["actor"].terms["height_scan"]
                critic_scan = cfg.observations["critic"].terms["height_scan"]
                self.assertEqual(actor_scan.params["sensor_name"], scan.name)
                self.assertEqual(critic_scan.params["sensor_name"], scan.name)
                self.assertEqual(actor_scan.scale, 0.2)
                self.assertEqual(critic_scan.scale, 0.2)
                self.assertEqual((actor_scan.noise.n_min, actor_scan.noise.n_max), (-0.1, 0.1))
                self.assertIsNone(critic_scan.noise)

                play_scan = next(
                    sensor for sensor in play_cfg.scene.sensors
                    if sensor.name == "forward_terrain_scan"
                )
                self.assertEqual(play_scan.pattern.size, (3.0, 1.0))

    def test_env_build_has_ratified_dimensions_and_ray_geometry(self):
        from mjlab.envs import ManagerBasedRlEnv

        for task_id in TASKS:
            with self.subTest(task_id=task_id):
                cfg = self.load_env_cfg(task_id)
                cfg.scene.num_envs = 1
                env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
                try:
                    self.assertEqual(env.observation_manager.group_obs_dim["actor"], (388,))
                    self.assertEqual(env.observation_manager.group_obs_dim["critic"], (415,))
                    scan = env.scene.sensors["forward_terrain_scan"]
                    self.assertEqual(scan.num_rays, 341)
                    self.assertAlmostEqual(float(scan._local_offsets[:, 1].min()), -0.5)
                    self.assertAlmostEqual(float(scan._local_offsets[:, 1].max()), 0.5)
                    self.assertAlmostEqual(float(scan._local_offsets[:, 0].min()), -0.8)
                    self.assertAlmostEqual(float(scan._local_offsets[:, 0].max()), 2.2)
                finally:
                    env.close()


if __name__ == "__main__":
    unittest.main()
