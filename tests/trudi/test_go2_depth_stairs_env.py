"""The depth task inherits recipe A's native Go2 stairs grid and contract."""

import unittest

try:
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401

    HAS_MJLAB = True
except ImportError:
    HAS_MJLAB = False

from tests.trudi.test_go2_stairs_envs import _walk


@unittest.skipUnless(HAS_MJLAB, "Go2 depth stairs configs require mjlab")
class DepthStairsEnvTests(unittest.TestCase):
    def test_train_and_play_keep_parent_physics_and_stairs_proportions(self):
        from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, list_tasks
        from src.tasks.velocity.config.go2.depth_env_cfg import (
            unitree_go2_stairs_g1cmd_depth_env_cfg,
        )
        from src.tasks.velocity.config.go2.env_cfgs import (
            unitree_go2_stairs_g1cmd_env_cfg,
        )
        from src.tasks.velocity.config.go2.depth_rl_cfg import (
            unitree_go2_depth_ppo_runner_cfg,
        )

        task = "Unitree-Go2-Stairs-G1Cmd-Depth"
        self.assertIn(task, list_tasks())
        self.assertEqual(
            _walk(load_rl_cfg(task)), _walk(unitree_go2_depth_ppo_runner_cfg())
        )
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
            "forward_height_scan": 961,
        }
        for play in (False, True):
            with self.subTest(play=play):
                parent = unitree_go2_stairs_g1cmd_env_cfg(play=play)
                cfg = load_env_cfg(task, play=play)
                expected = unitree_go2_stairs_g1cmd_depth_env_cfg(play=play)
                self.assertEqual(_walk(cfg), _walk(expected))
                for field in (
                    "commands",
                    "actions",
                    "rewards",
                    "terminations",
                    "curriculum",
                ):
                    self.assertEqual(
                        _walk(getattr(cfg, field)), _walk(getattr(parent, field))
                    )
                self.assertEqual(_walk(cfg.sim), _walk(parent.sim))
                self.assertEqual(_walk(cfg.scene.terrain), _walk(parent.scene.terrain))
                terrains = cfg.scene.terrain.terrain_generator.sub_terrains
                self.assertEqual(
                    set(terrains), {"pyramid_stairs", "pyramid_stairs_inv"}
                )
                self.assertEqual(
                    {name: t.proportion for name, t in terrains.items()},
                    {
                        name: t.proportion
                        for name, t in parent.scene.terrain.terrain_generator.sub_terrains.items()
                    },
                )
                self.assertEqual(
                    tuple(cfg.observations["critic"].terms)[:-1],
                    tuple(parent.observations["critic"].terms),
                )
                self.assertNotIn("teacher", cfg.observations)
                self.assertEqual(
                    sum(widths[n] for n in cfg.observations["critic"].terms), 1222
                )
                self.assertNotIn(
                    "forward_height_scan", parent.observations["critic"].terms
                )
                self.assertNotIn(
                    "forward_terrain_scan",
                    {sensor.name for sensor in parent.scene.sensors},
                )
                self.assertNotIn("height_scan", cfg.observations["actor"].terms)
                self.assertEqual(
                    sum(widths[n] for n in cfg.observations["actor"].terms), 47
                )
                self.assertEqual(
                    sum(widths[n] for n in cfg.observations["critic"].terms), 1222
                )
                camera = next(
                    sensor
                    for sensor in cfg.scene.sensors
                    if sensor.name == "front_depth"
                )
                self.assertEqual(
                    (camera.parent_body, camera.pos, camera.quat),
                    (
                        "robot/base_link",
                        (0.350, 0.0, 0.100),
                        (0.6472, 0.2848, -0.2848, -0.6472),
                    ),
                )
                self.assertEqual(
                    (camera.width, camera.height, camera.fovy), (87, 58, 58.0)
                )
                term = cfg.observations["camera"].terms["front_depth"]
                self.assertEqual(
                    (term.delay_min_lag, term.delay_max_lag, term.delay_per_env),
                    (7, 7, False),
                )
                # CW-46-01: camera corruption stays on in train and play.
                self.assertTrue(cfg.observations["camera"].enable_corruption)
                from mjlab.utils.noise import GaussianNoiseCfg

                self.assertIsInstance(term.noise, GaussianNoiseCfg)
                self.assertEqual(
                    (term.noise.mean, term.noise.std, term.noise.operation),
                    (0.0, 0.0115470054, "add"),
                )
                self.assertEqual(term.clip, (-0.5, 0.5))


class RestoreBareActorUnoiseTests(unittest.TestCase):
    """The play profile restores actor corruption for scan and depth actors alike."""

    @staticmethod
    def _cfg(corrupt, **terms):
        from types import SimpleNamespace

        return SimpleNamespace(
            observations={
                "actor": SimpleNamespace(enable_corruption=corrupt, terms=dict(terms))
            }
        )

    def test_depth_actor_without_scan_restores_corruption_only(self):
        from scaldp.envs.recipe import _restore_bare_actor_unoise

        play, bare = (
            self._cfg(False, joint_pos="play"),
            self._cfg(True, joint_pos="bare"),
        )
        _restore_bare_actor_unoise(play, bare)
        self.assertTrue(play.observations["actor"].enable_corruption)
        self.assertEqual(play.observations["actor"].terms, {"joint_pos": "play"})

    def test_scan_actor_takes_the_bare_scan(self):
        from scaldp.envs.recipe import _restore_bare_actor_unoise

        play, bare = (
            self._cfg(False, height_scan="play"),
            self._cfg(True, height_scan="bare"),
        )
        _restore_bare_actor_unoise(play, bare)
        self.assertEqual(play.observations["actor"].terms["height_scan"], "bare")
        self.assertTrue(play.observations["actor"].enable_corruption)

    def test_depth_bridge_requires_bare_corruption_and_no_scan(self):
        from scaldp.envs.recipe import _depth_actor_corruption

        _depth_actor_corruption(self._cfg(True, joint_pos="bare"))
        with self.assertRaisesRegex(ValueError, "requires the bare actor corruption"):
            _depth_actor_corruption(self._cfg(False, joint_pos="play"))
        with self.assertRaisesRegex(
            ValueError, "height_scan without a declared Unoise"
        ):
            _depth_actor_corruption(self._cfg(True, height_scan="bare"))

    def test_depth_bridge_metadata_checks_actor_corruption(self):
        from types import SimpleNamespace
        from scaldp.envs.mjlab import _resolved_evaluation_metadata
        from scaldp.tasks import get_task_spec

        spec = get_task_spec("Unitree-Go2-Stairs-G1Cmd-Depth")
        cfg = self._cfg(True, joint_pos="bare")
        cfg.commands = {
            "twist": SimpleNamespace(
                ranges=SimpleNamespace(lin_vel_y=spec.eval_lateral_command)
            )
        }
        cfg.scene = SimpleNamespace(
            terrain=SimpleNamespace(
                terrain_generator=SimpleNamespace(
                    curriculum=False,
                    difficulty_range=(0.0, 1.0),
                    num_rows=spec.train_grid[0],
                    num_cols=spec.train_grid[1],
                )
            )
        )
        cfg.curriculum = {}
        cfg.episode_length_s = 20.0
        env = SimpleNamespace(cfg=cfg, step_dt=0.02)
        metadata = _resolved_evaluation_metadata(
            env, "training_bridge", spec=spec, expected_step_dt=0.02
        )
        self.assertTrue(metadata["bare_unoise"])
        self.assertEqual(metadata["grid_shape"], list(spec.train_grid))
        cfg.observations["actor"].enable_corruption = False
        with self.assertRaisesRegex(ValueError, "requires the bare actor corruption"):
            _resolved_evaluation_metadata(
                env, "training_bridge", spec=spec, expected_step_dt=0.02
            )
