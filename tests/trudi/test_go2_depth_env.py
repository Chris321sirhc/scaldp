"""Structural acceptance tests for the Go2 depth env factory."""

import unittest

try:
    import mjlab.tasks  # noqa: F401
    import src.tasks  # noqa: F401

    HAS_MJLAB = True
except ImportError:
    HAS_MJLAB = False

from tests.trudi.test_go2_stairs_envs import _walk


@unittest.skipUnless(HAS_MJLAB, "depth env cfgs require mjlab")
class DepthEnvTests(unittest.TestCase):
    def test_groups_camera_and_balanced_teacher_terrain(self):
        import torch
        from src.tasks.velocity.config.go2.depth_env_cfg import (
            unitree_go2_rough_g1cmd_depth_env_cfg,
        )
        from src.tasks.velocity.config.go2.env_cfgs import (
            unitree_go2_rough_g1cmd_mixed_env_cfg,
        )

        cfg = unitree_go2_rough_g1cmd_depth_env_cfg()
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
        groups = cfg.observations
        self.assertNotIn("teacher", groups)
        self.assertEqual(sum(widths[n] for n in groups["actor"].terms), 47)
        self.assertEqual(sum(widths[n] for n in groups["critic"].terms), 1222)
        sensors = {sensor.name: sensor for sensor in cfg.scene.sensors}
        parent_scan = next(
            sensor
            for sensor in unitree_go2_rough_g1cmd_mixed_env_cfg().scene.sensors
            if sensor.name == "terrain_scan"
        )
        self.assertEqual(_walk(sensors["terrain_scan"]), _walk(parent_scan))
        camera = sensors["front_depth"]
        self.assertEqual(
            (camera.parent_body, camera.pos, camera.quat),
            (
                "robot/base_link",
                (0.350, 0.0, 0.100),
                (0.6472, 0.2848, -0.2848, -0.6472),
            ),
        )
        self.assertEqual((camera.width, camera.height, camera.fovy), (87, 58, 58.0))
        self.assertEqual(camera.data_types, ("depth",))
        term = groups["camera"].terms["front_depth"]
        self.assertEqual(
            term.params, {"sensor_name": "front_depth", "near": 0.3, "far": 3.0}
        )
        self.assertEqual(
            (term.delay_min_lag, term.delay_max_lag, term.delay_per_env), (7, 7, False)
        )
        scan = sensors["forward_terrain_scan"]
        self.assertEqual(
            (
                scan.frame.name,
                scan.ray_alignment,
                scan.max_distance,
                scan.exclude_parent_body,
            ),
            ("base_link", "yaw", 5.0, True),
        )
        offsets, directions = scan.pattern.generate_rays(None, "cpu")
        self.assertEqual(tuple(offsets.shape), (961, 3))
        torch.testing.assert_close(
            offsets.min(0).values, torch.tensor([-0.8, -1.5, 0.0]), atol=1e-6, rtol=0
        )
        torch.testing.assert_close(
            offsets.max(0).values, torch.tensor([2.2, 1.5, 0.0]), atol=1e-6, rtol=0
        )
        torch.testing.assert_close(
            directions, torch.tensor([[0.0, 0.0, -1.0]]).expand(961, -1)
        )
        forward_term = groups["critic"].terms["forward_height_scan"]
        self.assertEqual(forward_term.params, {"sensor_name": "forward_terrain_scan"})
        self.assertEqual(forward_term.scale, 0.2)
        self.assertIsNone(forward_term.noise)
        self.assertEqual(
            (forward_term.delay_min_lag, forward_term.delay_max_lag), (0, 0)
        )
        self.assertFalse(groups["critic"].enable_corruption)
        from scaldp.config import _validate_depth_contract
        from scaldp.tasks import get_task_spec

        expected = get_task_spec("Unitree-Go2-Rough-G1Cmd-Depth")
        # CW-46-03: the schema-1 contract is historical and refused by the
        # schema-2 task; the schema-2 contract with the strict noise/scan
        # metadata is the accepted one.
        with self.assertRaisesRegex(ValueError, "observation_schema_version"):
            _validate_depth_contract(
                {
                    "contract": {
                        "actor_observation_dim": 47,
                        "critic_observation_dim": 261,
                        "action_dim": 12,
                        "control_frequency_hz": 50,
                        "observation_schema_version": 1,
                        "teacher_observation_dim": 234,
                        "camera_shape": [1, 58, 87],
                    },
                    "perception": {
                        "sensor": "front_depth",
                        "near": 0.3,
                        "far": 3.0,
                        "fovy": 58.0,
                        "latency_steps": 7,
                        "parent_body": camera.parent_body,
                        "pos": camera.pos,
                        "quat": camera.quat,
                        "storage_dtype": "float32",
                    },
                },
                expected,
            )
        _validate_depth_contract(
            {
                "contract": {
                    "actor_observation_dim": 47,
                    "critic_observation_dim": 1222,
                    "action_dim": 12,
                    "control_frequency_hz": 50,
                    "observation_schema_version": 2,
                    "teacher_observation_dim": 5093,
                    "teacher_kind": "actor_camera",
                    "forward_scan_rays": 961,
                    "camera_shape": [1, 58, 87],
                },
                "perception": {
                    "sensor": "front_depth",
                    "near": 0.3,
                    "far": 3.0,
                    "fovy": 58.0,
                    "latency_steps": 7,
                    "parent_body": camera.parent_body,
                    "pos": camera.pos,
                    "quat": camera.quat,
                    "storage_dtype": "float32",
                    "camera_noise": {
                        "kind": "gaussian",
                        "units": "normalized",
                        "mean": 0.0,
                        "std": 0.0115470054,
                    },
                    "camera_clip": [-0.5, 0.5],
                },
            },
            expected,
        )
        self.assertEqual(
            {
                n: t.proportion
                for n, t in cfg.scene.terrain.terrain_generator.sub_terrains.items()
            },
            {
                "pyramid_stairs": 0.125,
                "pyramid_stairs_inv": 0.125,
                "hf_pyramid_slope": 0.125,
                "hf_pyramid_slope_inv": 0.125,
                "random_rough": 0.25,
                "wave_terrain": 0.25,
            },
        )

    def test_variants_are_independent_and_parent_contract_stays_intact(self):
        from src.tasks.velocity.config.go2.depth_env_cfg import (
            unitree_go2_rough_g1cmd_depth_env_cfg,
        )
        from src.tasks.velocity.config.go2.env_cfgs import (
            unitree_go2_rough_g1cmd_mixed_env_cfg,
        )

        first = unitree_go2_rough_g1cmd_depth_env_cfg()
        second = unitree_go2_rough_g1cmd_depth_env_cfg()
        first.scene.terrain.terrain_generator.sub_terrains.clear()
        self.assertEqual(len(second.scene.terrain.terrain_generator.sub_terrains), 6)
        parent = unitree_go2_rough_g1cmd_mixed_env_cfg()
        self.assertNotIn("teacher", parent.observations)
        self.assertIn("height_scan", parent.observations["actor"].terms)
        self.assertNotIn("forward_height_scan", parent.observations["critic"].terms)
        self.assertNotIn(
            "forward_terrain_scan", {sensor.name for sensor in parent.scene.sensors}
        )
        self.assertEqual(len(parent.scene.terrain.terrain_generator.sub_terrains), 6)
        self.assertEqual(
            _walk(parent.observations),
            _walk(unitree_go2_rough_g1cmd_mixed_env_cfg().observations),
        )


@unittest.skipUnless(HAS_MJLAB, "depth env cfgs require mjlab")
class DepthCameraNoiseTests(unittest.TestCase):
    """CW-46-01: additive Gaussian camera corruption in normalized units."""

    _STD = 0.0115470054

    def _camera_term(self, play: bool):
        from src.tasks.velocity.config.go2.depth_env_cfg import (
            unitree_go2_rough_g1cmd_depth_env_cfg,
        )

        cfg = unitree_go2_rough_g1cmd_depth_env_cfg(play=play)
        return (
            cfg,
            cfg.observations["camera"],
            cfg.observations["camera"].terms["front_depth"],
        )

    def test_camera_term_configures_noise_clip_and_corruption(self):
        for play in (False, True):
            with self.subTest(play=play):
                cfg, group, term = self._camera_term(play)
                self.assertTrue(group.enable_corruption)
                from mjlab.utils.noise import GaussianNoiseCfg

                self.assertIsInstance(term.noise, GaussianNoiseCfg)
                self.assertEqual(
                    (term.noise.mean, term.noise.std, term.noise.operation),
                    (0.0, self._STD, "add"),
                )
                self.assertEqual(term.clip, (-0.5, 0.5))
                # Sensor geometry, range and the 7-step delay stay untouched.
                self.assertEqual(
                    term.params, {"sensor_name": "front_depth", "near": 0.3, "far": 3.0}
                )
                self.assertEqual(
                    (term.delay_min_lag, term.delay_max_lag, term.delay_per_env),
                    (7, 7, False),
                )
                # Existing actor/critic terms keep parent settings; the actor scan
                # teacher group is removed and the forward scan is critic-only.
                from src.tasks.velocity.config.go2.env_cfgs import (
                    unitree_go2_rough_g1cmd_mixed_env_cfg,
                )

                parent = unitree_go2_rough_g1cmd_mixed_env_cfg(play=play)
                self.assertNotIn("teacher", cfg.observations)
                self.assertEqual(
                    _walk(
                        {
                            k: v
                            for k, v in cfg.observations["actor"].terms.items()
                            if k != "height_scan"
                        }
                    ),
                    _walk(
                        {
                            k: v
                            for k, v in parent.observations["actor"].terms.items()
                            if k != "height_scan"
                        }
                    ),
                )
                self.assertEqual(
                    _walk(
                        {
                            k: v
                            for k, v in cfg.observations["critic"].terms.items()
                            if k != "forward_height_scan"
                        }
                    ),
                    _walk(parent.observations["critic"].terms),
                )

    def test_noise_pipeline_matches_scan_rms_and_stays_bounded(self):
        import torch
        from mjlab.utils.buffers.delay_buffer import DelayBuffer

        _, _, term = self._camera_term(play=False)
        torch.manual_seed(46)
        # Interior pixels: values far from the -0.5/+0.5 clip band edges, so the
        # realized RMS estimates the configured std with sample tolerance.
        clean = torch.zeros(400, 1, 58, 87)
        noised = term.noise.apply(clean)
        rms = noised.pow(2).mean().sqrt().item()
        self.assertLess(abs(rms - self._STD), 0.1 * self._STD)
        self.assertLess(abs(noised.mean().item()), 0.1 * self._STD)
        # Pixels and environments draw independent noise.
        self.assertGreater(noised.view(400, -1).std(dim=1).min().item(), 0.0)
        # Clip bounds every output, including values pushed past the band.
        extreme = term.noise.apply(torch.full((50, 1, 58, 87), -0.499))
        bounded = extreme.clip_(min=term.clip[0], max=term.clip[1])
        self.assertGreaterEqual(bounded.min().item(), term.clip[0])
        self.assertLessEqual(bounded.max().item(), term.clip[1])
        # Noise precedes the delay: the 7-step queue stores realized noisy frames.
        delay = DelayBuffer(
            min_lag=7, max_lag=7, batch_size=3, device="cpu", per_env=False
        )
        frame = term.noise.apply(torch.full((3, 1, 58, 87), 0.25)).clip_(
            min=-0.5, max=0.5
        )
        delay.append(frame)
        torch.testing.assert_close(delay.compute(), frame)


@unittest.skipUnless(HAS_MJLAB, "registered depth task requires mjlab")
class DepthRegistrationTests(unittest.TestCase):
    def test_registered_train_and_play_configs_match_factory(self):
        from mjlab.tasks.registry import list_tasks, load_env_cfg
        from src.tasks.velocity.config.go2.depth_env_cfg import (
            unitree_go2_rough_g1cmd_depth_env_cfg,
        )

        task_id = "Unitree-Go2-Rough-G1Cmd-Depth"
        self.assertIn(task_id, list_tasks())
        for play in (False, True):
            with self.subTest(play=play):
                cfg = load_env_cfg(task_id, play=play)
                expected = unitree_go2_rough_g1cmd_depth_env_cfg(play=play)
                self.assertEqual(_walk(cfg.observations), _walk(expected.observations))
                self.assertEqual(_walk(cfg.actions), _walk(expected.actions))
                self.assertEqual(_walk(cfg.scene), _walk(expected.scene))
                terrain = cfg.scene.terrain.terrain_generator
                self.assertEqual(
                    (terrain.num_rows, terrain.num_cols), (5, 5) if play else (10, 20)
                )
                self.assertEqual(cfg.sim.mujoco.ccd_iterations, 500)


@unittest.skipUnless(HAS_MJLAB, "mjlab DelayBuffer is required")
class DepthLatencyTests(unittest.TestCase):
    def test_lag_seven_clamps_to_oldest_frame_during_warmup(self):
        import torch
        from mjlab.utils.buffers.delay_buffer import DelayBuffer

        delay = DelayBuffer(
            min_lag=7, max_lag=7, batch_size=2, device="cpu", per_env=False
        )
        for frame in range(10):
            delay.append(torch.full((2, 1), frame, dtype=torch.float32))
            result = delay.compute().squeeze(-1)
            self.assertEqual(result.tolist(), [max(0, frame - 7)] * 2)

    def test_reset_isolates_environment_and_clears_episode_history(self):
        import torch
        from mjlab.utils.buffers.delay_buffer import DelayBuffer

        delay = DelayBuffer(
            min_lag=7, max_lag=7, batch_size=2, device="cpu", per_env=False
        )
        for frame in range(8):
            delay.append(torch.tensor([[frame], [frame]], dtype=torch.float32))
            delay.compute()
        delay.reset(batch_ids=[0])
        for frame in range(9):
            delay.append(
                torch.tensor([[200 + frame], [8 + frame]], dtype=torch.float32)
            )
            result = delay.compute().squeeze(-1).tolist()
            self.assertEqual(result, [200 + max(0, frame - 7), frame + 1])


if __name__ == "__main__":
    unittest.main()
