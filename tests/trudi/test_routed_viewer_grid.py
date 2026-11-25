"""Mock-only wiring checks; these do not construct or validate a simulation grid."""

from copy import deepcopy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import ANY, Mock, patch

from scripts.viewers import trudi as viewer
import scaldp.supervision.config as guided_config
import scaldp.runs.environments as routed
import scaldp.rewards.specs as reward_routes


def settings(routed=True):
    return NS(routing=NS(families=("rough", "stairs")) if routed else None)


class RoutedViewerGridTests(unittest.TestCase):
    def test_builder_default_and_callback(self):
        cfg = NS(commands={"twist": NS(ranges=NS(lin_vel_y=(-0.5, 0.5)))})
        original_cfg = deepcopy(cfg)
        config = dict(
            task_id="task",
            terrain=dict(
                num_rows=10,
                num_cols=20,
                seed=7,
                difficulty_range=[0, 1],
                restrict_to_teacher_subterrains=True,
                family_allocation="uniform",
            ),
        )
        config["diffusion"] = {}
        config["contract"] = {"action_dim": 12}
        original_config = deepcopy(config)
        # Exact arguments forwarded before the optional callback was introduced.
        expected_args = (1, "cpu", 3)
        expected_kwargs = dict(
            task_id="task",
            families=("rough", "stairs"),
            num_rows=10,
            num_cols=20,
            terrain_seed=7,
            difficulty_range=(0.0, 1.0),
            restrict_to_teacher_subterrains=True,
            family_allocation="uniform",
            terrain_levels_curriculum=True,
            capture_twist_snapshot=False,
            render_mode=None,
            waves_spawn_lift=False,
        )

        def build(*args, **kwargs):
            # Mirror the existing oracle builder's optional callback semantics:
            # invoke it once on the resolved env config, before construction.
            if kwargs["configure_env_cfg"] is not None:
                kwargs["configure_env_cfg"](cfg)
            return cfg

        with (
            patch.object(routed, "parse_guided_settings", return_value=settings()),
            patch.object(
                reward_routes, "config_action_rate_half_widths", return_value=None
            ),
            patch.object(
                routed, "build_mixed_family_env", side_effect=build
            ) as builder,
            patch("src.envs.action_metrics.configure_action_metrics") as metrics,
        ):
            self.assertIs(routed.build_routed_mixed_env(config, 1, "cpu", 3), cfg)
            builder.assert_called_once_with(
                *expected_args, **expected_kwargs, configure_env_cfg=ANY
            )
            self.assertEqual(cfg, original_cfg)
            self.assertEqual(config, original_config)

            args = NS(lateral_max=0, hold_command=True, hold_lin_x=1.0, hold_ang_z=0.2)
            callback = Mock(
                side_effect=lambda resolved: viewer.configure_routed_playback(
                    resolved, args
                )
            )
            builder.reset_mock()
            self.assertIs(
                routed.build_routed_mixed_env(
                    config, 1, "cpu", 3, configure_env_cfg=callback
                ),
                cfg,
            )
            builder.assert_called_once_with(
                *expected_args, **expected_kwargs, configure_env_cfg=ANY
            )
            callback.assert_called_once_with(cfg)
            self.assertEqual(metrics.call_count, 2)
            self.assertEqual(config, original_config)

        twist = cfg.commands["twist"]
        self.assertEqual(twist.ranges.lin_vel_x, (1.0, 1.0))
        self.assertEqual(twist.ranges.lin_vel_y, (0.0, 0.0))
        self.assertEqual(twist.ranges.ang_vel_z, (0.2, 0.2))
        self.assertEqual(twist.resampling_time_range, (1e9, 1e9))
        self.assertFalse(twist.heading_command)
        self.assertIsNone(twist.ranges.heading)
        self.assertEqual(twist.rel_heading_envs, 0.0)
        self.assertEqual(twist.rel_standing_envs, 0.0)

    def test_routed_rejects_narrowing(self):
        with patch.object(
            guided_config, "parse_guided_settings", return_value=settings()
        ):
            for level, monitor in ((0, None), (None, "monitor.json")):
                with self.subTest(level=level, monitor=monitor):
                    with self.assertRaisesRegex(
                        SystemExit, "preserves the checkpoint grid"
                    ):
                        viewer.routed_playback_requested(
                            {}, NS(terrain_level=level, monitor_current_json=monitor)
                        )

    def test_selection_and_nonrouted_behavior(self):
        args = NS(terrain_level=None, monitor_current_json=None)
        with patch.object(
            guided_config, "parse_guided_settings", return_value=settings()
        ):
            self.assertTrue(viewer.routed_playback_requested({}, args))
        args.terrain_level = 3
        args.monitor_current_json = "monitor.json"
        for parsed in (None, settings(routed=False)):
            with self.subTest(settings=parsed):
                with patch.object(
                    guided_config, "parse_guided_settings", return_value=parsed
                ):
                    self.assertFalse(viewer.routed_playback_requested({}, args))
        self.assertEqual(viewer.resolve_terrain_level(3, [1, 0]), 3)
        self.assertEqual(viewer.resolve_terrain_level(None, [0, 1]), 1)
        self.assertIsNone(viewer.resolve_terrain_level(None, None))
        with self.assertRaisesRegex(SystemExit, "outside 0..9"):
            viewer.resolve_terrain_level(10, None)

    def test_explicit_lateral_override(self):
        cfg = NS(commands={"twist": NS(ranges=NS(lin_vel_y=(0, 0)))})
        viewer.configure_routed_playback(cfg, NS(lateral_max=0.7, hold_command=False))
        self.assertEqual(cfg.commands["twist"].ranges.lin_vel_y, (-0.7, 0.7))


if __name__ == "__main__":
    unittest.main()
