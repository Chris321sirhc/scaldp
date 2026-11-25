"""The environment-profile registry's timing facts.

Standalone on purpose: the analysis acceptance suite imports
``_analysis_support``, which resolves the main checkout relative to the repo
path and cannot run inside the sim container's flat ``/workspace`` mount. These
pins must hold everywhere, so they live in a module with no such import.
"""

from __future__ import annotations

import unittest

from scaldp.analysis.registry import ENVIRONMENT_PROFILES


class EnvironmentProfileTests(unittest.TestCase):
    def test_ant_flat_control_dt_is_sixty_hertz(self) -> None:
        # 120 Hz sim x decimation 2. The profile previously carried 0.05 (20 Hz),
        # which silently mis-scaled every time-normalized ant_flat quantity.
        profile = ENVIRONMENT_PROFILES["ant_flat"]
        self.assertEqual(profile.control_dt, 1 / 60)

    def test_g1_velocity_control_dt_is_unchanged(self) -> None:
        profile = ENVIRONMENT_PROFILES["g1_velocity"]
        self.assertEqual(profile.control_dt, 0.02)

    def test_ant_flat_is_gridless(self) -> None:
        profile = ENVIRONMENT_PROFILES["ant_flat"]
        self.assertIsNone(profile.terrain_grid)
        self.assertEqual(profile.terrain_families, ())

    def test_go2_depth_v2_profile_is_the_schema2_contract(self) -> None:
        profile = ENVIRONMENT_PROFILES["go2_depth_velocity_v2"]
        self.assertEqual(
            (
                profile.action_dim,
                profile.actor_obs_dim,
                profile.critic_obs_dim,
                profile.terrain_grid,
                profile.terrain_families,
                profile.control_dt,
                profile.observation_contract,
            ),
            (
                12,
                47,
                1222,
                (10, 20),
                ("stairs", "slopes", "rough", "waves"),
                0.02,
                "proprio47_depth1x58x87_priv1222_schema2",
            ),
        )

    def test_historical_go2_depth_profile_is_retained(self) -> None:
        profile = ENVIRONMENT_PROFILES["go2_depth_velocity"]
        self.assertEqual(profile.critic_obs_dim, 261)
        self.assertEqual(profile.observation_contract, "proprio47_depth1x58x87_priv261")


if __name__ == "__main__":
    unittest.main()
