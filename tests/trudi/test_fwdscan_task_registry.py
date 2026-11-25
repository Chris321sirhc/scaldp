"""Forward-scan expert identity and separation from historical teacher routes."""

import unittest

from scaldp.analysis.registry import ENVIRONMENT_PROFILES
from scaldp.tasks import get_task_spec


class ForwardScanTaskTests(unittest.TestCase):
    def test_expert_families_have_ratified_contracts(self):
        for label, family in (
            ("Stairs", "stairs"), ("Slopes", "slopes"),
            ("Rough", "rough"), ("Waves", "waves"),
        ):
            with self.subTest(family=family):
                spec = get_task_spec(f"Unitree-Go2-{label}-G1Cmd-FwdScan")
                self.assertEqual(spec.family, family)
                self.assertEqual(spec.contract, (388, 415, 12))
                self.assertEqual(spec.control_frequency_hz, 50)
                self.assertEqual(spec.eval_actor_scan_unoise, (-0.1, 0.1))
                profile = ENVIRONMENT_PROFILES[spec.analysis_profile]
                self.assertEqual((profile.actor_obs_dim, profile.critic_obs_dim), (388, 415))
                self.assertIn(family, profile.terrain_families)
                self.assertFalse(spec.action_matching)
                self.assertTrue(spec.campaign_task)
                self.assertTrue(spec.supports_bridged_eval)

    def test_historical_mixed_and_expert_contracts_stay_distinct(self):
        mixed = get_task_spec("Unitree-Go2-Rough-G1Cmd")
        old_expert = get_task_spec("Unitree-Go2-RandomRough-G1Cmd")
        self.assertEqual(mixed.family, "mixed")
        self.assertEqual(old_expert.family, "rough")
        self.assertEqual(mixed.contract, (234, 261, 12))
        self.assertEqual(old_expert.contract, (234, 261, 12))
