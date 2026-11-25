"""Arm A3 campaign plumbing: the campaign overlay and the evaluator arm registry.

The A3 comparisons were fixed before any number exists (hub brief 2026-09-19):
the merged action-matching Ant config with ONLY the training budget and cadence
changed, and the shared evaluator loading the student through the existing
fail-closed marked path. These tests pin both before the first cluster submit.
"""

from pathlib import Path
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[2]
BRING_UP = ROOT / "configs/trudi/action_matching_ant_flat.yaml"
CAMPAIGN = ROOT / "configs/trudi/action_matching_ant_flat_vs_ppo.yaml"
EVAL_A3 = ROOT / "configs/eval_ant_flat_action_matching.yaml"
EVAL_PRIOR = ROOT / "configs/eval_ant_flat_vs_ppo.yaml"


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


class CampaignOverlayTests(unittest.TestCase):
    def setUp(self):
        self.bring_up = _load(BRING_UP)
        self.campaign = _load(CAMPAIGN)

    def test_only_the_training_block_differs_from_the_merged_config(self):
        differing = {
            key
            for key in set(self.bring_up) | set(self.campaign)
            if self.bring_up.get(key) != self.campaign.get(key)
        }
        self.assertEqual(differing, {"training"})

    def test_campaign_budget_matches_the_preregistered_grid(self):
        training = self.campaign["training"]
        self.assertEqual(training["total_transitions"], 131_072_000)
        self.assertEqual(training["checkpoint_interval_transitions"], 13_107_200)
        self.assertEqual(training["evaluation_interval_transitions"], 13_107_200)
        # 250 iterations x 4096 envs x 128 steps, ten grid points.
        self.assertEqual(training["total_transitions"] // (4096 * 128), 250)
        self.assertEqual(
            training["total_transitions"]
            // training["checkpoint_interval_transitions"],
            10,
        )

    def test_the_locked_knobs_did_not_move(self):
        action_matching = self.campaign["action_matching"]
        self.assertEqual(action_matching["distance"], "huber")
        self.assertEqual(action_matching["delta"], 0.25)
        self.assertEqual(action_matching["lambda"], 1.0)
        self.assertEqual(action_matching["lambda_schedule"], "constant")
        self.assertEqual(
            action_matching["representation"], "post_tanh_pre_action_scale"
        )
        self.assertEqual(action_matching["projection"], "clamp_raw_teacher_mean")

    def test_task_identity_and_forced_opt_outs(self):
        self.assertEqual(self.campaign["task_id"], "Ant-Flat")
        self.assertEqual(self.campaign["teacher_manifest"], None)
        self.assertEqual(self.campaign["teacher"]["family"], "flat")
        self.assertEqual(self.campaign["student"]["families"], ["flat"])
        self.assertEqual(self.campaign["evaluation"]["conditions"], [])
        self.assertFalse(self.campaign["evaluation"]["stairs_slice"]["enabled"])
        self.assertFalse(self.campaign["monitor_current"]["enabled"])

    def test_identity_action_box_with_the_ant_joint_order(self):
        bounds = self.campaign["diffusion"]["action_bounds"]
        self.assertEqual(bounds["b"], [0] * 8)
        self.assertEqual(bounds["c"], [1] * 8)
        self.assertEqual(
            bounds["joints"],
            [
                "hip_1",
                "ankle_1",
                "hip_2",
                "ankle_2",
                "hip_3",
                "ankle_3",
                "hip_4",
                "ankle_4",
            ],
        )


class A3EvaluatorRegistryTests(unittest.TestCase):
    def setUp(self):
        self.spec_file = _load(EVAL_A3)
        self.prior_file = _load(EVAL_PRIOR)

    def test_protocol_matches_the_shared_grid_protocol(self):
        protocol = self.spec_file["protocol"]
        self.assertEqual(protocol["task"], "Ant-Flat")
        self.assertEqual(
            protocol["contract"], {"actor_obs": 48, "action": 8, "control_hz": 60}
        )

    def test_a3_arm_loads_through_the_marked_student_path(self):
        from scaldp.training_eval.policy_adapters import LOADERS

        spec = self.spec_file["policies"]["am"]
        self.assertEqual(spec["loader"], "trudi_student")
        self.assertIn("trudi_student", LOADERS)

    def test_the_two_preregistered_arms_are_untouched(self):
        prior = self.prior_file["policies"]
        self.assertEqual(sorted(prior), ["trudi"])
        self.assertEqual(prior["trudi"]["loader"], "ctrudi")
        self.assertEqual(prior["trudi"]["action_bounds"], 1.0)
        self.assertNotIn("am", prior)


if __name__ == "__main__":
    unittest.main()
