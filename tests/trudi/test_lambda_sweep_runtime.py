"""Exercise sweep control dispatch and strict intent admission with real owners."""

from __future__ import annotations

import copy
import unittest

import torch

from scaldp.runs.lambda_sweep import REPO_ROOT, resolve_points
from scaldp.supervision.guided_kd import resolve_guided_config
from scaldp.trainers.base import create_base_trainer


class LambdaSweepRuntimeTests(unittest.TestCase):
    def test_am_null_matches_control_config_initial_weights_and_rng(self):
        campaign = REPO_ROOT / "configs/campaigns"
        control = next(
            p
            for p in resolve_points(campaign / "go2_depth_trudi_kd_sweep.yaml")
            if p.lambda_value == "0"
        )
        null = next(
            p
            for p in resolve_points(campaign / "go2_depth_trudi_am_sweep.yaml")
            if p.lambda_value == "0"
        )
        # Compare the whole config: a reward, terrain, actor, normalizer, seed or
        # RNG-setting change must fail even if a summary signature omits it.
        self.assertEqual(null.effective_config, control.effective_config)
        states = []
        for point in (control, null):
            cfg = copy.deepcopy(point.effective_config)
            self.assertIsNone(resolve_guided_config(cfg, None, REPO_ROOT))
            cfg["training"].update(rollout_steps=2, epochs=1, minibatches=1)
            torch.manual_seed(point.seed)
            trainer = create_base_trainer(cfg, 1, "cpu")
            self.assertIsNone(trainer.guided_kd)
            self.assertFalse(hasattr(trainer.storage, "teacher_actions"))
            self.assertEqual(tuple(trainer.actor_normalizer.mean.shape), (47,))
            states.append(
                (
                    copy.deepcopy(trainer.actor.state_dict()),
                    copy.deepcopy(trainer.critic.state_dict()),
                    torch.get_rng_state().clone(),
                )
            )
            del trainer
        for left, right in zip(states[0][:2], states[1][:2]):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.assertTrue(torch.equal(left[key], right[key]), key)
        self.assertTrue(torch.equal(states[0][2], states[1][2]))


if __name__ == "__main__":
    unittest.main()
