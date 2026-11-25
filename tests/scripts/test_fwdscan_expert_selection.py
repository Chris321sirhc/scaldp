"""The historical selection protocol uses each new expert's native actor."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import torch

from scaldp.config import load_config
from scaldp.envs.recipe import resolve_mjlab_recipe
from scaldp.inference.adapters.ppo import FrozenPpoTeacher

ROOT = Path(__file__).resolve().parents[2]


class ForwardScanSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location(
            "fwdscan_selection", ROOT / "scripts/eval_ppo_reference.py"
        )
        cls.evaluator = importlib.util.module_from_spec(spec)
        original = list(sys.path)
        try:
            spec.loader.exec_module(cls.evaluator)
        finally:
            sys.path[:] = original

    def test_all_historical_conditions_keep_forward_scan_and_noisy_actor(self):
        for family in ("stairs", "slopes", "rough", "waves"):
            config = load_config(ROOT / self.evaluator.CONFIGS[f"go2_{family}_g1cmd_fwdscan"])
            self.assertEqual(config["contract"]["actor_observation_dim"], 388)
            for profile in ("play_headline", "training_bridge", "sde_headline", "stratified_v2"):
                with self.subTest(family=family, profile=profile):
                    kwargs = {"stratified_row": 3} if profile == "stratified_v2" else {}
                    recipe = resolve_mjlab_recipe(
                        config["task_id"], 1, "cpu", 0, evaluation_profile=profile, **kwargs
                    )
                    self.assertEqual(recipe.expected_contract, (388, 415, 12))
                    actor = recipe.config.observations["actor"]
                    self.assertTrue(actor.enable_corruption)
                    self.assertEqual(actor.terms["height_scan"].params["sensor_name"], "forward_terrain_scan")
                    self.assertEqual(actor.terms["height_scan"].scale, 0.2)
                    self.assertEqual(recipe.config.commands["twist"].ranges.lin_vel_y, (0.0, 0.0))

    def test_forward_actor_matches_native_eps_and_legacy_loader_stays_unchanged(self):
        torch.manual_seed(21)
        with tempfile.TemporaryDirectory() as tmp:
            for dimension, task, eps in (
                (388, "Unitree-Go2-Stairs-G1Cmd-FwdScan", 0.01),
                (234, "Unitree-Go2-Stairs-G1Cmd", 1e-8),
            ):
                with self.subTest(task=task):
                    actor = FrozenPpoTeacher(dimension, 12, [7], torch.nn.ELU, normalizer_epsilon=eps)
                    actor.obs_normalizer._mean.uniform_(-0.2, 0.2)
                    actor.obs_normalizer._std.zero_()
                    state = {"mlp." + k: v for k, v in actor.mlp.state_dict().items()}
                    state.update({"obs_normalizer." + k: v for k, v in actor.obs_normalizer.state_dict().items()})
                    path = Path(tmp) / f"{dimension}.pt"
                    torch.save({"actor_state_dict": state}, path)
                    actual = self.evaluator._load_reference_checkpoint(path, "cpu", task, (dimension, 12))
                    self.assertEqual(actual.obs_normalizer.eps, eps)
                    obs = torch.randn(2, dimension)
                    torch.testing.assert_close(actual(obs), actor(obs))
                    self.assertTrue(all(not p.requires_grad for p in actual.parameters()))

    def test_forward_actor_refuses_a_legacy_contract(self):
        with self.assertRaisesRegex(ValueError, "388-to-12"):
            self.evaluator._load_reference_checkpoint(
                "unopened.pt", "cpu", "Unitree-Go2-Stairs-G1Cmd-FwdScan", (234, 12)
            )
