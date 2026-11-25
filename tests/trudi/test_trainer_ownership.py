"""P4a ownership contracts and component boundary regressions."""

import copy
import importlib
import unittest
from unittest.mock import patch

import torch
from scaldp.trainers.assembly import assemble_components
from scaldp.trainers.base import create_base_trainer
from scaldp.trainers.base.engine import BaseTrainer
from scaldp.trainers.base.reverse import ReverseBaseTrainer
from scaldp.trainers.base.forward import ForwardBaseTrainer
from scaldp.trainers.base.gaussian import GaussianReverseTrainer
from scaldp.trainers.storage.rollout import RolloutStorage
from scaldp.trainers.storage.depth import (
    DepthRolloutStorage,
    DepthGuidedRolloutStorage,
    DepthRoutedGuidedRolloutStorage,
)
from tests.trudi.test_trudi_base_registry import tiny_base_config, tiny_forward_config
from tests.trudi import test_gaussian_arm as gaussian_tests


class TrainerOwnershipTests(unittest.TestCase):
    def test_historical_symbols_are_explicit_identical_aliases(self):
        for old, new, symbols in (
            (
                "trudi.base.engine",
                "scaldp.trainers.base.engine",
                ["BaseTrainer", "check_eta_bounds_against_guard"],
            ),
            (
                "trudi.base.registry",
                "scaldp.trainers.base.registry",
                [
                    "create_base_trainer",
                    "create_base_trainer_from_checkpoint",
                    "validate_base_checkpoint_payload",
                    "_PROFILES",
                ],
            ),
            (
                "trudi.base.reverse",
                "scaldp.trainers.base.reverse",
                ["ReverseBaseTrainer"],
            ),
            (
                "trudi.base.forward",
                "scaldp.trainers.base.forward",
                ["ForwardBaseTrainer"],
            ),
            (
                "trudi.base.gaussian",
                "scaldp.trainers.base.gaussian",
                ["GaussianReverseTrainer"],
            ),
            (
                "trudi.storage",
                "scaldp.trainers.storage.rollout",
                ["RolloutStorage", "RoutedGuidedKdRolloutBatch"],
            ),
            (
                "trudi.depth_storage",
                "scaldp.trainers.storage.depth",
                ["DepthRolloutStorage", "DepthRoutedGuidedRolloutStorage"],
            ),
            (
                "trudi.diagnostic_heads",
                "scaldp.trainers.diagnostics",
                ["DiagnosticValueHeads"],
            ),
        ):
            with self.subTest(old=old):
                a, b = importlib.import_module(old), importlib.import_module(new)
                for name in symbols:
                    self.assertIs(getattr(a, name), getattr(b, name))

    def test_profiles_override_no_engine_methods(self):
        for cls in (ReverseBaseTrainer, ForwardBaseTrainer, GaussianReverseTrainer):
            self.assertEqual(cls.__bases__, (BaseTrainer,))
            self.assertFalse(
                [name for name, value in vars(cls).items() if callable(value)]
            )
        for cls in (
            DepthRolloutStorage,
            DepthGuidedRolloutStorage,
            DepthRoutedGuidedRolloutStorage,
        ):
            self.assertEqual(cls.__bases__, (RolloutStorage,))
            self.assertIs(cls.add, RolloutStorage.add)
            self.assertIs(cls.batches, RolloutStorage.batches)

    def test_engine_accepts_supplied_components_without_reassembly(self):
        config = tiny_base_config()
        components = assemble_components(
            config,
            2,
            torch.device("cpu"),
            format_version=3,
            actor_kind="diffusion",
            objective_profile="reverse",
            resolved_config=copy.deepcopy(config),
        )
        with patch(
            "scaldp.trainers.assembly.assemble_components",
            side_effect=AssertionError("reassembled"),
        ):
            trainer = ReverseBaseTrainer(config, 2, "cpu", components=components)
        self.assertIs(trainer.components, components)
        self.assertIs(trainer.actor, components.actor)
        self.assertIs(trainer.storage, components.storage)
        self.assertIs(trainer.actor_optimizer, components.actor_optimizer)

    def test_objectives_return_attached_terms_detached_metrics_and_masks(self):
        for config in (
            tiny_base_config(),
            tiny_forward_config(),
            gaussian_tests.TrainerTests().gaussian_config(lambda_=0.0),
        ):
            with self.subTest(profile=config["algorithm_profile"]):
                trainer = create_base_trainer(config, 2, "cpu")
                result = trainer.objective(
                    trainer.actor,
                    torch.zeros(2, trainer.actor.observation_dim),
                    torch.zeros(2, trainer.critic.observation_dim),
                    trainer.critic,
                    trainer.reference_actor,
                    0.01,
                )
                self.assertTrue(result.loss.requires_grad)
                self.assertEqual(
                    set(dict(result.terms)), {"q", "entropy", "kl", "duals"}
                )
                self.assertTrue(all(v.requires_grad for _, v in result.terms))
                self.assertTrue(all(not v.requires_grad for _, v in result.diagnostics))
                self.assertEqual(tuple(result.violated.shape), (2,))
                self.assertEqual(result.violated.dtype, torch.bool)
                self.assertFalse(result.violated.requires_grad)
                torch.testing.assert_close(
                    sum(dict(result.terms).values()), result.loss
                )
                result.loss.backward()
                self.assertIsNotNone(trainer.actor.log_temperature.grad)
                self.assertIsNotNone(trainer.actor.log_lagrangian.grad)


if __name__ == "__main__":
    unittest.main()
