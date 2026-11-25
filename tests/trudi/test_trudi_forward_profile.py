from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ImportError as error:
    raise unittest.SkipTest("PyTorch tests run in the simulation container") from error

from scaldp.checkpoints.io import (
    load_checkpoint,
    save_checkpoint,
)
from scaldp.config import load_config
from scaldp.policies.diffusion import DiffusionActor
from scaldp.policies.critic import DistributionalCritic
from scaldp.trainers.base import (
    create_base_trainer,
    create_base_trainer_from_checkpoint,
    validate_base_checkpoint_payload,
)
from scaldp.trainers.base.forward import ForwardBaseTrainer


ROOT = Path(__file__).resolve().parents[2]


def forward_config() -> dict:
    config = load_config(ROOT / "configs/trudi/forward.yaml")
    config["training"].update(rollout_steps=1, epochs=1, minibatches=1)
    config["network"].update(
        actor_width=8,
        actor_layers=1,
        critic_width=8,
        critic_atoms=5,
        auxiliary_feature_dim=4,
    )
    config["diffusion"].update(steps=1, initial_std=1.0)
    return config


class ForwardProfileTests(unittest.TestCase):
    def _add_transition(self, trainer: ForwardBaseTrainer, reward: float = 1.0) -> None:
        trainer.storage.add(
            actor_observations=torch.zeros(1, 285),
            critic_observations=torch.zeros(1, 300),
            next_actor_observations=torch.ones(1, 285),
            next_critic_observations=torch.ones(1, 300),
            actions=torch.zeros(1, 29),
            rewards=torch.tensor([reward]),
            terminated=torch.tensor([False]),
            truncated=torch.tensor([False]),
            values=torch.zeros(1),
            bootstrap_values=torch.zeros(1),
            episode_lengths=torch.zeros(1, dtype=torch.long),
        )

    def _assert_equal(self, left, right) -> None:
        if isinstance(left, torch.Tensor):
            self.assertTrue(torch.equal(left, right))
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self._assert_equal(left[key], right[key])
        elif isinstance(left, (tuple, list)):
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right, strict=True):
                self._assert_equal(a, b)
        elif hasattr(left, "tolist") and type(left).__module__.startswith("numpy"):
            self.assertEqual(left.tolist(), right.tolist())
        else:
            self.assertEqual(left, right)

    def test_config_identity_and_k_one(self) -> None:
        config = forward_config()
        self.assertEqual(config["algorithm_profile"], "forward_trajectory_kl_base")
        self.assertEqual(config["diffusion"]["kl_action_rep"], 1)
        self.assertEqual(config["diffusion"]["dime_loss"], "reverse_kl")
        self.assertEqual(config["diffusion"]["friction"], 1.0)
        self.assertEqual(config["diffusion"]["entropy_start"], 0.01)
        self.assertEqual(config["diffusion"]["kl_start"], 0.01)
        self.assertEqual(config["aux_loss_mult"], 1.0)
        self.assertEqual(config["training"]["total_transitions"], 50_000_000)

    def test_one_step_archive_mean_only_formula_and_old_denominator(self) -> None:
        actor = DiffusionActor(3, 2, steps=1, initial_std=1.0, width=8, layers=1)
        reference = actor.reference_copy()
        observation = torch.zeros(1, 3)
        with torch.no_grad():
            for parameter in actor.forward_score.parameters():
                parameter.zero_()
            actor.forward_score.net[-1].bias.fill_(2.0)
            for parameter in reference.forward_score.parameters():
                parameter.zero_()
        generator = torch.Generator().manual_seed(4)
        cost = actor.forward_kl_surrogate(observation, reference, generator=generator)
        latent = torch.randn(1, 2, generator=torch.Generator().manual_seed(4))
        eta, _ = actor._coefficients(0)
        old_eta, old_std = reference._coefficients(0)
        old_mean = latent + old_eta * (
            -latent + reference.forward_score(latent, observation, 0)
        )
        current_mean = latent + eta * (
            -latent + actor.forward_score(latent, observation, 0)
        )
        expected = (
            (current_mean - old_mean).square() / (2.0 * old_std.square() + 1e-8)
        ).sum(dim=-1)
        self.assertTrue(torch.equal(cost, expected))

    def test_multistep_multistate_reduction_and_tiny_variance_epsilon(self) -> None:
        actor = DiffusionActor(3, 2, steps=2, initial_std=1.0, width=8, layers=1)
        reference = actor.reference_copy()
        observation = torch.zeros(3, 3)
        generator = torch.Generator().manual_seed(12)
        cost = actor.forward_kl_surrogate(observation, reference, generator=generator)
        self.assertEqual(tuple(cost.shape), (3,))
        self.assertTrue(torch.all(cost >= 0))
        tiny_actor = DiffusionActor(3, 2, steps=1, initial_std=1.0, width=8, layers=1)
        tiny_reference = tiny_actor.reference_copy()
        eta, _ = tiny_actor._coefficients(0)
        with patch.object(
            tiny_reference,
            "_coefficients",
            return_value=(eta.detach(), torch.zeros((), dtype=torch.float32)),
        ):
            with torch.no_grad():
                for parameter in tiny_actor.forward_score.parameters():
                    parameter.zero_()
                tiny_actor.forward_score.net[-1].bias.fill_(1.0)
                for parameter in tiny_reference.forward_score.parameters():
                    parameter.zero_()
            tiny = tiny_actor.forward_kl_surrogate(
                observation[:1],
                tiny_reference,
                generator=torch.Generator().manual_seed(12),
            )
        expected = ((eta * 1.0).square() / 1e-8).sum().reshape(1)
        self.assertTrue(torch.allclose(tiny, expected, atol=1e-6, rtol=1e-6))

    def test_two_step_multistate_manual_old_chain_replay_and_per_state_reduction(
        self,
    ) -> None:
        batch, action_dim = 3, 2
        actor = DiffusionActor(
            3, action_dim, steps=2, initial_std=1.0, width=8, layers=1
        )
        reference = actor.reference_copy()
        observation = torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, -0.5, 0.25], [-0.75, 0.4, 1.25]]
        )
        with torch.no_grad():
            for parameter in actor.forward_score.parameters():
                parameter.zero_()
            for parameter in reference.forward_score.parameters():
                parameter.zero_()
            # Hidden row 0/1 reads latent[0]/latent[1] and observation[0]/[1].
            # Different current/old weights make both the state and step-2 latent
            # affect the active mean mismatch.
            actor.forward_score.net[0].weight[0, 0] = 0.70
            actor.forward_score.net[0].weight[0, 2] = 0.30
            actor.forward_score.net[0].weight[1, 1] = -0.55
            actor.forward_score.net[0].weight[1, 3] = 0.40
            actor.forward_score.net[-1].weight[0, 0] = 1.10
            actor.forward_score.net[-1].weight[1, 1] = -0.90
            reference.forward_score.net[0].weight[0, 0] = -0.25
            reference.forward_score.net[0].weight[0, 2] = 0.45
            reference.forward_score.net[0].weight[1, 1] = 0.35
            reference.forward_score.net[0].weight[1, 3] = -0.30
            reference.forward_score.net[-1].weight[0, 0] = 0.80
            reference.forward_score.net[-1].weight[1, 1] = 0.65

        seed = 19
        surrogate = actor.forward_kl_surrogate(
            observation, reference, generator=torch.Generator().manual_seed(seed)
        )

        # Independent source-faithful replay of the old-policy chain. This does not
        # call forward_kl_surrogate, and therefore locks the state distribution,
        # transition ordering, denominator, and reductions independently.
        generator = torch.Generator().manual_seed(seed)
        old_input = (
            torch.randn(batch, action_dim, generator=generator) * actor.initial_std
        )
        old_inputs = [old_input.clone()]
        old_step_1_output = None
        transition_costs = []
        for step in range(actor.steps):
            old_eta, old_std = reference._coefficients(step)
            old_mean = reference.transition_mean(old_input, observation, step)
            current_mean = actor.transition_mean(old_input, observation, step)
            denominator = 2.0 * old_std.square() + 1e-8
            transition_costs.append(
                ((current_mean - old_mean).square() / denominator).sum(dim=-1)
            )
            old_input = old_mean + old_std * torch.randn(
                old_input.shape, generator=generator
            )
            if step == 0:
                old_step_1_output = old_input.clone()
            old_inputs.append(old_input.clone())
        expected_per_state = transition_costs[0] + transition_costs[1]
        self.assertTrue(torch.equal(surrogate, expected_per_state))
        self.assertTrue(torch.all(expected_per_state > 0))
        self.assertFalse(
            torch.equal(surrogate, expected_per_state.mean().expand_as(surrogate))
        )

        # The later KL state is the old transition output, not the current action
        # chain's transition output.
        current_generator = torch.Generator().manual_seed(seed)
        current_input = (
            torch.randn(batch, action_dim, generator=current_generator)
            * actor.initial_std
        )
        current_inputs = [current_input.clone()]
        for step in range(actor.steps):
            current_mean = actor.transition_mean(current_input, observation, step)
            _, current_std = actor._coefficients(step)
            current_input = current_mean + current_std * torch.randn(
                current_input.shape, generator=current_generator
            )
            current_inputs.append(current_input.clone())
        self.assertTrue(torch.equal(old_inputs[1], old_step_1_output))
        self.assertFalse(torch.equal(old_inputs[1], current_inputs[1]))
        current_transition_costs = []
        current_generator = torch.Generator().manual_seed(seed)
        current_input = (
            torch.randn(batch, action_dim, generator=current_generator)
            * actor.initial_std
        )
        for step in range(actor.steps):
            old_eta, old_std = reference._coefficients(step)
            old_mean = reference.transition_mean(current_input, observation, step)
            current_mean = actor.transition_mean(current_input, observation, step)
            current_transition_costs.append(
                (
                    (current_mean - old_mean).square() / (2.0 * old_std.square() + 1e-8)
                ).sum(dim=-1)
            )
            _, current_std = actor._coefficients(step)
            current_input = current_mean + current_std * torch.randn(
                current_input.shape, generator=current_generator
            )
        current_counterfactual = (
            current_transition_costs[0] + current_transition_costs[1]
        )
        self.assertGreater(
            float((expected_per_state - current_counterfactual).abs().max().detach()),
            1e-4,
        )
        # Step two must consume the exact old-chain output replayed above.
        old_eta_2, old_std_2 = reference._coefficients(1)
        old_mean_2 = reference.transition_mean(old_inputs[1], observation, 1)
        current_mean_2 = actor.transition_mean(old_inputs[1], observation, 1)
        expected_step_2 = (
            (current_mean_2 - old_mean_2).square() / (2.0 * old_std_2.square() + 1e-8)
        ).sum(dim=-1)
        self.assertTrue(torch.equal(expected_step_2, transition_costs[1]))

    def test_variance_only_mismatch_is_zero_and_old_chain_is_independent(self) -> None:
        actor = DiffusionActor(3, 2, steps=1, initial_std=1.0, width=8, layers=1)
        reference = actor.reference_copy()
        observation = torch.zeros(1, 3)
        eta, std = actor._coefficients(0)
        with patch.object(
            reference, "_coefficients", return_value=(eta.detach(), std.detach() * 3.0)
        ):
            cost = actor.forward_kl_surrogate(
                observation, reference, generator=torch.Generator().manual_seed(3)
            )
        self.assertEqual(float(cost.detach()), 0.0)
        reference.raw_friction.grad = None
        actor.raw_friction.grad = None
        actor.forward_kl_surrogate(
            observation, reference, generator=torch.Generator().manual_seed(3)
        ).sum().backward()
        self.assertIsNotNone(actor.raw_friction.grad)
        self.assertIsNone(reference.raw_friction.grad)

    def test_perturbed_forward_cost_has_current_gradients_and_no_reference_gradients(
        self,
    ) -> None:
        actor = DiffusionActor(3, 2, steps=2, initial_std=1.0, width=8, layers=1)
        reference = actor.reference_copy()
        with torch.no_grad():
            actor.forward_score.net[-1].bias.fill_(0.5)
        cost = actor.forward_kl_surrogate(
            torch.zeros(4, 3), reference, generator=torch.Generator().manual_seed(21)
        ).mean()
        cost.backward()
        self.assertTrue(
            any(
                parameter.grad is not None and parameter.grad.abs().sum() > 0
                for parameter in actor.parameters()
            )
        )
        self.assertTrue(
            all(parameter.grad is None for parameter in reference.parameters())
        )

    def test_forward_loss_uses_current_action_for_q_and_reports_bound_equality(
        self,
    ) -> None:
        actor = DiffusionActor(3, 2, steps=1, initial_std=1.0, width=8, layers=1)
        reference = actor.reference_copy()

        class SpyCritic(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.action = None

            def forward(self, observation, action):
                self.action = action.detach().clone()
                return action[:, 0]

        critic = SpyCritic()
        observation = torch.zeros(2, 3)
        replay_generator = torch.Generator().manual_seed(8)
        expected_current = actor.sample(
            observation, sampler="sde", generator=replay_generator
        )
        old_latent = torch.randn(2, 2, generator=replay_generator)
        for step in range(actor.steps):
            with torch.no_grad():
                _, old_std = reference._coefficients(step)
                old_mean = reference.transition_mean(old_latent, observation, step)
                old_latent = old_mean + old_std * torch.randn(
                    old_latent.shape, generator=replay_generator
                )
        expected_kl_action = torch.tanh(old_latent)
        loss, metrics = actor.forward_trajectory_dime_loss(
            observation,
            torch.zeros(2, 4),
            critic,
            reference,
            0.0,
            generator=torch.Generator().manual_seed(8),
        )
        self.assertEqual(float(metrics["forward_kl_surrogate"]), 0.0)
        self.assertEqual(float(metrics["kl_violation_fraction"]), 1.0)
        self.assertEqual(float(metrics["forward_kl_surrogate_max"]), 0.0)
        self.assertIsNotNone(critic.action)
        self.assertTrue(torch.equal(critic.action, expected_current))
        self.assertFalse(torch.equal(critic.action, expected_kl_action))
        self.assertTrue(torch.isfinite(loss))

    def test_forward_payload_populated_save_resume_and_cross_profile_rejection(
        self,
    ) -> None:
        config = forward_config()
        trainer = create_base_trainer(config, 1, "cpu")
        self._add_transition(trainer, 1.0)
        trainer.update()
        self._add_transition(trainer, 2.0)
        trainer.global_transitions = 777
        trainer.iteration = 11
        with self.assertRaisesRegex(RuntimeError, "non-empty storage"):
            trainer.checkpoint_payload({"populated": True})
        trainer.storage.clear()
        payload = trainer.checkpoint_payload({"populated": True})
        # Older checkpoints stored the allocated rollout tensors even at an empty
        # update boundary. Keep that load path covered while new saves stay slim.
        payload["storage"] = trainer.storage.state_dict()
        self.assertEqual(
            (payload["format_version"], payload["profile"]),
            (4, "forward_trajectory_kl_base"),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "forward.pt"
            save_checkpoint(path, payload)
            loaded, loaded_payload = create_base_trainer_from_checkpoint(
                load_checkpoint(path),
                1,
                "cpu",
                restore_rng=True,
                load_training_state=True,
            )
        self.assertEqual(
            loaded.config["algorithm_profile"], config["algorithm_profile"]
        )
        self.assertEqual(loaded.storage.cursor, 0)
        self.assertIn("actor_observations", loaded_payload["storage"])
        resumed_payload = loaded.checkpoint_payload({"populated": True})
        for section in (
            "actor",
            "reference_actor",
            "critic",
            "auxiliary_predictor",
            "actor_optimizer",
            "critic_optimizer",
            "actor_normalizer",
            "critic_normalizer",
            "rng",
        ):
            self._assert_equal(payload[section], resumed_payload[section])
        self.assertEqual((loaded.global_transitions, loaded.iteration), (777, 11))
        self.assertEqual(loaded_payload["metadata"], {"populated": True})
        malformed = copy.deepcopy(payload)
        malformed["profile"] = "canonical_reverse_base"
        with self.assertRaises(ValueError):
            validate_base_checkpoint_payload(malformed)
        malformed = copy.deepcopy(payload)
        malformed["format_version"] = 3
        with self.assertRaises(ValueError):
            validate_base_checkpoint_payload(malformed)
        malformed = copy.deepcopy(payload)
        malformed["format_version"] = 5
        with self.assertRaises(ValueError):
            validate_base_checkpoint_payload(malformed)


if __name__ == "__main__":
    unittest.main()
