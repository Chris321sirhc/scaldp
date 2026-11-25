from __future__ import annotations

import unittest
import copy
import math
from pathlib import Path
from unittest.mock import patch

try:
    import torch
except ImportError as error:  # The simulator container supplies torch.
    raise unittest.SkipTest("PyTorch tests run in the simulation container") from error

from scaldp.config import load_config, load_student_config
from scaldp.policies.diffusion import CANONICAL_DT_SCHEDULE, DiffusionActor
from scaldp.policies.critic import DistributionalCritic
from scaldp.trainers.storage.rollout import RolloutStorage
from scaldp.trainers.base.reverse import (
    ReverseBaseTrainer as CTrudiTrainer,
)
from scaldp.policies.multihead import (
    MultiTeacherStudent,
)
from scaldp.policies.score import TimeConditionedScore
from scaldp.trainers.multihead import (
    MultiTeacherStudentTrainer,
)


ROOT = Path(__file__).resolve().parents[2]


class CanonicalReverseBaseTests(unittest.TestCase):
    def _storage(self, steps: int = 3) -> RolloutStorage:
        storage = RolloutStorage(steps, 1, 1, 1, 1, "cpu")
        for step in range(steps):
            storage.add(
                actor_observations=torch.zeros(1, 1),
                critic_observations=torch.zeros(1, 1),
                next_actor_observations=torch.zeros(1, 1),
                next_critic_observations=torch.zeros(1, 1),
                actions=torch.zeros(1, 1),
                rewards=torch.tensor([float(step + 1)]),
                terminated=torch.tensor([False]),
                truncated=torch.tensor([False]),
                values=torch.zeros(1),
                bootstrap_values=torch.zeros(1),
                episode_lengths=torch.zeros(1, dtype=torch.long),
            )
        return storage

    def test_reverse_soft_td_lambda_uses_direct_boundary_and_mixture(self) -> None:
        storage = self._storage()
        storage.compute_soft_returns(
            torch.tensor([[1.0], [2.0], [3.0]]),
            torch.tensor([[10.0], [20.0], [30.0]]),
            gamma=0.9,
            td_lambda=0.5,
        )
        self.assertTrue(
            torch.allclose(storage.returns[:, 0], torch.tensor([16.525, 24.5, 30.0]))
        )

    def test_soft_td_termination_and_truncation_masks(self) -> None:
        storage = self._storage(4)
        storage.terminated[0, 0] = True
        storage.truncated[1, 0] = True
        storage.terminated[2, 0] = True
        storage.truncated[2, 0] = True
        storage.terminated[3, 0] = True  # final boundary truncation is forced
        storage.compute_soft_returns(
            torch.arange(1.0, 5.0).reshape(4, 1),
            torch.arange(10.0, 50.0, 10.0).reshape(4, 1),
            0.9,
            0.95,
        )
        self.assertEqual(float(storage.returns[0, 0]), 1.0)
        self.assertEqual(float(storage.returns[1, 0]), 20.0)
        self.assertEqual(float(storage.returns[2, 0]), 30.0)
        self.assertEqual(float(storage.returns[3, 0]), 40.0)

    def test_canonical_actor_has_analytic_backward_kernel_and_fixed_dt(self) -> None:
        actor = DiffusionActor(4, 3, steps=8, width=16, layers=3, entropy_start=0.01)
        self.assertFalse(
            any(key.startswith("backward_score") for key in actor.state_dict())
        )
        expected = torch.tensor(CANONICAL_DT_SCHEDULE)
        self.assertTrue(torch.equal(actor.base_dt * actor.dt_factors, expected))
        self.assertAlmostEqual(float(actor.base_dt), 0.125, places=7)
        self.assertFalse(any(name == "base_dt" for name, _ in actor.named_parameters()))
        before = actor._coefficients(7)[0].detach().clone()
        actor.base_dt.fill_(0.25)
        self.assertTrue(torch.equal(actor._coefficients(7)[0].detach(), before * 2.0))
        self.assertAlmostEqual(
            float(torch.nn.functional.softplus(actor.raw_friction[0]).detach()),
            1.0,
            places=6,
        )
        self.assertEqual(
            sum(
                isinstance(module, torch.nn.LayerNorm)
                for module in actor.forward_score.modules()
            ),
            1,
        )
        self.assertEqual(
            sum(
                isinstance(module, torch.nn.RMSNorm)
                for module in DistributionalCritic(5, 3, 16, 11, (-2, 2), 8).modules()
            ),
            3,
        )

    def test_zero_residual_backward_log_probability_is_numeric_and_differentiable(
        self,
    ) -> None:
        actor = DiffusionActor(4, 3, steps=2, width=16, layers=3)
        observation = torch.randn(5, 4)
        _, trace = actor.sample(
            observation,
            sampler="sde",
            generator=torch.Generator().manual_seed(9),
            return_trace=True,
        )
        terminal_cost, forward_terms, backward_terms, tanh_log_det, with_backward = (
            actor.trace_log_prob_components(observation, trace)
        )
        initial = trace.latents[0]
        prior = torch.distributions.Normal(
            torch.zeros(()), torch.full((), actor.initial_std)
        )
        tanh = torch.distributions.TanhTransform()
        terminal = prior.log_prob(initial).sum(dim=-1)
        tanh_jacobian = tanh.log_abs_det_jacobian(
            trace.latents[-1], torch.tanh(trace.latents[-1])
        ).sum(dim=-1)
        without_backward = trace.log_prob_steps.sum(dim=-1) - tanh_jacobian + terminal
        self.assertFalse(torch.equal(with_backward, without_backward))
        manual_forward = []
        manual_backward = []
        for step in range(actor.steps):
            latent, next_latent = trace.latents[step], trace.latents[step + 1]
            eta, std = actor._coefficients(step)
            analytic_mean = next_latent + eta * (-next_latent / actor.initial_std**2)
            manual_backward.append(
                torch.distributions.Normal(analytic_mean, std)
                .log_prob(latent)
                .sum(dim=-1)
            )
            manual_forward.append(
                actor.transition_log_prob(next_latent, latent, observation, step)
            )
        manual_forward_tensor = torch.stack(manual_forward, dim=1)
        manual_backward_tensor = torch.stack(manual_backward, dim=1)
        self.assertTrue(torch.equal(forward_terms, manual_forward_tensor))
        self.assertTrue(torch.equal(backward_terms, manual_backward_tensor))
        self.assertTrue(torch.equal(tanh_log_det, tanh_jacobian))
        self.assertTrue(
            torch.equal(
                with_backward,
                terminal_cost
                + forward_terms.sum(dim=1)
                - backward_terms.sum(dim=1)
                - tanh_log_det,
            )
        )
        (-with_backward.mean()).backward()
        self.assertIsNotNone(actor.raw_friction.grad)
        self.assertTrue(bool(actor.raw_friction.grad.abs().sum() > 0))
        self.assertTrue(
            any(
                parameter.grad is not None
                for parameter in actor.forward_score.parameters()
            )
        )

    def test_source_normalization_order_and_score_output_initialization(self) -> None:
        torch.manual_seed(321)
        baseline = TimeConditionedScore(4, 3, 16, 3, source_aligned=False)
        torch.manual_seed(321)
        actor = DiffusionActor(4, 3, steps=8, width=16, layers=3)
        critic = DistributionalCritic(5, 3, 16, 11, (-2, 2), 8)
        self.assertIsInstance(actor.forward_score.net[2], torch.nn.Linear)
        self.assertIsInstance(actor.forward_score.net[3], torch.nn.LayerNorm)
        self.assertIsInstance(actor.forward_score.net[7], torch.nn.Linear)
        self.assertTrue(
            torch.equal(
                actor.forward_score.net[7].bias,
                torch.zeros_like(actor.forward_score.net[7].bias),
            )
        )
        self.assertGreater(float(baseline.net[-1].weight.abs().sum().detach()), 0.0)
        self.assertTrue(
            torch.equal(
                actor.forward_score.net[7].weight, baseline.net[-1].weight * 1e-8
            )
        )
        self.assertLessEqual(
            float(actor.forward_score.net[7].weight.abs().max().detach()), 1e-8
        )
        for network in (critic.encoder, critic.value_head, critic.auxiliary_predictor):
            norms = [
                module for module in network if isinstance(module, torch.nn.RMSNorm)
            ]
            self.assertEqual(len(norms), 1)
            self.assertFalse(isinstance(network[-1], torch.nn.RMSNorm))
        self.assertIsInstance(critic.encoder[1], torch.nn.RMSNorm)
        self.assertIsInstance(critic.value_head[2], torch.nn.RMSNorm)
        self.assertIsInstance(critic.auxiliary_predictor[2], torch.nn.RMSNorm)

    def test_resolved_profile_values(self) -> None:
        config = load_config(ROOT / "configs/trudi/stairs.yaml")
        self.assertEqual(config["algorithm_profile"], "canonical_reverse_base")
        self.assertEqual(
            config["diffusion"]["dt_factors"],
            [
                0.99984472,
                0.95769808,
                0.84703368,
                0.68443608,
                0.49427304,
                0.30504320,
                0.14510544,
                0.03842864,
            ],
        )
        self.assertEqual(config["diffusion"]["entropy_start"], 0.01)
        self.assertEqual(config["diffusion"]["kl_start"], 0.01)
        self.assertEqual(config["diffusion"]["kl_bound"], 0.1)
        self.assertEqual(config["diffusion"]["friction"], 1.0)
        self.assertEqual(config["diffusion"]["dt_base"], 0.125)
        self.assertEqual(config["aux_loss_mult"], 1.0)
        self.assertEqual(29 * config["diffusion"]["entropy_target_mult"], 116.0)
        invalid = copy.deepcopy(config)
        invalid["diffusion"]["learn_friction"] = False
        with self.assertRaisesRegex(ValueError, "learn_friction"):
            from scaldp.config import validate_config

            validate_config(invalid)

    def test_retained_candidate_does_not_inherit_base_graph_or_auxiliary_default(
        self,
    ) -> None:
        student = MultiTeacherStudent(encoded_dim=16)
        head = student.heads[student.families[0]]
        self.assertTrue(head.legacy)
        self.assertEqual(tuple(head.raw_dt.shape), (8,))
        self.assertTrue(hasattr(head, "backward_score"))
        self.assertFalse(
            any(
                isinstance(module, torch.nn.LayerNorm)
                for module in head.forward_score.modules()
            )
        )
        self.assertFalse(
            any(
                isinstance(module, torch.nn.RMSNorm)
                for module in head.forward_score.modules()
            )
        )
        critic = DistributionalCritic(5, 3, 16, 11, (-2, 2), 8, legacy=True)
        self.assertFalse(
            any(isinstance(module, torch.nn.RMSNorm) for module in critic.modules())
        )

    def test_candidate_resolved_config_and_checkpoint_match_legacy_construction(
        self,
    ) -> None:
        config = load_student_config(ROOT / "configs/trudi/student.yaml")
        config["student"]["encoded_dim"] = 16
        config["network"].update(
            actor_width=8, critic_width=8, critic_atoms=5, auxiliary_feature_dim=4
        )
        config["training"].update(rollout_steps=1, epochs=1, minibatches=1)
        self.assertEqual(config["algorithm_profile"], "retained_multiteacher_candidate")
        self.assertEqual(config["aux_loss_mult"], 0.1)
        self.assertTrue(config["diffusion"]["learn_dt"])
        self.assertTrue(config["diffusion"]["learn_backward"])
        self.assertIsNone(config["diffusion"]["dt_base"])
        self.assertIsNone(config["diffusion"]["dt_factors"])
        self.assertAlmostEqual(config["diffusion"]["friction"], 0.6931471805599453)
        self.assertEqual(config["diffusion"]["entropy_start"], 1.0)
        trainer = MultiTeacherStudentTrainer(config, 1, "cpu")
        head = trainer.student.heads[trainer.families[0]]
        self.assertAlmostEqual(
            float(torch.nn.functional.softplus(head.raw_friction[0]).detach()),
            config["diffusion"]["friction"],
            places=6,
        )
        self.assertAlmostEqual(
            float(head.temperature().detach()),
            config["diffusion"]["entropy_start"],
            places=6,
        )
        payload = trainer.checkpoint_payload()
        self.assertEqual(
            payload["resolved_config"]["algorithm_profile"],
            "retained_multiteacher_candidate",
        )
        self.assertEqual(payload["resolved_config"]["aux_loss_mult"], 0.1)
        self.assertIsNone(payload["resolved_config"]["diffusion"]["dt_factors"])

    def test_format_three_requires_profile_identity(self) -> None:
        config = load_config(ROOT / "configs/trudi/stairs.yaml")
        trainer = CTrudiTrainer(config, 1, "cpu")
        payload = trainer.checkpoint_payload()
        clone = CTrudiTrainer(config, 1, "cpu")
        clone.load_checkpoint_payload(
            payload, restore_rng=False, load_training_state=False
        )
        for field, value in (("profile", None), ("profile", "wrong")):
            malformed = dict(payload)
            malformed[field] = value
            with self.assertRaisesRegex(ValueError, "profile"):
                clone.load_checkpoint_payload(
                    malformed, restore_rng=False, load_training_state=False
                )
        malformed = dict(payload)
        malformed["resolved_config"] = dict(payload["resolved_config"])
        malformed["resolved_config"]["algorithm_profile"] = "wrong"
        with self.assertRaisesRegex(ValueError, "resolved_config profile"):
            clone.load_checkpoint_payload(
                malformed, restore_rng=False, load_training_state=False
            )
        malformed = dict(payload)
        # One past the highest registered version (5 since H-E70's Gaussian
        # profile): a future version is refused, not guessed at.
        malformed["format_version"] = 6
        with self.assertRaisesRegex(ValueError, "future"):
            clone.load_checkpoint_payload(
                malformed, restore_rng=False, load_training_state=False
            )

    def test_trainer_soft_target_sign_gamma_alpha_snapshot_action_coupling_and_detachment(
        self,
    ) -> None:
        config = load_config(ROOT / "configs/trudi/stairs.yaml")
        config["training"].update(rollout_steps=1, epochs=1, minibatches=1)
        config["network"].update(
            actor_width=8,
            actor_layers=1,
            critic_width=8,
            critic_atoms=5,
            auxiliary_feature_dim=4,
        )
        config["diffusion"].update(steps=2, initial_std=1.0)
        trainer = CTrudiTrainer(config, 1, "cpu")
        action = torch.tensor([[5.0, 6.0] + [0.0] * 27])
        log_pi = torch.tensor([2.0])

        class SpyCritic(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.seen_action: torch.Tensor | None = None

            def forward(
                self, observation: torch.Tensor, candidate: torch.Tensor
            ) -> torch.Tensor:
                self.seen_action = candidate.detach().clone()
                return candidate[:, 0]

            def features(
                self, observation: torch.Tensor, candidate: torch.Tensor
            ) -> torch.Tensor:
                return torch.zeros(candidate.shape[0], 4)

        spy = SpyCritic()
        from dataclasses import replace

        trainer.critic = spy
        trainer.components = replace(trainer.components, critic=spy)
        trainer.storage.add(
            actor_observations=torch.zeros(1, 285),
            critic_observations=torch.zeros(1, 300),
            next_actor_observations=torch.zeros(1, 285),
            next_critic_observations=torch.zeros(1, 300),
            actions=torch.zeros(1, 29),
            rewards=torch.tensor([3.0]),
            terminated=torch.tensor([False]),
            truncated=torch.tensor([False]),
            values=torch.zeros(1),
            bootstrap_values=torch.zeros(1),
            episode_lengths=torch.zeros(1, dtype=torch.long),
        )
        with patch.object(
            trainer.actor, "sample_with_log_prob", return_value=(action, log_pi)
        ):
            trainer._compute_soft_rollout_targets()
        self.assertTrue(torch.equal(spy.seen_action, action))
        expected = 3.0 - 0.99 * 0.01 * 2.0 + 0.99 * 5.0
        self.assertAlmostEqual(float(trainer.storage.returns[0, 0]), expected, places=6)
        self.assertFalse(trainer.storage.returns.requires_grad)
        with torch.no_grad():
            trainer.actor.log_temperature.add_(1.0)
        self.assertAlmostEqual(float(trainer.storage.returns[0, 0]), expected, places=6)

    def test_score_architecture_mismatch_refuses_before_state_loading(self) -> None:
        config = load_config(ROOT / "configs/trudi/stairs.yaml")
        config["training"].update(rollout_steps=1, epochs=1, minibatches=1)
        config["network"].update(
            actor_width=8, critic_width=8, critic_atoms=5, auxiliary_feature_dim=4
        )
        trainer = CTrudiTrainer(config, 1, "cpu")
        payload = trainer.checkpoint_payload()
        payload["score_architecture"] = dict(
            payload["score_architecture"], score_activation="silu"
        )
        with patch.object(trainer.actor, "load_state_dict") as load_state:
            with self.assertRaisesRegex(
                ValueError, "checkpoint=.*silu.*loading=.*gelu"
            ):
                trainer.load_checkpoint_payload(
                    payload, restore_rng=False, load_training_state=False
                )
        load_state.assert_not_called()

    def test_old_payload_without_architecture_record_derives_historical_graph(
        self,
    ) -> None:
        config = load_config(ROOT / "configs/trudi/stairs.yaml")
        config["training"].update(rollout_steps=1, epochs=1, minibatches=1)
        config["network"].update(
            actor_width=8, critic_width=8, critic_atoms=5, auxiliary_feature_dim=4
        )
        trainer = CTrudiTrainer(config, 1, "cpu")
        payload = trainer.checkpoint_payload()
        payload.pop("score_architecture")
        old_config = copy.deepcopy(payload["resolved_config"])
        old_config["network"]["actor_layers"] = 3
        old_config["network"].pop("score_activation", None)
        old_config["network"].pop("time_embedding", None)
        old_config["network"].pop("score_output_clip", None)
        payload["resolved_config"] = old_config
        with patch.object(trainer.actor, "load_state_dict") as load_state:
            with self.assertRaises(ValueError) as error:
                trainer.load_checkpoint_payload(
                    payload, restore_rng=False, load_training_state=False
                )
        message = str(error.exception)
        self.assertIn("checkpoint=", message)
        self.assertIn("loading=", message)
        self.assertIn("'actor_layers': 3", message)
        self.assertIn("'score_activation': 'silu'", message)
        self.assertIn("'actor_layers': 2", message)
        self.assertIn("'score_activation': 'gelu'", message)
        load_state.assert_not_called()


class TestTruncationMask(unittest.TestCase):
    def test_mask_drops_truncated_and_final_rows(self) -> None:
        critic = DistributionalCritic(1, 1, width=4, atoms=3, support=(-1.0, 1.0))
        observation = torch.zeros(3, 1)
        action = torch.zeros(3, 1)
        target = torch.tensor([0.0, 1.0, -1.0])
        per_row = -(
            critic.target_distribution(target)
            * critic.logits(observation, action).log_softmax(dim=-1)
        ).sum(-1)
        mask = torch.tensor([1.0, 0.0, 0.0])
        self.assertTrue(
            torch.equal(
                critic.loss(observation, action, target, mask), (mask * per_row).mean()
            )
        )


class TestAuxiliaryTarget(unittest.TestCase):
    def test_frozen_features_are_batched_and_missing_source_is_rejected(self) -> None:
        storage = RolloutStorage(2, 1, 1, 1, 1, "cpu", feature_dim=3)
        for _ in range(2):
            storage.add(
                actor_observations=torch.zeros(1, 1),
                critic_observations=torch.zeros(1, 1),
                next_actor_observations=torch.zeros(1, 1),
                next_critic_observations=torch.zeros(1, 1),
                actions=torch.zeros(1, 1),
                rewards=torch.zeros(1),
                terminated=torch.zeros(1, dtype=torch.bool),
                truncated=torch.zeros(1, dtype=torch.bool),
                values=torch.zeros(1),
                bootstrap_values=torch.zeros(1),
                episode_lengths=torch.zeros(1, dtype=torch.long),
            )
        assert storage.next_features is not None
        storage.next_features.copy_(
            torch.tensor([[[1.0, 2.0, 3.0]], [[4.0, 5.0, 6.0]]])
        )
        batches = list(
            storage.batches(1, 2, generator=torch.Generator().manual_seed(0))
        )
        self.assertTrue(
            torch.equal(
                batches[0].next_features.sort(dim=0).values,
                batches[1].next_features.sort(dim=0).values,
            )
        )
        legacy_storage = RolloutStorage(1, 1, 1, 1, 1, "cpu")
        self.assertIsNone(legacy_storage.next_features)
        critic = DistributionalCritic(
            1, 1, width=4, atoms=3, support=(-1.0, 1.0), feature_dim=3
        )
        with self.assertRaisesRegex(ValueError, "target_features"):
            critic.auxiliary_loss(torch.zeros(1, 1), torch.zeros(1, 1), None, None)


class TestLegacyCheckpointCompatibility(unittest.TestCase):
    def test_legacy_v1_v2_are_bit_identical_for_eval_and_refused_for_resume(
        self,
    ) -> None:
        config = load_config(ROOT / "configs/trudi/stairs.yaml")
        config["training"].update(rollout_steps=1, epochs=1, minibatches=1)
        config["network"].update(
            actor_width=8,
            actor_layers=1,
            critic_width=8,
            auxiliary_feature_dim=4,
            critic_atoms=5,
        )
        config["diffusion"].update(steps=2, initial_std=1.0)
        torch.manual_seed(123)
        legacy = DiffusionActor(
            285, 29, steps=2, initial_std=1.0, width=8, layers=1, legacy=True
        )
        legacy_reference = legacy.reference_copy()
        critic = DistributionalCritic(300, 29, 8, 5, (-10.0, 10.0), 4, legacy=True)
        seed_trainer = CTrudiTrainer(config, 1, "cpu")
        for version, include_duals in ((1, False), (2, True)):
            actor_state = {
                key: value
                for key, value in legacy.state_dict().items()
                if include_duals or key not in {"log_temperature", "log_lagrangian"}
            }
            reference_state = {
                key: value
                for key, value in legacy_reference.state_dict().items()
                if include_duals or key not in {"log_temperature", "log_lagrangian"}
            }
            payload = seed_trainer.checkpoint_payload()
            payload.update(
                format_version=version,
                actor=actor_state,
                reference_actor=reference_state,
                critic=critic.state_dict(),
                auxiliary_predictor=critic.auxiliary_predictor.state_dict(),
            )
            payload.pop("profile", None)
            loaded = CTrudiTrainer(config, 1, "cpu")
            loaded.load_checkpoint_payload(
                payload, restore_rng=False, load_training_state=False
            )
            observation = torch.arange(285, dtype=torch.float32).reshape(1, 285) / 100.0
            golden = {
                "sde": [
                    -0.8212642669677734,
                    0.7372397184371948,
                    0.6195895671844482,
                    -0.5288969874382019,
                    -0.20802980661392212,
                    0.06066472455859184,
                    -0.710503876209259,
                    -0.9060544967651367,
                    0.411615252494812,
                    -0.3253476619720459,
                    -0.39278659224510193,
                    0.43255603313446045,
                    0.5895972847938538,
                    0.19296783208847046,
                    -0.9805797934532166,
                    0.2122049629688263,
                    -0.04541793093085289,
                    0.08120186626911163,
                    0.7173646092414856,
                    0.6833412647247314,
                    0.8217648863792419,
                    0.8714996576309204,
                    0.7927386164665222,
                    0.8241514563560486,
                    0.17055609822273254,
                    0.5905022025108337,
                    0.7604684829711914,
                    -0.8893242478370667,
                    -0.39911770820617676,
                ],
                "ode": [
                    -0.5157582759857178,
                    0.32274290919303894,
                    0.5589785575866699,
                    -0.7938634157180786,
                    -0.16443617641925812,
                    0.3192179203033447,
                    -0.41690048575401306,
                    -0.5484651923179626,
                    0.5476483106613159,
                    -0.3812193274497986,
                    -0.7412851452827454,
                    -0.2909873425960541,
                    0.5027357339859009,
                    0.1610555648803711,
                    -0.8021489381790161,
                    0.47218894958496094,
                    -0.004246835131198168,
                    0.04228774458169937,
                    0.15643517673015594,
                    0.9448864459991455,
                    0.6703566312789917,
                    0.38498643040657043,
                    0.808613121509552,
                    0.7610300779342651,
                    -0.7935075759887695,
                    0.7570180296897888,
                    0.8561680316925049,
                    -0.6473038196563721,
                    -0.2661876380443573,
                ],
            }
            for sampler in ("sde", "ode"):
                actual = loaded.actor.sample(
                    observation,
                    sampler=sampler,
                    generator=torch.Generator().manual_seed(7),
                )
                self.assertTrue(
                    torch.equal(actual, torch.tensor([golden[sampler]])),
                    f"legacy v{version} changed {sampler} eval actions",
                )
            with self.assertRaisesRegex(RuntimeError, "evaluation-only"):
                loaded.load_checkpoint_payload(payload)


class ActionBoundsTests(unittest.TestCase):
    """W-0f sections 6.1-6.5: the action_bounds density correction, and the proof
    that s=1 is a bit-identical no-op rather than a close-enough one.

    Every twin shares weights with its base actor through the real constructor plus
    `load_state_dict`, so `bounds_log_det` is derived by the production code, never
    re-stated by the test. Fresh `torch.Generator().manual_seed(k)` per sampler call.
    """

    OBS_DIM = 10

    def _actor(self, bounds: float = 1.0, seed: int = 2026) -> DiffusionActor:
        torch.manual_seed(seed)
        return DiffusionActor(
            self.OBS_DIM,
            29,
            steps=3,
            initial_std=1.5,
            width=16,
            layers=2,
            action_bounds=bounds,
        )

    def _twin(self, actor: DiffusionActor, bounds: float) -> DiffusionActor:
        twin = self._actor(bounds=bounds, seed=0)  # weights overwritten below
        twin.load_state_dict(actor.state_dict())
        return twin

    def _critic(self) -> DistributionalCritic:
        torch.manual_seed(99)
        return DistributionalCritic(self.OBS_DIM + 2, 29, 16, 11, (-10.0, 10.0), 8)

    def test_action_bounds_one_is_bit_identical(self) -> None:
        # Section 6.1. torch.equal, not allclose: x*1.0 and t+0.0 are exact for
        # finite floats and 29 * math.log(1.0) == 0.0 exactly, so anything less than
        # bit identity is a real change, not roundoff.
        base = self._actor()
        twin = self._twin(base, 1.0)
        critic = self._critic()
        reference = base.reference_copy()
        torch.manual_seed(41)
        observation = torch.randn(6, self.OBS_DIM)
        critic_observation = torch.randn(6, self.OBS_DIM + 2)

        action_base, trace_base = base.sample(
            observation,
            sampler="sde",
            generator=torch.Generator().manual_seed(5),
            return_trace=True,
        )
        action_twin, trace_twin = twin.sample(
            observation,
            sampler="sde",
            generator=torch.Generator().manual_seed(5),
            return_trace=True,
        )
        self.assertTrue(torch.equal(action_base, action_twin))
        self.assertEqual(len(trace_base.latents), len(trace_twin.latents))
        for latent_base, latent_twin in zip(
            trace_base.latents, trace_twin.latents, strict=True
        ):
            self.assertTrue(torch.equal(latent_base, latent_twin))

        components_base = base.trace_log_prob_components(observation, trace_base)
        components_twin = twin.trace_log_prob_components(observation, trace_twin)
        self.assertEqual(len(components_base), 5)
        for element_base, element_twin in zip(
            components_base, components_twin, strict=True
        ):
            self.assertTrue(torch.equal(element_base, element_twin))

        loss_base, metrics_base = base.trajectory_dime_loss(
            observation,
            critic_observation,
            critic,
            reference,
            0.1,
            generator=torch.Generator().manual_seed(6),
        )
        loss_twin, metrics_twin = twin.trajectory_dime_loss(
            observation,
            critic_observation,
            critic,
            reference,
            0.1,
            generator=torch.Generator().manual_seed(6),
        )
        self.assertTrue(torch.equal(loss_base, loss_twin))
        self.assertEqual(metrics_base.keys(), metrics_twin.keys())
        for key, value_base in metrics_base.items():
            value_twin = metrics_twin[key]
            # S-T-TERM-LOGGING: an empty mask side logs NaN (missing coverage,
            # never zero). Twins that both read NaN are the same reproduction.
            if (
                torch.is_tensor(value_base)
                and value_base.numel() == 1
                and torch.isnan(value_base)
            ):
                self.assertTrue(torch.isnan(value_twin), key)
            else:
                self.assertTrue(torch.equal(value_base, value_twin), key)

        teacher = torch.tanh(
            torch.randn(6, 29, generator=torch.Generator().manual_seed(7))
        )
        kd_base = base.denoising_loss(
            observation, teacher, generator=torch.Generator().manual_seed(8)
        )
        kd_twin = twin.denoising_loss(
            observation, teacher, generator=torch.Generator().manual_seed(8)
        )
        self.assertTrue(torch.equal(kd_base, kd_twin))

    def test_action_bounds_shifts_log_prob_by_exactly_n_log_s(self) -> None:
        # Section 6.2. n = 29 (asserted, so the constants below mean what they say),
        # expected constants computed in float64. s = 0.5 exercises the
        # negative-constant branch and would catch an abs() or a sign clamp.
        base = self._actor()
        self.assertEqual(base.action_dim, 29)
        torch.manual_seed(43)
        observation = torch.randn(6, self.OBS_DIM)
        for bounds in (0.5, 3.5):
            with self.subTest(bounds=bounds):
                twin = self._twin(base, bounds)
                action_one, trace_one = base.sample(
                    observation,
                    sampler="sde",
                    generator=torch.Generator().manual_seed(5),
                    return_trace=True,
                )
                action_s, trace_s = twin.sample(
                    observation,
                    sampler="sde",
                    generator=torch.Generator().manual_seed(5),
                    return_trace=True,
                )
                # Same operands, same op: fl(s * tanh(latent)) on both sides.
                self.assertTrue(torch.equal(action_s, float(bounds) * action_one))
                log_prob_one = base.log_prob_from_trace(observation, trace_one).detach()
                log_prob_s = twin.log_prob_from_trace(observation, trace_s).detach()
                expected = -29 * math.log(bounds)
                self.assertLess(
                    float((log_prob_s - log_prob_one - expected).abs().max()), 1e-2
                )
                squash_one = base.trace_log_prob_components(observation, trace_one)[
                    3
                ].detach()
                squash_s = twin.trace_log_prob_components(observation, trace_s)[
                    3
                ].detach()
                self.assertLess(
                    float((squash_s - squash_one - 29 * math.log(bounds)).abs().max()),
                    1e-2,
                )

    def test_action_bounds_entropy_target_cancels(self) -> None:
        # Section 6.3, the highest-value assertion in the suite: the exact quantity
        # the dual differentiates, target_entropy + entropy, is invariant under s.
        # A flipped sign on the target shift moves it by 2 * 29 * ln(3.5) = 72.66.
        shift = 29 * math.log(3.5)
        base = self._actor()
        critic = self._critic()
        reference = base.reference_copy()
        torch.manual_seed(44)
        observation = torch.randn(7, self.OBS_DIM)
        critic_observation = torch.randn(7, self.OBS_DIM + 2)
        metrics_by_bounds = {}
        for bounds in (1.0, 3.5):
            twin = self._twin(base, bounds)
            _, metrics = twin.trajectory_dime_loss(
                observation,
                critic_observation,
                critic,
                reference,
                0.1,
                generator=torch.Generator().manual_seed(9),
            )
            metrics_by_bounds[bounds] = metrics
        entropy_shift = float(
            metrics_by_bounds[3.5]["entropy"] - metrics_by_bounds[1.0]["entropy"]
        )
        target_shift = float(
            metrics_by_bounds[3.5]["entropy_target"]
            - metrics_by_bounds[1.0]["entropy_target"]
        )
        self.assertAlmostEqual(entropy_shift, shift, delta=1e-2)
        self.assertAlmostEqual(target_shift, -shift, delta=1e-2)
        total_one = float(
            metrics_by_bounds[1.0]["entropy_target"] + metrics_by_bounds[1.0]["entropy"]
        )
        total_s = float(
            metrics_by_bounds[3.5]["entropy_target"] + metrics_by_bounds[3.5]["entropy"]
        )
        self.assertAlmostEqual(total_one, total_s, delta=1e-2)

    def test_action_bounds_inverse_round_trip(self) -> None:
        # Section 6.4. Bitwise inversion holds where (s*t)/s is an exact exponent
        # shift, i.e. power-of-two s. At s = 3.5 (7/2) fl(fl(s*t)/s) can sit one ulp
        # off t (~12% of float32 values), so the equality there is allclose, not
        # torch.equal -- see the W-0f implementation report.
        base = self._actor()
        x = torch.linspace(-2.0, 2.0, 29).unsqueeze(0).repeat(3, 1)
        tanh_x = torch.tanh(x)
        via_one = base._action_to_latent(tanh_x)
        for bounds in (0.5, 2.0):
            with self.subTest(bounds=bounds):
                twin = self._twin(base, bounds)
                via_s = twin._action_to_latent(bounds * tanh_x)
                self.assertTrue(torch.equal(via_s, via_one))
                self.assertTrue(torch.allclose(via_s, x, atol=1e-5))
        twin = self._twin(base, 3.5)
        via_s = twin._action_to_latent(3.5 * tanh_x)
        self.assertTrue(torch.allclose(via_s, via_one, atol=1e-6))
        self.assertTrue(torch.allclose(via_s, x, atol=1e-5))
        # The clamp bites in the POST-DIVISION coordinate: s * 0.9999 lands above the
        # 0.999 clamp bound after dividing by s, so it clamps to atanh(0.999) exactly;
        # clamping first would give atanh(0.999/s) instead.
        clamped = twin._action_to_latent(torch.full((1, 29), 3.5 * 0.9999))
        self.assertTrue(torch.equal(clamped, torch.atanh(torch.full((1, 29), 0.999))))
        self.assertFalse(
            torch.equal(clamped, torch.atanh(torch.full((1, 29), 0.999 / 3.5)))
        )

    def test_dime_elbo_terms_carry_the_bounds_constant(self) -> None:
        # Section 6.5: the existing DIME-terms reconstruction (action_dim 3 there),
        # parametrised over s with the production action_dim so the constant is
        # literally 29 * math.log(3.5). At s = 1 this passes unchanged because
        # 29 * math.log(1.0) == 0.0 exactly.
        for bounds in (1.0, 3.5):
            with self.subTest(bounds=bounds):
                torch.manual_seed(321)
                actor = DiffusionActor(
                    4, 29, steps=2, width=16, layers=3, action_bounds=bounds
                )
                observation = torch.randn(5, 4)
                _, trace = actor.sample(
                    observation,
                    sampler="sde",
                    generator=torch.Generator().manual_seed(9),
                    return_trace=True,
                )
                (
                    terminal_cost,
                    forward_terms,
                    backward_terms,
                    squash_log_det,
                    log_probability,
                ) = actor.trace_log_prob_components(observation, trace)
                initial = trace.latents[0]
                prior = torch.distributions.Normal(
                    torch.zeros(()), torch.full((), actor.initial_std)
                )
                tanh = torch.distributions.TanhTransform()
                terminal = prior.log_prob(initial).sum(dim=-1)
                tanh_jacobian = tanh.log_abs_det_jacobian(
                    trace.latents[-1], torch.tanh(trace.latents[-1])
                ).sum(dim=-1)
                self.assertTrue(torch.equal(terminal, terminal_cost))
                self.assertTrue(
                    torch.equal(squash_log_det, tanh_jacobian + 29 * math.log(bounds))
                )
                # The ELBO reassembly still holds term-for-term with the full
                # log|det da/dx| in place of the bare tanh Jacobian.
                self.assertTrue(
                    torch.equal(
                        log_probability,
                        terminal_cost
                        + forward_terms.sum(dim=1)
                        - backward_terms.sum(dim=1)
                        - squash_log_det,
                    )
                )


if __name__ == "__main__":
    unittest.main()
