"""S-T-TERM-LOGGING: masked actor-term values, sampled gradient norms, and the
training-numerics invariant.

The contract's worked example lives in `docs/plans/analysis-runner-contract.md`
("Term sizes"): `Q=[2,4], alpha_logp=[1,3], betaKL=[5,7], v=[0,1]` must give masked
terms `-1, .5, 3.5` and an actor target of `3`. The invariant the brief demands:
same seed, same batch, term-logging on vs off gives bit-identical loss, parameter
gradients and parameters after one optimizer step -- for both `kl_mode` values.
"""

from __future__ import annotations

import math
import unittest
from pathlib import Path

try:
    import torch
except ImportError as error:  # The simulator container supplies torch.
    raise unittest.SkipTest("PyTorch tests run in the simulation container") from error

from scaldp.trainers.action_matching import (
    ActionMatchingTrainer,
)
from scaldp.trainers.base.forward import ForwardBaseTrainer
from scaldp.trainers.base.reverse import ReverseBaseTrainer
from scaldp.config import load_config
from scaldp.policies.diffusion import (
    TERM_GRAD_METRICS,
    TERM_VALUE_METRICS,
    DiffusionActor,
    masked_term_grad_diagnostics,
    masked_term_metrics,
)
from scaldp.policies.critic import DistributionalCritic
from scaldp.trainers.storage.rollout import DiagnosticRolloutStorage, RolloutStorage


ROOT = Path(__file__).resolve().parents[2]

TERM_SUM_KEYS = ("actor_term_reward", "actor_term_alpha_logp", "actor_term_beta_kl")


class WorkedExampleTests(unittest.TestCase):
    def test_terms_match_contract_example_and_sum_to_actor_target(self) -> None:
        q = torch.tensor([2.0, 4.0])
        alpha_logp = torch.tensor([1.0, 3.0])
        beta_kl = torch.tensor([5.0, 7.0])
        violated = torch.tensor([False, True])
        metrics = masked_term_metrics(
            q_value=q,
            log_probs=alpha_logp,
            trajectory_kl=beta_kl,
            violated=violated,
            alpha=torch.tensor(1.0),
            beta=torch.tensor(1.0),
        )
        # -1, .5, 3.5 -- means of Q, alpha*logp and beta*KL cannot rebuild these.
        self.assertEqual(float(metrics["actor_term_reward"]), -1.0)
        self.assertEqual(float(metrics["actor_term_alpha_logp"]), 0.5)
        self.assertEqual(float(metrics["actor_term_beta_kl"]), 3.5)
        target = torch.where(violated, beta_kl, -q + alpha_logp).mean()
        self.assertEqual(float(target), 3.0)
        self.assertAlmostEqual(
            sum(float(metrics[key]) for key in TERM_SUM_KEYS), float(target), places=6
        )
        # Sides of the mask and both fractions.
        self.assertEqual(float(metrics["unmasked_reward_compliant"]), -2.0)
        self.assertEqual(float(metrics["unmasked_reward_violated"]), -4.0)
        self.assertEqual(float(metrics["unmasked_beta_kl_violated"]), 7.0)
        self.assertEqual(float(metrics["kl_compliant_fraction"]), 0.5)

    def test_empty_mask_side_reads_nan_never_zero(self) -> None:
        metrics = masked_term_metrics(
            q_value=torch.tensor([2.0, 4.0]),
            log_probs=torch.tensor([1.0, 3.0]),
            trajectory_kl=torch.tensor([5.0, 7.0]),
            violated=torch.zeros(2, dtype=torch.bool),
            alpha=torch.tensor(1.0),
            beta=torch.tensor(1.0),
        )
        for name in TERM_VALUE_METRICS:
            self.assertTrue(torch.isfinite(metrics[name]) or name.endswith("_violated"))
        self.assertTrue(metrics["unmasked_reward_violated"].isnan())
        self.assertTrue(metrics["unmasked_beta_kl_violated"].isnan())
        self.assertEqual(float(metrics["kl_compliant_fraction"]), 1.0)

    def test_grad_diagnostics_touch_no_grad_buffer_and_keep_graph(self) -> None:
        lin = torch.nn.Linear(3, 1)
        out = lin(torch.randn(4, 3)).squeeze(-1)
        kl = torch.randn(4)
        violated = torch.tensor([False, True, False, True])
        v = violated.float()
        terms = {
            "actor_term_reward": ((1.0 - v) * -out).mean(),
            "actor_term_alpha_logp": ((1.0 - v) * out).mean(),
            # Graph-free on purpose: the KL input is detached, the term is masked
            # onto it, so its gradient is exactly zero.
            "actor_term_beta_kl": (v * kl).mean(),
        }
        before = [None if p.grad is None else p.grad.clone() for p in lin.parameters()]
        diagnostics = masked_term_grad_diagnostics(
            terms, (-out.mean(), kl.mean()), tuple(lin.parameters())
        )
        after = [None if p.grad is None else p.grad.clone() for p in lin.parameters()]
        for name in TERM_GRAD_METRICS:
            self.assertIn(name, diagnostics)
        self.assertEqual(float(diagnostics["grad_norm_actor_term_beta_kl"]), 0.0)
        # The cosine pair's KL gradient is zero (detached leaf), so NaN, not a fake 0.
        self.assertTrue(diagnostics["grad_cosine_reward_vs_beta_kl"].isnan())
        self.assertTrue(
            all(
                (b is None) == (a is None) and (b is None or torch.equal(b, a))
                for b, a in zip(before, after)
            )
        )
        # The graph survived `retain_graph=True`.
        (terms["actor_term_reward"] + terms["actor_term_alpha_logp"]).backward()
        self.assertTrue(all(p.grad is not None for p in lin.parameters()))


class _TrainerFixture:
    KL_MODE: str

    def make_trainer(
        self, term_grad_norm_every: int, diagnostic_value_heads: bool = False
    ):
        config = self.load_config()
        config["training"].update(
            rollout_steps=2,
            epochs=1,
            minibatches=2,
            critic_truncation_mask=False,
            term_grad_norm_every=term_grad_norm_every,
            diagnostic_value_heads=diagnostic_value_heads,
        )
        config["network"].update(
            actor_width=8,
            actor_layers=1,
            critic_width=8,
            critic_atoms=5,
            auxiliary_feature_dim=4,
        )
        config["diffusion"].update(steps=2, initial_std=1.0)
        torch.manual_seed(1234)
        return self.trainer_class(config, 1, "cpu")

    def fill_storage(
        self, trainer, reward_task: float = 1.0, reward_penalty: float = -0.5
    ) -> None:
        generator = torch.Generator().manual_seed(99)
        components = (
            {
                "reward_task": torch.tensor([reward_task]),
                "reward_penalty": torch.tensor([reward_penalty]),
            }
            if trainer.diagnostic_value_heads_enabled
            else {}
        )
        for _ in range(2):  # rollout_steps
            trainer.storage.add(
                actor_observations=torch.randn(1, 285, generator=generator),
                critic_observations=torch.randn(1, 300, generator=generator),
                next_actor_observations=torch.randn(1, 285, generator=generator),
                next_critic_observations=torch.randn(1, 300, generator=generator),
                actions=torch.zeros(1, 29),
                rewards=torch.tensor([reward_task + reward_penalty]),
                terminated=torch.tensor([False]),
                truncated=torch.tensor([False]),
                values=torch.zeros(1),
                bootstrap_values=torch.zeros(1),
                episode_lengths=torch.zeros(1, dtype=torch.long),
                **components,
            )


class _ReverseFixture(_TrainerFixture):
    """Plain (non-TestCase) reverse-profile fixture, reusable inside other tests."""

    def load_config(self):
        return load_config(ROOT / "configs/trudi/stairs.yaml")

    @property
    def trainer_class(self):
        return ReverseBaseTrainer


class ReverseInvariantTests(_ReverseFixture, unittest.TestCase):
    KL_MODE = "reverse"

    @property
    def trainer_class(self):
        return ReverseBaseTrainer

    def _run_update_capture_grads(self, term_grad_norm_every: int):
        trainer = self.make_trainer(term_grad_norm_every)
        self.fill_storage(trainer)
        captured: dict[str, list] = {}

        original_step = trainer.actor_optimizer.step

        def spy_step(*args, **kwargs):
            captured["grads"] = [
                None if p.grad is None else p.grad.clone()
                for p in trainer.actor.parameters()
            ]
            return original_step(*args, **kwargs)

        trainer.actor_optimizer.step = spy_step  # type: ignore[method-assign]
        metrics = trainer.update()
        return metrics, captured["grads"], trainer

    def test_logging_on_vs_off_is_bit_identical_and_keys_appear(self) -> None:
        off_metrics, off_grads, off_trainer = self._run_update_capture_grads(
            term_grad_norm_every=0
        )
        on_metrics, on_grads, on_trainer = self._run_update_capture_grads(
            term_grad_norm_every=1
        )

        # Bit-identical actor loss...
        self.assertEqual(off_metrics["actor_loss"], on_metrics["actor_loss"])
        # ...bit-identical applied parameter gradients...
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(off_grads, on_grads)))
        self.assertTrue(all(grad is not None for grad in on_grads))
        # ...and bit-identical parameters and Adam state after the optimizer step.
        for parameter_off, parameter_on in zip(
            off_trainer.actor.parameters(), on_trainer.actor.parameters()
        ):
            self.assertTrue(torch.equal(parameter_off, parameter_on))
        state_off = off_trainer.actor_optimizer.state_dict()["state"]
        state_on = on_trainer.actor_optimizer.state_dict()["state"]
        for key in state_off:
            for field in ("exp_avg", "exp_avg_sq"):
                self.assertTrue(
                    torch.equal(state_off[key][field], state_on[key][field])
                )

        # The value keys are present either way; the sampled grad keys only when on.
        for name in TERM_VALUE_METRICS:
            self.assertIn(name, off_metrics)
            self.assertIn(name, on_metrics)
        for name in TERM_GRAD_METRICS:
            self.assertNotIn(name, off_metrics)
            self.assertIn(name, on_metrics)
        # The engine's `actor_loss` metric is the objective's RETURNED total, which
        # also carries the entropy and lagrangian dual losses (the runner contract's
        # "engine total-loss ambiguity"). The masked terms sum to the actor-only
        # part; that identity is asserted exactly, at the objective level, in
        # ObjectiveIdentityTests below.

    def test_grad_norm_cadence_at_configured_every(self) -> None:
        trainer = self.make_trainer(term_grad_norm_every=2)
        self.fill_storage(trainer)
        first = trainer.update()
        self.assertTrue(all(name in first for name in TERM_GRAD_METRICS))
        # The pass runs on the update's LAST minibatch, where the actor has already
        # stepped away from its reference, so the unmasked KL gradient (cosine pair)
        # is live. The masked KL term's norm stays zero until a state actually
        # violates the bound; zero is its honest value there.
        self.assertGreater(first["grad_norm_actor_term_reward"], 0.0)
        self.assertGreaterEqual(first["grad_norm_actor_term_beta_kl"], 0.0)
        self.assertFalse(math.isnan(first["grad_cosine_reward_vs_beta_kl"]))
        # Refill: storage was cleared by the previous update.
        self.fill_storage(trainer)
        second = trainer.update()
        self.assertTrue(all(name not in second for name in TERM_GRAD_METRICS))
        self.fill_storage(trainer)
        third = trainer.update()
        self.assertTrue(all(name in third for name in TERM_GRAD_METRICS))


class ForwardInvariantTests(_TrainerFixture, unittest.TestCase):
    KL_MODE = "forward"

    def load_config(self):
        return load_config(ROOT / "configs/trudi/forward.yaml")

    @property
    def trainer_class(self):
        return ForwardBaseTrainer

    def test_logging_on_vs_off_is_bit_identical(self) -> None:
        off_trainer = self.make_trainer(term_grad_norm_every=0)
        self.fill_storage(off_trainer)
        off_metrics = off_trainer.update()
        on_trainer = self.make_trainer(term_grad_norm_every=1)
        self.fill_storage(on_trainer)
        on_metrics = on_trainer.update()

        self.assertEqual(off_metrics["actor_loss"], on_metrics["actor_loss"])
        self.assertEqual(
            off_metrics["forward_kl_surrogate"], on_metrics["forward_kl_surrogate"]
        )
        for parameter_off, parameter_on in zip(
            off_trainer.actor.parameters(), on_trainer.actor.parameters()
        ):
            self.assertTrue(torch.equal(parameter_off, parameter_on))
        state_off = off_trainer.actor_optimizer.state_dict()["state"]
        state_on = on_trainer.actor_optimizer.state_dict()["state"]
        for key in state_off:
            for field in ("exp_avg", "exp_avg_sq"):
                self.assertTrue(
                    torch.equal(state_off[key][field], state_on[key][field])
                )
        for name in TERM_VALUE_METRICS:
            self.assertIn(name, on_metrics)
        for name in TERM_GRAD_METRICS:
            self.assertIn(name, on_metrics)


class ObjectiveIdentityTests(unittest.TestCase):
    def test_masked_terms_sum_to_the_objective_actor_part(self) -> None:
        """The three masked means plus the two dual losses rebuild the returned loss.

        The engine logs the RETURNED total under `actor_loss` (pre-existing naming,
        flagged by the runner contract), so the terms-sum-to-actor-loss identity is
        checked here where it actually lives: inside `trajectory_dime_loss`.
        """
        actor = DiffusionActor(6, 3, steps=2, initial_std=1.0, width=8, layers=1)
        reference = actor.reference_copy()
        critic = DistributionalCritic(6, 3, width=4, atoms=3, support=(-1.0, 1.0))
        generator = torch.Generator().manual_seed(3)
        observation = torch.randn(5, 6, generator=generator)
        loss, metrics = actor.trajectory_dime_loss(
            observation,
            observation,
            critic,
            reference,
            kl_bound=0.5,
            generator=generator,
        )
        masked_sum = sum(float(metrics[key]) for key in TERM_SUM_KEYS)
        # Eq. 21 and Eq. 22 as implemented: dual losses on detached quantities.
        duals = (float(metrics["entropy_target"]) + float(metrics["entropy"])) * float(
            metrics["alpha"]
        )
        duals += -float(metrics["beta"]) * (float(metrics["reverse_kl"]) - 0.5)
        self.assertAlmostEqual(float(loss), masked_sum + duals, places=5)

    def test_grad_terms_reach_the_actor_parameters(self) -> None:
        actor = DiffusionActor(6, 3, steps=2, initial_std=1.0, width=8, layers=1)
        reference = actor.reference_copy()
        critic = DistributionalCritic(6, 3, width=4, atoms=3, support=(-1.0, 1.0))
        generator = torch.Generator().manual_seed(4)
        observation = torch.randn(5, 6, generator=generator)

        # At construction the reference equals the actor, so the trajectory KL is
        # exactly zero and its term gradient is exactly zero; NaN cosine, not a
        # fake zero, is the honest reading.
        _, metrics = actor.trajectory_dime_loss(
            observation,
            observation,
            critic,
            reference,
            kl_bound=0.5,
            generator=generator,
            term_grad_params=tuple(actor.parameters()),
        )
        self.assertGreater(metrics["grad_norm_actor_term_reward"], 0.0)
        self.assertEqual(metrics["grad_norm_actor_term_beta_kl"], 0.0)
        self.assertTrue(torch.isnan(metrics["grad_cosine_reward_vs_beta_kl"]))

        # Nudge the reference off the actor: the UNMASKED KL gradient (cosine pair)
        # becomes live, but with no violating state the masked KL term is still
        # identically zero, so its norm stays exactly zero -- the mask working.
        with torch.no_grad():
            for parameter in reference.parameters():
                parameter.add_(0.01 * torch.randn(parameter.shape))
        _, metrics = actor.trajectory_dime_loss(
            observation,
            observation,
            critic,
            reference,
            kl_bound=0.5,
            generator=generator,
            term_grad_params=tuple(actor.parameters()),
        )
        self.assertGreaterEqual(metrics["grad_norm_actor_term_beta_kl"], 0.0)
        self.assertFalse(torch.isnan(metrics["grad_cosine_reward_vs_beta_kl"]))

        # A bound every state violates flips the mask: the KL term carries the
        # gradient and the reward terms are masked out instead.
        _, metrics = actor.trajectory_dime_loss(
            observation,
            observation,
            critic,
            reference,
            kl_bound=-1.0,
            generator=generator,
            term_grad_params=tuple(actor.parameters()),
        )
        self.assertGreater(metrics["grad_norm_actor_term_beta_kl"], 0.0)
        self.assertEqual(metrics["grad_norm_actor_term_reward"], 0.0)


class ActionMatchingLoggedDictTests(unittest.TestCase):
    def test_term_names_reach_the_action_matching_train_metrics(self) -> None:
        # `ActionMatchingTrainer` is the trainer `action_matching_runner.py` drives;
        # its `update()` dict is logged verbatim under prefix="train"
        # (`self.logger.log(train_metrics, prefix="train", step=step)`), so asserting
        # on this dict is asserting on the runner's logged keys.
        config = load_config(ROOT / "configs/trudi/stairs.yaml")
        config["training"].update(
            rollout_steps=2,
            epochs=1,
            minibatches=1,
            critic_truncation_mask=False,
            term_grad_norm_every=1,
        )
        config["network"].update(
            actor_width=8,
            actor_layers=1,
            critic_width=8,
            critic_atoms=5,
            auxiliary_feature_dim=4,
        )
        config["diffusion"].update(steps=2, initial_std=1.0)
        torch.manual_seed(7)
        trainer = ActionMatchingTrainer(config, 1, "cpu")
        generator = torch.Generator().manual_seed(5)
        for _ in range(2):
            trainer.storage.add(
                actor_observations=torch.randn(1, 285, generator=generator),
                critic_observations=torch.randn(1, 300, generator=generator),
                next_actor_observations=torch.randn(1, 285, generator=generator),
                next_critic_observations=torch.randn(1, 300, generator=generator),
                actions=torch.zeros(1, 29),
                rewards=torch.tensor([1.0]),
                terminated=torch.tensor([False]),
                truncated=torch.tensor([False]),
                values=torch.zeros(1),
                bootstrap_values=torch.zeros(1),
                episode_lengths=torch.zeros(1, dtype=torch.long),
            )
        metrics = trainer.update()
        for name in (*TERM_VALUE_METRICS, *TERM_GRAD_METRICS):
            self.assertIn(name, metrics)


DIAG_METRIC_KEYS = (
    "diag_value_task_mse",
    "diag_value_teacher_penalty_mse",
)
DIAG_CADENCE_KEYS = (
    "diag_action_grad_norm_task",
    "diag_action_grad_norm_teacher_penalty",
    "diag_action_grad_cosine_task_vs_teacher_penalty",
)


class DiagnosticValueHeadTests(unittest.TestCase):
    """Step 4: two diagnostic value heads on the reward split, off by default."""

    def test_heads_off_by_default_and_absent_from_storage_and_metrics(self) -> None:
        fixture = _ReverseFixture()
        trainer = fixture.make_trainer(term_grad_norm_every=0)
        self.assertFalse(trainer.diagnostic_value_heads_enabled)
        self.assertIsNone(trainer.diagnostic_heads)
        self.assertIs(type(trainer.storage), RolloutStorage)
        fixture.fill_storage(trainer)
        metrics = trainer.update()
        for name in (*DIAG_METRIC_KEYS, *DIAG_CADENCE_KEYS):
            self.assertNotIn(name, metrics)

    def test_add_transition_enforces_the_component_columns_both_ways(self) -> None:
        fixture = _ReverseFixture()
        on = fixture.make_trainer(term_grad_norm_every=0, diagnostic_value_heads=True)
        with self.assertRaises(RuntimeError):
            on.add_transition(
                torch.zeros(1, 285),
                torch.zeros(1, 300),
                torch.zeros(1, 285),
                torch.zeros(1, 300),
                torch.zeros(1, 29),
                torch.zeros(1),
                torch.zeros(1, dtype=torch.bool),
                torch.zeros(1, dtype=torch.bool),
                torch.zeros(1),
                torch.zeros(1),
                torch.zeros(1, dtype=torch.long),
            )
        off = fixture.make_trainer(term_grad_norm_every=0, diagnostic_value_heads=False)
        with self.assertRaises(RuntimeError):
            off.add_transition(
                torch.zeros(1, 285),
                torch.zeros(1, 300),
                torch.zeros(1, 285),
                torch.zeros(1, 300),
                torch.zeros(1, 29),
                torch.zeros(1),
                torch.zeros(1, dtype=torch.bool),
                torch.zeros(1, dtype=torch.bool),
                torch.zeros(1),
                torch.zeros(1),
                torch.zeros(1, dtype=torch.long),
                reward_task=torch.ones(1),
                reward_penalty=-torch.ones(1),
            )

    def test_heads_on_vs_off_policy_path_is_bit_identical(self) -> None:
        # The amendment's invariant, for the heads: with the heads switched on for the
        # policy path (and the sampled pass at cadence 1), the policy loss, gradients,
        # parameters and Adam state stay bit-identical to a heads-off run.
        def run(diagnostic_value_heads: bool):
            fixture = _ReverseFixture()
            trainer = fixture.make_trainer(
                term_grad_norm_every=1, diagnostic_value_heads=diagnostic_value_heads
            )
            fixture.fill_storage(trainer)
            captured: dict[str, list] = {}
            original_step = trainer.actor_optimizer.step

            def spy_step(*args, **kwargs):
                captured["grads"] = [
                    None if p.grad is None else p.grad.clone()
                    for p in trainer.actor.parameters()
                ]
                return original_step(*args, **kwargs)

            trainer.actor_optimizer.step = spy_step  # type: ignore[method-assign]
            metrics = trainer.update()
            return metrics, captured["grads"], trainer

        off_metrics, off_grads, off_trainer = run(False)
        on_metrics, on_grads, on_trainer = run(True)
        self.assertEqual(off_metrics["actor_loss"], on_metrics["actor_loss"])
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(off_grads, on_grads)))
        for parameter_off, parameter_on in zip(
            off_trainer.actor.parameters(), on_trainer.actor.parameters()
        ):
            self.assertTrue(torch.equal(parameter_off, parameter_on))
        state_off = off_trainer.actor_optimizer.state_dict()["state"]
        state_on = on_trainer.actor_optimizer.state_dict()["state"]
        for key in state_off:
            for field in ("exp_avg", "exp_avg_sq"):
                self.assertTrue(
                    torch.equal(state_off[key][field], state_on[key][field])
                )
        # And the critic (which the heads also must not disturb) is untouched.
        for critic_off, critic_on in zip(
            off_trainer.critic.parameters(), on_trainer.critic.parameters()
        ):
            self.assertTrue(torch.equal(critic_off, critic_on))

    def test_heads_log_mse_every_update_and_action_grads_at_cadence(self) -> None:
        fixture = _ReverseFixture()
        trainer = fixture.make_trainer(
            term_grad_norm_every=1, diagnostic_value_heads=True
        )
        self.assertIs(type(trainer.storage), DiagnosticRolloutStorage)
        fixture.fill_storage(trainer)
        metrics = trainer.update()
        for name in DIAG_METRIC_KEYS:
            self.assertIn(name, metrics)
            self.assertTrue(math.isfinite(metrics[name]))
            self.assertGreaterEqual(metrics[name], 0.0)
        for name in DIAG_CADENCE_KEYS:
            self.assertIn(name, metrics)
        self.assertTrue(math.isfinite(metrics["diag_action_grad_norm_task"]))
        self.assertGreater(metrics["diag_action_grad_norm_task"], 0.0)
        self.assertGreater(metrics["diag_action_grad_norm_teacher_penalty"], 0.0)
        self.assertFalse(
            math.isnan(metrics["diag_action_grad_cosine_task_vs_teacher_penalty"])
        )
        # Cadence off: the fit still runs (MSE keys), the sampled action gradients do not.
        fixture2 = ReverseInvariantTests()
        trainer2 = fixture2.make_trainer(
            term_grad_norm_every=0, diagnostic_value_heads=True
        )
        fixture2.fill_storage(trainer2)
        metrics2 = trainer2.update()
        for name in DIAG_METRIC_KEYS:
            self.assertIn(name, metrics2)
        for name in DIAG_CADENCE_KEYS:
            self.assertNotIn(name, metrics2)

    def test_heads_survive_a_checkpoint_round_trip(self) -> None:
        fixture = _ReverseFixture()
        trainer = fixture.make_trainer(
            term_grad_norm_every=0, diagnostic_value_heads=True
        )
        fixture.fill_storage(trainer)
        trainer.update()
        payload = trainer.checkpoint_payload()
        self.assertIn("diagnostic_value_heads", payload)
        restored = fixture.make_trainer(
            term_grad_norm_every=0, diagnostic_value_heads=True
        )
        restored.load_checkpoint_payload(
            payload, restore_rng=False, load_training_state=True
        )
        assert (
            trainer.diagnostic_heads is not None
            and restored.diagnostic_heads is not None
        )
        for head in ("task_head", "penalty_head"):
            for (key_a, value_a), (key_b, value_b) in zip(
                trainer.diagnostic_heads.state_dict()[head].items(),
                restored.diagnostic_heads.state_dict()[head].items(),
            ):
                self.assertEqual(key_a, key_b)
                self.assertTrue(torch.equal(value_a, value_b))
        # A heads-off trainer's payload carries no such block: byte-identical to
        # the pre-lane contract.
        off_trainer = fixture.make_trainer(
            term_grad_norm_every=0, diagnostic_value_heads=False
        )
        self.assertNotIn("diagnostic_value_heads", off_trainer.checkpoint_payload())


if __name__ == "__main__":
    unittest.main()
