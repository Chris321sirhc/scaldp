"""The Gaussian student arm's local gates (hub H-E70, brief CV package 1).

Closed forms first, then the masks, then the wiring:

* `ClosedFormTests`      -- squashed log-prob, trust-region KL, KD KL against
                            Monte-Carlo, and the W-0f bounds invariance
* `TrajectoryLossTests`  -- the Eq. 19 structure on one Gaussian, metric
                            surface, gradients
* `KdTermTests`          -- hand-computed KL, m-/v masks, stop-gradient flag,
                            determinism
* `TrainerTests`         -- registry dispatch, lambda-0 path, eta refusal,
                            checkpoint round trip
* `LoaderTests`          -- the trudi_gaussian evaluator adapter
* `ManifestTests`        -- the l2-candidate-a-gaussian expansion (no torch)
"""

from __future__ import annotations

import copy
import hashlib
import math
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError as error:  # The simulator container supplies torch.
    raise unittest.SkipTest("PyTorch tests run in the simulation container") from error

from scaldp.trainers.base import create_base_trainer
from scaldp.checkpoints.contracts import (
    GAUSSIAN_PROFILE,
    validate_base_checkpoint_payload,
)
from scaldp.trainers.base.registry import (
    get_base_profile,
)
from scaldp.policies.gaussian import GaussianActor, gaussian_trajectory_loss
from scaldp.supervision.gaussian_kd import GaussianKdLoss
from scaldp.supervision.denoising_targets import projected_teacher_latent
from scaldp.supervision.config import parse_guided_settings
from scaldp.training_eval.policy_adapters import LOADERS, load_policy

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tests" / "logging")]
from contract import Context, assert_keys, keys as contract_keys  # noqa: E402

OBS_DIM, ACTION_DIM = 48, 8
FAMILIES = ("stairs", "slopes", "rough", "waves")
JOINTS = tuple(f"j{i}" for i in range(ACTION_DIM))


def make_actor(
    *, bounds: float = 1.0, sigma: float = 0.5, seed: int = 7
) -> GaussianActor:
    torch.manual_seed(seed)
    return GaussianActor(OBS_DIM, ACTION_DIM, width=32, layers=2, action_bounds=bounds)


def kd_settings(lambda_: float = 0.01, **block):
    from scaldp.supervision.config import GuidedKdSettings, TeacherSpec

    teacher = TeacherSpec(
        path=None,
        sha256=None,
        family="flat",
        observation_dim=OBS_DIM,
        action_dim=ACTION_DIM,
        joint_order=JOINTS,
        action_term="joint_pos",
        action_scale=(0.25,) * ACTION_DIM,
        action_offset=(0.0,) * ACTION_DIM,
    )
    return GuidedKdSettings(
        lambda_=lambda_,
        timestep_distribution="uniform",
        delta=0.02,
        smoothing_std=block.pop("smoothing_std", 0.2),
        smoothing_rule=None,
        eta_min=1.0e-4,
        a_min=0.8,
        kd_seed_offset=7919,
        diagnostics_every=0,
        teacher=teacher,
        sde_pass=False,
        teacher_action_distance=False,
        distance_huber_delta=0.25,
        **block,
    )


class ClosedFormTests(unittest.TestCase):
    def test_squashed_log_prob_bounds_shift_is_exact(self) -> None:
        unit, scaled = make_actor(bounds=1.0), make_actor(bounds=0.7)
        obs = torch.randn(64, OBS_DIM)
        x = torch.randn(64, ACTION_DIM)
        expected = unit.squashed_log_prob(obs, x) - math.log(0.7) * ACTION_DIM
        torch.testing.assert_close(scaled.squashed_log_prob(obs, x), expected)

    def test_squashed_log_prob_at_origin_matches_the_formula(self) -> None:
        actor = make_actor(sigma=0.3)
        obs = torch.randn(1, OBS_DIM)
        x = torch.zeros(1, ACTION_DIM)
        mu = actor.mean(obs)
        sigma = actor.sigma()
        expected = (
            torch.distributions.Normal(mu, sigma).log_prob(x).sum(-1)
            - torch.zeros(())
            - actor.bounds_log_det
        )
        torch.testing.assert_close(actor.squashed_log_prob(obs, x), expected)

    def test_trust_region_kl_matches_torch_kl_divergence(self) -> None:
        actor, reference = make_actor(sigma=0.4, seed=1), make_actor(sigma=0.9, seed=2)
        obs = torch.randn(32, OBS_DIM)
        mu, sigma = actor.mean(obs), actor.sigma()
        with torch.no_grad():
            ref_mu, ref_sigma = reference.mean(obs), reference.sigma()
        ours = (
            torch.log(ref_sigma / sigma)
            + (sigma.square() + (mu - ref_mu).square()) / (2.0 * ref_sigma.square())
            - 0.5
        ).sum(-1)
        theirs = torch.distributions.kl_divergence(
            torch.distributions.Normal(mu, sigma),
            torch.distributions.Normal(ref_mu, ref_sigma),
        ).sum(-1)
        torch.testing.assert_close(ours, theirs)

    def test_kd_kl_closed_form_matches_monte_carlo(self) -> None:
        actor = make_actor(sigma=0.3, seed=3)
        settings = kd_settings(smoothing_std=0.4)
        obs = torch.randn(16, OBS_DIM)
        teacher = torch.tanh(torch.randn(16, ACTION_DIM)) * 0.6
        latent, _ = projected_teacher_latent(
            teacher,
            action_center=actor.action_b,
            action_half_range=actor.action_c,
            delta=settings.delta,
        )
        sigma_e = settings.smoothing_std / actor.action_c
        mu, sigma = actor.mean(obs), actor.sigma()
        closed = (
            torch.log(sigma_e / sigma)
            + (sigma.square() + (mu - latent).square()) / (2.0 * sigma_e.square())
            - 0.5
        ).sum(-1)
        # Per-dimension Monte-Carlo of E_x[log p0 - log p1]; 2M draws per
        # (row, dim) keep the estimate's standard deviation far below 1e-2.
        generator = torch.Generator().manual_seed(99)
        estimate = torch.zeros(16)
        for dim in range(ACTION_DIM):
            x = mu[:, dim] + sigma[dim] * torch.randn(
                4_000_000, 16, generator=generator
            )
            estimate += (
                torch.distributions.Normal(mu[:, dim], sigma[dim]).log_prob(x)
                - torch.distributions.Normal(latent[:, dim], sigma_e[dim]).log_prob(x)
            ).mean(dim=0)
        torch.testing.assert_close(estimate, closed, rtol=0.0, atol=3e-2)

    def test_entropy_target_invariance_under_bounds(self) -> None:
        _, metrics_a = gaussian_trajectory_loss(
            make_actor(bounds=1.0, seed=4),
            torch.randn(8, OBS_DIM),
            torch.randn(8, 32),
            lambda obs, action: action.square().sum(-1),
            make_actor(bounds=1.0, seed=5),
            1e9,
            generator=torch.Generator().manual_seed(11),
        )
        shift = math.log(1.3) * ACTION_DIM
        _, metrics_b = gaussian_trajectory_loss(
            make_actor(bounds=1.3, seed=4),
            torch.randn(8, OBS_DIM),
            torch.randn(8, 32),
            lambda obs, action: action.square().sum(-1),
            make_actor(bounds=1.3, seed=5),
            1e9,
            generator=torch.Generator().manual_seed(11),
        )
        torch.testing.assert_close(
            metrics_b["entropy_target"] + shift, metrics_a["entropy_target"]
        )
        torch.testing.assert_close(metrics_b["entropy"], metrics_a["entropy"] + shift)


class TrajectoryLossTests(unittest.TestCase):
    def _run(self, kl_bound: float, seed: int = 7):
        actor = make_actor(sigma=0.5, seed=seed)
        reference = actor.reference_copy()
        obs, critic_obs = torch.randn(16, OBS_DIM), torch.randn(16, 32)
        extras: dict = {"want_terms": True}
        loss, metrics = gaussian_trajectory_loss(
            actor,
            obs,
            critic_obs,
            lambda obs, action: action.square().sum(-1),
            reference,
            kl_bound,
            generator=torch.Generator().manual_seed(3),
            extras=extras,
        )
        return actor, loss, metrics, extras

    def test_metric_surface_is_the_l1_contract(self) -> None:
        _, _, metrics, _ = self._run(kl_bound=1e9)
        for name in (
            "actor_reward",
            "entropy",
            "kl_violation_fraction",
            "alpha",
            "beta",
            "reverse_kl",
            "reverse_kl_max",
            "entropy_target",
            "action_bounds_log_det",
            "actor_term_reward",
            "actor_term_alpha_logp",
            "actor_term_beta_kl",
            "kl_compliant_fraction",
            "policy_sigma_min",
            "policy_sigma_max",
        ):
            self.assertIn(name, metrics)

    def test_kl_bound_gates_the_violation_fraction(self) -> None:
        _, _, calm, _ = self._run(kl_bound=1e9)
        self.assertEqual(float(calm["kl_violation_fraction"]), 0.0)
        _, _, hot, _ = self._run(kl_bound=-1.0)
        self.assertEqual(float(hot["kl_violation_fraction"]), 1.0)

    def test_extras_terms_reconstruct_the_loss(self) -> None:
        _, loss, _, extras = self._run(kl_bound=0.05)
        terms = extras["terms"]
        rebuilt = terms["q"] + terms["entropy"] + terms["kl"] + terms["duals"]
        torch.testing.assert_close(rebuilt.detach(), loss.detach())

    def test_gradients_reach_mean_and_sigma(self) -> None:
        actor, loss, _, _ = self._run(kl_bound=1e9)
        loss.backward()
        self.assertIsNotNone(actor.mean_net[0].weight.grad)
        self.assertGreater(float(actor.raw_log_sigma.grad.abs().sum()), 0.0)


class KdTermTests(unittest.TestCase):
    def _loss_fn(self, lambda_: float = 0.01, **block):
        settings = kd_settings(lambda_, **block)
        return (
            GaussianKdLoss(
                settings,
                steps=8,
                action_dim=ACTION_DIM,
                initial_std=2.5,
                seed=5,
                device=torch.device("cpu"),
            ),
            settings,
        )

    def _flat_actor(self, sigma: float = 0.5) -> GaussianActor:
        actor = make_actor(sigma=sigma, seed=9)
        with torch.no_grad():
            actor.mean_net[-1].weight.zero_()
            actor.mean_net[-1].bias.zero_()
            actor.raw_log_sigma.fill_(math.log(sigma))
        return actor

    def test_hand_computed_kl_on_a_flat_actor(self) -> None:
        loss_fn, settings = self._loss_fn(lambda_=0.01)
        actor = self._flat_actor(sigma=0.5)
        obs = torch.randn(4, OBS_DIM)
        teacher = torch.full((4, ACTION_DIM), 0.1)
        loss, metrics = loss_fn(
            actor,
            obs,
            teacher,
            torch.ones(4, dtype=torch.bool),
            torch.zeros(4, dtype=torch.bool),
        )
        x_e = torch.atanh(torch.clamp(teacher, -0.98, 0.98))
        sigma_e = settings.smoothing_std
        per_row = (
            math.log(sigma_e / 0.5) + (0.5**2 + x_e.square()) / (2.0 * sigma_e**2) - 0.5
        ).sum(-1)
        expected = 0.01 * per_row.sum() / 4
        torch.testing.assert_close(loss, expected)
        self.assertEqual(metrics["guided_kd/active_fraction"], 1.0)
        torch.testing.assert_close(
            torch.tensor(metrics["guided_kd/kl_active_mean"]), per_row.mean()
        )

    def test_masks_gate_rows(self) -> None:
        loss_fn, _ = self._loss_fn()
        actor = self._flat_actor()
        obs = torch.randn(4, OBS_DIM)
        teacher = torch.zeros(4, ACTION_DIM)
        all_kl, _ = loss_fn(
            actor,
            obs,
            teacher,
            torch.ones(4, dtype=torch.bool),
            torch.zeros(4, dtype=torch.bool),
        )
        none_kl, metrics_none = loss_fn(
            actor,
            obs,
            teacher,
            torch.zeros(4, dtype=torch.bool),
            torch.zeros(4, dtype=torch.bool),
        )
        violated_kl, _ = loss_fn(
            actor,
            obs,
            teacher,
            torch.ones(4, dtype=torch.bool),
            torch.ones(4, dtype=torch.bool),
        )
        self.assertEqual(float(none_kl.detach()), 0.0)
        self.assertEqual(float(violated_kl.detach()), 0.0)
        self.assertEqual(metrics_none["guided_kd/valid_fraction"], 0.0)
        self.assertGreater(float(all_kl), 0.0)

    def test_stopgrad_silences_the_sigma_gradient_only(self) -> None:
        for stopgrad in (False, True):
            loss_fn, _ = self._loss_fn(
                **({"kd_sigma_stopgrad": True} if stopgrad else {})
            )
            actor = self._flat_actor()
            obs = torch.randn(4, OBS_DIM)
            # A teacher the flat actor does not already match: the mean
            # gradient must be alive in both modes.
            teacher = torch.full((4, ACTION_DIM), 0.2)
            loss, _ = loss_fn(
                actor,
                obs,
                teacher,
                torch.ones(4, dtype=torch.bool),
                torch.zeros(4, dtype=torch.bool),
            )
            loss.backward()
            # A stopped leaf keeps grad None; that reads as exactly zero here.
            sigma_grad = (
                0.0
                if actor.raw_log_sigma.grad is None
                else float(actor.raw_log_sigma.grad.abs().sum())
            )
            mean_grad = (
                0.0
                if actor.mean_net[-1].weight.grad is None
                else float(actor.mean_net[-1].weight.grad.abs().sum())
            )
            if stopgrad:
                self.assertEqual(sigma_grad, 0.0)
                self.assertGreater(mean_grad, 0.0)
            else:
                self.assertGreater(sigma_grad, 0.0)
                self.assertGreater(mean_grad, 0.0)

    def test_term_is_deterministic_and_state_round_trips(self) -> None:
        loss_fn, _ = self._loss_fn()
        actor = self._flat_actor()
        obs = torch.randn(4, OBS_DIM)
        args = (
            actor,
            obs,
            torch.zeros(4, ACTION_DIM),
            torch.ones(4, dtype=torch.bool),
            torch.zeros(4, dtype=torch.bool),
        )
        first, _ = loss_fn(*args)
        second, _ = loss_fn(*args)
        torch.testing.assert_close(first, second)
        loss_fn.load_state_dict(copy.deepcopy(loss_fn.state_dict()))


class TrainerTests(unittest.TestCase):
    def gaussian_config(self, *, lambda_: float = 0.01, eta_keys: bool = False) -> dict:
        from scaldp.config import load_config

        name = (
            "candidate_a_ant_flat_kd.yaml"
            if lambda_ > 0
            else "candidate_a_ant_flat_zero_kd.yaml"
        )
        config = load_config(ROOT / "configs/trudi" / name)
        config["algorithm_profile"] = GAUSSIAN_PROFILE
        config["training"].update(rollout_steps=4, epochs=2, minibatches=2)
        config["network"].update(
            actor_width=32, critic_width=32, auxiliary_feature_dim=16
        )
        config["seed"] = 11
        if not eta_keys:
            config["diffusion"].pop("eta_max_fraction", None)
            config["diffusion"].pop("eta_min", None)
        if lambda_ > 0:
            config["guided_distillation"]["smoothing_std"] = 0.2
            config["guided_distillation"]["evaluation"]["teacher_action_distance"] = (
                False
            )
        config["guided_distillation"]["kd_sigma_stopgrad"] = False
        return config

    def test_profile_dispatch_builds_the_gaussian_trainer(self) -> None:
        trainer = create_base_trainer(self.gaussian_config(lambda_=0.0), 6, "cpu")
        self.assertEqual(type(trainer).__name__, "GaussianReverseTrainer")
        self.assertIs(type(trainer.actor), GaussianActor)
        self.assertIsNone(trainer.guided_kd)
        self.assertEqual(trainer.PROFILE_NAME, GAUSSIAN_PROFILE)
        # The Gaussian actor reports no eta by construction.
        self.assertFalse(hasattr(trainer.actor, "_coefficients"))
        self.assertIsNone(trainer.actor.eta_bounds)

    def test_lambda_positive_builds_the_gaussian_kd_term(self) -> None:
        trainer = create_base_trainer(self.gaussian_config(lambda_=0.01), 6, "cpu")
        self.assertIs(type(trainer.guided_kd), GaussianKdLoss)

    def test_eta_keys_are_refused_on_the_gaussian_profile(self) -> None:
        config = self.gaussian_config(lambda_=0.0, eta_keys=True)
        config["diffusion"]["eta_max_fraction"] = 0.2
        config["diffusion"]["eta_min"] = 1.0e-4
        with self.assertRaises(ValueError):
            create_base_trainer(config, 6, "cpu")

    def test_registry_identity_and_format_version(self) -> None:
        self.assertEqual(get_base_profile(GAUSSIAN_PROFILE).format_version, 5)
        payload = {
            "format_version": 3,
            "profile": GAUSSIAN_PROFILE,
            "resolved_config": {"algorithm_profile": GAUSSIAN_PROFILE},
        }
        with self.assertRaises(ValueError):
            validate_base_checkpoint_payload(payload)

    def test_checkpoint_round_trip_preserves_samples(self) -> None:
        config = self.gaussian_config(lambda_=0.0)
        trainer = create_base_trainer(config, 6, "cpu")
        payload = trainer.checkpoint_payload()
        self.assertEqual(
            validate_base_checkpoint_payload(payload).name, GAUSSIAN_PROFILE
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            torch.save(payload, path)
            reloaded = create_base_trainer(config, 6, "cpu")
            reloaded.load_checkpoint_payload(
                torch.load(path, map_location="cpu", weights_only=False),
                restore_rng=False,
                load_training_state=False,
            )
        obs = torch.randn(6, OBS_DIM)
        a = trainer.actor.sample(trainer.actor_normalizer(obs), sampler="ode")
        b = reloaded.actor.sample(reloaded.actor_normalizer(obs), sampler="ode")
        torch.testing.assert_close(a, b)

    def test_guided_settings_parse_the_stopgrad_flag(self) -> None:
        config = self.gaussian_config(lambda_=0.01)
        config["guided_distillation"]["kd_sigma_stopgrad"] = True
        self.assertTrue(parse_guided_settings(config).kd_sigma_stopgrad)
        config["guided_distillation"]["kd_sigma_stopgrad"] = "yes"
        with self.assertRaises(ValueError):
            parse_guided_settings(config)

    def _rollout(
        self, trainer, *, obs_dim: int, action_dim: int, seed: int = 13, kd: bool
    ) -> dict:
        generator = torch.Generator().manual_seed(seed)
        for step in range(4):
            obs = torch.randn(6, obs_dim, generator=generator)
            kwargs = {}
            if kd:
                kwargs["guided_kd_columns"] = {
                    "teacher_actions": torch.randn(6, action_dim, generator=generator)
                    * 0.1,
                    "teacher_valid": torch.ones(6, dtype=torch.bool),
                }
            trainer.add_transition(
                obs,
                obs,
                obs,
                obs,
                torch.rand(6, action_dim, generator=generator) * 2 - 1,
                torch.randn(6, generator=generator),
                torch.zeros(6, dtype=torch.bool),
                torch.tensor([step == 3] * 6),
                torch.zeros(6),
                torch.zeros(6),
                torch.full((6,), step, dtype=torch.long),
                **kwargs,
            )
        return trainer.update()

    def test_trainer_update_emits_sigma_extrema(self) -> None:
        """The smoke's one defect: the engine cherry-picked actor metrics, so
        policy_sigma_min/max never reached the returned update metrics. The
        gaussian trainer must emit them on both lambda arms, mapped to
        trudi/policy_sigma_*, and neither arm fabricates eta."""
        from scaldp.runs.telemetry import live_actor_metrics, public_update_metrics

        for lambda_ in (0.01, 0.0):
            trainer = create_base_trainer(
                self.gaussian_config(lambda_=lambda_), 6, "cpu"
            )
            metrics = self._rollout(
                trainer, obs_dim=OBS_DIM, action_dim=ACTION_DIM, kd=lambda_ > 0
            )
            self.assertIn("policy_sigma_min", metrics)
            self.assertIn("policy_sigma_max", metrics)
            self.assertNotIn("eta_min", metrics)
            # The runner merges live_actor_metrics(trainer.actor) before the
            # logger boundary; mirror it here.
            metrics.update(live_actor_metrics(trainer.actor))
            public = public_update_metrics(
                {**metrics, "seconds": 1.0},
                student=False,
                learning_seconds=1.0,
                rollout_transitions=1,
                guided_kd_enabled=lambda_ > 0,
            )
            self.assertIn("trudi/policy_sigma_min", public)
            self.assertIn("trudi/policy_sigma_max", public)
            self.assertNotIn("trudi/eta_min", public)

    def test_diffusion_trainer_update_stays_sigma_free(self) -> None:
        from scaldp.config import load_config
        from scaldp.runs.telemetry import live_actor_metrics, public_update_metrics

        config = load_config(ROOT / "configs/trudi/candidate_a_ant_flat_zero_kd.yaml")
        config["training"].update(rollout_steps=4, epochs=1, minibatches=2)
        config["network"].update(
            actor_width=32, critic_width=32, auxiliary_feature_dim=16
        )
        trainer = create_base_trainer(config, 6, "cpu")
        metrics = self._rollout(trainer, obs_dim=48, action_dim=8, kd=False)
        self.assertNotIn("policy_sigma_min", metrics)
        metrics.update(live_actor_metrics(trainer.actor))
        public = public_update_metrics(
            {**metrics, "seconds": 1.0},
            student=False,
            learning_seconds=1.0,
            rollout_transitions=1,
            guided_kd_enabled=False,
        )
        self.assertIn("trudi/eta_min", public)
        self.assertNotIn("trudi/policy_sigma_min", public)


class LoaderTests(unittest.TestCase):
    def test_loader_registered_and_loads_gated(self) -> None:
        self.assertIn("trudi_gaussian", LOADERS)
        from scaldp.config import load_config

        config = load_config(ROOT / "configs/trudi/candidate_a_ant_flat_zero_kd.yaml")
        config["algorithm_profile"] = GAUSSIAN_PROFILE
        config["training"].update(rollout_steps=4, epochs=2, minibatches=2)
        config["network"].update(
            actor_width=32, critic_width=32, auxiliary_feature_dim=16
        )
        config["guided_distillation"]["evaluation"]["teacher_action_distance"] = False
        config["diffusion"].pop("eta_max_fraction", None)
        config["diffusion"].pop("eta_min", None)
        trainer = create_base_trainer(config, 6, "cpu")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model_final.pt"
            torch.save(trainer.checkpoint_payload(), path)
            spec = {
                "loader": "trudi_gaussian",
                "checkpoint": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
            policy = load_policy(
                "gaussian-test",
                spec,
                device="cpu",
                contract={
                    "protocol": {
                        "contract": {
                            "actor_obs": 48,
                            "action": 8,
                            "control_hz": int(
                                config["contract"]["control_frequency_hz"]
                            ),
                        }
                    }
                },
            )
        self.assertEqual(policy.actor_obs_dim, 48)
        self.assertEqual(policy.action_dim, 8)
        self.assertEqual(policy.metadata["profile"], GAUSSIAN_PROFILE)
        self.assertIsNone(policy.denoising_steps)
        action = policy.act(torch.randn(3, 48))
        self.assertEqual(tuple(action.shape), (3, 8))
        self.assertTrue(bool(torch.isfinite(action).all()))

    def test_eval_student_loader_loads_gaussian_and_acts_with_the_mean(self) -> None:
        """CX step 1: `eval_routed_stratified.py --policy student` loads through
        `load_ctrudi_checkpoint`, whose registry dispatch routes a v5 gaussian
        payload to the Gaussian trainer; `--sampler ode` must act with the
        deterministic mean."""
        from scaldp.config import load_config
        from scaldp.training_eval.policy_adapters import load_ctrudi_checkpoint

        config = load_config(ROOT / "configs/trudi/candidate_a_ant_flat_zero_kd.yaml")
        config["algorithm_profile"] = GAUSSIAN_PROFILE
        config["training"].update(rollout_steps=4, epochs=2, minibatches=2)
        config["network"].update(
            actor_width=32, critic_width=32, auxiliary_feature_dim=16
        )
        config["guided_distillation"]["evaluation"]["teacher_action_distance"] = False
        config["diffusion"].pop("eta_max_fraction", None)
        config["diffusion"].pop("eta_min", None)
        trainer = create_base_trainer(config, 6, "cpu")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model_144179200.pt"
            torch.save(trainer.checkpoint_payload(), path)
            loaded, payload = load_ctrudi_checkpoint(path, "cpu")
        self.assertEqual(type(loaded).__name__, "GaussianReverseTrainer")
        self.assertEqual(payload["profile"], GAUSSIAN_PROFILE)
        self.assertEqual(payload["format_version"], 5)
        obs = torch.randn(4, 48)
        normalized = loaded.actor_normalizer(obs)
        a1 = loaded.actor.sample(normalized, sampler="ode")
        a2 = loaded.actor.sample(normalized, sampler="ode")
        self.assertTrue(torch.equal(a1, a2))
        self.assertTrue(bool(torch.isfinite(a1).all()))
        box_ok = (
            (a1 - loaded.actor.action_b).abs() <= loaded.actor.action_c + 1e-6
        ).all()
        self.assertTrue(bool(box_ok))


class ManifestTests(unittest.TestCase):
    CONTEXT = dict(
        families=FAMILIES,
        valid_families=FAMILIES,
        active_families=FAMILIES,
        visited_families=FAMILIES,
        joints=JOINTS,
        allow_empty=(
            "actor_parameter",
            "valid_family",
            "active_family",
            "visited_family",
            "env_key",
        ),
    )

    def test_gaussian_manifest_expands(self) -> None:
        ctx = Context(actor_has_eta=False, actor_has_sigma=True, **self.CONTEXT)
        required, optional = contract_keys(
            "l2-candidate-a-gaussian",
            context=ctx,
            diagnostics=("routed", "guided", "eta_bound"),
        )
        self.assertIn("trudi/teacher/guided_kd/kl_active_mean", required)
        self.assertIn("trudi/teacher/guided_kd/kl_unmasked_mean", required)
        self.assertIn("trudi/teacher/family/stairs/guided_kd/kl_active_mean", required)
        self.assertIn("trudi/policy_sigma_min", required)
        self.assertIn("trudi/policy_sigma_max", required)
        self.assertNotIn("trudi/eta_min", required)
        self.assertNotIn("trudi/eta_min", optional)
        self.assertNotIn("trudi/teacher/guided_kd/ell_a_active_mean", required)

    def test_zero_kd_gaussian_falls_back_to_l1_with_sigma(self) -> None:
        ctx = Context(
            families=("flat",),
            joints=JOINTS,
            guided_kd_enabled=False,
            actor_has_eta=False,
            actor_has_sigma=True,
            allow_empty=("env_key",),
        )
        required, _ = contract_keys("l2-candidate-a-gaussian", context=ctx)
        self.assertIn("trudi/policy_sigma_min", required)
        self.assertNotIn("trudi/eta_min", required)
        self.assertNotIn("trudi/teacher/lambda_value", required)

    def test_diffusion_producer_contexts_are_unchanged(self) -> None:
        required, _ = contract_keys(
            "l1-trudi-base", context=Context(joints=JOINTS, allow_empty=("env_key",))
        )
        self.assertIn("trudi/eta_min", required)
        self.assertNotIn("trudi/policy_sigma_min", required)
        required_candidate, _ = contract_keys(
            "l2-candidate-a",
            context=Context(
                families=FAMILIES,
                valid_families=FAMILIES,
                active_families=FAMILIES,
                visited_families=FAMILIES,
                joints=JOINTS,
                timesteps=tuple(range(1, 9)),
                allow_empty=(
                    "actor_parameter",
                    "valid_family",
                    "active_family",
                    "visited_family",
                    "env_key",
                ),
            ),
            diagnostics=("routed",),
        )
        self.assertIn("trudi/eta_min", required_candidate)
        self.assertIn("trudi/teacher/guided_kd/ell_a_active_mean", required_candidate)
        self.assertNotIn("trudi/policy_sigma_min", required_candidate)


class RoutedSigmaTableTests(unittest.TestCase):
    """The routed KD sigma table: per-joint checkpoint law, mapped once (D1/D2).

    Expected values are the Candidate A rerun's own recorded per-family teacher
    stds and the Go2 union box half ranges
    (scaldp/logs/kit/2026-09-30-candidate-a-go2-mixed-rerun/
    go2.g1cmd.ablation-kd0p01...-0/resolved_config.yaml,
    `smoothing_std_source.per_family` and `diffusion.action_bounds.c`).
    """

    RERUN_TEACHER_STD = {
        "stairs": [
            0.48858290910720825,
            0.6203840374946594,
            0.5277553796768188,
            0.4828307628631592,
            0.6052231788635254,
            0.5099954605102539,
            0.4939673840999603,
            0.5853961110115051,
            0.5197919011116028,
            0.48976945877075195,
            0.5836437940597534,
            0.513547420501709,
        ],
        "slopes": [
            0.3535103499889374,
            0.43352505564689636,
            0.3691330850124359,
            0.33927401900291443,
            0.42332398891448975,
            0.358390748500824,
            0.3340129554271698,
            0.4166931211948395,
            0.36016204953193665,
            0.33280453085899353,
            0.41092708706855774,
            0.36944669485092163,
        ],
        "rough": [
            0.48688554763793945,
            0.607804536819458,
            0.51618891954422,
            0.49513980746269226,
            0.6392779350280762,
            0.523014485836029,
            0.49242135882377625,
            0.6177228093147278,
            0.5454050302505493,
            0.48735830187797546,
            0.5981988906860352,
            0.5279196500778198,
        ],
        "waves": [
            0.3906813859939575,
            0.49683070182800293,
            0.4124370515346527,
            0.38891011476516724,
            0.49930280447006226,
            0.4018261134624481,
            0.3819746971130371,
            0.4924575090408325,
            0.42232295870780945,
            0.376608282327652,
            0.4828394949436188,
            0.4143033027648926,
        ],
    }
    RERUN_C = [
        1.4509638667106628,
        2.5158792614936827,
        3.4400553703308105,
        1.5350011706352233,
        2.4756298422813416,
        3.332238233089447,
        1.497442650794983,
        2.6878166079521177,
        3.3684445858001713,
        1.524922502040863,
        2.5464049100875856,
        3.5939165353775024,
    ]

    def expected_table(self) -> dict[str, list[float]]:
        return {
            family: [std / c for std, c in zip(stds, self.RERUN_C, strict=True)]
            for family, stds in self.RERUN_TEACHER_STD.items()
        }

    def _gaussian_overlay(self, root: Path, manifest_name: str) -> dict:
        from scaldp.config import load_config

        config = load_config(
            ROOT / "configs/trudi/candidate_a_go2_mixed_gaussian_kd.yaml"
        )
        config["guided_distillation"]["teacher"]["manifest"] = manifest_name
        return config

    # The experts' real registered task ids: `student_family_records` keys each
    # record by the task's own terrain family, so rough must be
    # Unitree-Go2-RandomRough-G1Cmd (the mixed-grid id would key as "mixed").
    EXPERT_TASKS = {
        "stairs": "Unitree-Go2-Stairs-G1Cmd",
        "slopes": "Unitree-Go2-Slopes-G1Cmd",
        "rough": "Unitree-Go2-RandomRough-G1Cmd",
        "waves": "Unitree-Go2-Waves-G1Cmd",
    }

    def test_resolution_writes_the_checkpoint_table_for_all_four_experts(self) -> None:
        import json
        import tempfile

        from scaldp.supervision.guided_kd import resolve_guided_config
        from scaldp.supervision.manifests import sha256 as file_sha256

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = root / "artifacts/fake"
            specialists = {}
            for index, (family, stds) in enumerate(self.RERUN_TEACHER_STD.items()):
                folder = artifacts / family
                folder.mkdir(parents=True, exist_ok=True)
                generator = torch.Generator().manual_seed(20 + index)
                state = {
                    "mlp.0.weight": torch.randn(16, 234, generator=generator) * 0.2,
                    "mlp.0.bias": torch.zeros(16),
                    "mlp.2.weight": torch.randn(12, 16, generator=generator) * 0.2,
                    "mlp.2.bias": torch.zeros(12),
                    # The rerun's own recorded per-joint std for this expert.
                    "distribution.std_param": torch.tensor(stds),
                }
                path = folder / "model_9999.pt"
                torch.save({"actor_state_dict": state, "iter": 9999}, path)
                specialists[family] = {
                    "terrain_family": family,
                    "task_id_as_trained": self.EXPERT_TASKS[family],
                    "checkpoint": {
                        "path": f"{family}/model_9999.pt",
                        "sha256": file_sha256(path),
                    },
                }
            manifest = root / "configs/fake_manifest.json"
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text(
                json.dumps(
                    {"artifact_root": "artifacts/fake", "specialists": specialists}
                )
            )
            config = self._gaussian_overlay(root, "configs/fake_manifest.json")
            record = resolve_guided_config(config, None, root)
            expected = self.expected_table()
            written = config["guided_distillation"]["teacher"]["teacher_sigma_latent"]
            self.assertEqual(list(written), list(expected))
            for family in expected:
                torch.testing.assert_close(
                    torch.tensor(written[family]),
                    torch.tensor(expected[family]),
                    rtol=1e-6,
                    atol=0.0,
                )
            self.assertEqual(list(record["teacher_sigma_latent"]), list(expected))
            settings = parse_guided_settings(config)
            assert settings is not None and settings.routing is not None
            assert settings.routing.teacher_sigma_latent is not None
            rough_row = settings.routing.teacher_sigma_latent[FAMILIES.index("rough")]
            torch.testing.assert_close(
                torch.tensor(rough_row), torch.tensor(expected["rough"])
            )

    def test_kd_term_consumes_the_table_and_never_the_heuristic(self) -> None:
        from scaldp.supervision.config import ExpertSpec, RoutingSpec

        # The rerun table is 12-joint; this fixture is 8-joint, so truncate to
        # the fixture's joints. The point is the source of the values, not the
        # robot's joint count.
        expected = {
            family: row[:ACTION_DIM] for family, row in self.expected_table().items()
        }
        table = tuple(tuple(expected[family]) for family in FAMILIES)
        routing = RoutingSpec(
            manifest="configs/fake_manifest.json",
            families=FAMILIES,
            experts=tuple(
                ExpertSpec(family=f, path="unused", sha256="0" * 64, task_id="t")
                for f in FAMILIES
            ),
            # Poison: if the term ever reads smoothing_stds again, the loss
            # moves and this test fails.
            smoothing_stds=tuple(7.5 for _ in FAMILIES),
            teacher_sigma_latent=table,
        )
        settings = kd_settings(smoothing_std=9.25, routing=routing)
        loss_fn = GaussianKdLoss(
            settings,
            steps=8,
            action_dim=ACTION_DIM,
            initial_std=2.5,
            seed=5,
            device=torch.device("cpu"),
        )
        torch.testing.assert_close(
            loss_fn.sigma_table, torch.tensor(table), rtol=0.0, atol=0.0
        )
        actor = self._flat_actor_local(0.4)
        obs = torch.randn(4, OBS_DIM)
        labels = torch.tensor([0, 1, 2, 3])
        teacher = torch.full((4, ACTION_DIM), 0.1)
        loss, _ = loss_fn(
            actor,
            obs,
            teacher,
            torch.ones(4, dtype=torch.bool),
            torch.zeros(4, dtype=torch.bool),
            teacher_labels=labels,
        )
        mu = torch.zeros(4, ACTION_DIM)
        sigma = torch.full((), 0.4)
        x_e = torch.atanh(torch.full((4, ACTION_DIM), 0.1))
        sigma_e = torch.stack([torch.tensor(expected[f]) for f in FAMILIES])
        kl = (
            torch.log(sigma_e / sigma)
            + (sigma**2 + (mu - x_e) ** 2) / (2.0 * sigma_e**2)
            - 0.5
        ).sum(-1)
        torch.testing.assert_close(loss.detach(), (0.01 * kl).sum() / 4)

    def _flat_actor_local(self, sigma: float) -> GaussianActor:
        actor = make_actor(sigma=sigma, seed=9)
        with torch.no_grad():
            actor.mean_net[-1].weight.zero_()
            actor.mean_net[-1].bias.zero_()
            actor.raw_log_sigma.fill_(math.log(sigma))
        return actor

    def test_unresolved_gaussian_table_is_refused_at_the_trainer(self) -> None:
        """Config loading runs pre-resolution and must accept the overlay; the
        fail-closed point is the trainer's KD construction, like the diffusion
        arm's unresolved-rule refusal."""
        from scaldp.config import load_config

        config = load_config(
            ROOT / "configs/trudi/candidate_a_go2_mixed_gaussian_kd.yaml"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_fake_manifest(root)
            config["guided_distillation"]["teacher"]["manifest"] = (
                "configs/fake_manifest.json"
            )
            settings = parse_guided_settings(config)  # parse succeeds pre-resolution
            assert settings is not None and settings.routing is not None
            self.assertIsNone(settings.routing.teacher_sigma_latent)
            settings_for_trainer = parse_guided_settings(config)
            with self.assertRaisesRegex(ValueError, "teacher_sigma_latent"):
                GaussianKdLoss(
                    settings_for_trainer,
                    steps=8,
                    action_dim=ACTION_DIM,
                    initial_std=2.5,
                    seed=5,
                    device=torch.device("cpu"),
                )

    def _write_fake_manifest(self, root: Path) -> None:
        import json

        from scaldp.supervision.manifests import sha256 as file_sha256

        artifacts = root / "artifacts/fake"
        specialists = {}
        for family in FAMILIES:
            folder = artifacts / family
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "model_9999.pt"
            torch.save({"iter": 9999}, path)
            specialists[family] = {
                "terrain_family": family,
                "task_id_as_trained": f"Unitree-Go2-{family.capitalize()}-G1Cmd",
                "checkpoint": {
                    "path": f"{family}/model_9999.pt",
                    "sha256": file_sha256(path),
                },
            }
        manifest = root / "configs/fake_manifest.json"
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(
            json.dumps({"artifact_root": "artifacts/fake", "specialists": specialists})
        )


if __name__ == "__main__":
    unittest.main()
