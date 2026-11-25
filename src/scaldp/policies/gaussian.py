"""Scope: Tanh-Gaussian sampling and trajectory loss; composes policies.mlp,
actions.transforms and policies.distributions, with no actor superclass.
Non-goals: No trainer orchestration, environment identity or checkpoint schema decisions.
Shapes: Scan observation (B,O), action (B,A), scalar trajectory loss; no camera.
Dtype/device: Tensor operations retain input dtype/device; modules follow .to().
RNG: Constructors retain historical order; sampling uses supplied generator or global torch RNG.
Gradients: Sampling and objective retain gradients; reference and reported diagnostics detach.
State identity: No wrappers: parameter order, duals and forward_score/backward_score hierarchy unchanged.
Configuration: Existing sampler, schedule, bounds, score and dual options; Gaussian has no diffusion schedule.
"""

from __future__ import annotations

from scaldp.observations.depth_transport import CAMERA_SHAPE, PROPRIO_DIM
from scaldp.observations.depth_encoder_ids import ENCODER_PHP
from scaldp.policies.depth import DepthEncoder

import copy
import math
from typing import Mapping

import torch
from torch import nn
from scaldp.actions.transforms import affine_action, tanh_log_det
from scaldp.policies.distributions import diagonal_normal_kl
from scaldp.policies.mlp import _mlp
from scaldp.policies.interfaces import TrajectoryTerms

from scaldp.actions.bounds import (
    DEFAULT_ACTION_BOUNDS,
    ActionBounds,
    resolve_action_bounds,
)
from scaldp.policies.diffusion import (
    DIME_ENTROPY_START,
    DIME_ENTROPY_TARGET_MULT,
    DIME_KL_START,
)

from scaldp.policies.objective_diagnostics import (
    masked_term_grad_diagnostics,
    masked_term_metrics,
)
from scaldp.policies.trust_region import (
    clipped_objective,
)


class GaussianActor(nn.Module):
    """tanh-Gaussian policy with per-joint state-independent sigma (PPO-style)."""

    # The H-E47 eta bound has no Gaussian counterpart. The engine's
    # construction-time guard reads this and no-ops (engine.py:41-51).
    eta_bounds: tuple[float, float] | None = None

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        width: int = 512,
        layers: int = 2,
        # Accepted for DiffusionActor signature parity; both are inert here.
        steps: int = 8,
        initial_std: float = 2.5,
        entropy_start: float = DIME_ENTROPY_START,
        kl_start: float = DIME_KL_START,
        entropy_target_mult: float = DIME_ENTROPY_TARGET_MULT,
        # The mean MLP's activation. The score net's time embedding and output
        # clip have no Gaussian analogue and are not accepted.
        activation: type[nn.Module] = nn.GELU,
        action_bounds: float
        | Mapping[str, object]
        | ActionBounds = DEFAULT_ACTION_BOUNDS,
        initial_sigma: float = 1.0,
        # PF6b: the depth path. ``camera_shape`` makes ``observation`` the packed
        # 5093-d transport row (proprio 47 + image) and puts the shared encoder
        # in front of the mean MLP, exactly as the TruDi score consumes depth.
        camera_shape: tuple[int, int, int] | None = None,
        depth_encoder: str = ENCODER_PHP,
    ) -> None:
        super().__init__()
        if initial_sigma <= 0.0:
            raise ValueError("initial_sigma must be positive")
        self.depth_encoder: DepthEncoder | None = None
        mean_input_dim = observation_dim
        if camera_shape is not None:
            if tuple(camera_shape) != CAMERA_SHAPE or observation_dim != PROPRIO_DIM:
                raise ValueError(
                    f"depth Gaussian actor requires observation_dim=47 and camera_shape={CAMERA_SHAPE}"
                )
            if depth_encoder != ENCODER_PHP:
                # No pre-PF6 Gaussian depth checkpoint exists, so there is no legacy
                # encoder to keep: this arm reads depth through the shared encoder only.
                raise ValueError(
                    f"the Gaussian depth actor requires the shared encoder {ENCODER_PHP!r}, got {depth_encoder!r}"
                )
            self.depth_encoder = DepthEncoder(depth_encoder)
            mean_input_dim = self.depth_encoder.feature_dim
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.action_bounds = resolve_action_bounds(action_bounds, action_dim)
        # NON-PERSISTENT, exactly like DiffusionActor: they follow .to(device),
        # survive deepcopy, and stay out of state_dict so the v3-era payload
        # contract keeps loading strict=True.
        self.register_buffer(
            "action_b",
            torch.tensor(self.action_bounds.b, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "action_c",
            torch.tensor(self.action_bounds.c, dtype=torch.float32),
            persistent=False,
        )
        self.bounds_log_det = self.action_bounds.log_det
        self.mean_net = _mlp(
            mean_input_dim, action_dim, width, layers, activation=activation
        )
        # Log-parameterised per-joint sigma: exp() keeps it positive under the
        # actor optimizer and its gradient clipping, like the duals below.
        self.raw_log_sigma = nn.Parameter(
            torch.full((action_dim,), math.log(initial_sigma))
        )
        # Same duals, same init, same place the reference keeps them
        # (diffusion.py:324-335): the actor optimizer and its clipping cover
        # them without a second optimizer.
        self.entropy_target_mult = float(entropy_target_mult)
        self.log_temperature = nn.Parameter(torch.full((1,), math.log(entropy_start)))
        self.log_lagrangian = nn.Parameter(torch.full((1,), math.log(kl_start)))

    # ---- policy -----------------------------------------------------------------

    def sigma(self) -> torch.Tensor:
        return torch.exp(self.raw_log_sigma)

    def mean(self, observation: torch.Tensor) -> torch.Tensor:
        if self.depth_encoder is not None:
            observation = self.depth_encoder(observation)
        return self.mean_net(observation)

    def temperature(self) -> torch.Tensor:
        """Entropy temperature ``alpha`` (diffusion.py:329-331)."""
        return torch.exp(self.log_temperature)

    def lagrangian(self) -> torch.Tensor:
        """Trust-region multiplier ``beta`` (diffusion.py:333-335)."""
        return torch.exp(self.log_lagrangian)

    def eta_bound_metrics(self) -> dict[str, float]:
        """No eta, no bound: always empty (engine.py:628 passes it through)."""
        return {}

    def trajectory_terms(self, *args, **kwargs):
        if "extras" in kwargs:
            raise TypeError("trajectory_terms owns its structured terms")
        extras = {"want_terms": True}
        loss, metrics = gaussian_trajectory_loss(self, *args, extras=extras, **kwargs)
        return TrajectoryTerms(
            loss,
            tuple(extras["terms"].items()),
            tuple((k, v.detach()) for k, v in metrics.items()),
            extras["violated"],
        )

    def encoder_witness(self):
        if self.depth_encoder is None:
            return None
        from scaldp.policies.interfaces import EncoderWitness

        return EncoderWitness(
            tuple(
                (k, v.detach().cpu().clone())
                for k, v in self.depth_encoder.state_dict().items()
            )
        )

    def architecture_manifest(self):
        return {
            "kind": "gaussian",
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "denoising": False,
        }

    def schedule_snapshot(self):
        raise NotImplementedError("Gaussian actor has no diffusion schedule")

    def denoising_score(self, *args, **kwargs):
        raise NotImplementedError("Gaussian actor has no denoising score")

    def action_contract(self):
        """Immutable resolved bounds; no raw buffer mutation surface."""
        return self.action_bounds

    def prepare_condition(self, observation):
        """Identity for current observations; does not run or hoist the CNN."""
        return observation

    def begin_collection(self) -> None:
        """No cached condition exists in the legacy current-only path."""

    def end_update(self) -> None:
        """No cache invalidation needed in the legacy current-only path."""

    def reference_copy(self) -> "GaussianActor":
        reference = copy.deepcopy(self)
        reference.requires_grad_(False)
        reference.eval()
        return reference

    def _squash(self, x: torch.Tensor) -> torch.Tensor:
        return affine_action(torch.tanh(x), self.action_b, self.action_c)

    def squashed_log_prob(
        self, observation: torch.Tensor, x: torch.Tensor
    ) -> torch.Tensor:
        """Exact log-density of ``a = b + c * tanh(x)`` for the policy at ``observation``.

        ``log N(x; mu(s), sigma) - sum_j log(1 - tanh(x_j)^2) - sum_j log c_j``,
        the change-of-variables form safe_rl's StochasticActor uses
        (safe_rl/modules/actor.py:308-312). The constant ``-sum_j log c_j``
        puts the density in policy units, which is what makes the entropy dual
        in ``trajectory_gaussian_loss`` bounds-invariant the same W-0f way.
        """
        mu = self.mean(observation)
        sigma = self.sigma().to(dtype=x.dtype)
        return (
            torch.distributions.Normal(mu, sigma).log_prob(x).sum(dim=-1)
            - _softplus_correction(x)
            - self.bounds_log_det
        )

    def sample(
        self,
        observation: torch.Tensor,
        sampler: str = "sde",
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if sampler not in {"sde", "ode"}:
            raise ValueError("sampler must be 'sde' or 'ode'")
        mu = self.mean(observation)
        if sampler == "ode":
            # Deterministic path: the Gaussian analogue of the ODE sampler's
            # mean-action rollout for evaluation and deployment.
            action = self._squash(mu)
        else:
            sigma = self.sigma().to(dtype=mu.dtype)
            eps = torch.randn(
                mu.shape, device=mu.device, dtype=mu.dtype, generator=generator
            )
            action = self._squash(mu + sigma * eps)
        if not torch.isfinite(action).all():
            raise FloatingPointError("non-finite Gaussian action")
        return action

    def sample_with_log_prob(
        self,
        observation: torch.Tensor,
        sampler: str = "sde",
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if sampler != "sde":
            raise ValueError("sample_with_log_prob draws from the stochastic path only")
        mu = self.mean(observation)
        sigma = self.sigma().to(dtype=mu.dtype)
        eps = torch.randn(
            mu.shape, device=mu.device, dtype=mu.dtype, generator=generator
        )
        x = mu + sigma * eps
        action = self._squash(x)
        log_prob = self.squashed_log_prob(observation, x)
        if not torch.isfinite(action).all() or not torch.isfinite(log_prob).all():
            raise FloatingPointError("non-finite Gaussian action or log-probability")
        return action, log_prob


def _softplus_correction(x: torch.Tensor) -> torch.Tensor:
    """``sum_j log(1 - tanh(x_j)^2)`` in the numerically stable TanhTransform form.

    ``2 * (log 2 - x - softplus(-2x))``, exactly what
    ``TanhTransform.log_abs_det_jacobian`` computes (diffusion.py:477-479).
    """
    return tanh_log_det(x)


def gaussian_trajectory_loss(
    actor: GaussianActor,
    observation: torch.Tensor,
    critic_observation: torch.Tensor,
    critic: nn.Module,
    reference: GaussianActor,
    kl_bound: float,
    generator: torch.Generator | None = None,
    term_grad_params: list[nn.Parameter] | tuple[nn.Parameter, ...] | None = None,
    extras: dict[str, object] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The Eq. 19 structure on one Gaussian: one sample, one Q, one-step KL.

    Mirrors ``DiffusionActor.trajectory_dime_loss`` (diffusion.py:546-770)
    term for term with the chain collapsed to a single reparameterized draw:

    - ``log_probs``: the exact squashed log-density (no ELBO estimate);
    - ``trajectory_kl``: the one-step reverse KL to the reference;
    - the clipped branch, the duals, the entropy target, the term split and
      every metric name the engine and the L1 manifest expect.

    ``reference_observation`` has no Gaussian analogue (the trust region sees
    the same observation both sides) and is not accepted.
    """
    batch = observation.shape[0]
    device, dtype = observation.device, observation.dtype
    mu = actor.mean(observation)
    sigma = actor.sigma().to(dtype=mu.dtype)
    eps = torch.randn(mu.shape, device=device, dtype=dtype, generator=generator)
    x = mu + sigma * eps
    action = actor._squash(x)
    if not torch.isfinite(action).all():
        raise FloatingPointError("non-finite Gaussian action in the objective")
    log_probs = (
        torch.distributions.Normal(mu, sigma).log_prob(x).sum(dim=-1)
        - _softplus_correction(x)
        - actor.bounds_log_det
    )
    entropy = -log_probs.mean()

    with torch.no_grad():
        reference_mu = reference.mean(observation)
        reference_sigma = reference.sigma().to(dtype=reference_mu.dtype)
    # The trust region's own per-step term (diffusion.py:622-627), once.
    trajectory_kl = diagonal_normal_kl(mu, sigma, reference_mu, reference_sigma).sum(
        dim=-1
    )

    q_value = critic(critic_observation, action)
    alpha = actor.temperature()
    beta = actor.lagrangian()
    objective = clipped_objective(
        q_value,
        log_probs,
        trajectory_kl,
        entropy,
        alpha,
        beta,
        kl_bound,
        actor.action_dim,
        actor.entropy_target_mult,
        actor.bounds_log_det,
    )
    loss, actor_loss = objective.loss, objective.actor_loss
    entropy_loss, lagrangian_loss = objective.entropy_loss, objective.lagrangian_loss
    violated, target_entropy = objective.violated, objective.target_entropy
    if extras is not None:
        extras["violated"] = violated.detach()
        if extras.get("want_terms"):
            v_attached = violated.to(dtype)
            extras["terms"] = {
                "q": ((1.0 - v_attached) * -q_value).mean(),
                "entropy": ((1.0 - v_attached) * alpha.detach() * log_probs).mean(),
                "kl": (v_attached * beta.detach() * trajectory_kl).mean(),
                "duals": entropy_loss + lagrangian_loss,
            }

    with torch.no_grad():
        metrics_term = masked_term_metrics(
            q_value=q_value,
            log_probs=log_probs,
            trajectory_kl=trajectory_kl,
            violated=violated,
            alpha=alpha.detach(),
            beta=beta.detach(),
        )
    metrics = {
        "actor_reward": q_value.mean().detach(),
        "entropy": entropy.detach(),
        "kl_violation_fraction": violated.to(dtype).mean().detach(),
        "alpha": alpha.detach().reshape(()),
        "beta": beta.detach().reshape(()),
        "entropy_target": torch.as_tensor(target_entropy, device=device, dtype=dtype),
        "action_bounds_log_det": torch.as_tensor(
            actor.bounds_log_det, device=device, dtype=dtype
        ),
        "policy_sigma_min": sigma.min().detach().reshape(()),
        "policy_sigma_max": sigma.max().detach().reshape(()),
    }
    metrics.update(metrics_term)
    if term_grad_params is not None:
        v_attached = violated.to(dtype)
        grad_metrics = masked_term_grad_diagnostics(
            terms={
                "actor_term_reward": ((1.0 - v_attached) * -q_value).mean(),
                "actor_term_alpha_logp": (
                    (1.0 - v_attached) * alpha.detach() * log_probs
                ).mean(),
                "actor_term_beta_kl": (
                    v_attached * beta.detach() * trajectory_kl
                ).mean(),
            },
            cosine_pair=(
                (-q_value).mean(),
                (beta.detach() * trajectory_kl).mean(),
            ),
            params=term_grad_params,
        )
        metrics.update(grad_metrics)
    if actor.action_bounds.is_uniform:
        metrics["action_bounds"] = torch.as_tensor(
            actor.action_bounds.scalar, device=device, dtype=dtype
        )
    metrics.update(
        reverse_kl=trajectory_kl.mean().detach(),
        reverse_kl_max=trajectory_kl.max().detach(),
    )
    return loss, metrics


__all__ = ["GaussianActor", "_softplus_correction", "gaussian_trajectory_loss"]
