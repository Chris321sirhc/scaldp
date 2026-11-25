"""Scope: Diffusion chain and trajectory estimators; composes score.py, actions.transforms
and distributions.py. Inherits torch.nn.Module registration, not trainer behavior.
Non-goals: No trainer orchestration, environment identity or checkpoint schema decisions.
Shapes: Observation (B,O) or packed depth; action/score (B,A); trajectory loss scalar.
Dtype/device: Tensor operations retain input dtype/device; modules follow .to().
RNG: Constructors retain historical order; sampling uses supplied generator or global torch RNG.
Gradients: Sampling and objective retain gradients; reference and reported diagnostics detach.
State identity: No wrappers: parameter order, duals and forward_score/backward_score hierarchy unchanged.
Configuration: Existing sampler, schedule, bounds, score and dual options; Gaussian has no diffusion schedule.
"""

from __future__ import annotations

from scaldp.observations.temporal import WindowLayout

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import nn
from scaldp.actions.transforms import affine_action, tanh_log_det
from scaldp.policies.distributions import diagonal_normal_kl
from scaldp.policies.interfaces import EncoderWitness, ScheduleSnapshot, TrajectoryTerms
from torch.nn import functional as F

from scaldp.actions.bounds import (
    DEFAULT_ACTION_BOUNDS,
    ActionBounds,
    resolve_action_bounds,
)
from scaldp.checkpoints.contracts import resolve_eta_bounds
from scaldp.policies.score import TimeConditionedScore


# Dual-variable initialisation and the entropy target, transcribed from the reference's
# own IsaacLab configuration (`artifacts/trudi/trudi.zip :
# config/reppo_dime_rev_kl_isaaclab.yaml:59,67,68`), the locomotion config closest to
# ours. Literals, not re-derivations; see
# `docs/reports/2026-08-23-trust-region-fidelity/README.md` sections 2.4-2.5.
#
# SIGN (W-0f repair, 2026-08-26): mult * action_dim = +116 is NOT the regulated
# entropy. Our `entropy_loss` is written with the opposite sign to safe_rl's reppo
# (`alpha_temp * (entropy - target_entropy)` there; `(target_entropy + entropy)` here),
# so it regulates entropy -> -target_entropy: the regulated target is -116 nats and the
# local `target_entropy` in `trajectory_dime_loss` is its NEGATION. The old comment here
# and at configs/trudi/shared.yaml:72 read "target entropy = +mult * action_dim =
# +116", which hands the next editor a sign inversion.
DIME_ENTROPY_START = 0.01  # launched archive ent_start
DIME_KL_START = 0.01  # kl_start
DIME_ENTROPY_TARGET_MULT = (
    4.0  # ent_target_mult; regulated entropy target is -mult*action_dim = -116
)
# The squashing map is a = b + c*tanh(x) (W-0g), generalising W-0f's single scalar
# s to a per-joint pair. DEFAULT_ACTION_BOUNDS = 1.0 is re-exported from
# `trudi.actions.bounds`, which owns the resolution and the G1 derivation; it is
# upstream's IsaacLab default (`artifacts/trudi/trudi.zip :
# src/torchrl/hyperparams.py:119-120,456`). Upstream applies the bound env-side and
# ships 3.0 on its two Franka tasks; ours lives inside the actor so the bound travels
# with the checkpoint.

# The two parameters the 2026-08-23 fidelity repair added to `DiffusionActor`. A
# checkpoint written before the repair has neither.
DUAL_PARAMETER_KEYS = ("log_temperature", "log_lagrangian")
CANONICAL_DT_SCHEDULE = (
    0.12498059,
    0.11971226,
    0.10587921,
    0.08555451,
    0.06178413,
    0.03813040,
    0.01813818,
    0.00480358,
)
CANONICAL_DT_FACTORS = (
    0.99984472,
    0.95769808,
    0.84703368,
    0.68443608,
    0.49427304,
    0.30504320,
    0.14510544,
    0.03842864,
)


def is_pre_repair_actor_state(state: Mapping[str, object]) -> bool:
    """True for a `DiffusionActor` state dict written before the fidelity repair."""
    return any(key not in state for key in DUAL_PARAMETER_KEYS)


def merge_pre_repair_actor_state(
    actor: "DiffusionActor", state: Mapping[str, object]
) -> dict[str, object]:
    """Adapt a pre-repair actor state dict for loading into a repaired actor.

    The dual variables keep their freshly constructed values: they are the state of a
    constraint the old run never enforced, so there is nothing to inherit. Every tensor
    that participates in ``sample()`` is loaded unchanged, which is why *evaluating* a
    pre-repair checkpoint is bit-identical to before. Resuming *training* from one is a
    different question and is refused -- see ``CTrudiTrainer.load_checkpoint_payload``.
    """
    merged = dict(actor.state_dict())
    merged.update(state)
    return merged


@dataclass
class DiffusionTrace:
    latents: list[torch.Tensor]
    noises: list[torch.Tensor]
    log_prob_steps: torch.Tensor


from scaldp.policies.objective_diagnostics import (
    TERM_VALUE_METRICS,
    TERM_GRAD_METRICS,
    masked_term_metrics,
    masked_term_grad_diagnostics,
)
from scaldp.policies.trust_region import (
    clipped_objective,
)


from scaldp.observations.observers import Observers


class DiffusionActor(nn.Module):
    """Eight-step C-TruDi actor with stochastic SDE and deterministic ODE samplers."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        steps: int = 8,
        initial_std: float = 2.5,
        width: int = 512,
        layers: int = 3,
        entropy_start: float = DIME_ENTROPY_START,
        kl_start: float = DIME_KL_START,
        entropy_target_mult: float = DIME_ENTROPY_TARGET_MULT,
        dt_base: float = 0.125,
        dt_factors: tuple[float, ...] = CANONICAL_DT_FACTORS,
        friction_init: float = 1.0,
        legacy: bool = False,
        legacy_duals: bool = True,
        # Appended at the VERY END (W-0f): engine.py, student.py and dppo.py construct
        # positionally through `legacy_duals`, so a mid-signature insert breaks them.
        # W-0g widened the type in place: a float still means b=0, c=s*1.
        action_bounds: float
        | Mapping[str, object]
        | ActionBounds = DEFAULT_ACTION_BOUNDS,
        score_activation: str = "silu",
        time_embedding: str = "sinusoidal",
        score_output_clip: float | None = None,
        # H-E47 (hub ADR 2026-09-30): an opt-in bound on the per-step noise variance,
        # eta_min <= eta <= eta_max_fraction * initial_std**2. None/None is off, and off
        # is the pre-bound code path exactly: `_coefficients` never calls clamp.
        eta_max_fraction: float | None = None,
        eta_min: float | None = None,
        camera_shape: tuple[int, int, int] | None = None,
        # privfb PF3: the compiled window layout, or None for today's path.
        # Appended last for the same reason as camera_shape above.
        window: "WindowLayout | None" = None,
        # PF6: the depth encoder schema id (trudi.depth.ENCODER_*); the default is
        # the original encoder, so every existing caller and checkpoint is unchanged.
        depth_encoder: str = "conv_elu_gap_v1",
    ) -> None:
        super().__init__()
        self.sample_observers = Observers()
        if camera_shape is not None and legacy:
            raise ValueError("depth observations require the canonical score path")
        if window is not None and legacy:
            raise ValueError("window observations require the canonical score path")
        if window is not None and camera_shape is None:
            raise ValueError("a window actor requires the camera path")
        self.window = window
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.action_bounds = resolve_action_bounds(action_bounds, action_dim)
        # NON-PERSISTENT buffers: they follow .to(device) and survive deepcopy, and
        # `persistent=False` keeps them out of state_dict, so every pre-existing v3
        # checkpoint still loads with strict=True. The coefficients round-trip through
        # resolved_config instead, exactly as the W-0f scalar did.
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
        # Exactly 0.0 at c=1, which is what makes the identity path bit-identical
        # rather than merely close: log(1.0) == 0.0 exactly, and so does their sum.
        self.bounds_log_det = self.action_bounds.log_det
        self.steps = steps
        self.initial_std = float(initial_std)
        self.eta_bounds = resolve_eta_bounds(
            eta_max_fraction, eta_min, self.initial_std
        )
        self.legacy = legacy
        if score_activation not in {"silu", "gelu"}:
            raise ValueError(f"unknown score_activation {score_activation!r}")
        activation = {"silu": nn.SiLU, "gelu": nn.GELU}[score_activation]
        self.forward_score = TimeConditionedScore(
            observation_dim,
            action_dim,
            width,
            layers,
            source_aligned=not legacy,
            activation=activation,
            time_embedding=time_embedding,
            output_clip=score_output_clip,
            camera_shape=camera_shape,
            window=window,
            encoder_kind=depth_encoder,
        )
        if legacy:
            self.backward_score = TimeConditionedScore(
                observation_dim,
                action_dim,
                width,
                layers,
                source_aligned=False,
                activation=activation,
                time_embedding=time_embedding,
                output_clip=score_output_clip,
            )
            self.raw_dt = nn.Parameter(torch.full((steps,), -2.0))
        else:
            self.register_buffer("base_dt", torch.tensor(float(dt_base)))
            self.register_buffer(
                "dt_factors", torch.tensor(tuple(dt_factors), dtype=torch.float32)
            )
        friction_raw = math.log(math.expm1(float(friction_init)))
        self.raw_friction = nn.Parameter(torch.full((action_dim,), friction_raw))
        # Entropy temperature and trust-region multiplier, log-parameterised, both
        # parameters of the actor -- exactly where the reference puts them
        # (`src/networks/reppo_dime/torch_dime_models.py:164-168`), so the actor
        # optimiser and its gradient clipping cover them without a second optimiser.
        self.entropy_target_mult = float(entropy_target_mult)
        if not legacy or legacy_duals:
            self.log_temperature = nn.Parameter(
                torch.full((1,), math.log(entropy_start))
            )
            self.log_lagrangian = nn.Parameter(torch.full((1,), math.log(kl_start)))

    def temperature(self) -> torch.Tensor:
        """Entropy temperature ``alpha`` (`torch_dime_models.py:351-353`)."""
        return torch.exp(self.log_temperature)

    def lagrangian(self) -> torch.Tensor:
        """Trust-region multiplier ``beta`` (`torch_dime_models.py:355-357`)."""
        return torch.exp(self.log_lagrangian)

    def _scale_to_action(self, squashed: torch.Tensor) -> torch.Tensor:
        """Apply ``a = b + c * tanh(x)`` to an already-squashed latent.

        No identity branch. Multiplying a finite float by 1.0 and adding 0.0 changes no
        bit, so the default b=0/c=1 path is exactly the pre-bounds code. The `.to` calls
        are no-ops at matching dtype and keep a lower-precision caller's dtype rather
        than silently promoting the action the critic sees.
        """
        return affine_action(squashed, self.action_b, self.action_c)

    def transition_coefficients(self, step: int):
        """Live attached coefficient pair; no schedule mutation or RNG draw."""
        return self._coefficients(step)

    def schedule_snapshot(self) -> ScheduleSnapshot:
        """Detached clones in sampler order; KD owns its own admissibility guard."""
        with torch.no_grad():
            rows = [self._coefficients(step) for step in range(self.steps)]
            eta = torch.stack(
                [e.reshape(-1).expand(self.action_dim).clone() for e, _ in rows]
            )
            std = torch.stack(
                [v.reshape(-1).expand(self.action_dim).clone() for _, v in rows]
            )
        return ScheduleSnapshot(eta, std, float(self.initial_std) ** 2)

    def denoising_score(self, latent, observation, step):
        """Differentiable forward score; keep current-frame encoding inline."""
        return self.forward_score(latent, observation, step)

    def trajectory_terms(self, *args, profile="reverse", **kwargs):
        """Structured public objective; legacy extras stay inside this adapter."""
        if "extras" in kwargs:
            raise TypeError("trajectory_terms owns its structured terms")
        if profile == "reverse":
            extras = {"want_terms": True}
            loss, metrics = self.trajectory_dime_loss(*args, extras=extras, **kwargs)
            terms = tuple(extras["terms"].items())
            violated = extras["violated"]
        elif profile == "forward":
            extras = {"want_terms": True}
            loss, metrics = self.trajectory_dime_loss(
                *args, kl_mode="forward", extras=extras, **kwargs
            )
            terms, violated = tuple(extras["terms"].items()), extras["violated"]
        else:
            raise ValueError(f"unknown trajectory profile {profile!r}")
        return TrajectoryTerms(
            loss, terms, tuple((k, v.detach()) for k, v in metrics.items()), violated
        )

    def encoder_witness(self) -> EncoderWitness | None:
        encoder = self.forward_score.depth_encoder
        if encoder is None:
            return None
        return EncoderWitness(
            tuple(
                (k, v.detach().cpu().clone()) for k, v in encoder.state_dict().items()
            )
        )

    def architecture_manifest(self):
        return {
            "kind": "diffusion",
            "legacy": self.legacy,
            "steps": self.steps,
            "observation_dim": self.observation_dim,
            "action_dim": self.action_dim,
            "depth": self.forward_score.depth_encoder is not None,
        }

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

    def reference_copy(self) -> "DiffusionActor":
        reference = copy.deepcopy(self)
        reference.requires_grad_(False)
        reference.eval()
        return reference

    def _coefficients(self, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.legacy:
            dt = F.softplus(self.raw_dt[step]).clamp(1e-4, 0.5)
        else:
            # The archive stores one scalar dt and fixed cosine factors. Keep the
            # scalar as a buffer (not an optimizer parameter) and derive every
            # effective coefficient from it so changing base_dt is meaningful.
            dt = self.base_dt * self.dt_factors[step]
        friction = F.softplus(self.raw_friction)
        eta = dt / friction
        if self.eta_bounds is not None:
            # A hard clamp: clamped entries pass no gradient to their friction. Accepted
            # for H-E47; a smooth bound is the parked H-E52. The sampler, the log-prob
            # and the KD snapshot (`GuidedKdLoss.live_eta`) all read eta from here, so
            # they see the same bounded value.
            eta = eta.clamp(min=self.eta_bounds[0], max=self.eta_bounds[1])
        return eta, torch.sqrt(2.0 * eta)

    def unclamped_eta(self) -> torch.Tensor:
        """Every step's eta before the H-E47 bound, shape ``(steps, action_dim)``, detached."""
        with torch.no_grad():
            friction = F.softplus(self.raw_friction)
            rows = []
            for step in range(self.steps):
                dt = (
                    F.softplus(self.raw_dt[step]).clamp(1e-4, 0.5)
                    if self.legacy
                    else self.base_dt * self.dt_factors[step]
                )
                rows.append((dt / friction).expand(self.action_dim))
            return torch.stack(rows, dim=0)

    def eta_bound_metrics(self) -> dict[str, float]:
        """Per-update telemetry of the H-E47 bound; empty when the bound is off.

        Fractions count (step, joint) entries whose unclamped eta sits at or beyond a
        bound, so they read how often the clamp fires. ``eta_min``/``eta_max`` are the
        bounded values the sampler uses; ``eta_raw_max`` shows how far the friction has
        pushed past the upper bound, which the clamp itself hides.
        """
        if self.eta_bounds is None:
            return {}
        lower, upper = self.eta_bounds
        raw = self.unclamped_eta()
        bounded = raw.clamp(min=lower, max=upper)
        return {
            "eta_bound/at_max_fraction": float((raw >= upper).float().mean()),
            "eta_bound/at_min_fraction": float((raw <= lower).float().mean()),
            "eta_bound/eta_min": float(bounded.min()),
            "eta_bound/eta_max": float(bounded.max()),
            "eta_bound/eta_raw_max": float(raw.max()),
        }

    def _backward_residual(
        self, latent: torch.Tensor, observation: torch.Tensor, step: int
    ) -> torch.Tensor:
        if self.legacy:
            return self.backward_score(latent, observation, step + 1)
        return torch.zeros_like(latent)

    def transition_mean(
        self,
        latent: torch.Tensor,
        observation: torch.Tensor,
        step: int,
        features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        eta, _ = self._coefficients(step)
        prior_score = -latent / (self.initial_std**2)
        score = self.forward_score(latent, observation, step, depth_features=features)
        return latent + eta * (prior_score + score)

    def transition_log_prob(
        self,
        next_latent: torch.Tensor,
        latent: torch.Tensor,
        observation: torch.Tensor,
        step: int,
    ) -> torch.Tensor:
        mean = self.transition_mean(latent, observation, step)
        _, std = self._coefficients(step)
        distribution = torch.distributions.Normal(mean, std)
        return distribution.log_prob(next_latent).sum(dim=-1)

    def log_prob_from_trace(
        self,
        observation: torch.Tensor,
        trace: DiffusionTrace,
        features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the archive reverse-DIME log probability for a sampled trace.

        With ``learn_backward: false`` the reverse kernel is still present: its
        residual score is analytically zero, and its Gaussian log probability is
        retained in the ELBO. This helper is also used for the detached soft
        rollout target, so the action used for ``log_pi_hat`` is exactly the one
        passed to the next-state critic.
        """
        return self.trace_log_prob_components(observation, trace, features=features)[-1]

    def trace_log_prob_components(
        self,
        observation: torch.Tensor,
        trace: DiffusionTrace,
        features: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Expose the local DIME ELBO terms for parity diagnostics.

        The returned tuple is ``(terminal, forward_steps, backward_steps,
        squash_log_det, log_probability)``. ``squash_log_det`` is the FULL
        ``log|det da/dx|`` of the squashing map ``a = b + c * tanh(x)``: the tanh
        Jacobian plus the constant ``sum_j log c_j``, which ``b`` does not enter --
        a translation has unit Jacobian. The backward entries are retained even when
        their residual score is analytically zero.
        """
        initial = trace.latents[0]
        prior = torch.distributions.Normal(
            torch.zeros((), device=initial.device, dtype=initial.dtype),
            torch.full(
                (), self.initial_std, device=initial.device, dtype=initial.dtype
            ),
        )
        forward_terms: list[torch.Tensor] = []
        backward_terms: list[torch.Tensor] = []
        for step in range(self.steps):
            latent = trace.latents[step]
            next_latent = trace.latents[step + 1]
            eta, std = self._coefficients(step)
            backward_mean = next_latent + eta * (
                -next_latent / (self.initial_std**2)
                + self._backward_residual(next_latent, observation, step)
            )
            forward_mean = self.transition_mean(
                latent, observation, step, features=features
            )
            forward_log_prob = (
                torch.distributions.Normal(forward_mean, std)
                .log_prob(next_latent)
                .sum(-1)
            )
            backward_log_prob = (
                torch.distributions.Normal(backward_mean, std).log_prob(latent).sum(-1)
            )
            forward_terms.append(forward_log_prob)
            backward_terms.append(backward_log_prob)
        final_latent = trace.latents[-1]
        # TanhTransform.log_abs_det_jacobian(x, y) ignores y (it is 2*(log2 - x -
        # softplus(-2x))), so the second argument is the UNSCALED tanh and the bound
        # enters only as the additive constant.
        squashed = torch.tanh(final_latent)
        squash_log_det = (
            torch.distributions.TanhTransform()
            .log_abs_det_jacobian(final_latent, squashed)
            .sum(dim=-1)
            + self.bounds_log_det
        )
        terminal = prior.log_prob(initial).sum(dim=-1)
        forward = torch.stack(forward_terms, dim=1)
        backward = torch.stack(backward_terms, dim=1)
        log_probability = (
            terminal + forward.sum(dim=1) - backward.sum(dim=1) - squash_log_det
        )
        return terminal, forward, backward, squash_log_det, log_probability

    def sample_with_log_prob(
        self,
        observation: torch.Tensor,
        sampler: str = "sde",
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self._encode_observation(observation)
        action, trace = self.sample(
            observation,
            sampler=sampler,
            generator=generator,
            return_trace=True,
            features=features,
        )
        return action, self.log_prob_from_trace(observation, trace, features=features)

    def sample(
        self,
        observation: torch.Tensor,
        sampler: str = "sde",
        generator: torch.Generator | None = None,
        return_trace: bool = False,
        features: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, DiffusionTrace]:
        if sampler not in {"sde", "ode"}:
            raise ValueError("sampler must be 'sde' or 'ode'")
        if features is None:
            features = self._encode_observation(observation)
        latent = (
            torch.randn(
                observation.shape[0],
                self.action_dim,
                device=observation.device,
                dtype=observation.dtype,
                generator=generator,
            )
            * self.initial_std
        )
        latents = [latent]
        noises: list[torch.Tensor] = []
        log_probs: list[torch.Tensor] = []
        for step in range(self.steps):
            mean = self.transition_mean(latent, observation, step, features=features)
            _, std = self._coefficients(step)
            if sampler == "sde":
                noise = torch.randn(
                    latent.shape,
                    device=latent.device,
                    dtype=latent.dtype,
                    generator=generator,
                )
                next_latent = mean + std * noise
                log_probs.append(
                    torch.distributions.Normal(mean, std).log_prob(next_latent).sum(-1)
                )
            else:
                noise = torch.zeros_like(latent)
                next_latent = mean
                log_probs.append(torch.zeros(latent.shape[0], device=latent.device))
            noises.append(noise)
            latent = next_latent
            latents.append(latent)
        action = self._scale_to_action(torch.tanh(latent))
        if not torch.isfinite(action).all():
            raise FloatingPointError("non-finite diffusion action")
        self.sample_observers.emit(action, sampler)
        if not return_trace:
            return action
        return action, DiffusionTrace(latents, noises, torch.stack(log_probs, dim=1))

    def trajectory_dime_loss(
        self,
        observation: torch.Tensor,
        critic_observation: torch.Tensor,
        critic: nn.Module,
        reference: "DiffusionActor",
        kl_bound: float,
        generator: torch.Generator | None = None,
        reference_observation: torch.Tensor | None = None,
        kl_mode: str = "reverse",
        term_grad_params: Sequence[torch.nn.Parameter] | None = None,
        extras: dict[str, object] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Trajectory-level TruDi objective: one differentiable chain, one Q, one KL.

        Replaces the step-local ``per_step_dime_loss`` (fidelity repair, 2026-08-23).
        Structure transcribed from the reference implementation --
        ``src/networks/reppo_dime/torch_dime_models.py:258-291`` (``sde_sample_and_kl``),
        ``src/networks/reppo_dime/torch_dime_integrators.py:62-149``
        (``sde_integrator_with_kl``) and ``src/torchrl/reppo_dime_rev_kl.py:307-352``
        (the actor update) -- and to the paper's Eq. 17-22. The five divergences it
        closes are enumerated in `docs/reports/2026-08-23-trust-region-fidelity/README.md`.

        ``reference_observation`` is the conditioning input the REFERENCE policy sees, and
        defaults to ``observation`` -- which is the whole story for a C-TruDi specialist,
        whose actor is the policy. The unified student's policy is ``encoder o head``, so
        its trust region has to compare ``reference_encoder o reference_head`` against
        ``encoder o head``; passing the reference encoding here is what makes the KL see
        encoder drift instead of silently ignoring it. Note that both policies are now
        evaluated at the SAME latent, drawn from the current chain, which is what reverse
        KL requires and what the reference does (`torch_dime_integrators.py:105-111`).
        """
        if kl_mode not in {"reverse", "forward"}:
            raise ValueError("kl_mode must be 'reverse' or 'forward'")
        if reference_observation is None:
            reference_observation = observation
        batch = observation.shape[0]
        device, dtype = observation.device, observation.dtype

        # The prior is sampled ONCE and the chain runs ONCE, differentiably: the latent
        # entering step n carries gradient from steps 0..n-1. The pre-repair code drew
        # the chain from the frozen reference and detached every latent, which severed
        # exactly this coupling.
        # PF3 hoist: one encode per observation, reused by every denoise step.
        features = self._encode_observation(observation)
        with torch.no_grad():
            reference_features = reference._encode_observation(reference_observation)
        latent = (
            torch.randn(
                batch, self.action_dim, device=device, dtype=dtype, generator=generator
            )
            * self.initial_std
        )
        prior = torch.distributions.Normal(
            torch.zeros((), device=device, dtype=dtype),
            torch.full((), self.initial_std, device=device, dtype=dtype),
        )
        terminal_cost = prior.log_prob(latent).sum(dim=-1)
        log_weight = torch.zeros(batch, device=device, dtype=dtype)
        trajectory_kl = torch.zeros(batch, device=device, dtype=dtype)

        for step in range(self.steps):
            eta, std = self._coefficients(step)
            mean = self.transition_mean(latent, observation, step, features=features)
            with torch.no_grad():
                _, old_std = reference._coefficients(step)
                old_mean = reference.transition_mean(
                    latent, reference_observation, step, features=reference_features
                )
            noise = torch.randn(
                latent.shape, device=device, dtype=dtype, generator=generator
            )
            next_latent = mean + std * noise

            # DIME entropy bound: the backward kernel is what makes `log_weight` an
            # ELBO rather than a bare forward log-probability. This is the term whose
            # absence left `self.backward_score` allocated but never trained.
            backward_mean = next_latent + eta * (
                -next_latent / (self.initial_std**2)
                + self._backward_residual(next_latent, observation, step)
            )
            forward_log_prob = (
                torch.distributions.Normal(mean, std).log_prob(next_latent).sum(dim=-1)
            )
            backward_log_prob = (
                torch.distributions.Normal(backward_mean, std)
                .log_prob(latent)
                .sum(dim=-1)
            )
            log_weight = log_weight + (backward_log_prob - forward_log_prob)

            if kl_mode == "reverse":
                step_kl = diagonal_normal_kl(mean, std, old_mean, old_std)
                trajectory_kl = trajectory_kl + step_kl.sum(dim=-1)

            latent = next_latent

        if kl_mode == "forward":
            # Archive-forward alternate: an independent chain sampled from the old
            # policy supplies the expectation state. Only the current-vs-old mean
            # mismatch is retained; variance and log terms are deliberately absent.
            trajectory_kl = self.forward_kl_surrogate(
                observation,
                reference,
                generator=generator,
                reference_observation=reference_observation,
            )

        transform = torch.distributions.TanhTransform()
        squashed = transform(latent)
        # Scaled, unlike the `squashed` local above: this action is what the critic
        # sees (and what the environment would see).
        action = self._scale_to_action(squashed)
        if not torch.isfinite(action).all():
            raise FloatingPointError(
                "non-finite diffusion action in the DIME objective"
            )
        # The constant goes into running_cost -- the only site feeding BOTH log_probs
        # (which must gain -sum_j log c_j) and entropy (which must gain +sum_j log c_j).
        # Putting it in terminal_cost would correct the log-prob and leave entropy
        # unshifted, at which point the target_entropy shift below stops cancelling
        # (W-0f 5.1f).
        squash_log_det = (
            transform.log_abs_det_jacobian(latent, squashed).sum(dim=-1)
            + self.bounds_log_det
        )
        running_cost = -(log_weight + squash_log_det)
        log_probs = running_cost + terminal_cost
        entropy = -running_cost.mean()

        # ONE critic call, on the fully denoised action (Eq. 17; `reppo_dime_rev_kl.py:320`).
        q_value = critic(critic_observation, action)

        alpha = self.temperature()
        beta = self.lagrangian()
        objective = clipped_objective(
            q_value,
            log_probs,
            trajectory_kl,
            entropy,
            alpha,
            beta,
            kl_bound,
            self.action_dim,
            self.entropy_target_mult,
            self.bounds_log_det,
        )
        loss, actor_loss = objective.loss, objective.actor_loss
        entropy_loss, lagrangian_loss = (
            objective.entropy_loss,
            objective.lagrangian_loss,
        )
        violated, target_entropy = objective.violated, objective.target_entropy
        if extras is not None:
            # Candidate A (H-E21, `trudi/guided_kd.py`). The stopped trust-region mask
            # m_j^- of U1 gates the KD branch, and the attached term split feeds the
            # gradient-share diagnostics. Nothing here feeds `loss`, and Base callers
            # pass no `extras`, so the objective above is unchanged either way.
            extras["violated"] = violated.detach()
            if extras.get("want_terms"):
                v_attached = violated.to(dtype)
                extras["terms"] = {
                    "q": ((1.0 - v_attached) * -q_value).mean(),
                    "entropy": ((1.0 - v_attached) * alpha.detach() * log_probs).mean(),
                    "kl": (v_attached * beta.detach() * trajectory_kl).mean(),
                    "duals": entropy_loss + lagrangian_loss,
                }

        # S-T-TERM-LOGGING: the Eq. 19 term split, logged every update. Computed under
        # no_grad so the metrics can neither retain the graph nor touch numerics: the
        # actor loss above stays byte-identical, with or without the term logging.
        with torch.no_grad():
            metrics_term = masked_term_metrics(
                q_value=q_value,
                log_probs=log_probs,
                trajectory_kl=trajectory_kl,
                violated=violated,
                alpha=alpha.detach(),
                beta=beta.detach(),
            )
        # Every entry is logging-only, so detach here rather than leaving callers to
        # remember: an attached metric silently retains the whole chain's graph.
        metrics = {
            "actor_reward": q_value.mean().detach(),
            "entropy": entropy.detach(),
            # Mean of the PER-STATE trajectory KL. Directly comparable to `kl_bound`,
            # unlike the pre-repair metric of the same name, which was ~8x smaller
            # because it averaged over denoising steps instead of summing.
            "kl_violation_fraction": violated.to(dtype).mean().detach(),
            "alpha": alpha.detach().reshape(()),
            "beta": beta.detach().reshape(()),
            # W-0f: `entropy_target + objective_entropy` is invariant under
            # action_bounds by construction, so logging the pair is live proof in a
            # running job that the density correction and the target shift cancel.
            "entropy_target": torch.as_tensor(
                target_entropy, device=device, dtype=dtype
            ),
            # W-0g: per-joint bounds have no single number, and there is no honest way
            # to summarise 29 of them as one. `sum_j log c_j` is the quantity that
            # actually enters the objective, so it is the one that is always logged;
            # `action_bounds` stays exactly what it meant before and is emitted only
            # while the box is still a uniform s.
            "action_bounds_log_det": torch.as_tensor(
                self.bounds_log_det, device=device, dtype=dtype
            ),
        }
        metrics.update(metrics_term)
        if term_grad_params is not None:
            # Sampled companions (S-T-TERM-LOGGING). Attached terms rebuilt from the
            # same tensors the loss used, so the norms describe exactly the objective
            # that was optimised on this update. `retain_graph=True` inside keeps the
            # graph alive for the caller's own `backward`; `.grad` and the optimizer
            # are never touched.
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
        if self.action_bounds.is_uniform:
            metrics["action_bounds"] = torch.as_tensor(
                self.action_bounds.scalar, device=device, dtype=dtype
            )
        if kl_mode == "reverse":
            metrics.update(
                reverse_kl=trajectory_kl.mean().detach(),
                reverse_kl_max=trajectory_kl.max().detach(),
            )
        else:
            # Explicit caveat: this is the archive's mean-only forward cost, not
            # the full mathematical Gaussian forward KL.
            metrics.update(
                forward_kl_surrogate=trajectory_kl.mean().detach(),
                archive_forward_cost=trajectory_kl.mean().detach(),
                forward_kl_surrogate_max=trajectory_kl.max().detach(),
            )
        return loss, metrics

    def forward_trajectory_dime_loss(
        self,
        observation: torch.Tensor,
        critic_observation: torch.Tensor,
        critic: nn.Module,
        reference: "DiffusionActor",
        kl_bound: float,
        generator: torch.Generator | None = None,
        reference_observation: torch.Tensor | None = None,
        term_grad_params: Sequence[torch.nn.Parameter] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Archive launcher forward-cost alternate (K=1)."""
        return self.trajectory_dime_loss(
            observation,
            critic_observation,
            critic,
            reference,
            kl_bound,
            generator=generator,
            reference_observation=reference_observation,
            kl_mode="forward",
            term_grad_params=term_grad_params,
        )

    def forward_kl_surrogate(
        self,
        observation: torch.Tensor,
        reference: "DiffusionActor",
        generator: torch.Generator | None = None,
        reference_observation: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the archive-forward mean-only cost from an old-policy chain."""
        if reference_observation is None:
            reference_observation = observation
        batch = observation.shape[0]
        device, dtype = observation.device, observation.dtype
        features = self._encode_observation(observation)
        with torch.no_grad():
            reference_features = reference._encode_observation(reference_observation)
        old_latent = (
            torch.randn(
                batch, self.action_dim, device=device, dtype=dtype, generator=generator
            )
            * self.initial_std
        )
        cost = torch.zeros(batch, device=device, dtype=dtype)
        for step in range(self.steps):
            with torch.no_grad():
                _, old_std = reference._coefficients(step)
                old_mean = reference.transition_mean(
                    old_latent, reference_observation, step, features=reference_features
                )
            current_mean = self.transition_mean(
                old_latent, observation, step, features=features
            )
            cost = cost + (
                (current_mean - old_mean).square() / (2.0 * old_std.square() + 1e-8)
            ).sum(dim=-1)
            with torch.no_grad():
                old_latent = old_mean + old_std * torch.randn(
                    old_latent.shape,
                    device=device,
                    dtype=dtype,
                    generator=generator,
                )
        return cost

    def _action_to_latent(self, action: torch.Tensor) -> torch.Tensor:
        """Invert the squashing map: recentre and rescale FIRST, then clamp.

        The clamp lives in the post-tanh coordinate, whose support is [-1, 1]
        regardless of the bounds: an input of ``b + 0.9999*c`` must clamp to
        ``atanh(0.999)``, not to ``atanh((b + 0.9999*c)/c)`` or worse. Clamping before
        the affine inverse would clamp in the wrong coordinate, and would do it
        silently. ``(x - 0.0) / 1.0`` is exact identity.
        """
        centred = (action - self.action_b.to(dtype=action.dtype)) / self.action_c.to(
            dtype=action.dtype
        )
        return torch.atanh(centred.clamp(-0.999, 0.999))

    def denoising_loss(
        self,
        observation: torch.Tensor,
        clean_action: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Per-step diffusion KD loss using a deterministic teacher action as x0."""
        clean_latent = self._action_to_latent(clean_action)
        step = torch.randint(
            self.steps,
            (observation.shape[0],),
            device=observation.device,
            generator=generator,
        )
        fraction = (step.float() + 1.0) / self.steps
        sigma = self.initial_std * fraction.reshape(-1, 1)
        noise = torch.randn(
            clean_latent.shape, device=clean_latent.device, generator=generator
        )
        noisy = clean_latent + sigma * noise
        target_score = -noise / sigma
        predicted = self.forward_score(noisy, observation, step)
        return F.mse_loss(predicted, target_score)

    def encode_history_frame(self, packed):
        return self.forward_score.depth_encoder.encode_frame(
            packed[:, 47:].reshape(-1, 1, 58, 87)
        )

    def _encode_observation(self, observation: torch.Tensor) -> torch.Tensor | None:
        """Encode the window once per observation (PF3 hoist); None keeps the legacy path.

        Window modes only: the per-step features feed every denoise step, so the
        encoder runs once instead of K times per chain. The legacy (no-window)
        path returns None and the score keeps encoding inline, preserving its
        numerics bit for bit.
        """
        if self.window is None:
            return None
        return self.forward_score.encode_observation(observation)


__all__ = [
    "resolve_eta_bounds",
    "is_pre_repair_actor_state",
    "merge_pre_repair_actor_state",
    "DiffusionTrace",
    "masked_term_metrics",
    "masked_term_grad_diagnostics",
    "DiffusionActor",
    "DIME_ENTROPY_START",
    "DIME_KL_START",
    "DIME_ENTROPY_TARGET_MULT",
    "DUAL_PARAMETER_KEYS",
    "CANONICAL_DT_SCHEDULE",
    "CANONICAL_DT_FACTORS",
    "TERM_VALUE_METRICS",
    "TERM_GRAD_METRICS",
]
