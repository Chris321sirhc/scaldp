"""Scope: Closed-form Gaussian KL(student ‖ teacher Gaussian) with stopped row gates.
Inherits: config supplies resolved settings; denoising_targets supplies joint projection; policies.gaussian owns the actor distribution.
Non-goals: No trainer orchestration, environment/reward identity definitions or logging lifecycle.
Shapes: Features (B,O), teacher means (B,A), row labels/masks (B,) to scalar loss and metrics.
Dtype/device: Tensor math retains input dtype/device; loaders honor their requested device.
RNG: No random draws; Gaussian KD has no generator.
Gradients: Teacher targets and validity gates stay stopped; score/student loss remains differentiable.
State identity: File relocation adds no registered modules, buffers or parameter nesting.
Configuration: Existing validated options and refusal behavior remain; no RS-F1 support.

The Gaussian arm's KD term: closed-form KL to the routed expert's Gaussian.

Candidate A's ℓ_A regresses a score network along a denoising schedule; a
Gaussian actor has neither, so the term is undefined and this module replaces
it (scope.md section 2, Chris 2026-10-03: KL to the teacher's Gaussian). Same
call signature, checkpoint state and masks as ``trudi.supervision.guided_kd.GuidedKdLoss``
-- the engine cannot tell the two apart:

- direction: ``KL(pi_theta || pi_E,k)``, the trust region's own orientation;
- coordinate: pre-squash. The teacher mean maps through the same atanh
  projection with margin ``delta`` the diffusion term uses
  (``guided_distillation.projected_teacher_latent``); the teacher std enters
  as the resolved ``teacher_sigma_latent`` table -- each expert checkpoint's
  own per-joint std via ``teacher_action_std``, mapped once
  ``sigma^x_j = sigma_E,k,j / c_j`` at resolution (H-E70 review D1/D2). NOT
  the first-order local map ``sigma_E / (c * (1 - q^2))``, and NOT
  ``smoothing_stds``: that is the diffusion arm's mean_j(s_j/c_j) smoothing
  heuristic (ADR 2026-09-23), whose reuse would double-scale the spread and
  erase the per-joint law;
- masks: the stopped trust-region gate ``(1 - m^-)`` and the oracle validity
  ``v`` gate exactly the diffusion term's rows (U1/U4);
- normalization: ``lambda * sum(active * kl) / full_batch``, byte-for-byte the
  diffusion term's reduction (``guided_kd.py:598-601``);
- ``kd_sigma_stopgrad``: when on, sigma_theta enters detached. The KL then
  acts on the mean only while its value stays a proper KL, restoring Candidate
  A's separation that the KD gradient never moves the entropy machinery.
  Off by default (decision 1: the interaction is a measured risk first).

The term is deterministic: no schedule snapshot, no timestep draw, no noise,
so the isolated generator exists only for the state-dict contract and draws
nothing.

"""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch
from torch import nn

from scaldp.policies.gaussian import GaussianActor
from scaldp.supervision.denoising_targets import projected_teacher_latent
from scaldp.config_guided import GuidedKdSettings


class GaussianKdLoss:
    """``lambda * mean_batch[(1 - m) * v * KL]`` for one minibatch."""

    def __init__(
        self,
        settings: GuidedKdSettings,
        *,
        steps: int,
        action_dim: int,
        initial_std: float,
        seed: int,
        device: torch.device,
    ) -> None:
        # ``steps`` and ``initial_std`` are accepted for GuidedKdLoss signature
        # parity and ignored: there is no denoising schedule here.
        del steps, initial_std
        if not settings.active:
            raise ValueError(
                "GaussianKdLoss is built only for lambda > 0; lambda = 0 is a runtime skip"
            )
        routing = settings.routing
        if routing is not None:
            # H-E70 (package-1 review D1/D2): the routed term consumes the
            # resolved per-family per-joint table `teacher_sigma_latent` --
            # each expert checkpoint's own per-joint std via
            # `teacher_action_std`, mapped once sigma^x_j = sigma_E,k,j / c_j
            # at resolution. `smoothing_stds` is the diffusion arm's
            # mean_j(s_j/c_j) heuristic and is never read here; using it
            # double-scales the teacher spread and hides the per-joint law.
            if routing.teacher_sigma_latent is None:
                raise ValueError(
                    "the routed Gaussian KD term needs "
                    "teacher.teacher_sigma_latent; resolve_guided_config must "
                    "run first"
                )
            if len(routing.teacher_sigma_latent) != len(routing.families):
                raise ValueError(
                    "teacher_sigma_latent must give one row per family, in label order"
                )
        elif settings.smoothing_std is None:
            # Fixture-only path: a single-expert config with a direct
            # latent-unit sigma. The real arm is routed by construction.
            raise ValueError(
                "guided_distillation.smoothing_std is an unresolved rule; "
                "resolve_guided_config must run first"
            )
        self.settings = settings
        # Routed: a (families, action_dim) table, row k gathered by label k.
        # Single-expert fixture: the scalar latent sigma, broadcast per joint.
        self.families = routing.families if routing is not None else None
        self.sigma_table: torch.Tensor | None = (
            torch.tensor(
                routing.teacher_sigma_latent, device=device, dtype=torch.float32
            )
            if routing is not None
            else None
        )
        self.sigma_scalar = (
            None if routing is not None else float(settings.smoothing_std)
        )
        self.action_dim = int(action_dim)
        self.device = torch.device(device)
        # No randomness is drawn (the closed-form KL needs none); the generator
        # rides the checkpoint so the state contract matches GuidedKdLoss.
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed) + settings.kd_seed_offset)

    def __call__(
        self,
        actor: GaussianActor,
        features: torch.Tensor,
        teacher_actions: torch.Tensor,
        valid: torch.Tensor,
        violated: torch.Tensor,
        *,
        diagnostics: bool = False,
        teacher_labels: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        batch = features.shape[0]
        if (teacher_labels is None) != (self.sigma_table is None):
            raise ValueError(
                "teacher_labels are required for a routed Gaussian KD term and refused otherwise"
            )
        if teacher_actions.shape != (batch, self.action_dim):
            raise ValueError(
                f"teacher actions {tuple(teacher_actions.shape)} do not match the "
                f"[batch, {self.action_dim}] action contract"
            )
        # Same projection as the diffusion term: atanh with the delta margin,
        # detached (guided_distillation.py:172-185).
        latent_center, projection_mask = projected_teacher_latent(
            teacher_actions.detach(),
            action_center=actor.action_b.to(dtype=teacher_actions.dtype),
            action_half_range=actor.action_c.to(dtype=teacher_actions.dtype),
            delta=self.settings.delta,
        )
        mu = actor.mean(features)
        sigma = actor.sigma().to(dtype=mu.dtype)
        if self.settings.kd_sigma_stopgrad:
            sigma = sigma.detach()
        # sigma_E^x per row, already in latent units: routed rows gather their
        # expert's per-joint row from the resolved table (row k = label k); the
        # fixture path broadcasts the scalar. No division by c here -- the
        # mapping happened exactly once at resolution (review D1).
        if self.sigma_table is not None:
            sigma_e = self.sigma_table.to(dtype=mu.dtype)[teacher_labels]
        else:
            sigma_e = torch.full(
                (batch, self.action_dim),
                self.sigma_scalar,
                device=mu.device,
                dtype=mu.dtype,
            )
        kl = (
            torch.log(sigma_e / sigma)
            + (sigma.square() + (mu - latent_center).square())
            / (2.0 * sigma_e.square())
            - 0.5
        ).sum(dim=-1)
        if not torch.isfinite(kl).all():
            raise FloatingPointError("non-finite Gaussian KD KL")
        stopped_gate = (~violated.detach()).to(kl.dtype)
        validity = valid.detach().to(kl.dtype)
        active = stopped_gate * validity
        loss = self.settings.lambda_ * (active * kl).sum() / batch
        with torch.no_grad():
            active_count = float(active.sum())
            metrics = {
                "guided_kd/lambda": self.settings.lambda_,
                "guided_kd/loss_weighted": float(loss.detach()),
                "guided_kd/kl_active_mean": float(
                    (active * kl).sum() / max(active_count, 1.0)
                ),
                "guided_kd/kl_unmasked_mean": float(kl.mean()),
                "guided_kd/valid_fraction": float(validity.mean()),
                "guided_kd/active_fraction": active_count / batch,
                "guided_kd/violating_fraction": float(violated.float().mean()),
                "guided_kd/projection_fraction": float(projection_mask.float().mean()),
            }
            for index, family in enumerate(self.families or ()):
                rows = (teacher_labels == index).to(kl.dtype) * active
                count = float(rows.sum())
                metrics[f"guided_kd/active_rows/{family}"] = count
                if count > 0:
                    metrics[f"guided_kd/kl_active_mean/{family}"] = float(
                        (rows * kl).sum() / count
                    )
            if diagnostics:
                metrics.update(self._diagnostics(sigma))
        return loss, metrics

    def _diagnostics(self, sigma: torch.Tensor) -> dict[str, float]:
        """No term-specific extras: the KL has no timesteps and no score error.

        The dual-fight gate reads ``policy_sigma_min/max`` (every update) and
        the engine-side ``guided_kd/dual/*`` steps, both already wired.
        """
        del sigma
        return {}

    def state_dict(self) -> dict[str, Any]:
        return {"generator": self.generator.get_state()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.generator.set_state(state["generator"].cpu())


__all__ = ["GaussianKdLoss"]
