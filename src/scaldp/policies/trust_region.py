"""Scope: Shared clipped objective and dual aggregation; policy estimators supply explicit entropy/log-density/KL.
Non-goals: No diffusion chain, Gaussian density, sampling, optimizer steps or metric aggregation.
Shapes: Q/log-density/KL/violation (B,); entropy, duals and returned losses scalar.
Dtype/device: Use supplied tensors without casting or moving them.
RNG: Draw nothing.
Gradients: Actor branch detaches dual weights; dual losses detach constraint estimates; loss terms remain attached.
State identity: Register no parameters; actor continues to own temperature and Lagrangian duals.
Configuration: Explicit KL bound, action width, entropy multiplier and affine log determinant.
"""

from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class ClippedObjective:
    loss: torch.Tensor
    actor_loss: torch.Tensor
    entropy_loss: torch.Tensor
    lagrangian_loss: torch.Tensor
    violated: torch.Tensor
    target_entropy: float


def clipped_objective(
    q_value,
    log_probs,
    trajectory_kl,
    entropy,
    alpha,
    beta,
    kl_bound,
    action_dim,
    entropy_target_mult,
    bounds_log_det,
):
    """Eq. 19/21/22 in historical operation order; entropy estimators stay policy-owned."""
    violated = trajectory_kl >= kl_bound

    # Eq. 19 / `actor_kl_clip_mode: "clipped"`: on a violating STATE the reward term
    # is replaced, not merely penalised.
    actor_loss = torch.where(
        violated,
        trajectory_kl * beta.detach(),
        -q_value + alpha.detach() * log_probs,
    ).mean()
    # Eq. 21 and Eq. 22, transcribed sign-for-sign from
    # `reppo_dime_rev_kl.py:337-350` rather than re-derived. MINUS, not plus:
    # the regulated entropy is -target_entropy (see the sign note at
    # DIME_ENTROPY_TARGET_MULT), stretching the tanh per joint raises entropy by
    # exactly +sum_j log c_j, so the negated target drops by the same amount. A
    # `+=` here would move the regulated quantity by 2*sum_j log c_j instead of
    # zero. `b` contributes nothing: it shifts the action, not its density.
    target_entropy = action_dim * entropy_target_mult - bounds_log_det
    entropy_loss = ((target_entropy + entropy).detach() * alpha).mean()
    lagrangian_loss = (-beta * (trajectory_kl - kl_bound).mean().detach()).mean()
    loss = actor_loss + entropy_loss + lagrangian_loss
    return ClippedObjective(
        loss, actor_loss, entropy_loss, lagrangian_loss, violated, target_entropy
    )


__all__ = ["ClippedObjective", "clipped_objective"]
