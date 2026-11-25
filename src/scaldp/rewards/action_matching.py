"""Scope: Huber action distance and masked reward penalty; composes actions.projection without a trainer.
Non-goals: No algorithm, logging, format or validation-order changes.
Shapes: Actions (B,A), rewards/validity (B,); one distance and shaped reward per environment.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve constructor, sampling and restore order; shared RNG helpers live in checkpoints.io.
Gradients: Preserve attached learner terms and detached collection/metrics.
State identity: No new module nesting or state keys; checkpoint fields keep their order.
Configuration: Existing family settings and frozen versioned contracts.
"""

from __future__ import annotations
import torch
from scaldp.actions.bounds import ActionBounds
from scaldp.config_action_matching import _finite_number
from scaldp.actions.projection import (
    ACTION_DIM,
    DEFAULT_HUBER_DELTA,
    DEFAULT_LAMBDA,
    DEFAULT_DT,
    ACTION_SUPPORT_TOLERANCE,
    support_limits,
    project_teacher_mean,
)


def _huber(error: torch.Tensor, delta: float) -> torch.Tensor:
    if not torch.isfinite(torch.as_tensor(delta)) or delta <= 0.0:
        raise ValueError("Huber delta must be positive and finite")
    magnitude = error.abs()
    return torch.where(
        magnitude <= delta,
        0.5 * magnitude.square(),
        delta * (magnitude - 0.5 * delta),
    )


def normalized_action_distance(
    student_action: torch.Tensor,
    raw_teacher_mean: torch.Tensor,
    *,
    delta: float = DEFAULT_HUBER_DELTA,
    distance: str = "huber",
    support: ActionBounds | None = None,
) -> torch.Tensor:
    """Return one bounded, per-environment action distance in ``[0, 1]``.

    Both inputs are coordinates before action scaling.  The teacher input is projected
    with :func:`project_teacher_mean`; the denominator is the Huber distance at the
    maximum possible coordinate difference, which is the support's diameter ``2*c_j``
    per joint, then averaged over action dimensions. At the unit box every diameter is
    2 and this is the pre-W-0g scalar denominator exactly.

    A per-joint denominator is what keeps the result in ``[0, 1]`` and the reward
    bounded by ``lambda*dt``. It also means a normalised distance is NOT comparable
    across supports: widening a joint's box shrinks the same absolute error's
    contribution. Log the raw Huber numerator beside it, never this alone.

    Mahalanobis is intentionally fail-closed until teacher sigma is supported.
    """
    if distance != "huber":
        raise ValueError(
            f"distance {distance!r} is not implemented; Mahalanobis requires supported teacher sigma"
        )
    if student_action.shape != raw_teacher_mean.shape or student_action.ndim != 2:
        raise ValueError(
            "student_action and raw_teacher_mean must have the same (N, action_dim) shape"
        )
    expected_dim = support.action_dim if support is not None else ACTION_DIM
    if student_action.shape[-1] != expected_dim:
        raise ValueError(f"action matching requires {expected_dim} action coordinates")
    if not torch.isfinite(student_action).all():
        raise FloatingPointError("non-finite student action")
    if not torch.isfinite(raw_teacher_mean).all():
        raise FloatingPointError("non-finite raw teacher mean")
    lower, upper = support_limits(support, student_action)
    if bool(
        (
            (student_action < lower - ACTION_SUPPORT_TOLERANCE)
            | (student_action > upper + ACTION_SUPPORT_TOLERANCE)
        ).any()
    ):
        raise ValueError("student action is materially outside the post-tanh support")
    target = project_teacher_mean(raw_teacher_mean, support=support)
    numerator = _huber(student_action - target, float(delta))
    denominator = _huber(upper - lower, float(delta))
    result = (numerator / denominator).mean(dim=-1)
    return result.clamp(0.0, 1.0)


def action_matching_reward(
    task_reward: torch.Tensor,
    student_action: torch.Tensor,
    raw_teacher_mean: torch.Tensor,
    valid: torch.Tensor,
    *,
    lambda_: float = DEFAULT_LAMBDA,
    dt: float = DEFAULT_DT,
    delta: float = DEFAULT_HUBER_DELTA,
    distance: str = "huber",
    support: ActionBounds | None = None,
) -> torch.Tensor:
    """Shape task reward without changing invalid-label transitions."""
    if (
        task_reward.ndim != 1
        or valid.shape != task_reward.shape
        or valid.dtype != torch.bool
    ):
        raise ValueError(
            "task_reward and valid must be one-dimensional with matching shapes"
        )
    if not torch.isfinite(task_reward).all():
        raise FloatingPointError("non-finite task reward")
    lambda_ = _finite_number(lambda_, "lambda")
    dt = _finite_number(dt, "dt")
    if lambda_ < 0.0 or dt <= 0.0:
        raise ValueError("lambda must be non-negative and dt must be positive")
    matching_distance = normalized_action_distance(
        student_action,
        raw_teacher_mean,
        delta=delta,
        distance=distance,
        support=support,
    )
    penalty = torch.where(
        valid.to(dtype=torch.bool),
        float(lambda_) * float(dt) * matching_distance,
        torch.zeros_like(matching_distance),
    )
    return task_reward - penalty


__all__ = ["_huber", "normalized_action_distance", "action_matching_reward"]
