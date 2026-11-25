"""Scope: Stopped denoising schedules, projected teacher centers, targets and row losses.
Inherits: Actors supply detached sampler coefficients and differentiable score callbacks; no policy construction.
Non-goals: No trainer orchestration, environment/reward identity definitions or logging lifecycle.
Shapes: Schedule (T,A), centers/noise (B,A), timesteps (B,) to targets and losses (B,).
Dtype/device: Tensor math retains input dtype/device; loaders honor their requested device.
RNG: All noise is explicit input; no random draws.
Gradients: Teacher targets and validity gates stay stopped; score/student loss remains differentiable.
State identity: File relocation adds no registered modules, buffers or parameter nesting.
Configuration: Existing validated options and refusal behavior remain; no RS-F1 support.

Pure guided-distillation math for a frozen diffusion schedule.

This module does not certify G/covariance genuineness, the h-only gate, or
deployability.  It freezes the schedule snapshot supplied by the caller; it
does not inspect live actor or friction parameters.  Batch reduction and the
gate belong to the caller, which can apply ``lambda * (stop_gate * valid *
per_row).sum() / original_full_batch`` without changing this utility.

"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Callable

import torch
from torch import Tensor
from scaldp.checkpoints.contracts import SCHEDULE_MARGIN_RTOL


def _require_finite_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite float")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite float")
    return result


def _require_tensor(value: object, name: str) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    return value


def _reject_requires_grad(tensor: Tensor, name: str) -> None:
    if tensor.requires_grad:
        raise ValueError(f"{name} must be detached")


def _require_float_tensor(
    value: object, name: str, *, ndim: int | None = None
) -> Tensor:
    tensor = _require_tensor(value, name)
    if not tensor.is_floating_point():
        raise TypeError(f"{name} must have a floating dtype")
    if ndim is not None and tensor.ndim != ndim:
        raise ValueError(f"{name} must have ndim={ndim}")
    if tensor.numel() == 0 or not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"{name} must be non-empty and finite")
    return tensor


def _same_layout(left: Tensor, right: Tensor, left_name: str, right_name: str) -> None:
    if left.dtype != right.dtype or left.device != right.device:
        raise ValueError(
            f"{left_name} and {right_name} must have matching dtype and device"
        )


def _same_shape(left: Tensor, right: Tensor, left_name: str, right_name: str) -> None:
    if left.shape != right.shape:
        raise ValueError(f"{left_name} and {right_name} must have matching shapes")


@dataclass(frozen=True)
class DenoisingSchedule:
    """A detached CLEAN-to-NOISY schedule, indexed by code step ``r - 1``."""

    eta: Tensor
    a: Tensor
    variance: Tensor
    cumulative_signal: Tensor
    cumulative_variance: Tensor
    score_weight: Tensor
    prior_variance: float


def snapshot_schedule(
    eta_by_code_step: Tensor,
    *,
    prior_variance: float,
    eta_min: float,
    a_min: float,
) -> DenoisingSchedule:
    """Freeze and reverse a caller-supplied code-step schedule."""

    source = _require_float_tensor(eta_by_code_step, "eta_by_code_step", ndim=2)
    if source.shape[0] == 0 or source.shape[1] == 0:
        raise ValueError("eta_by_code_step must be non-empty")
    prior = _require_finite_float(prior_variance, "prior_variance")
    minimum_eta = _require_finite_float(eta_min, "eta_min")
    minimum_a = _require_finite_float(a_min, "a_min")
    if prior <= 0:
        raise ValueError("prior_variance must be positive")
    if minimum_eta <= 0:
        raise ValueError("eta_min must be positive")
    if not 0 < minimum_a < 1:
        raise ValueError("a_min must be in (0, 1)")
    # The margins carry a relative tolerance of SCHEDULE_MARGIN_RTOL. H-E47 clamps eta
    # inside the actor at exactly these margins, in float32, while the margins here are
    # float64: float32(1e-4) sits below 1e-4, and (1 - 0.8) * 6.25 is 1.2499999999999998
    # against a clamped 1.25. Without the slack the guard would fire on the bound
    # itself. It stays a guard: an unclamped schedule past the margin still raises.
    lower = minimum_eta * (1.0 - SCHEDULE_MARGIN_RTOL)
    upper = (1.0 - minimum_a) * prior * (1.0 + SCHEDULE_MARGIN_RTOL)
    if bool((source < lower).any().item()) or bool((source > upper).any().item()):
        raise ValueError("eta_by_code_step violates eta or a margins")

    eta = source.detach().clone().flip(0)
    a = 1.0 - eta / prior
    variance_step = 2.0 * eta
    cumulative_signal = torch.cumprod(a, dim=0)
    variance_rows: list[Tensor] = []
    previous = torch.zeros_like(eta[0])
    for a_step, d_step in zip(a.unbind(0), variance_step.unbind(0)):
        previous = a_step.square() * previous + d_step
        variance_rows.append(previous)
    cumulative_variance = torch.stack(variance_rows, dim=0)
    score_weight = variance_step / (2.0 * a.square())

    for name, tensor in (
        ("eta", eta),
        ("a", a),
        ("variance", variance_step),
        ("cumulative_signal", cumulative_signal),
        ("cumulative_variance", cumulative_variance),
        ("score_weight", score_weight),
    ):
        if not bool(torch.isfinite(tensor).all().item()) or bool(
            (tensor <= 0).any().item()
        ):
            raise ValueError(f"computed {name} must be finite and positive")

    return DenoisingSchedule(
        eta=eta,
        a=a,
        variance=variance_step,
        cumulative_signal=cumulative_signal,
        cumulative_variance=cumulative_variance,
        score_weight=score_weight,
        prior_variance=prior,
    )


def projected_teacher_latent(
    teacher_policy_actions: Tensor,
    *,
    action_center: Tensor,
    action_half_range: Tensor,
    delta: float,
) -> tuple[Tensor, Tensor]:
    """Project already-certified policy-unit teacher actions into latent space."""

    actions = _require_float_tensor(
        teacher_policy_actions, "teacher_policy_actions", ndim=2
    )
    center = _require_float_tensor(action_center, "action_center", ndim=1)
    half_range = _require_float_tensor(action_half_range, "action_half_range", ndim=1)
    if actions.shape[0] == 0 or actions.shape[1] == 0:
        raise ValueError("teacher_policy_actions must be non-empty")
    if center.shape[0] != actions.shape[1] or half_range.shape[0] != actions.shape[1]:
        raise ValueError("action bounds must match the action dimension")
    _same_layout(actions, center, "teacher_policy_actions", "action_center")
    _same_layout(actions, half_range, "teacher_policy_actions", "action_half_range")
    if bool((half_range <= 0).any().item()):
        raise ValueError("action_half_range must be positive")
    margin = _require_finite_float(delta, "delta")
    if not 0 < margin < 1:
        raise ValueError("delta must be in (0, 1)")
    _reject_requires_grad(actions, "teacher_policy_actions")
    _reject_requires_grad(center, "action_center")
    _reject_requires_grad(half_range, "action_half_range")

    q = (actions - center) / half_range
    if not bool(torch.isfinite(q).all().item()):
        raise ValueError("projected teacher action ratio must be finite")
    margin_tensor = torch.tensor(margin, dtype=actions.dtype, device=actions.device)
    lower = -torch.ones((), dtype=actions.dtype, device=actions.device) + margin_tensor
    upper = torch.ones((), dtype=actions.dtype, device=actions.device) - margin_tensor
    if not bool((lower > -1).item()) or not bool((upper < 1).item()):
        raise ValueError(
            "delta is not representable as a strict interior margin in the input dtype"
        )
    q_clipped = torch.clamp(q, min=lower, max=upper)
    projection_mask = q != q_clipped
    latent_center = torch.atanh(q_clipped)
    if not bool(torch.isfinite(latent_center).all().item()):
        raise ValueError("projected teacher latent must be finite")
    return latent_center.detach(), projection_mask.detach()


@dataclass(frozen=True)
class DenoisingTargets:
    """Detached targets from the factory; tensor contents are read-only by convention.

    Validation checks the public contract, not arbitrary forged dataclass algebraic
    consistency.
    """

    noisy: Tensor
    target_score: Tensor
    code_steps: Tensor
    importance_weight: Tensor


def _validate_schedule(schedule: DenoisingSchedule) -> tuple[int, int]:
    if not isinstance(schedule, DenoisingSchedule):
        raise TypeError("schedule must be a DenoisingSchedule")
    eta = _require_float_tensor(schedule.eta, "schedule.eta", ndim=2)
    _reject_requires_grad(eta, "schedule.eta")
    n_steps, action_dim = eta.shape
    if n_steps == 0 or action_dim == 0:
        raise ValueError("schedule must be non-empty")
    prior = _require_finite_float(schedule.prior_variance, "schedule.prior_variance")
    if prior <= 0:
        raise ValueError("schedule.prior_variance must be positive")
    for name in (
        "a",
        "variance",
        "cumulative_signal",
        "cumulative_variance",
        "score_weight",
    ):
        tensor = _require_float_tensor(
            getattr(schedule, name), f"schedule.{name}", ndim=2
        )
        _reject_requires_grad(tensor, f"schedule.{name}")
        _same_layout(eta, tensor, "schedule.eta", f"schedule.{name}")
        if tensor.shape != eta.shape:
            raise ValueError(f"schedule.{name} must match schedule.eta")
        if bool((tensor <= 0).any().item()):
            raise ValueError(f"schedule.{name} must be positive")
    if bool((eta <= 0).any().item()):
        raise ValueError("schedule.eta must be positive")
    return n_steps, action_dim


def make_denoising_targets(
    latent_center: Tensor,
    schedule: DenoisingSchedule,
    *,
    smoothing_std: float | Tensor,
    teacher_noise: Tensor,
    timesteps: Tensor,
    diffusion_noise: Tensor,
    timestep_probabilities: Tensor,
) -> DenoisingTargets:
    """Construct detached targets for clean-to-noisy step ``r - 1`` and predictor ``N-r``.

    ``smoothing_std`` is sigma_E: one float, or a ``[B]`` tensor giving each row its own
    expert's sigma_E when several experts are routed (H-E41). It enters only ``y_zero``;
    the target score does not depend on it.
    """

    center = _require_float_tensor(latent_center, "latent_center", ndim=2)
    _reject_requires_grad(center, "latent_center")
    if center.shape[0] == 0 or center.shape[1] == 0:
        raise ValueError("latent_center must be non-empty")
    n_steps, action_dim = _validate_schedule(schedule)
    _same_layout(center, schedule.eta, "latent_center", "schedule.eta")
    if center.shape[1] != action_dim:
        raise ValueError("latent_center must match schedule action dimension")
    teacher_eps = _require_float_tensor(teacher_noise, "teacher_noise", ndim=2)
    diffusion_eps = _require_float_tensor(diffusion_noise, "diffusion_noise", ndim=2)
    _reject_requires_grad(teacher_eps, "teacher_noise")
    _reject_requires_grad(diffusion_eps, "diffusion_noise")
    _same_shape(center, teacher_eps, "latent_center", "teacher_noise")
    _same_shape(center, diffusion_eps, "latent_center", "diffusion_noise")
    _same_layout(center, teacher_eps, "latent_center", "teacher_noise")
    _same_layout(center, diffusion_eps, "latent_center", "diffusion_noise")
    steps = _require_tensor(timesteps, "timesteps")
    if (
        steps.dtype != torch.int64
        or steps.ndim != 1
        or steps.shape[0] != center.shape[0]
    ):
        raise ValueError("timesteps must have shape [B] and dtype torch.int64")
    if steps.device != center.device:
        raise ValueError("timesteps must share latent_center's device")
    if bool((steps < 1).any().item()) or bool((steps > n_steps).any().item()):
        raise ValueError("timesteps must be in 1..N")
    probabilities = _require_float_tensor(
        timestep_probabilities, "timestep_probabilities", ndim=1
    )
    _reject_requires_grad(probabilities, "timestep_probabilities")
    if probabilities.shape[0] != n_steps:
        raise ValueError("timestep_probabilities must have shape [N]")
    _same_layout(center, probabilities, "latent_center", "timestep_probabilities")
    if bool((probabilities <= 0).any().item()):
        raise ValueError("timestep_probabilities must be positive")
    tolerance = 10.0 * torch.finfo(probabilities.dtype).eps * max(n_steps, 1)
    if not bool(
        torch.isclose(
            probabilities.sum(),
            torch.ones((), dtype=probabilities.dtype, device=probabilities.device),
            rtol=tolerance,
            atol=tolerance,
        ).item()
    ):
        raise ValueError("timestep_probabilities must sum to one")
    if isinstance(smoothing_std, Tensor):
        smoothing_rows = _require_float_tensor(smoothing_std, "smoothing_std", ndim=1)
        _reject_requires_grad(smoothing_rows, "smoothing_std")
        if smoothing_rows.shape[0] != center.shape[0]:
            raise ValueError("smoothing_std rows must match latent_center rows")
        _same_layout(center, smoothing_rows, "latent_center", "smoothing_std")
        if not bool(torch.isfinite(smoothing_rows).all().item()) or bool(
            (smoothing_rows <= 0).any().item()
        ):
            raise ValueError("smoothing_std must be finite and positive")
        smoothing: float | Tensor = smoothing_rows.unsqueeze(1)
    else:
        smoothing = _require_finite_float(smoothing_std, "smoothing_std")
        if smoothing <= 0:
            raise ValueError("smoothing_std must be positive")

    indices = steps - 1
    y_zero = (center.detach() + smoothing * teacher_eps.detach()).detach()
    cumulative_signal = schedule.cumulative_signal.detach()[indices]
    cumulative_variance = schedule.cumulative_variance.detach()[indices]
    step_variance = schedule.variance.detach()[indices]
    step_weight = schedule.score_weight.detach()[indices]
    y_noisy = (
        cumulative_signal * y_zero
        + torch.sqrt(cumulative_variance) * diffusion_eps.detach()
    ).detach()
    target_score = (-diffusion_eps.detach() / torch.sqrt(cumulative_variance)).detach()
    importance_weight = (
        step_weight / probabilities.detach()[indices].unsqueeze(1)
    ).detach()
    for name, tensor in (
        ("y_zero", y_zero),
        ("targets.noisy", y_noisy),
        ("targets.target_score", target_score),
        ("targets.importance_weight", importance_weight),
    ):
        if not bool(torch.isfinite(tensor).all().item()):
            raise ValueError(f"computed {name} must be finite")
    if bool((importance_weight <= 0).any().item()):
        raise ValueError("computed targets.importance_weight must be positive")
    return DenoisingTargets(
        noisy=y_noisy,
        target_score=target_score,
        code_steps=(n_steps - steps).detach().clone(),
        importance_weight=importance_weight,
    )


ScoreFn = Callable[[Tensor, Tensor, int], Tensor]


def denoising_losses(
    score_fn: ScoreFn,
    actor_input: Tensor,
    targets: DenoisingTargets,
    schedule: DenoisingSchedule,
) -> Tensor:
    """Return differentiable per-row represented-score squared losses."""

    if not callable(score_fn):
        raise TypeError("score_fn must be callable")
    features = _require_float_tensor(actor_input, "actor_input", ndim=2)
    if features.shape[0] == 0:
        raise ValueError("actor_input must be non-empty")
    n_steps, action_dim = _validate_schedule(schedule)
    _same_layout(features, schedule.eta, "actor_input", "schedule.eta")
    if not isinstance(targets, DenoisingTargets):
        raise TypeError("targets must be DenoisingTargets")
    noisy = _require_float_tensor(targets.noisy, "targets.noisy", ndim=2)
    target_score = _require_float_tensor(
        targets.target_score, "targets.target_score", ndim=2
    )
    weights = _require_float_tensor(
        targets.importance_weight, "targets.importance_weight", ndim=2
    )
    _same_shape(noisy, target_score, "targets.noisy", "targets.target_score")
    _same_shape(noisy, weights, "targets.noisy", "targets.importance_weight")
    if noisy.shape != (features.shape[0], action_dim):
        raise ValueError("target tensors must have shape [B, D]")
    for name, tensor in (
        ("targets.noisy", noisy),
        ("targets.target_score", target_score),
        ("targets.importance_weight", weights),
    ):
        _reject_requires_grad(tensor, name)
        _same_layout(features, tensor, "actor_input", name)
    if bool((weights <= 0).any().item()):
        raise ValueError("targets.importance_weight must be positive")
    code_steps = _require_tensor(targets.code_steps, "targets.code_steps")
    if (
        code_steps.dtype != torch.int64
        or code_steps.ndim != 1
        or code_steps.shape[0] != features.shape[0]
    ):
        raise ValueError("targets.code_steps must have shape [B] and dtype torch.int64")
    if code_steps.device != features.device:
        raise ValueError("targets.code_steps must share actor_input's device")
    if bool((code_steps < 0).any().item()) or bool(
        (code_steps >= n_steps).any().item()
    ):
        raise ValueError("targets.code_steps must be in 0..N-1")

    row_losses: list[Tensor] = []
    row_indices: list[Tensor] = []
    for code_tensor in torch.unique(code_steps, sorted=True):
        code = int(code_tensor.item())
        rows = torch.nonzero(code_steps == code_tensor, as_tuple=False).flatten()
        prediction = score_fn(noisy[rows], features[rows], code)
        prediction = _require_float_tensor(prediction, "score_fn output", ndim=2)
        if prediction.shape != (rows.shape[0], action_dim):
            raise ValueError("score_fn output must match the selected [group, D] shape")
        _same_layout(features, prediction, "actor_input", "score_fn output")
        reverse_index = n_steps - 1 - code
        eta = schedule.eta[reverse_index]
        a = schedule.a[reverse_index]
        d = schedule.variance[reverse_index]
        mean = noisy[rows] + eta * (-noisy[rows] / schedule.prior_variance + prediction)
        represented_score = (a * mean - noisy[rows]) / d
        if not bool(torch.isfinite(mean).all().item()) or not bool(
            torch.isfinite(represented_score).all().item()
        ):
            raise ValueError("computed represented score must be finite")
        squared_error = (
            weights[rows] * (represented_score - target_score[rows]).square()
        )
        if not bool(torch.isfinite(squared_error).all().item()):
            raise ValueError("computed denoising loss must be finite")
        row_losses.append(squared_error.sum(dim=1))
        row_indices.append(rows)

    grouped_losses = torch.cat(row_losses, dim=0)
    grouped_rows = torch.cat(row_indices, dim=0)
    original_order = torch.argsort(grouped_rows)
    result = grouped_losses[original_order]
    if not bool(torch.isfinite(result).all().item()):
        raise ValueError("denoising loss output must be finite")
    return result


__all__ = [
    "DenoisingSchedule",
    "DenoisingTargets",
    "ScoreFn",
    "denoising_losses",
    "make_denoising_targets",
    "projected_teacher_latent",
    "snapshot_schedule",
]
