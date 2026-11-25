"""Compatibility forwarder. Logic lives in scaldp.supervision.denoising_targets.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.supervision.denoising_targets import (
    Callable,
    DenoisingSchedule,
    DenoisingTargets,
    Real,
    SCHEDULE_MARGIN_RTOL,
    ScoreFn,
    Tensor,
    _reject_requires_grad,
    _require_finite_float,
    _require_float_tensor,
    _require_tensor,
    _same_layout,
    _same_shape,
    _validate_schedule,
    dataclass,
    denoising_losses,
    make_denoising_targets,
    projected_teacher_latent,
    snapshot_schedule,
)

__all__ = [
    "Callable",
    "DenoisingSchedule",
    "DenoisingTargets",
    "Real",
    "SCHEDULE_MARGIN_RTOL",
    "ScoreFn",
    "Tensor",
    "_reject_requires_grad",
    "_require_finite_float",
    "_require_float_tensor",
    "_require_tensor",
    "_same_layout",
    "_same_shape",
    "_validate_schedule",
    "dataclass",
    "denoising_losses",
    "make_denoising_targets",
    "projected_teacher_latent",
    "snapshot_schedule",
]
