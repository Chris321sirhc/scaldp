"""Compatibility forwarder. Logic lives in trudi.supervision.denoising_targets.
Kept because: Historical symbol aliases retained under plan §4: 21 local checkpoints do not exhaust the historical archive; explicit symbol tests record identity.
Do not edit or patch this module."""

from scaldp.supervision.denoising_targets import (
    dataclass,
    Real,
    Callable,
    Tensor,
    _require_finite_float,
    _require_tensor,
    _reject_requires_grad,
    _require_float_tensor,
    _same_layout,
    _same_shape,
    SCHEDULE_MARGIN_RTOL,
    DenoisingSchedule,
    snapshot_schedule,
    projected_teacher_latent,
    DenoisingTargets,
    _validate_schedule,
    make_denoising_targets,
    ScoreFn,
    denoising_losses,
)

__all__ = [
    "dataclass",
    "Real",
    "Callable",
    "Tensor",
    "_require_finite_float",
    "_require_tensor",
    "_reject_requires_grad",
    "_require_float_tensor",
    "_same_layout",
    "_same_shape",
    "SCHEDULE_MARGIN_RTOL",
    "DenoisingSchedule",
    "snapshot_schedule",
    "projected_teacher_latent",
    "DenoisingTargets",
    "_validate_schedule",
    "make_denoising_targets",
    "ScoreFn",
    "denoising_losses",
]
