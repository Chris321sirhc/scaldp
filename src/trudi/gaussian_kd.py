"""Compatibility forwarder. Logic lives in trudi.supervision.gaussian_kd.
Kept because: Historical symbol aliases retained under plan §4: 21 local checkpoints do not exhaust the historical archive; explicit symbol tests record identity.
Do not edit or patch this module."""

from scaldp.supervision.gaussian_kd import (
    Any,
    Mapping,
    nn,
    GaussianActor,
    projected_teacher_latent,
    GuidedKdSettings,
    GaussianKdLoss,
)

__all__ = [
    "Any",
    "Mapping",
    "nn",
    "GaussianActor",
    "projected_teacher_latent",
    "GuidedKdSettings",
    "GaussianKdLoss",
]
