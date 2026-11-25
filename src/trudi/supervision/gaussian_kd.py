"""Compatibility forwarder. Logic lives in scaldp.supervision.gaussian_kd.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.supervision.gaussian_kd import (
    Any,
    GaussianActor,
    GaussianKdLoss,
    GuidedKdSettings,
    Mapping,
    nn,
    projected_teacher_latent,
)

__all__ = [
    "Any",
    "GaussianActor",
    "GaussianKdLoss",
    "GuidedKdSettings",
    "Mapping",
    "nn",
    "projected_teacher_latent",
]
