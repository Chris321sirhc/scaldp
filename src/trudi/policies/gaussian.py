"""Compatibility forwarder. Logic lives in scaldp.policies.gaussian.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.policies.gaussian import (
    GaussianActor,
    _softplus_correction,
    gaussian_trajectory_loss,
)

__all__ = ["GaussianActor", "_softplus_correction", "gaussian_trajectory_loss"]
