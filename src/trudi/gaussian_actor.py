"""Compatibility forwarder. Logic lives in trudi.policies.gaussian.
Kept because: Historical symbol aliases retained under plan §4: 21 local checkpoints do not exhaust the historical archive; explicit symbol tests record identity.
Do not edit or patch this module."""

from scaldp.policies.gaussian import (
    GaussianActor,
    _softplus_correction,
    gaussian_trajectory_loss,
)

__all__ = ["GaussianActor", "_softplus_correction", "gaussian_trajectory_loss"]
