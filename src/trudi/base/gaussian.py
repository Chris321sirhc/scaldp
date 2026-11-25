"""Compatibility forwarder. Logic lives in trudi.trainers.base.gaussian.
Kept because: Historical symbol aliases retained under plan §4: 21 local checkpoints do not exhaust the historical archive; explicit symbol tests record identity.
Do not edit or patch this module."""

from scaldp.trainers.base.gaussian import (
    GaussianReverseTrainer,
)

__all__ = ["GaussianReverseTrainer"]
