"""Compatibility forwarder. Logic lives in scaldp.trainers.base.gaussian.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.trainers.base.gaussian import (
    GaussianReverseTrainer,
)

__all__ = ["GaussianReverseTrainer"]
