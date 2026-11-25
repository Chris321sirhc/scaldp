"""Compatibility forwarder. Logic lives in scaldp.trainers.objectives.gaussian.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.trainers.objectives.gaussian import (
    GaussianObjective,
)

__all__ = ["GaussianObjective"]
