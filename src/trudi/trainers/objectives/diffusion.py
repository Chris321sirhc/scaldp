"""Compatibility forwarder. Logic lives in scaldp.trainers.objectives.diffusion.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.trainers.objectives.diffusion import (
    DiffusionObjective,
)

__all__ = ["DiffusionObjective"]
