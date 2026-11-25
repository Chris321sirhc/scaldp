"""Compatibility forwarder. Logic lives in scaldp.trainers.dppo.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.trainers.dppo import (
    DiffusionPPO,
)

__all__ = ["DiffusionPPO"]
