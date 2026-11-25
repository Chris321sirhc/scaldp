"""Compatibility forwarder. Logic lives in scaldp.trainers.base.reverse.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.trainers.base.reverse import (
    ReverseBaseTrainer,
)

__all__ = ["ReverseBaseTrainer"]
