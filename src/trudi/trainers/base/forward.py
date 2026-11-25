"""Compatibility forwarder. Logic lives in scaldp.trainers.base.forward.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.trainers.base.forward import (
    ForwardBaseTrainer,
)

__all__ = ["ForwardBaseTrainer"]
