"""Compatibility forwarder. Logic lives in scaldp.trainers.action_matching.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.trainers.action_matching import (
    ActionMatchingTrainer,
)

__all__ = ["ActionMatchingTrainer"]
