"""Compatibility forwarder. Logic lives in scaldp.trainers.interfaces.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.trainers.interfaces import (
    Components,
    Objective,
    ObjectiveResult,
    Trainer,
)

__all__ = ["Components", "Objective", "ObjectiveResult", "Trainer"]
