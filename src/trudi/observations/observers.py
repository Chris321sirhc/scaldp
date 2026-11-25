"""Compatibility forwarder. Logic lives in scaldp.observations.observers.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.observations.observers import (
    Observers,
)

__all__ = ["Observers"]
