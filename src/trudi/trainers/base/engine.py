"""Compatibility forwarder. Logic lives in scaldp.trainers.base.engine.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.trainers.base.engine import (
    BaseTrainer,
    _finite,
    check_eta_bounds_against_guard,
)

__all__ = ["BaseTrainer", "_finite", "check_eta_bounds_against_guard"]
