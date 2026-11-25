"""Compatibility forwarder. Logic lives in trudi.trainers.base.engine.
Kept because: Historical symbol aliases retained under plan §4: 21 local checkpoints do not exhaust the historical archive; explicit symbol tests record identity.
Do not edit or patch this module."""

from scaldp.trainers.base.engine import (
    BaseTrainer,
    check_eta_bounds_against_guard,
    _finite,
)

__all__ = ["BaseTrainer", "check_eta_bounds_against_guard", "_finite"]
