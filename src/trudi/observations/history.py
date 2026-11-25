"""Compatibility forwarder. Logic lives in scaldp.observations.history.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.observations.history import (
    history_resume_guard,
    history_stamp,
)

__all__ = ["history_resume_guard", "history_stamp"]
