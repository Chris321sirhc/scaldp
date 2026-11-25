"""Compatibility forwarder. Logic lives in scaldp.runs.lifecycle.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.runs.lifecycle import (
    RunSession,
)

__all__ = ["RunSession"]
