"""Compatibility forwarder. Logic lives in scaldp.policies.temporal.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.policies.temporal import (
    TemporalHead,
)

__all__ = ["TemporalHead"]
