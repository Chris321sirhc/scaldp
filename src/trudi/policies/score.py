"""Compatibility forwarder. Logic lives in scaldp.policies.score.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.policies.score import (
    TimeConditionedScore,
)

__all__ = ["TimeConditionedScore"]
