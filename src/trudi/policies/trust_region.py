"""Compatibility forwarder. Logic lives in scaldp.policies.trust_region.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.policies.trust_region import (
    ClippedObjective,
    clipped_objective,
)

__all__ = ["ClippedObjective", "clipped_objective"]
