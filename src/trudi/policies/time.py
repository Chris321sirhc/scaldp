"""Compatibility forwarder. Logic lives in scaldp.policies.time.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.policies.time import (
    FourierTimeCoder,
    timestep_embedding,
)

__all__ = ["FourierTimeCoder", "timestep_embedding"]
