"""Compatibility forwarder. Logic lives in scaldp.observations.normalizer.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.observations.normalizer import (
    DepthNormalizer,
    EmpiricalNormalizer,
)

__all__ = ["DepthNormalizer", "EmpiricalNormalizer"]
