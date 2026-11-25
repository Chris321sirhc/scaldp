"""Compatibility forwarder. Logic lives in trudi.observations.normalizer.
Kept because: Historical symbol aliases retained under plan §4: 21 local checkpoints do not exhaust the historical archive; explicit symbol tests record identity.
Do not edit or patch this module."""

from scaldp.observations.normalizer import EmpiricalNormalizer

__all__ = ["EmpiricalNormalizer"]
