"""Compatibility forwarder. Logic lives in scaldp.policies.distributions.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.policies.distributions import (
    diagonal_normal_kl,
)

__all__ = ["diagonal_normal_kl"]
