"""Compatibility forwarder. Logic lives in scaldp.policies.mlp.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.policies.mlp import (
    _mlp,
)

__all__ = ["_mlp"]
