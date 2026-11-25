"""Compatibility forwarder. Logic lives in scaldp.policies.factory.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.policies.factory import (
    build_actor,
)

__all__ = ["build_actor"]
