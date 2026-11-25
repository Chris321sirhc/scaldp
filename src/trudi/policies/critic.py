"""Compatibility forwarder. Logic lives in scaldp.policies.critic.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.policies.critic import (
    DistributionalCritic,
    hl_gauss,
)

__all__ = ["DistributionalCritic", "hl_gauss"]
