"""Compatibility forwarder. Logic lives in scaldp.rewards.specs.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.rewards.specs import (
    RewardRecipe,
    apply_action_rate_route,
    config_action_rate_half_widths,
    tanh_action_rate_l2,
    validate_reward_routes,
)

__all__ = [
    "RewardRecipe",
    "apply_action_rate_route",
    "config_action_rate_half_widths",
    "tanh_action_rate_l2",
    "validate_reward_routes",
]
