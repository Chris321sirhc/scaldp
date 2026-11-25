"""Compatibility forwarder. Logic lives in scaldp.rewards.action_matching.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.rewards.action_matching import (
    _huber,
    action_matching_reward,
    normalized_action_distance,
)

__all__ = ["_huber", "action_matching_reward", "normalized_action_distance"]
