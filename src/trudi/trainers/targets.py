"""Compatibility forwarder. Logic lives in scaldp.trainers.targets.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.trainers.targets import (
    compute_soft_rollout_targets,
)

__all__ = ["compute_soft_rollout_targets"]
