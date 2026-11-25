"""Compatibility forwarder. Logic lives in scaldp.checkpoints.action_matching.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.checkpoints.action_matching import (
    action_matching_clip_snapshot,
    action_matching_metadata,
    checkpoint_payload,
    load_action_matching_checkpoint,
    load_action_matching_clip_snapshot,
    load_checkpoint_payload,
)

__all__ = [
    "action_matching_clip_snapshot",
    "action_matching_metadata",
    "checkpoint_payload",
    "load_action_matching_checkpoint",
    "load_action_matching_clip_snapshot",
    "load_checkpoint_payload",
]
