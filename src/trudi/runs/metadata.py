"""Compatibility forwarder. Logic lives in scaldp.runs.metadata.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.runs.metadata import (
    _git_commit,
    _recorded_action_bounds,
    checkpoint_metadata,
)

__all__ = ["_git_commit", "_recorded_action_bounds", "checkpoint_metadata"]
