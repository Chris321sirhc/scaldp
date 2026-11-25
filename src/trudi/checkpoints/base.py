"""Compatibility forwarder. Logic lives in scaldp.checkpoints.base.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.checkpoints.base import (
    checkpoint_payload,
    load_checkpoint_payload,
    score_architecture,
)

__all__ = ["checkpoint_payload", "load_checkpoint_payload", "score_architecture"]
