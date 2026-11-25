"""Compatibility forwarder. Logic lives in scaldp.checkpoints.io.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.checkpoints.io import (
    capture_rng_state,
    load_checkpoint,
    publish_final_checkpoint,
    restore_rng_state,
    save_checkpoint,
    save_numbered_checkpoint,
)

__all__ = [
    "capture_rng_state",
    "load_checkpoint",
    "publish_final_checkpoint",
    "restore_rng_state",
    "save_checkpoint",
    "save_numbered_checkpoint",
]
