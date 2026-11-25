"""Compatibility forwarder. Logic lives in scaldp.trainers.base.
Kept because: R3b preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.trainers.base import (
    create_base_trainer,
    create_base_trainer_from_checkpoint,
    get_base_profile,
    validate_base_checkpoint_payload,
)

__all__ = [
    "create_base_trainer",
    "create_base_trainer_from_checkpoint",
    "get_base_profile",
    "validate_base_checkpoint_payload",
]
