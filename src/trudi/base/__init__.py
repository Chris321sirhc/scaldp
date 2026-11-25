"""Compatibility forwarder. Logic lives in trudi.trainers.base.
Kept because: Historical symbol aliases retained under plan §4: 21 local checkpoints do not exhaust the historical archive; explicit symbol tests record identity.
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
