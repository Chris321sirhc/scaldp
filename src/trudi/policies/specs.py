"""Compatibility forwarder. Logic lives in scaldp.policies.specs.
Kept because: R3a preserves exact historical import and pickle paths.
Do not edit or patch this module."""

from scaldp.policies.specs import (
    ActorSpec,
    actor_spec_from_checkpoint,
    decode_actor_spec,
)

__all__ = ["ActorSpec", "actor_spec_from_checkpoint", "decode_actor_spec"]
