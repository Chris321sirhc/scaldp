"""Scope: Action-matching payload markers and shaping admission over the Base codec.
Non-goals: No trainer construction, provenance assembly or checkpoint file IO.
Shapes: Preserve the Base payload's tensor, config and metadata dictionaries.
Dtype/device: Delegate tensor storage and restore placement unchanged to Base.
RNG: Delegate capture and optional restore unchanged to Base; draw no random values.
Gradients: Do not change gradients or parameter flags; delegate state loading to Base.
State identity: Keep Base state keys and append objective markers to payload and metadata.
Configuration: Validate the existing shaping contract before delegating restore to Base.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from scaldp.config_action_matching import (
    ACTION_MATCHING_MODE,
    ACTION_MATCHING_OBJECTIVE,
    validate_shaping_contract,
)


def checkpoint_payload(
    self, metadata: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    payload = self.base.checkpoint_payload(dict(metadata or {}))
    payload["training_mode"] = ACTION_MATCHING_MODE
    payload["objective"] = ACTION_MATCHING_OBJECTIVE
    payload["metadata"].update(
        {"training_mode": ACTION_MATCHING_MODE, "objective": ACTION_MATCHING_OBJECTIVE}
    )
    return payload


def load_checkpoint_payload(
    self,
    payload: dict[str, Any],
    *,
    restore_rng: bool = True,
    load_training_state: bool = True,
) -> None:
    if (
        payload.get("training_mode") != ACTION_MATCHING_MODE
        or payload.get("objective") != ACTION_MATCHING_OBJECTIVE
    ):
        raise ValueError("checkpoint is not marked as the action-matching objective")
    metadata = payload.get("metadata")
    if (
        not isinstance(metadata, Mapping)
        or metadata.get("training_mode") != ACTION_MATCHING_MODE
        or metadata.get("objective") != ACTION_MATCHING_OBJECTIVE
    ):
        raise ValueError("action-matching checkpoint metadata marker is missing")
    validate_shaping_contract(metadata, self.config)
    self.base.load_checkpoint_payload(
        payload, restore_rng=restore_rng, load_training_state=load_training_state
    )


__all__ = ["checkpoint_payload", "load_checkpoint_payload"]
