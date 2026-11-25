"""Scope: Reward-shaped trainer facade; composes one canonical Base learner and checkpoints.action_matching_codec.
Non-goals: No algorithm, logging, format or validation-order changes.
Shapes: Base observations and actions; no additional learner tensors or KD heads.
Dtype/device: Preserve tensor placement and dtype.
RNG: Preserve constructor, sampling and restore order; shared RNG helpers live in checkpoints.io.
Gradients: Preserve attached learner terms and detached collection/metrics.
State identity: No new module nesting or state keys; checkpoint fields keep their order.
Configuration: Existing family settings and frozen versioned contracts.
"""

from __future__ import annotations
import copy
from collections.abc import Mapping
from typing import Any
import torch
from scaldp.trainers.base import create_base_trainer
from scaldp.config_action_matching import _finite_number
from scaldp.actions.projection import (
    DEFAULT_HUBER_DELTA,
    DEFAULT_LAMBDA,
    DEFAULT_DT,
    config_action_support,
)


class ActionMatchingTrainer:
    """Thin action-matching facade over exactly one canonical reverse Base trainer."""

    def __init__(
        self, config: dict[str, Any], num_envs: int, device: str | torch.device
    ) -> None:
        from scaldp.config_action_matching import validate_action_matching_actor_config

        self.support = validate_action_matching_actor_config(config)
        self.config = copy.deepcopy(config)
        self.base = create_base_trainer(self.config, num_envs, device)
        # The support the reward uses and the box the actor can actually reach are the
        # same object or the run is meaningless: a target outside the actor's box is
        # unreachable, and a box wider than the support would let the student leave it
        # and trip the out-of-support assertion mid-episode.
        actor_bounds = self.base.actor.action_bounds
        if (
            actor_bounds.lower != self.support.lower
            or actor_bounds.upper != self.support.upper
        ):
            raise ValueError(
                "action-matching support disagrees with the Base actor's action bounds"
            )

    def __getattr__(self, name: str) -> Any:
        if name == "base":
            raise AttributeError(name)
        return getattr(self.base, name)

    def checkpoint_payload(
        self, metadata: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        from scaldp.checkpoints.action_matching_codec import checkpoint_payload

        return checkpoint_payload(self, metadata)

    def load_checkpoint_payload(
        self,
        payload: dict[str, Any],
        *,
        restore_rng: bool = True,
        load_training_state: bool = True,
    ) -> None:
        from scaldp.checkpoints.action_matching_codec import load_checkpoint_payload

        load_checkpoint_payload(
            self,
            payload,
            restore_rng=restore_rng,
            load_training_state=load_training_state,
        )


__all__ = ["ActionMatchingTrainer"]
