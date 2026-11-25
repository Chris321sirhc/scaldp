"""Scope: Components record and structured objective/trainer protocols; composes policies.interfaces.
Non-goals: No construction, tensor math, validation or persistence implementation.
Shapes: Batched actor/critic observations; scalar attached loss, named terms/metrics, (B,) violation mask.
Dtype/device: Implementations preserve input tensor placement; records perform no conversions.
RNG: Records and protocols draw nothing.
Gradients: ObjectiveResult carries attached terms and detached diagnostics/masks.
State identity: Components registers no modules and introduces no state_dict nesting.
Configuration: Existing objective/storage/supervision choices enter through explicit components.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Protocol
import torch
from scaldp.policies.interfaces import Actor, TrajectoryTerms

ObjectiveResult = TrajectoryTerms


class Objective(Protocol):
    def __call__(self, actor: Actor, *args: Any, **kwargs: Any) -> ObjectiveResult: ...
    def legacy(
        self, actor: Actor, *args: Any, **kwargs: Any
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]: ...


@dataclass(frozen=True)
class Components:
    actor: Actor
    reference: Actor
    critic: Any
    actor_normalizer: Any
    critic_normalizer: Any
    storage: Any
    objective: Objective
    supervision: Any = None
    supervision_settings: Any = None
    diagnostics: Any = None
    actor_optimizer: Any = None
    critic_optimizer: Any = None
    scaler: Any = None


class Trainer(Protocol):
    components: Components

    def normalize_collection(self, actor_observation, critic_observation): ...
    def action_and_value(
        self, actor_observation, critic_observation, sampler="sde"
    ): ...
    def add_transition(self, *args, **kwargs) -> None: ...
    def update(self) -> dict[str, float]: ...
    def checkpoint_payload(self, metadata=None) -> dict[str, Any]: ...
    def load_checkpoint_payload(
        self, payload, restore_rng=True, load_training_state=True
    ) -> None: ...


__all__ = ["Components", "Objective", "ObjectiveResult", "Trainer"]
