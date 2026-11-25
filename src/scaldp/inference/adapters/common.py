"""Frozen actor input, batch, reset and private-generator behavior."""

from __future__ import annotations
import torch
from scaldp.checkpoints.source import (
    plain_recipe,
    read_source,
    validate_dimensions,
    validate_normalizer_state,
)
from scaldp.inference.contracts import UnsupportedActor, description
from scaldp.inference.adapters.native import source_recipe

__all__ = [
    "FrozenActor",
    "freeze_module",
    "UnsupportedActor",
    "description",
    "plain_recipe",
    "read_source",
    "source_recipe",
    "validate_dimensions",
    "validate_normalizer_state",
]


def freeze_module(module):
    module.eval().requires_grad_(False)
    for child in module.modules():
        if hasattr(child, "updates_enabled"):
            child.updates_enabled = False
    for name, value in module.state_dict().items():
        if not torch.isfinite(value).all():
            raise ValueError(f"nonfinite learned state: {name}")
    return module


class FrozenActor:
    """Full env-index output with a private RNG initialized once per TrialBatch.

    These feed-forward models have no environment history. reset validates IDs
    and leaves learned statistics and RNG untouched. Batch boundaries come from
    the frozen trial plan, rather than confusing a full episode reset with a batch.
    """

    def __init__(self, trial, model, predict, *, normalizer=None):
        self.trial, self.model, self.normalizer = (
            trial,
            freeze_module(model),
            normalizer,
        )
        if normalizer is not None:
            freeze_module(normalizer)
        self.predict = predict
        self.device = next(model.parameters()).device
        self.generator = torch.Generator(device=self.device)
        self._batch = -1
        self._steps = 0
        self._active = None
        self._closed = False

    def reset(self, env_ids):
        if self._closed:
            raise RuntimeError("actor is closed")
        # Before first act, the runner resets all environments of the next batch.
        limit = self.trial.batches[max(self._batch, 0)].num_envs
        if len(set(env_ids)) != len(env_ids) or any(
            type(i) is not int or i < 0 or i >= limit for i in env_ids
        ):
            raise ValueError("invalid actor reset IDs")

    def _start_batch(self, observation, context):
        if context.cell_id != self.trial.cell.id:
            raise ValueError("actor cell mismatch")
        # Each batch contains one scored trial per env. Its declared seed
        # distinguishes the next batch from episode resets within this batch.
        expected_index = 0 if self._batch < 0 else self._batch
        if (
            self._batch >= 0
            and context.actor_seed != self.trial.batches[self._batch].actor_seed
        ):
            expected_index += 1
        if expected_index >= len(self.trial.batches):
            raise ValueError("unexpected actor batch")
        batch = self.trial.batches[expected_index]
        if context.actor_seed != batch.actor_seed:
            raise ValueError("actor seed differs from resolved batch plan")
        if observation.env_ids != tuple(range(batch.num_envs)):
            raise ValueError("actor observation env order mismatch")
        active = context.active_env_ids
        if (
            len(set(active)) != len(active)
            or not active
            or any(type(i) is not int or i not in observation.env_ids for i in active)
        ):
            raise ValueError("invalid active env IDs")
        if expected_index != self._batch:
            if active != observation.env_ids:
                raise ValueError("batch must begin with every trial active")
            self.generator.manual_seed(batch.actor_seed)
            self._batch, self._steps, self._active = expected_index, 0, set(active)
        elif not set(active) <= self._active:
            raise ValueError("completed trial reactivated")
        self._active = set(active)
        self._steps += 1
        if self._steps > self.trial.cell.condition.horizon_steps:
            raise ValueError("actor exceeded batch horizon")
        return batch.num_envs

    def act(self, observation_batch, context):
        if self._closed:
            raise RuntimeError("actor is closed")
        n = self._start_batch(observation_batch, context)
        requested = set(self.trial.policy.required_capabilities)
        if set(context.capabilities) != requested:
            raise ValueError("actor context differs from declared capabilities")
        groups = observation_batch.groups
        for name, shape in self.trial.policy.observation["groups"].items():
            value = groups.get(name)
            if (
                not torch.is_tensor(value)
                or tuple(value.shape) != (n, *shape)
                or value.device != self.device
                or value.dtype != torch.float32
                or not torch.isfinite(value).all()
            ):
                raise ValueError(f"invalid actor input group: {name}")
        with torch.inference_mode():
            action = self.predict(groups, context, self.generator)
        if (
            tuple(action.shape) != (n, self.trial.action["dimension"])
            or not torch.isfinite(action).all()
        ):
            raise ValueError("invalid actor action batch")
        return action

    def close(self):
        self._closed = True
        self.predict = None
        self.model = self.normalizer = None
