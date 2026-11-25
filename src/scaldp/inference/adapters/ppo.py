"""Frozen PPO model and historical state layout; routing stays in supervision."""

from __future__ import annotations
from typing import Any
import torch
import math
from torch import nn


class _ObservationNormalizer(nn.Module):
    def __init__(self, dimension: int, eps: float = 1e-8) -> None:
        super().__init__()
        self.eps = eps
        self.register_buffer("_mean", torch.zeros(1, dimension))
        self.register_buffer("_var", torch.ones(1, dimension))
        self.register_buffer("_std", torch.ones(1, dimension))
        self.register_buffer("count", torch.zeros(()))

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return (observation - self._mean) / (self._std + self.eps)


class FrozenPpoTeacher(nn.Module):
    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        layer_sizes: list[int],
        activation: type[nn.Module],
        *,
        normalizer_epsilon: float = 1e-8,
    ) -> None:
        super().__init__()
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.obs_normalizer = _ObservationNormalizer(
            observation_dim, normalizer_epsilon
        )
        modules: list[nn.Module] = []
        current = observation_dim
        for size in layer_sizes:
            modules.extend((nn.Linear(current, size), activation()))
            current = size
        modules.append(nn.Linear(current, action_dim))
        self.mlp = nn.Sequential(*modules)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.obs_normalizer(observation))


def _actor_state(saved: dict[str, Any]) -> tuple[dict[str, torch.Tensor], str, str]:
    if "model_state_dict" in saved:
        state = saved["model_state_dict"]
        actor_prefix, normalizer_prefix = "actor.", "actor_obs_normalizer."
    elif "actor_state_dict" in saved:
        state = saved["actor_state_dict"]
        actor_prefix, normalizer_prefix = "", "obs_normalizer."
    else:
        raise ValueError(f"unknown PPO checkpoint layout: {sorted(saved)}")
    network_name = (
        "mlp"
        if any(key.startswith(actor_prefix + "mlp.") for key in state)
        else "network"
    )
    return state, actor_prefix + network_name + ".", normalizer_prefix


def load_ppo_actor(path, device="cpu", *, expected_contract, normalizer_epsilon=1e-8):
    if (
        type(normalizer_epsilon) not in (int, float)
        or not math.isfinite(normalizer_epsilon)
        or normalizer_epsilon < 0
    ):
        raise ValueError("normalizer epsilon must be finite and nonnegative")
    saved = torch.load(path, map_location=device, weights_only=False)
    state, network_prefix, normalizer_prefix = _actor_state(saved)
    weights = sorted(
        (
            (int(key[len(network_prefix) :].split(".", 1)[0]), value)
            for key, value in state.items()
            if key.startswith(network_prefix) and key.endswith(".weight")
        ),
        key=lambda item: item[0],
    )
    if len(weights) < 2:
        raise ValueError("teacher actor has no recognizable MLP")
    observation_dim = int(weights[0][1].shape[1])
    action_dim = int(weights[-1][1].shape[0])
    if (observation_dim, action_dim) != tuple(expected_contract):
        raise ValueError(
            f"teacher contract is {observation_dim}->{action_dim}, "
            f"expected {expected_contract[0]}->{expected_contract[1]}"
        )
    hidden = [int(value.shape[0]) for _, value in weights[:-1]]
    teacher = FrozenPpoTeacher(
        observation_dim,
        action_dim,
        hidden,
        nn.ELU,
        normalizer_epsilon=normalizer_epsilon,
    )
    network_state = {
        key[len(network_prefix) :]: value
        for key, value in state.items()
        if key.startswith(network_prefix)
    }
    teacher.mlp.load_state_dict(network_state)
    normalizer_state = {
        key[len(normalizer_prefix) :]: value
        for key, value in state.items()
        if key.startswith(normalizer_prefix)
    }
    if normalizer_state:
        teacher.obs_normalizer.load_state_dict(normalizer_state)
    teacher.to(device).eval().requires_grad_(False)
    return teacher
