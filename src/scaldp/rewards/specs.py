"""Scope: Opt-in reward route descriptions and kernels.
Non-goals: No nested task registrations, PPO implementation or logging.
Shapes: TaskSpec observation/action contracts; recipe fields keep their shapes.
Dtype/device: Preserve simulator and tensor dtype/device.
RNG: Preserve factory, reset and step order; no extra random draws.
Gradients: Environment recipes and observations add no learner graph.
State identity: Definitions live here; historical exports preserve old lookup paths.
Configuration: Existing validated task, terrain, reward and action settings.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

import torch

from scaldp.actions.bounds import resolve_action_bounds

ACTION_RATE_SPACES = ("raw", "tanh")
_ROUTE_KEYS = frozenset({"action_rate_space"})
_HALF_WIDTHS: dict[tuple[Any, ...], torch.Tensor] = {}


def validate_reward_routes(config: Mapping[str, Any]) -> None:
    """Refuse an unknown route or space at config time, not hours into a run."""
    if "rewards" not in config:
        return
    routes = config["rewards"]
    if not isinstance(routes, Mapping):
        raise ValueError("rewards must be a mapping of opt-in reward routes")
    unknown = set(routes) - _ROUTE_KEYS
    if unknown:
        raise ValueError(
            f"unknown reward routes {sorted(unknown)}; expected {sorted(_ROUTE_KEYS)}"
        )
    space = routes.get("action_rate_space", "raw")
    if space not in ACTION_RATE_SPACES:
        raise ValueError(
            f"rewards.action_rate_space must be one of {ACTION_RATE_SPACES}, got {space!r}"
        )


def config_action_rate_half_widths(
    config: Mapping[str, Any] | None,
) -> tuple[float, ...] | None:
    """The per-joint `c` the tanh route divides by, or None on the mjlab contract."""
    if config is None:
        return None
    routes = config.get("rewards") or {}
    if routes.get("action_rate_space", "raw") != "tanh":
        return None
    bounds = resolve_action_bounds(
        (config.get("diffusion") or {}).get("action_bounds"),
        int(config["contract"]["action_dim"]),
    )
    return tuple(float(value) for value in bounds.c)


def _half_width_tensor(
    half_widths: Sequence[float], like: torch.Tensor
) -> torch.Tensor:
    # Cached per device and dtype: the term runs every environment step, and rebuilding a
    # 29-entry tensor there would copy host to device each time.
    key = (like.device, like.dtype, tuple(half_widths))
    tensor = _HALF_WIDTHS.get(key)
    if tensor is None:
        tensor = torch.tensor(tuple(half_widths), device=like.device, dtype=like.dtype)
        _HALF_WIDTHS[key] = tensor
    return tensor


def tanh_action_rate_l2(env: Any, half_widths: Sequence[float]) -> torch.Tensor:
    """`sum_j ((a_t - a_{t-1}) / c_j)**2` on the raw action, mjlab's kernel otherwise."""
    action = env.action_manager.action
    previous = env.action_manager.prev_action
    if action.shape[-1] != len(half_widths):
        raise ValueError(
            f"tanh action-rate route has {len(half_widths)} half-widths for {action.shape[-1]} actions"
        )
    return torch.sum(
        torch.square((action - previous) / _half_width_tensor(half_widths, action)),
        dim=1,
    )


def apply_action_rate_route(env_cfg: Any, half_widths: Sequence[float]) -> None:
    """Swap the task's `action_rate_l2` for the tanh-space term, keeping its weight."""
    term = env_cfg.rewards.get("action_rate_l2")
    if term is None:
        raise ValueError(
            "the tanh action-rate route needs the task's action_rate_l2 reward term"
        )
    routed = copy.deepcopy(term)
    routed.func = tanh_action_rate_l2
    routed.params = {"half_widths": tuple(float(value) for value in half_widths)}
    env_cfg.rewards["action_rate_l2"] = routed


__all__ = [
    "validate_reward_routes",
    "config_action_rate_half_widths",
    "tanh_action_rate_l2",
    "apply_action_rate_route",
]

from dataclasses import dataclass


@dataclass(frozen=True)
class RewardRecipe:
    action_rate_half_widths: tuple[float, ...] | None

    @classmethod
    def from_config(cls, config):
        return cls(config_action_rate_half_widths(config))

    def apply(self, env_cfg):
        if self.action_rate_half_widths is not None:
            apply_action_rate_route(env_cfg, self.action_rate_half_widths)


__all__.append("RewardRecipe")
