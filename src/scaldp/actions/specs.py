"""Scope: Immutable action metric recipe; bounds math lives in actions.bounds.
Non-goals: No nested task registrations, PPO implementation or logging.
Shapes: TaskSpec observation/action contracts; recipe fields keep their shapes.
Dtype/device: Preserve simulator and tensor dtype/device.
RNG: Preserve factory, reset and step order; no extra random draws.
Gradients: Environment recipes and observations add no learner graph.
State identity: Definitions live here; historical exports preserve old lookup paths.
Configuration: Existing validated task, terrain, reward and action settings.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Mapping
from scaldp.actions.bounds import resolve_action_bounds


@dataclass(frozen=True)
class ActionRecipe:
    support: Any

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | None, action_dim: int):
        return cls(
            resolve_action_bounds(
                ((config or {}).get("diffusion") or {}).get("action_bounds"), action_dim
            )
        )

    def apply(self, env_cfg):
        from src.envs.action_metrics import configure_action_metrics

        configure_action_metrics(
            env_cfg, lower=self.support.lower, upper=self.support.upper
        )


__all__ = ["ActionRecipe"]
