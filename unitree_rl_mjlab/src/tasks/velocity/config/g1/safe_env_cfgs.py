"""Safe (constrained) velocity env configs for Unitree G1.

Each factory takes the plain velocity env cfg and attaches a ``costs`` config,
yielding a ``ManagerBasedSafeRlEnvCfg``. The safe-RL trainer activates the cost
manager for these; the plain mjlab trainer ignores ``costs`` (ordinary PPO).
"""

from __future__ import annotations

from mjlab.managers.scene_entity_config import SceneEntityCfg

from src.envs import ManagerBasedSafeRlEnvCfg, as_safe_rl_cfg
from src.managers.cost_manager import CostTermCfg
from src.tasks.velocity.mdp import costs as cost_mdp

from .env_cfgs import (
  unitree_g1_flat_env_cfg,
  unitree_g1_inverted_pyramid_env_cfg,
  unitree_g1_pyramid_env_cfg,
  unitree_g1_rough_env_cfg,
)


def g1_velocity_costs() -> dict[str, CostTermCfg]:
  """Cost config for G1 velocity: stay upright, and avoid self-collisions.

  Budgets (``cost_limit``) are per-episode targets and will likely need tuning.
  """
  return {
    "base_orientation": CostTermCfg(
      func=cost_mdp.base_orientation_cost,
      weight=1.0,
      cost_limit=0.25,
      params={"asset_cfg": SceneEntityCfg("robot")},
    ),
    "self_collision": CostTermCfg(
      func=cost_mdp.self_collision_cost,
      weight=1.0,
      cost_limit=0.0,
      params={"sensor_name": "self_collision", "force_threshold": 10.0},
    ),
  }


def unitree_g1_rough_safe_env_cfg(play: bool = False) -> ManagerBasedSafeRlEnvCfg:
  """G1 rough velocity cfg + cost config."""
  return as_safe_rl_cfg(unitree_g1_rough_env_cfg(play=play), g1_velocity_costs())


def unitree_g1_flat_safe_env_cfg(play: bool = False) -> ManagerBasedSafeRlEnvCfg:
  """G1 flat velocity cfg + cost config."""
  return as_safe_rl_cfg(unitree_g1_flat_env_cfg(play=play), g1_velocity_costs())


def unitree_g1_pyramid_safe_env_cfg(play: bool = False) -> ManagerBasedSafeRlEnvCfg:
  """G1 regular-pyramid velocity cfg + cost config."""
  return as_safe_rl_cfg(unitree_g1_pyramid_env_cfg(play=play), g1_velocity_costs())


def unitree_g1_inverted_pyramid_safe_env_cfg(
  play: bool = False,
) -> ManagerBasedSafeRlEnvCfg:
  """G1 inverted-pyramid velocity cfg + cost config."""
  return as_safe_rl_cfg(
    unitree_g1_inverted_pyramid_env_cfg(play=play), g1_velocity_costs()
  )
