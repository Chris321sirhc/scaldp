"""Cost functions for constrained (safe) velocity locomotion.

Each function follows the standard mjlab term signature
``func(env, **params) -> torch.Tensor`` returning a **non-negative** per-step
value of shape ``(num_envs,)`` (a constraint-violation magnitude). The
``CostManager`` scales each by its ``weight`` and (by default) ``step_dt`` and
clamps to ``>= 0``; the safe-RL algorithm turns the accumulated cost into a
constraint via its own Lagrange multiplier against the term's ``cost_limit``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

# Reuse the existing, tested self-collision counter as a cost term. NOTE:
# upstream (karam_mjlab) imports this from ``mjlab.tasks.velocity.mdp.rewards``;
# we import from this fork's own rewards module (where it is defined) so the
# cost term resolves to the exact function our reward config already uses.
from src.tasks.velocity.mdp.rewards import self_collision_cost  # noqa: F401

if TYPE_CHECKING:
  from mjlab.entity import Entity
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def base_orientation_cost(
  env: "ManagerBasedRlEnv",
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Cost for tilting away from upright.

  Returns the squared magnitude of the gravity vector projected onto the base
  ``xy`` plane (``0`` when perfectly upright, growing as the robot tilts). This
  is the raw violation quantity underlying ``flat_orientation`` (which wraps it
  in an exponential reward kernel).
  """
  asset: "Entity" = env.scene[asset_cfg.name]
  projected_gravity_b = asset.data.projected_gravity_b
  return torch.sum(torch.square(projected_gravity_b[:, :2]), dim=1)
