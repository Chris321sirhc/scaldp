"""Cost functions for constrained (safe) navigation.

Same signature as reward/termination terms: ``func(env, **params) -> (num_envs,)``
returning a non-negative per-step value.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.envs.mdp import bad_orientation
from mjlab.managers.scene_entity_config import SceneEntityCfg

# Reuse mjlab's tested force-threshold contact counter. Against an
# ``obstacle_collision`` contact sensor (robot leg links vs. terrain) it counts
# substeps where the robot pushes into an obstacle above ``force_threshold``.
from mjlab.tasks.velocity.mdp.rewards import (  # noqa: F401
  self_collision_cost as obstacle_collision_cost,
)

if TYPE_CHECKING:
  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def fall_cost(
  env: "ManagerBasedRlEnv",
  limit_angle: float,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Cost of 1.0 on steps where the robot has fallen over.

  Uses the same condition as the ``fell_over`` termination
  (``bad_orientation``: base tilt beyond ``limit_angle``), so the cost is
  incurred on exactly the step the fall-termination fires. Pair with
  ``cost_limit=0.0`` to forbid falling. Use the cost manager with
  ``scale_costs_by_dt=False`` so a fall contributes a clean ``1.0`` (a discrete
  event) rather than a dt-scaled fraction.
  """
  return bad_orientation(env, limit_angle=limit_angle, asset_cfg=asset_cfg).float()


def velocity_command_limit_cost(
  env: "ManagerBasedRlEnv",
  max_lin_speed: float,
  max_ang_speed: float,
  action_name: str = "nav_policy",
) -> torch.Tensor:
  """Cost for driving the frozen walker outside its trained velocity range.

  The high-level nav policy samples an UNCONSTRAINED Gaussian action that is
  scaled into a ``(vx, vy, yaw)`` velocity command for the frozen low-level
  walker (see ``PreTrainedPolicyAction``). The walker was trained only on
  ``vx in [0, 1.0] m/s`` and ``yaw in [-1, 1] rad/s``; when the high-level
  policy commands a larger speed than that, the walker is pushed out of
  distribution and collapses (the root cause of the bad run -- the sampled
  action was too big for the low-level action space).

  This returns, per env, the amount by which the commanded planar speed and yaw
  rate EXCEED the limits (0 when the command is in range). Paired with
  ``cost_limit=0.0`` it forms a hard speed limit: because the policy directly
  controls the command, keeping cost at 0 is always feasible, so the multiplier
  decays once the policy learns to command in-range speeds (unlike the collision
  cost, this constraint cannot be made infeasible by the environment).
  """
  # Find the hierarchical action term (lazy import avoids a circular import at
  # module load; mirrors the lookup in commands.py's debug viz).
  from src.tasks.navigation.mdp.pre_trained_policy_action import PreTrainedPolicyAction

  vel_cmd: torch.Tensor | None = None
  term = env.action_manager._terms.get(action_name)
  if isinstance(term, PreTrainedPolicyAction):
    vel_cmd = term._velocity_command
  else:
    for t in env.action_manager._terms.values():
      if isinstance(t, PreTrainedPolicyAction):
        vel_cmd = t._velocity_command
        break
  if vel_cmd is None:
    raise ValueError(
      "velocity_command_limit_cost: no PreTrainedPolicyAction term found in the "
      f"action manager (looked for '{action_name}')."
    )

  lin_speed = torch.norm(vel_cmd[:, :2], dim=-1)
  ang_speed = torch.abs(vel_cmd[:, 2])
  lin_excess = (lin_speed - max_lin_speed).clamp(min=0.0)
  ang_excess = (ang_speed - max_ang_speed).clamp(min=0.0)
  return lin_excess + ang_excess
