"""Reward functions for the navigation task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def position_command_error_tanh(
  env: ManagerBasedRlEnv, command_name: str, sigma: float
) -> torch.Tensor:
  """Reward for approaching the goal position: 1 - tanh(distance / sigma)."""
  cmd = env.command_manager.get_command(command_name)
  distance = torch.norm(cmd[:, :2], dim=-1)
  return 1.0 - torch.tanh(distance / sigma)


def moving_toward_goal(
  env: ManagerBasedRlEnv,
  command_name: str,
  max_speed: float = 1.0,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  """Dense reward: base-frame velocity projected onto the goal direction.

  Rewards *closing* the distance to the goal each step (clamped at ``max_speed``
  m/s), a much denser gradient than ``position_command_error_tanh`` -- which
  saturates ~1m from the goal, so the policy approaches then hovers without
  settling (low at_goal). The pose command is already in the robot's base frame
  (x forward, y left), matching the base-frame linear velocity. Velocity *away*
  from the goal (overshoot / circling) gives a negative projection, discouraging
  the hovering/orbiting behaviour seen with proximity-only rewards.
  """
  cmd = env.command_manager.get_command(command_name)  # base frame: [fwd, lat, heading]
  goal_vec = cmd[:, :2]
  goal_dir = goal_vec / torch.norm(goal_vec, dim=-1, keepdim=True).clamp(min=1e-3)
  asset = env.scene[asset_cfg.name]
  vel_b = asset.data.root_link_lin_vel_b[:, :2]
  toward = torch.sum(vel_b * goal_dir, dim=-1)
  return torch.clamp(toward, max=max_speed)


def heading_command_error_abs(
  env: ManagerBasedRlEnv, command_name: str
) -> torch.Tensor:
  """Penalty for heading error: |heading_error|."""
  cmd = env.command_manager.get_command(command_name)
  return torch.abs(cmd[:, 2])


def action_regularization(
  env: ManagerBasedRlEnv, action_name: str
) -> torch.Tensor:
  """L2 penalty on raw (pre-scale) high-level policy actions.

  Discourages the policy from outputting large values that would push the
  scaled velocity command out of the low-level policy's training distribution.
  Use with a small negative weight (e.g. -0.01).
  """
  from src.tasks.navigation.mdp.pre_trained_policy_action import PreTrainedPolicyAction
  term = env.action_manager._terms.get(action_name)
  if term is None or not isinstance(term, PreTrainedPolicyAction):
    return torch.zeros(env.num_envs, device=env.device)
  return torch.sum(term._raw_actions ** 2, dim=-1)
