"""Observation terms for the classic Ant forward-run task.

Faithful port of IsaacLab's ``manager_based/classic/humanoid/mdp`` observations:
target-relative heading/angle and up projection are what let the policy know
which way to run. All quantities derive from the torso pose in the world frame.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import euler_xyz_from_quat, normalize, quat_apply, wrap_to_pi

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")


def _to_target(
  env: ManagerBasedRlEnv,
  target_pos: tuple[float, float, float],
  asset: Entity,
) -> torch.Tensor:
  target = torch.tensor(target_pos, device=env.device, dtype=torch.float32)
  to_target = target - asset.data.root_link_pos_w[:, :3]
  to_target[:, 2] = 0.0
  return to_target


def base_height(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.root_link_pos_w[:, 2:3]


def base_yaw_roll(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  roll, _, yaw = euler_xyz_from_quat(asset.data.root_link_quat_w)
  return torch.cat([wrap_to_pi(yaw).unsqueeze(-1), wrap_to_pi(roll).unsqueeze(-1)], dim=-1)


def base_up_proj(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  """Cosine between the torso up-axis and world up (1 when upright)."""
  asset: Entity = env.scene[asset_cfg.name]
  return (-asset.data.projected_gravity_b)[:, 2:3]


def base_heading_proj(
  env: ManagerBasedRlEnv,
  target_pos: tuple[float, float, float] = (1000.0, 0.0, 0.0),
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
  """Projection of the torso forward axis onto the (unit) direction to target."""
  asset: Entity = env.scene[asset_cfg.name]
  to_target = normalize(_to_target(env, target_pos, asset))
  forward = torch.tensor(
    (1.0, 0.0, 0.0), device=env.device, dtype=torch.float32
  ).expand(env.num_envs, 3)
  heading_vec = quat_apply(asset.data.root_link_quat_w, forward)
  return torch.sum(heading_vec * to_target, dim=-1, keepdim=True)


def base_angle_to_target(
  env: ManagerBasedRlEnv,
  target_pos: tuple[float, float, float] = (1000.0, 0.0, 0.0),
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
  """Signed heading error (rad) between torso yaw and the bearing to target."""
  asset: Entity = env.scene[asset_cfg.name]
  to_target = _to_target(env, target_pos, asset)
  walk_target_angle = torch.atan2(to_target[:, 1], to_target[:, 0])
  _, _, yaw = euler_xyz_from_quat(asset.data.root_link_quat_w)
  return wrap_to_pi(walk_target_angle - yaw).unsqueeze(-1)


def joint_pos_norm(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
  """Joint positions scaled to [-1, 1] against their soft limits."""
  asset: Entity = env.scene[asset_cfg.name]
  limits = asset.data.soft_joint_pos_limits
  lower, upper = limits[..., 0], limits[..., 1]
  return (2.0 * asset.data.joint_pos - upper - lower) / (upper - lower)


def feet_body_forces(
  env: ManagerBasedRlEnv, sensor_name: str = "feet_forces"
) -> torch.Tensor:
  """Log-scaled net contact force on each foot vs. the terrain (12 dims)."""
  sensor: ContactSensor = env.scene[sensor_name]
  forces = sensor.data.force
  assert forces is not None
  forces_flat = forces.flatten(start_dim=1)
  return torch.sign(forces_flat) * torch.log1p(torch.abs(forces_flat))
