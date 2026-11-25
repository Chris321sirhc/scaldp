"""Reward terms for the classic forward-run tasks (Ant and Humanoid).

Faithful port of IsaacLab's ``manager_based/classic/humanoid/mdp`` rewards,
which IsaacLab shares between Ant and Humanoid. Same funcs, different weights:

  Ant:      progress (0.5) · alive (0.5) · upright (0.1) · move_to_target (0.5)
            action_l2 (-0.005) · energy (-0.05) · joint_pos_limits (-0.001)
  Humanoid: progress (1.0) · alive (2.0) · upright (0.1) · move_to_target (0.5)
            action_l2 (-0.01) · energy (-0.005) · joint_pos_limits (-0.25)

``progress_reward`` is a potential-based (distance-to-target) term, so it is a
stateful ``ManagerTermBase`` whose ``reset`` re-seeds the potential each episode.
The gear-ratio dict for Ant is uniform (``{".*": 15.0}``), so the effort-ratio
normalization (gear / max_gear) collapses to 1.0 for every joint; the Humanoid's
gear table is genuinely per-joint.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers import ManagerTermBase
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from src.tasks.classic.mdp.observations import base_heading_proj, base_up_proj

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")


class progress_reward(ManagerTermBase):
  """Potential-based progress toward the target (IsaacLab ``progress_reward``).

  potential(t) = -||torso_xy - target_xy|| / dt, and the reward is
  potential(t) - potential(t-1), i.e. displacement toward the target per step.

  Episode boundaries need care. ``reset`` runs inside ``_reset_idx``, *before*
  mjlab's single ``sim.forward()`` refreshes derived quantities, so
  ``root_link_pos_w`` still holds the pre-teleport pose there. Seeding the
  potential from it would charge the next step a -(distance covered)/dt spike,
  which cancels the whole episode's progress in the logged return and injects a
  large one-off negative reward into training. Instead ``reset`` only *flags*
  the envs, and the next ``__call__`` seeds both potentials from the (by then
  refreshed) reset pose, yielding a zero delta for that first step.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    self._target = torch.tensor(
      cfg.params["target_pos"], device=self.device, dtype=torch.float32
    )
    self.potentials = torch.zeros(self.num_envs, device=self.device)
    self.prev_potentials = torch.zeros_like(self.potentials)
    self._needs_reseed = torch.ones(
      self.num_envs, device=self.device, dtype=torch.bool
    )

  def _potential(self, env_ids: torch.Tensor | slice) -> torch.Tensor:
    asset: Entity = self._env.scene["robot"]
    to_target = self._target - asset.data.root_link_pos_w[env_ids, :3]
    to_target[:, 2] = 0.0
    return -torch.norm(to_target, p=2, dim=-1) / self._env.step_dt

  def reset(self, env_ids: torch.Tensor | slice | None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._needs_reseed[env_ids] = True

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    target_pos: tuple[float, float, float],
    asset_cfg: SceneEntityCfg = _ROBOT,
  ) -> torch.Tensor:
    potential = self._potential(slice(None))
    # Freshly reset envs seed both buffers here -> zero progress this step.
    self.prev_potentials[:] = torch.where(
      self._needs_reseed, potential, self.potentials
    )
    self.potentials[:] = potential
    self._needs_reseed[:] = False
    return self.potentials - self.prev_potentials


def upright_posture_bonus(
  env: ManagerBasedRlEnv,
  threshold: float,
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
  """Binary bonus when the torso up-axis projection exceeds ``threshold``."""
  up_proj = base_up_proj(env, asset_cfg).squeeze(-1)
  return (up_proj > threshold).float()


def move_to_target_bonus(
  env: ManagerBasedRlEnv,
  threshold: float,
  target_pos: tuple[float, float, float],
  asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
  """Reward heading toward the target: 1 above threshold, else a smooth ramp."""
  heading_proj = base_heading_proj(env, target_pos, asset_cfg).squeeze(-1)
  return torch.where(
    heading_proj > threshold, 1.0, heading_proj / threshold
  )


def action_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Penalize the magnitude of the applied action (sum of squares)."""
  return torch.sum(torch.square(env.action_manager.action), dim=1)


class power_consumption(ManagerTermBase):
  """Electrical power proxy: sum |gear_ratio * action * joint_vel| (IsaacLab)."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    asset: Entity = env.scene["robot"]
    self._gear_ratio = _resolve_gear_ratio(asset, cfg.params["gear_ratio"], self.device)

  def __call__(
    self, env: ManagerBasedRlEnv, gear_ratio: dict[str, float]
  ) -> torch.Tensor:
    asset: Entity = env.scene["robot"]
    return torch.sum(
      torch.abs(self._gear_ratio * env.action_manager.action * asset.data.joint_vel),
      dim=-1,
    )


class joint_pos_limits_penalty_ratio(ManagerTermBase):
  """Gear-weighted soft joint-limit penalty (IsaacLab ``..._penalty_ratio``).

  Joint positions are scaled to [-1, 1] against their soft limits; the amount by
  which |scaled| exceeds ``threshold``, normalized by the width of the violation
  band ``1 - threshold``, is summed (weighted by the effort ratio). A joint
  pinned at its soft limit therefore contributes 1.0 (times its effort ratio).
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    super().__init__(env)
    asset: Entity = env.scene["robot"]
    self._gear_ratio = _resolve_gear_ratio(asset, cfg.params["gear_ratio"], self.device)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    threshold: float,
    gear_ratio: dict[str, float],
  ) -> torch.Tensor:
    asset: Entity = env.scene["robot"]
    limits = asset.data.soft_joint_pos_limits
    lower, upper = limits[..., 0], limits[..., 1]
    scaled = (2.0 * asset.data.joint_pos - upper - lower) / (upper - lower)
    violation = (scaled.abs() - threshold).clip(min=0.0) / (1.0 - threshold)
    return torch.sum(violation * self._gear_ratio, dim=-1)


def _resolve_gear_ratio(
  asset: Entity, gear_ratio: dict[str, float], device: str
) -> torch.Tensor:
  """Build a per-joint effort ratio (gear / max_gear) from a name->gear dict."""
  from mjlab.utils.lab_api.string import resolve_matching_names_values

  num_joints = len(asset.joint_names)
  gears = torch.ones(num_joints)
  index_list, _, value_list = resolve_matching_names_values(
    gear_ratio, list(asset.joint_names)
  )
  for i, v in zip(index_list, value_list):
    gears[i] = v
  gears = gears / gears.max()
  return gears.to(device=device)
