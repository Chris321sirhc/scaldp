"""Pose2D command generator for navigation tasks."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import matrix_from_quat, wrap_to_pi

if TYPE_CHECKING:
  import viser

  from mjlab.envs.manager_based_rl_env import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer


class Pose2dCommand(CommandTerm):
  """Generate random 2D pose goals (x, y, heading) for navigation."""

  cfg: Pose2dCommandCfg

  def __init__(self, cfg: Pose2dCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.robot: Entity = env.scene[cfg.entity_name]

    # Optional: draw goals from precomputed clear flat patches on the terrain
    # (guaranteed off-obstacle), instead of a uniform box that can land goals
    # on/against obstacles. Falls back to uniform sampling if not configured.
    self._goal_patches: torch.Tensor | None = None
    self._terrain = None
    if cfg.flat_patch_name is not None:
      terrain = getattr(env.scene, "terrain", None)
      patches = getattr(terrain, "flat_patches", None) if terrain is not None else None
      if patches and cfg.flat_patch_name in patches:
        # (num_rows, num_cols, num_patches, 3) world-frame positions.
        self._goal_patches = patches[cfg.flat_patch_name]
        self._terrain = terrain
      else:
        raise ValueError(
          f"flat_patch_name='{cfg.flat_patch_name}' not found in terrain "
          f"flat_patches (available: {list(patches) if patches else []})."
        )

    # World-frame targets.
    self._goal_pos_w = torch.zeros(self.num_envs, 2, device=self.device)
    self._goal_heading_w = torch.zeros(self.num_envs, device=self.device)

    # Body-frame relative command (what the policy sees).
    self._pose_command_b = torch.zeros(self.num_envs, 3, device=self.device)

    self.metrics["distance_to_goal"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["heading_error"] = torch.zeros(self.num_envs, device=self.device)
    # Goal-reaching success: fraction of the episode the robot is within the
    # success radius of the goal (at_goal = position only; at_goal_pose also
    # requires the heading to be aligned). Logged as Metrics/pose/at_goal[_pose];
    # an honest measure of navigation quality (unlike reward, which pays out for
    # merely hovering near the goal).
    self.metrics["at_goal"] = torch.zeros(self.num_envs, device=self.device)
    self.metrics["at_goal_pose"] = torch.zeros(self.num_envs, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    return self._pose_command_b

  def _update_metrics(self) -> None:
    distance = torch.norm(self._pose_command_b[:, :2], dim=-1)
    heading_err = torch.abs(self._pose_command_b[:, 2])
    steps_per_episode = max(
      self.cfg.resampling_time_range[1] / self._env.step_dt, 1.0
    )
    self.metrics["distance_to_goal"] += distance / steps_per_episode
    self.metrics["heading_error"] += heading_err / steps_per_episode
    at_goal = (distance < self.cfg.success_threshold).float()
    at_goal_pose = at_goal * (
      heading_err < self.cfg.heading_success_threshold
    ).float()
    self.metrics["at_goal"] += at_goal / steps_per_episode
    self.metrics["at_goal_pose"] += at_goal_pose / steps_per_episode

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    r = torch.empty(len(env_ids), device=self.device)

    if self._goal_patches is not None:
      # Draw each goal from a random clear flat patch on the env's own terrain
      # tile (guaranteed >=patch_radius from any obstacle), so goals never spawn
      # on/against an obstacle and collision-free reaching is feasible. The env's
      # tile is (terrain_levels, terrain_types); patches are world-frame.
      rows = self._terrain.terrain_levels[env_ids]
      cols = self._terrain.terrain_types[env_ids]
      n_patches = self._goal_patches.shape[2]
      pidx = torch.randint(0, n_patches, (len(env_ids),), device=self.device)
      chosen = self._goal_patches[rows, cols, pidx]  # (len(env_ids), 3)
      self._goal_pos_w[env_ids] = chosen[:, :2]
    else:
      # Uniform-box fallback. Anchor goals to the environment origin (where the
      # robot spawns and the obstacle ring is centred), NOT the robot's live
      # world position. At a reset the robot-state buffer can still hold a
      # pre-reset / near-zero position while each robot actually sits at its
      # env-grid origin (tens of metres away on a multi-env terrain), which
      # placed goals ~20-80m from the robot -- impossible to reach, so the policy
      # never learned to navigate. The episode length ~ the resample period, so
      # the robot is at its origin when goals are (re)sampled; anchoring to
      # env_origins is both correct and robust to reset ordering.
      origin = self._env.scene.env_origins[env_ids, :2]
      self._goal_pos_w[env_ids, 0] = origin[:, 0] + r.uniform_(*self.cfg.ranges.pos_x)
      self._goal_pos_w[env_ids, 1] = origin[:, 1] + r.uniform_(*self.cfg.ranges.pos_y)

    self._goal_heading_w[env_ids] = r.uniform_(*self.cfg.ranges.heading)

  def _update_command(self) -> None:
    # Compute relative position in body frame.
    robot_pos_w = self.robot.data.root_link_pos_w[:, :2]
    robot_quat_w = self.robot.data.root_link_quat_w
    heading_w = self.robot.data.heading_w

    # World-frame displacement.
    delta_pos_w = self._goal_pos_w - robot_pos_w  # (N, 2)

    # Rotate to body frame using yaw.
    cos_yaw = torch.cos(heading_w)
    sin_yaw = torch.sin(heading_w)
    self._pose_command_b[:, 0] = cos_yaw * delta_pos_w[:, 0] + sin_yaw * delta_pos_w[:, 1]
    self._pose_command_b[:, 1] = -sin_yaw * delta_pos_w[:, 0] + cos_yaw * delta_pos_w[:, 1]

    # Heading error.
    self._pose_command_b[:, 2] = wrap_to_pi(self._goal_heading_w - heading_w)

  # Visualization.

  def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
    env_indices = visualizer.get_env_indices(self.num_envs)
    if not env_indices:
      return

    # Fetch the velocity command being sent to the low-level policy.
    # Falls back gracefully if the action term is not present.
    vel_cmd_np: np.ndarray | None = None
    try:
      from src.tasks.navigation.mdp.pre_trained_policy_action import PreTrainedPolicyAction
      for term in self._env.action_manager._terms.values():
        if isinstance(term, PreTrainedPolicyAction):
          vel_cmd_np = term._velocity_command.cpu().numpy()
          break
    except Exception:
      pass

    goals = self._goal_pos_w.cpu().numpy()
    goal_headings = self._goal_heading_w.cpu().numpy()
    base_pos_ws = self.robot.data.root_link_pos_w.cpu().numpy()
    base_mat_ws = matrix_from_quat(self.robot.data.root_link_quat_w).cpu().numpy()
    lin_vel_bs = self.robot.data.root_link_lin_vel_b.cpu().numpy()
    ang_vel_bs = self.robot.data.root_link_ang_vel_b.cpu().numpy()

    scale = 0.5
    z_offset = 0.2   # same default as UniformVelocityCommand.VizCfg

    for batch in env_indices:
      base_pos_w = base_pos_ws[batch]
      base_mat_w = base_mat_ws[batch]
      goal_xy = goals[batch]
      goal_z = base_pos_w[2]
      lin_vel_b = lin_vel_bs[batch]
      ang_vel_b = ang_vel_bs[batch]

      if np.linalg.norm(base_pos_w) < 1e-6:
        continue

      def local_to_world(vec: np.ndarray) -> np.ndarray:
        return base_pos_w + base_mat_w @ vec

      # --- Velocity arrows on the robot (identical to UniformVelocityCommand style) ---
      if vel_cmd_np is not None:
        cmd = vel_cmd_np[batch]   # [vx, vy, yaw_rate]

        origin = local_to_world(np.array([0.0, 0.0, z_offset]) * scale)

        # Commanded linear velocity — blue.
        cmd_lin_end = local_to_world(
          (np.array([0.0, 0.0, z_offset]) + np.array([cmd[0], cmd[1], 0.0])) * scale
        )
        visualizer.add_arrow(origin, cmd_lin_end, color=(0.2, 0.2, 0.6, 0.6), width=0.015)

        # Commanded angular velocity — green.
        cmd_ang_end = local_to_world(
          (np.array([0.0, 0.0, z_offset]) + np.array([0.0, 0.0, cmd[2]])) * scale
        )
        visualizer.add_arrow(origin, cmd_ang_end, color=(0.2, 0.6, 0.2, 0.6), width=0.015)

        # Actual linear velocity — cyan.
        act_lin_end = local_to_world(
          (np.array([0.0, 0.0, z_offset]) + np.array([lin_vel_b[0], lin_vel_b[1], 0.0])) * scale
        )
        visualizer.add_arrow(origin, act_lin_end, color=(0.0, 0.6, 1.0, 0.7), width=0.015)

        # Actual angular velocity — light green.
        act_ang_end = local_to_world(
          (np.array([0.0, 0.0, z_offset]) + np.array([0.0, 0.0, ang_vel_b[2]])) * scale
        )
        visualizer.add_arrow(origin, act_ang_end, color=(0.0, 1.0, 0.4, 0.7), width=0.015)

      # --- Goal marker in the world ---
      goal_pos = np.array([goal_xy[0], goal_xy[1], goal_z + 0.05])
      visualizer.add_sphere(goal_pos, radius=0.12, color=(0.2, 0.8, 0.2, 0.8))

      heading = goal_headings[batch]
      heading_end = goal_pos + np.array([
        0.6 * math.cos(heading), 0.6 * math.sin(heading), 0.0,
      ])
      visualizer.add_arrow(goal_pos, heading_end, color=(0.9, 0.5, 0.1, 0.9), width=0.02)

  # GUI.

  def create_gui(
    self,
    name: str,
    server: "viser.ViserServer",
    get_env_idx: Callable[[], int],
  ) -> None:
    pass


@dataclass(kw_only=True)
class Pose2dCommandCfg(CommandTermCfg):
  """Configuration for the 2D pose command generator."""

  entity_name: str

  @dataclass
  class Ranges:
    pos_x: tuple[float, float] = (-3.0, 3.0)
    pos_y: tuple[float, float] = (-3.0, 3.0)
    heading: tuple[float, float] = (-math.pi, math.pi)

  ranges: Ranges = field(default_factory=Ranges)

  # If set, sample goal positions from this named set of precomputed clear flat
  # patches on the terrain (off-obstacle, with clearance), instead of the uniform
  # box in ``ranges`` (which can place goals on/against obstacles, forcing
  # unavoidable collisions). The heading is still sampled uniformly from
  # ``ranges.heading``. Requires the terrain to define matching flat_patch_sampling.
  flat_patch_name: str | None = None

  debug_vis: bool = True

  # Goal-reaching ("success") thresholds for the at_goal metrics. A goal counts
  # as reached when the robot is within success_threshold metres of it (and,
  # for the full-pose metric, within heading_success_threshold radians).
  success_threshold: float = 0.5
  heading_success_threshold: float = math.radians(30.0)

  def build(self, env: ManagerBasedRlEnv) -> Pose2dCommand:
    return Pose2dCommand(self, env)
