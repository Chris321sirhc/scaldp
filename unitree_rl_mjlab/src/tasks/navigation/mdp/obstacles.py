"""Obstacle management for the navigation-with-obstacles task.

Provides MjSpec factory, event/observation/reward/termination functions
for a set of free-floating box obstacles that are randomly re-placed at
each episode reset.
"""

from __future__ import annotations

import functools
import math
from typing import TYPE_CHECKING

import mujoco
import torch

from mjlab.entity import EntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


# ---------------------------------------------------------------------------
# Scene entity
# ---------------------------------------------------------------------------

def get_box_obstacle_spec(
    width: float = 0.5,
    length: float = 0.5,
    height: float = 0.8,
) -> mujoco.MjSpec:
    """Return a MuJoCo spec for a single free-floating box obstacle."""
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="obstacle")
    body.add_freejoint(name="obstacle_joint")
    body.add_geom(
        name="obstacle_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=(width / 2, length / 2, height / 2),
        mass=1000.0,  # heavy so physics doesn't drift it
        rgba=(0.85, 0.35, 0.1, 1.0),
    )
    return spec


def make_obstacle_entity_cfg(
    width: float = 0.5,
    length: float = 0.5,
    height: float = 0.8,
) -> EntityCfg:
    return EntityCfg(
        spec_fn=functools.partial(
            get_box_obstacle_spec,
            width=width,
            length=length,
            height=height,
        )
    )


# ---------------------------------------------------------------------------
# Event: reset obstacle positions
# ---------------------------------------------------------------------------

def reset_obstacles(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    *,
    num_obstacles: int,
    obstacle_height: float = 0.8,
    min_dist: float = 1.5,
    max_dist: float = 3.5,
    obstacle_name_prefix: str = "obstacle",
) -> None:
    """Randomly place obstacles in a ring around each environment origin.

    Obstacles are spread at roughly equal angular spacing (with per-obstacle
    random jitter) and at a random radius in [min_dist, max_dist].
    """
    n = len(env_ids)
    device = env.device
    half_h = obstacle_height / 2.0

    base_angles = torch.linspace(0.0, 2 * math.pi, num_obstacles + 1, device=device)[
        :num_obstacles
    ]
    angle_jitter = (torch.rand(n, num_obstacles, device=device) - 0.5) * (
        2 * math.pi / num_obstacles
    )
    radii = min_dist + torch.rand(n, num_obstacles, device=device) * (
        max_dist - min_dist
    )

    env_origins = env.scene.env_origins[env_ids]  # (n, 3)

    for i in range(num_obstacles):
        angles = base_angles[i] + angle_jitter[:, i]  # (n,)
        x = env_origins[:, 0] + radii[:, i] * torch.cos(angles)
        y = env_origins[:, 1] + radii[:, i] * torch.sin(angles)
        z = env_origins[:, 2] + half_h

        state = torch.zeros(n, 13, device=device)
        state[:, 0] = x
        state[:, 1] = y
        state[:, 2] = z
        state[:, 3] = 1.0  # quaternion w (identity rotation)

        env.scene[f"{obstacle_name_prefix}_{i}"].write_root_state_to_sim(
            state, env_ids=env_ids
        )


# ---------------------------------------------------------------------------
# Observation: nearest obstacle positions in robot body frame
# ---------------------------------------------------------------------------

def nearest_obstacle_positions(
    env: ManagerBasedRlEnv,
    *,
    num_obstacles: int,
    max_sense_dist: float = 5.0,
    obstacle_name_prefix: str = "obstacle",
) -> torch.Tensor:
    """Return obstacle relative positions (dx, dy) in robot body frame, sorted by distance.

    Obstacles beyond max_sense_dist are clamped to that distance (direction
    preserved) so the policy always sees a bounded signal.

    Output shape: (num_envs, num_obstacles * 2).
    """
    robot = env.scene["robot"]
    robot_pos = robot.data.root_link_pos_w[:, :2]   # (N, 2)
    heading = robot.data.heading_w                    # (N,)
    cos_h = torch.cos(heading)
    sin_h = torch.sin(heading)

    # Stack all obstacle world positions: (N, K, 2)
    obs_pos_w = torch.stack(
        [
            env.scene[f"{obstacle_name_prefix}_{i}"].data.root_link_pos_w[:, :2]
            for i in range(num_obstacles)
        ],
        dim=1,
    )

    # Relative displacement in world frame: (N, K, 2)
    rel_w = obs_pos_w - robot_pos.unsqueeze(1)

    # Rotate to robot body frame (yaw only)
    dx_w, dy_w = rel_w[:, :, 0], rel_w[:, :, 1]
    dx_b = cos_h.unsqueeze(1) * dx_w + sin_h.unsqueeze(1) * dy_w
    dy_b = -sin_h.unsqueeze(1) * dx_w + cos_h.unsqueeze(1) * dy_w
    rel_b = torch.stack([dx_b, dy_b], dim=-1)  # (N, K, 2)

    # Sort by distance (nearest first)
    dists = torch.norm(rel_w, dim=-1)  # (N, K)
    order = torch.argsort(dists, dim=-1)
    idx = order.unsqueeze(-1).expand(-1, -1, 2)
    rel_b = torch.gather(rel_b, 1, idx)
    dists = torch.gather(dists, 1, order)

    # Clamp far obstacles: preserve direction, cap magnitude at max_sense_dist
    safe_dists = dists.clamp(min=1e-6)
    rel_b = torch.where(
        (dists > max_sense_dist).unsqueeze(-1),
        rel_b / safe_dists.unsqueeze(-1) * max_sense_dist,
        rel_b,
    )

    return rel_b.reshape(env.num_envs, num_obstacles * 2)


# ---------------------------------------------------------------------------
# Reward: smooth proximity penalty
# ---------------------------------------------------------------------------

def obstacle_proximity_penalty(
    env: ManagerBasedRlEnv,
    *,
    num_obstacles: int,
    sigma: float = 1.0,
    obstacle_name_prefix: str = "obstacle",
) -> torch.Tensor:
    """Sum of exp(-dist/sigma) over all obstacles — penalises proximity smoothly."""
    robot_pos = env.scene["robot"].data.root_link_pos_w[:, :2]
    penalty = torch.zeros(env.num_envs, device=env.device)
    for i in range(num_obstacles):
        obs_pos = env.scene[f"{obstacle_name_prefix}_{i}"].data.root_link_pos_w[:, :2]
        dist = torch.norm(robot_pos - obs_pos, dim=-1)
        penalty += torch.exp(-dist / sigma)
    return penalty


# ---------------------------------------------------------------------------
# Termination: collision detection
# ---------------------------------------------------------------------------

def obstacle_collision(
    env: ManagerBasedRlEnv,
    *,
    num_obstacles: int,
    collision_radius: float = 0.45,
    obstacle_name_prefix: str = "obstacle",
) -> torch.Tensor:
    """True when the robot centre is within collision_radius of any obstacle centre."""
    robot_pos = env.scene["robot"].data.root_link_pos_w[:, :2]
    hit = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for i in range(num_obstacles):
        obs_pos = env.scene[f"{obstacle_name_prefix}_{i}"].data.root_link_pos_w[:, :2]
        hit |= torch.norm(robot_pos - obs_pos, dim=-1) < collision_radius
    return hit
