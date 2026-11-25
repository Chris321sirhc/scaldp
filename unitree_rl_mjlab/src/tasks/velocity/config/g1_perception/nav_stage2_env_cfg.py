"""True 50 Hz direct-joint environment for G11 Navigation Stage 2.

Stage 1 advances a hierarchical action term at 5 Hz.  Stage 2 must instead expose
the walker's raw 29-D joint action at every 50 Hz low-level tick.  This factory
keeps the navigation terrain, pose command, terminations, and high-level ``actor``
observation, but replaces the hierarchical action with the G1 joint-position term.

The deployable ``state`` is 98-D and ordered as:
``ang_vel(3), gravity(3), relative_goal(3), phase(2), joint_pos(29),
joint_vel(29), previous_raw_action(29)``.  In other words, it is the 95-D
command-free locomotion proprioception plus the 3-D relative navigation goal.
"""

from __future__ import annotations

import copy
import torch

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from src.assets.robots import G1_ACTION_SCALE
from src.tasks.navigation import mdp as navigation_mdp
from src.tasks.velocity import mdp as velocity_mdp

from .nav_collect_env_cfg import nav_collect_env_cfg

STATE_DIM = 98
ACTION_DIM = 29
FPS = 50
HIGH_LEVEL_HOLD_TICKS = 10
_DEPTH_LATENCY_TICKS = 7


def navigation_gait_phase(env, period: float = 0.6) -> torch.Tensor:
  """Deployable sin/cos clock, independent of the privileged teacher command."""
  phase = (env.episode_length_buf * env.step_dt) % period / period
  return torch.stack(
    (torch.sin(phase * 2.0 * torch.pi), torch.cos(phase * 2.0 * torch.pi)), dim=-1
  )


def nav_stage2_env_cfg(
  terrain: str,
  *,
  play: bool = False,
  episode_length_s: float = 12.0,
  nconmax: int | None = 512,
  passive_leg_collision_sensor: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Build the synchronized 50 Hz Stage-2 collection/evaluation environment."""
  # The walker path is irrelevant after replacing the hierarchical action.  The
  # factory is still the authority for the exact navigation terrain and command.
  cfg = nav_collect_env_cfg(
    terrain,
    play=play,
    episode_length_s=episode_length_s,
    nconmax=nconmax,
    passive_leg_collision_sensor=passive_leg_collision_sensor,
  )
  # Preserve the deployable 9-D Stage-1 input for the accepted high-level DP that
  # generates offline Stage-2 demonstrations. It excludes the obstacle scan.
  cfg.observations["stage1_state"] = copy.deepcopy(cfg.observations["state"])
  cfg.observations["stage1_camera"] = copy.deepcopy(cfg.observations["camera"])
  stage1_camera_term = cfg.observations["stage1_camera"].terms["front_depth"]
  stage1_camera_term.delay_min_lag = HIGH_LEVEL_HOLD_TICKS
  stage1_camera_term.delay_max_lag = HIGH_LEVEL_HOLD_TICKS
  cfg.decimation = 4  # 0.005 s physics × 4 = 50 Hz control.
  cfg.actions = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      scale=G1_ACTION_SCALE,
      use_default_offset=True,
    )
  }
  cfg.observations["state"] = ObservationGroupCfg(
    terms={
      "base_ang_vel": ObservationTermCfg(
        func=velocity_mdp.builtin_sensor,
        params={"sensor_name": "robot/imu_ang_vel"},
      ),
      "projected_gravity": ObservationTermCfg(func=velocity_mdp.projected_gravity),
      "pose_command": ObservationTermCfg(
        func=navigation_mdp.generated_commands,
        params={"command_name": "pose"},
      ),
      "phase": ObservationTermCfg(func=navigation_gait_phase, params={"period": 0.6}),
      "joint_pos": ObservationTermCfg(func=velocity_mdp.joint_pos_rel),
      "joint_vel": ObservationTermCfg(func=velocity_mdp.joint_vel_rel),
      "actions": ObservationTermCfg(func=velocity_mdp.last_action),
    },
    concatenate_terms=True,
    enable_corruption=False,
    history_length=1,
  )
  camera_term = cfg.observations["camera"].terms["front_depth"]
  camera_term.delay_min_lag = _DEPTH_LATENCY_TICKS
  camera_term.delay_max_lag = _DEPTH_LATENCY_TICKS
  return cfg
