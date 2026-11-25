"""Navigation task configuration.

This module provides a factory function to create a base navigation task config.
The navigation task uses a pretrained velocity policy as a low-level controller
and trains a high-level policy to reach 2D pose goals.
"""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

from src.tasks.navigation.mdp.commands import Pose2dCommandCfg
import src.tasks.navigation.mdp as mdp


def make_navigation_env_cfg() -> ManagerBasedRlEnvCfg:
  """Create base navigation task configuration."""

  ##
  # Observations
  ##

  actor_terms = {
    "base_lin_vel": ObservationTermCfg(
      func=mdp.builtin_sensor,
      params={"sensor_name": "robot/imu_lin_vel"},
    ),
    "projected_gravity": ObservationTermCfg(
      func=mdp.projected_gravity,
    ),
    "pose_command": ObservationTermCfg(
      func=mdp.generated_commands,
      params={"command_name": "pose"},
    ),
  }

  observations = {
    "actor": ObservationGroupCfg(
      terms=actor_terms,
      concatenate_terms=True,
      enable_corruption=False,
      history_length=1,
    ),
    "critic": ObservationGroupCfg(
      terms={**actor_terms},
      concatenate_terms=True,
      enable_corruption=False,
      history_length=1,
    ),
  }

  ##
  # Actions — set per-robot (PreTrainedPolicyActionCfg)
  ##

  actions = {}  # Must be set by robot-specific config.

  ##
  # Commands
  ##

  commands: dict[str, CommandTermCfg] = {
    "pose": Pose2dCommandCfg(
      entity_name="robot",
      resampling_time_range=(12.0, 12.0),
      debug_vis=True,
      ranges=Pose2dCommandCfg.Ranges(
        pos_x=(-2.5, 2.5),
        pos_y=(-2.5, 2.5),
        heading=(-math.pi, math.pi),
      ),
    ),
  }

  ##
  # Events
  ##

  events = {
    "reset_base": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {
          "x": (-0.5, 0.5),
          "y": (-0.5, 0.5),
          "z": (0.0, 0.0),
          "yaw": (-math.pi, math.pi),
        },
        "velocity_range": {},
      },
    ),
    "reset_robot_joints": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-0.0, 0.0),
        "velocity_range": (-0.0, 0.0),
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      },
    ),
  }

  ##
  # Rewards
  ##

  # IsaacLab navigation reward baseline (manager_based/navigation/config/anymal_c):
  # two EQUAL tanh position terms -- coarse (std 2.0) carries the approach
  # gradient, fine (std 0.2) is a near-goal settle bonus -- a small heading
  # penalty, and a STRONG termination penalty. The termination penalty is
  # IsaacLab's mechanism for keeping the high-level command sane: it uses no
  # command clip/scale/cost, so the only thing discouraging velocities that topple
  # the robot is the large penalty paid when the robot falls. (Equal 0.5/0.5
  # weights are why std 0.2 is safe here -- run #12's tight-fine failure happened
  # when the fine term had weight 3.0 and dominated the approach.)
  rewards = {
    "position_tracking_coarse": RewardTermCfg(
      func=mdp.position_command_error_tanh,
      weight=0.5,
      params={"command_name": "pose", "sigma": 2.0},
    ),
    "position_tracking_fine": RewardTermCfg(
      func=mdp.position_command_error_tanh,
      weight=0.5,
      params={"command_name": "pose", "sigma": 0.2},
    ),
    "heading_tracking": RewardTermCfg(
      func=mdp.heading_command_error_abs,
      weight=-0.2,
      params={"command_name": "pose"},
    ),
    "is_terminated": RewardTermCfg(func=mdp.is_terminated, weight=-400.0),
  }

  ##
  # Terminations
  ##

  terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "fell_over": TerminationTermCfg(
      func=mdp.bad_orientation,
      params={"limit_angle": math.radians(70.0)},
    ),
  }

  ##
  # Assemble and return
  ##

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(
        terrain_type="plane",
        terrain_generator=None,
      ),
      num_envs=1,
      extent=2.5,
    ),
    observations=observations,
    actions=actions,
    commands=commands,
    events=events,
    rewards=rewards,
    terminations=terminations,
    curriculum={},
    metrics={},
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="",  # Set per-robot.
      distance=5.0,
      elevation=-10.0,
      azimuth=90.0,
    ),
    sim=SimulationCfg(
      njmax=300,
      mujoco=MujocoCfg(
        timestep=0.005,
        iterations=10,
        ls_iterations=20,
        ccd_iterations=50,
      ),
    ),
    # High-level control rate: hold each velocity command for decimation physics
    # steps (0.005s * 40 = 0.2s), matching IsaacLab's navigation cadence
    # (decimation = low_level_decimation(4) * 10). The frozen walker re-infers
    # every low_level_decimation(4) steps, so it runs 10 times per high-level
    # command -- giving it time to respond to a stable, held command instead of a
    # jittery one that changes every few steps (a fast-changing command is more
    # likely to destabilise the walker).
    decimation=40,
    episode_length_s=12.0,
  )
