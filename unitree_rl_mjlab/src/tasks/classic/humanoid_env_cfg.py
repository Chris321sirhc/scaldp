"""Classic Humanoid forward-run task configuration (faithful IsaacLab port).

Mirrors IsaacLab's ``manager_based/classic/humanoid`` env: the classic
forward-run objective with a potential-based progress reward, target-aware
observations (heading / angle-to-target / up projection), foot contact forces,
and direct joint-torque control. Built on mjlab so it runs GPU-batched under
MuJoCo-Warp and can be dropped onto the shared Unitree terrains.

Deviations from IsaacLab:
  * Action scale is 1.0, not the per-joint gear dict (22.5 ... 135.0): the MJCF
    motors already carry their gear (20 ... 120) with ctrl clamped to [-1, 1],
    so a policy action maps directly to full-scale torque. The gear table still
    feeds the energy / joint-limit rewards via ``GEAR_RATIO`` below.
  * The robot does not self-collide (mjlab convention); IsaacLab enables it.
Everything else (reward funcs + weights + params, obs set and scales, sim dt /
decimation / episode length, terminations) matches IsaacLab.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointEffortActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import (
  ObservationGroupCfg,
  ObservationTermCfg,
)
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

from src.assets.robots import get_humanoid_robot_cfg
from src.tasks.classic import mdp

# The target sits far down +x; the Humanoid is rewarded for progressing toward it.
TARGET_POS = (1000.0, 0.0, 0.0)

# Per-joint gear, read off the MJCF <motor> elements. Used by the energy and
# joint-limit rewards, which normalize it by the max (120.0).
GEAR_RATIO = {
  "abdomen_.*": 40.0,
  "hip_[xz]_.*": 40.0,
  "hip_y_.*": 120.0,
  "knee_.*": 80.0,
  "ankle_.*": 20.0,
  "shoulder[12]_.*": 20.0,
  "elbow_.*": 40.0,
}

# The four foot collision geoms (two capsules per foot).
_FOOT_GEOMS = (
  "foot1_right",
  "foot2_right",
  "foot1_left",
  "foot2_left",
)


def make_humanoid_env_cfg() -> ManagerBasedRlEnvCfg:
  """Create the base (flat-terrain) classic Humanoid forward-run configuration."""

  ##
  # Sensors: per-foot net contact force against the terrain.
  ##

  feet_forces = ContactSensorCfg(
    name="feet_forces",
    primary=ContactMatch(mode="geom", pattern=_FOOT_GEOMS, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("force",),
    reduce="netforce",
    num_slots=1,
  )

  ##
  # Observations (IsaacLab classic Humanoid policy group; no corruption noise).
  ##

  obs_terms = {
    "base_height": ObservationTermCfg(func=mdp.base_height),
    "base_lin_vel": ObservationTermCfg(func=mdp.base_lin_vel),
    "base_ang_vel": ObservationTermCfg(func=mdp.base_ang_vel, scale=0.25),
    "base_yaw_roll": ObservationTermCfg(func=mdp.base_yaw_roll),
    "base_angle_to_target": ObservationTermCfg(
      func=mdp.base_angle_to_target, params={"target_pos": TARGET_POS}
    ),
    "base_up_proj": ObservationTermCfg(func=mdp.base_up_proj),
    "base_heading_proj": ObservationTermCfg(
      func=mdp.base_heading_proj, params={"target_pos": TARGET_POS}
    ),
    "joint_pos_norm": ObservationTermCfg(func=mdp.joint_pos_norm),
    "joint_vel_rel": ObservationTermCfg(func=mdp.joint_vel_rel, scale=0.1),
    "feet_body_forces": ObservationTermCfg(
      func=mdp.feet_body_forces, params={"sensor_name": "feet_forces"}
    ),
    "actions": ObservationTermCfg(func=mdp.last_action),
  }

  observations = {
    "actor": ObservationGroupCfg(
      terms=dict(obs_terms), concatenate_terms=True, enable_corruption=False
    ),
    "critic": ObservationGroupCfg(
      terms=dict(obs_terms), concatenate_terms=True, enable_corruption=False
    ),
  }

  ##
  # Actions: direct joint torques (see module deviation note on scale).
  ##

  actions: dict[str, ActionTermCfg] = {
    "joint_effort": JointEffortActionCfg(
      entity_name="robot",
      actuator_names=(".*",),
      scale=1.0,
    )
  }

  ##
  # Events (IsaacLab randomizes the joints only; the root resets to default).
  ##

  events = {
    "reset_base": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={"pose_range": {}, "velocity_range": {}},
    ),
    "reset_joints": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-0.2, 0.2),
        "velocity_range": (-0.1, 0.1),
        "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      },
    ),
  }

  ##
  # Rewards (IsaacLab classic/humanoid funcs, weights and params).
  ##

  rewards = {
    "progress": RewardTermCfg(
      func=mdp.progress_reward, weight=1.0, params={"target_pos": TARGET_POS}
    ),
    "alive": RewardTermCfg(func=mdp.is_alive, weight=2.0),
    "upright": RewardTermCfg(
      func=mdp.upright_posture_bonus, weight=0.1, params={"threshold": 0.93}
    ),
    "move_to_target": RewardTermCfg(
      func=mdp.move_to_target_bonus,
      weight=0.5,
      params={"threshold": 0.8, "target_pos": TARGET_POS},
    ),
    "action_l2": RewardTermCfg(func=mdp.action_l2, weight=-0.01),
    "energy": RewardTermCfg(
      func=mdp.power_consumption, weight=-0.005, params={"gear_ratio": GEAR_RATIO}
    ),
    "dof_pos_limits": RewardTermCfg(
      func=mdp.joint_pos_limits_penalty_ratio,
      weight=-0.25,
      params={"threshold": 0.98, "gear_ratio": GEAR_RATIO},
    ),
  }

  ##
  # Terminations (IsaacLab: timeout + torso height below 0.8).
  ##

  terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "torso_too_low": TerminationTermCfg(
      func=mdp.root_height_below_minimum, params={"minimum_height": 0.8}
    ),
  }

  ##
  # Assemble.
  ##

  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      sensors=(feet_forces,),
      # Matches IsaacLab's HumanoidEnvCfg scene; play cfgs shrink this to 32.
      num_envs=4096,
      extent=2.0,
    ),
    observations=observations,
    actions=actions,
    events=events,
    rewards=rewards,
    terminations=terminations,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="torso",
      distance=5.0,
      elevation=-15.0,
      azimuth=90.0,
    ),
    sim=SimulationCfg(
      mujoco=MujocoCfg(
        timestep=1.0 / 120.0,
        iterations=10,
        ls_iterations=20,
      ),
    ),
    decimation=2,
    episode_length_s=16.0,
  )

  cfg.scene.entities = {"robot": get_humanoid_robot_cfg()}
  return cfg
