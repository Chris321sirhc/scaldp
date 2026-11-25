"""Unitree Go2 velocity environment configurations."""

from dataclasses import replace
from typing import Literal

from src.assets.robots import (
  get_go2_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import TerminationTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, RayCastSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

# The fork's own velocity mdp namespace, distinct from mjlab's `mdp` above:
# the slopes progress terms exist only here. Never shadow `mdp` itself — the
# stairs golden dump pins function identities by module path.
import src.tasks.velocity.mdp as velocity_mdp

from src.tasks.velocity.config.terrain_subset import terrain_subset_env_cfg
from src.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

TerrainType = Literal["rough", "obstacles"]

# Smoothed forward/lateral speed-command curriculum. The base config
# (make_velocity_env_cfg) ramps the command in a SINGLE jump from lin_vel_x
# (-0.5, 1.0) -> (-1.0, 2.0) at iter 5000, which shocked velocity tracking and --
# because the terrain-demotion distance scales with commanded speed -- collapsed
# the terrain curriculum (observed: err_vel_xy 0.5 -> 2.0, terrain 1.5 -> 0.3,
# never recovering). This ramps the ceiling up in gentle +0.1 m/s steps between
# iters 1500-7500 so tracking and terrain can keep pace. Steps are in
# common_step_counter units = iteration * num_steps_per_env (24).
#
# The forward ceiling is capped at 1.5 m/s (not 2.0): a probe run showed the Go2
# tracks fine up to ~1.4 m/s on rough terrain but strains above it (err_vel_xy
# climbed past 1.2 and terrain began eroding once the command exceeded ~1.6 m/s),
# so 2 m/s is beyond what this robot walks well on this terrain. Lateral caps at
# 0.7 and backward at 0.8 for the same reason.
_SMOOTH_VELOCITY_STAGES = [
  {"step": 0, "lin_vel_x": (-0.5, 1.0), "lin_vel_y": (-0.5, 0.5), "ang_vel_z": (-1.0, 1.0)},
  {"step": 1500 * 24, "lin_vel_x": (-0.6, 1.1), "lin_vel_y": (-0.55, 0.55)},
  {"step": 3000 * 24, "lin_vel_x": (-0.6, 1.2), "lin_vel_y": (-0.6, 0.6)},
  {"step": 4500 * 24, "lin_vel_x": (-0.7, 1.3), "lin_vel_y": (-0.65, 0.65)},
  {"step": 6000 * 24, "lin_vel_x": (-0.7, 1.4), "lin_vel_y": (-0.7, 0.7)},
  {"step": 7500 * 24, "lin_vel_x": (-0.8, 1.5), "lin_vel_y": (-0.7, 0.7)},
]


def unitree_go2_rough_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """Create Unitree Go2 rough terrain velocity configuration."""
  cfg = make_velocity_env_cfg()

  cfg.sim.mujoco.ccd_iterations = 500
  cfg.sim.contact_sensor_maxmatch = 500

  cfg.scene.entities = {"robot": get_go2_robot_cfg()}

  # Set raycast sensor frame to Go2 base_link.
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      sensor.frame.name = "base_link"

  foot_names = ("FR", "FL", "RR", "RL")
  site_names = ("FR", "FL", "RR", "RL")
  geom_names = tuple(f"{name}_foot_collision" for name in foot_names)

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(mode="geom", pattern=geom_names, entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  nonfoot_ground_cfg = ContactSensorCfg(
    name="nonfoot_ground_touch",
    primary=ContactMatch(
      mode="geom",
      entity="robot",
      # Grab all collision geoms...
      pattern=r".*_collision\d*$",
      # Except for the foot geoms.
      exclude=tuple(geom_names),
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    feet_ground_cfg,
    nonfoot_ground_cfg,
  )

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.curriculum = True

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)

  cfg.viewer.body_name = "base_link"
  cfg.viewer.distance = 1.5
  cfg.viewer.elevation = -10.0

  cfg.observations["critic"].terms["foot_height"].params["asset_cfg"].site_names = site_names

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
  cfg.events["base_com"].params["asset_cfg"].body_names = ("base_link",)

  cfg.rewards["pose"].params["std_standing"] = {
    r".*(FR|FL|RR|RL)_hip_joint.*": 0.05,
    r".*(FR|FL|RR|RL)_thigh_joint.*": 0.1,
    r".*(FR|FL|RR|RL)_calf_joint.*": 0.15,
  }
  cfg.rewards["pose"].params["std_walking"] = {
    r".*(FR|FL|RR|RL)_hip_joint.*": 0.15,
    r".*(FR|FL|RR|RL)_thigh_joint.*": 0.35,
    r".*(FR|FL|RR|RL)_calf_joint.*": 0.5,
  }
  cfg.rewards["pose"].params["std_running"] = {
    r".*(FR|FL|RR|RL)_hip_joint.*": 0.15,
    r".*(FR|FL|RR|RL)_thigh_joint.*": 0.35,
    r".*(FR|FL|RR|RL)_calf_joint.*": 0.5,
  }

  cfg.rewards["foot_gait"].params["offset"] = [0.0, 0.5, 0.5, 0.0]
  cfg.rewards["body_orientation_l2"].params["asset_cfg"].body_names = ("base_link",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("base_link",)
  cfg.rewards["foot_clearance"].params["asset_cfg"].site_names = site_names
  cfg.rewards["foot_slip"].params["asset_cfg"].site_names = site_names

  cfg.terminations["illegal_contact"] = TerminationTermCfg(
    func=mdp.illegal_contact,
    params={"sensor_name": nonfoot_ground_cfg.name, "force_threshold": 10.0},
  )

  # Apply play mode overrides.
  if play:
    # Effectively infinite episode length.
    cfg.episode_length_s = int(1e9)

    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}
    cfg.events["randomize_terrain"] = EventTermCfg(
      func=envs_mdp.randomize_terrain,
      mode="reset",
      params={},
    )

    if cfg.scene.terrain is not None:
      if cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator.curriculum = False
        cfg.scene.terrain.terrain_generator.num_cols = 5
        cfg.scene.terrain.terrain_generator.num_rows = 5
        cfg.scene.terrain.terrain_generator.border_width = 10.0

  return cfg


def unitree_go2_rough_smooth_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Go2 rough velocity with a SMOOTHED command-velocity curriculum.

  Identical to :func:`unitree_go2_rough_env_cfg` except the forward/lateral speed
  command ramps to its final (-0.8, 1.5) / (-0.7, 0.7) m/s range in gentle +0.1
  steps (see ``_SMOOTH_VELOCITY_STAGES``) instead of a single 1.0 -> 2.0 m/s jump
  at iter 5000. Prevents the tracking + terrain-curriculum collapse that the
  stepped version caused, and caps the forward speed at 1.5 m/s (2.0 is beyond
  what the Go2 tracks well on rough terrain).
  """
  cfg = unitree_go2_rough_env_cfg(play=play)
  # Play mode clears the curriculum entirely; only patch it when present.
  if "command_vel" in cfg.curriculum:
    cfg.curriculum["command_vel"].params["velocity_stages"] = [
      dict(stage) for stage in _SMOOTH_VELOCITY_STAGES
    ]
  return cfg


def unitree_go2_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree Go2 flat terrain velocity configuration."""
  cfg = unitree_go2_rough_env_cfg(play=play)

  cfg.sim.njmax = 300
  cfg.sim.mujoco.ccd_iterations = 50
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.nconmax = None

  # Switch to flat terrain.
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  # Remove raycast sensor and height scan (no terrain to scan).
  cfg.scene.sensors = tuple(
    s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"
  )
  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]

  # Disable terrain curriculum (not present in play mode since rough clears all).
  cfg.curriculum.pop("terrain_levels", None)

  if play:
    twist_cmd = cfg.commands["twist"]
    assert isinstance(twist_cmd, UniformVelocityCommandCfg)
    twist_cmd.ranges.lin_vel_x = (-0.5, 1.0)
    twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
    twist_cmd.ranges.ang_vel_z = (-0.5, 0.5)

  return cfg


def _use_clean_scan(cfg: ManagerBasedRlEnvCfg) -> None:
  """Strip ALL noise from the actor's height scan, leaving the privileged reading.

  The same mechanism as the G1 `-Clean` cfgs (config/g1/env_cfgs.py). The bare
  Go2 ids are NOT noise-free: their actor `height_scan` carries the headline
  `Unoise(-0.1, 0.1)` on all 187 rays. The critic term is untouched, because it
  was already clean. There is no Go2 `-Noisy`/`-Noisy2`: those corruption
  models are shaped by the G1 reconstructor's measured per-ray error, which
  has no meaning on a Go2 mount (H-E27 decision 3).
  """
  cfg.observations["actor"].terms["height_scan"].noise = None


def unitree_go2_stairs_env_cfg(
  play: bool = False, play_levels: tuple[int, int] | None = None
) -> ManagerBasedRlEnvCfg:
  """Upstream Go2 rough recipe (recipe C) on the stairs sub-terrains, difficulty 0-1.

  H-E27 Phase D. Everything that makes the recipe what it is upstream stays:
  the omnidirectional commands, the stepped `command_vel` curriculum, start
  level 5, and all Go2 rewards, the trot gait offset and the non-foot contact
  termination. Only the terrain mix is restricted (the robot-generic subset
  helper, shared with the G1 family envs).

  Args:
    play: Build the play variant (no curriculum, 5x5 grid, infinite episodes).
      Go2's play overrides never widen the commands, so the upstream ranges
      carry into play unchanged.
    play_levels: (first, last) training curriculum levels to span. Play only.
  """
  return terrain_subset_env_cfg(
    unitree_go2_rough_env_cfg, "stairs", play=play, play_levels=play_levels
  )


def _use_g1_commands(cfg: ManagerBasedRlEnvCfg) -> ManagerBasedRlEnvCfg:
  """Apply recipe A's four settings to a Go2 terrain-subset cfg, in place.

  Forward-only commands, no lateral command, the `command_vel` curriculum
  popped, and start level 2: the settings that make our G1 family envs what
  they are. Go2 keeps its own rewards, trot gait offset and contact
  termination -- this is a command/curriculum comparison, not a reward
  transplant (H-E27 Phase D; the hub's working assumption, recorded in the ADR).

  Go2's play overrides never widen the commands (unlike G1's), so the lateral-0
  contract holds in play without an extra reset.
  """
  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  twist_cmd.ranges.lin_vel_x = (0.0, 1.0)
  twist_cmd.ranges.lin_vel_y = (0.0, 0.0)
  twist_cmd.ranges.ang_vel_z = (-1.0, 1.0)
  cfg.curriculum.pop("command_vel", None)
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.max_init_terrain_level = 2
  return cfg


def unitree_go2_stairs_g1cmd_env_cfg(
  play: bool = False, play_levels: tuple[int, int] | None = None
) -> ManagerBasedRlEnvCfg:
  """Go2 Stairs with our G1 command and curriculum settings (recipe A).

  Identical to :func:`unitree_go2_stairs_env_cfg` except for the four settings
  :func:`_use_g1_commands` applies.

  Args:
    play: Build the play variant (no curriculum, 5x5 grid, infinite episodes).
    play_levels: (first, last) training curriculum levels to span. Play only.
  """
  return _use_g1_commands(unitree_go2_stairs_env_cfg(play=play, play_levels=play_levels))


# Recipe A on the other three G1 families (H-E42). Same keywords as the G1
# family envs (config/g1/env_cfgs.py), so each Go2 expert trains on the grid its
# G1 counterpart trained on. Stairs keeps its own function above, unchanged.
def _go2_family_g1cmd_env_cfg(
  keyword: str, play: bool = False, play_levels: tuple[int, int] | None = None
) -> ManagerBasedRlEnvCfg:
  return _use_g1_commands(
    terrain_subset_env_cfg(
      unitree_go2_rough_env_cfg, keyword, play=play, play_levels=play_levels
    )
  )


# Slopes progress-efficiency curriculum thresholds (scaldp plan 2026-10-27,
# calibrated on the waves teacher-reference rows; do not retune inside a run).
SLOPES_PROMOTE_EFFICIENCY = 0.83
SLOPES_DEMOTE_EFFICIENCY = 0.30
# Weight of the paired anti-loitering reward; -0.5 makes a stationary robot
# under a nonzero command cost 0.5 per step and backward motion 1.0.
SLOPES_COMMAND_PROGRESS_DEFICIT_WEIGHT = -0.5


def unitree_go2_slopes_g1cmd_env_cfg(
  play: bool = False, play_levels: tuple[int, int] | None = None
) -> ManagerBasedRlEnvCfg:
  """Recipe A on pyramid slopes only (up + inverted), progress curriculum.

  Training swaps the displacement rule for ``terrain_levels_progress``
  (promote on command-progress efficiency at a time-out) and adds the
  ``command_progress_rate`` accumulator metric plus the
  ``command_progress_deficit`` reward; stairs, random rough and waves keep
  ``terrain_levels_vel`` and the 4 m rule. Play builds neither: it clears the
  curriculum wholesale and must stay reward-comparable with the other
  families' evaluation. The ``-Clean`` and FwdScan constructors build on this
  one, so all three slopes observation modes inherit the change.
  """
  cfg = _go2_family_g1cmd_env_cfg("slope", play=play, play_levels=play_levels)
  if not play:
    cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
      func=velocity_mdp.terrain_levels_progress,
      params={
        "command_name": "twist",
        "promote_efficiency": SLOPES_PROMOTE_EFFICIENCY,
        "demote_efficiency": SLOPES_DEMOTE_EFFICIENCY,
      },
    )
    cfg.metrics["command_progress_rate"] = MetricsTermCfg(
      func=velocity_mdp.command_progress_rate,
      params={"command_name": "twist"},
    )
    cfg.rewards["command_progress_deficit"] = RewardTermCfg(
      func=velocity_mdp.command_progress_deficit,
      weight=SLOPES_COMMAND_PROGRESS_DEFICIT_WEIGHT,
      params={"command_name": "twist"},
    )
  return cfg


def unitree_go2_random_rough_g1cmd_env_cfg(
  play: bool = False, play_levels: tuple[int, int] | None = None
) -> ManagerBasedRlEnvCfg:
  """Recipe A on random uniform rough only."""
  return _go2_family_g1cmd_env_cfg("random_rough", play=play, play_levels=play_levels)


def unitree_go2_waves_g1cmd_env_cfg(
  play: bool = False, play_levels: tuple[int, int] | None = None
) -> ManagerBasedRlEnvCfg:
  """Recipe A on wave terrain only."""
  return _go2_family_g1cmd_env_cfg("wave", play=play, play_levels=play_levels)


def unitree_go2_rough_g1cmd_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Recipe A on the whole Go2 rough grid: the routed Candidate A grid (scaldp H-E47).

  The unfiltered Go2 rough recipe with :func:`_use_g1_commands`, so a robot on
  any family's columns sees the commands that family's recipe A expert trained
  on. The sub-terrain filter, difficulty span and contact budget stay with the
  caller: scaldp's mixed-family builder restricts the grid to the experts'
  sub-terrains and sets them, as it does for the G1 mixed grid.
  """
  return _use_g1_commands(unitree_go2_rough_env_cfg(play=play))


def unitree_go2_rough_g1cmd_mixed_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """The Candidate A student grid as one registered PPO task (scaldp CR, 2026-10-03).

  Recipe A on the four teacher domains only: the rough grid restricted to the
  stairs/slopes/random_rough/waves sub-terrains (the flat cell no recipe A
  expert saw is out), difficulty lifted to (0.0, 1.0), and the contact budget
  raised to 140 for the all-heightfield grid. The three lifts are the ones
  scaldp's mixed-family builder applies for the student (trudi/oracle_env.py:
  TEACHER_DIFFICULTY_RANGE, MIXED_FAMILY_MIN_NCONMAX, restrict_sub_terrains);
  baking them in makes the grid a plain task id the cluster launcher can take.
  Bare id: the actor scan keeps the headline Unoise, as every expert's did.
  """
  cfg = unitree_go2_rough_g1cmd_env_cfg(play=play)
  assert cfg.scene.terrain is not None
  generator = cfg.scene.terrain.terrain_generator
  assert generator is not None
  keywords = ("stairs", "slope", "random_rough", "wave")
  generator.sub_terrains = {
    name: terrain for name, terrain in generator.sub_terrains.items()
    if any(keyword in name for keyword in keywords)
  }
  assert generator.sub_terrains
  generator.difficulty_range = (0.0, 1.0)
  cfg.sim.nconmax = 140
  return cfg


def unitree_go2_rough_g1cmd_mixed_uniform_env_cfg(
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """CY: the mixed PPO task with equal family shares, matching the student.

  Split each 0.25 family share equally across its sub-terrains, as scaldp's
  uniform_family_proportions does. Replace cfgs to preserve the original task.
  """
  cfg = unitree_go2_rough_g1cmd_mixed_env_cfg(play=play)
  proportions = {
    "pyramid_stairs": 0.125, "pyramid_stairs_inv": 0.125,
    "hf_pyramid_slope": 0.125, "hf_pyramid_slope_inv": 0.125,
    "random_rough": 0.25, "wave_terrain": 0.25,
  }
  generator = cfg.scene.terrain.terrain_generator
  assert generator is not None
  assert set(generator.sub_terrains) == set(proportions)
  generator.sub_terrains = {
    name: replace(terrain, proportion=proportions[name])
    for name, terrain in generator.sub_terrains.items()
  }
  return cfg


def unitree_go2_stairs_clean_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Upstream-recipe Stairs grid, actor scan noise-free."""
  cfg = unitree_go2_stairs_env_cfg(play=play)
  _use_clean_scan(cfg)
  return cfg


def unitree_go2_stairs_g1cmd_clean_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """G1Cmd-recipe Stairs grid, actor scan noise-free."""
  cfg = unitree_go2_stairs_g1cmd_env_cfg(play=play)
  _use_clean_scan(cfg)
  return cfg


def unitree_go2_slopes_g1cmd_clean_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """G1Cmd-recipe Slopes grid, actor scan noise-free."""
  cfg = unitree_go2_slopes_g1cmd_env_cfg(play=play)
  _use_clean_scan(cfg)
  return cfg


def unitree_go2_random_rough_g1cmd_clean_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """G1Cmd-recipe RandomRough grid, actor scan noise-free."""
  cfg = unitree_go2_random_rough_g1cmd_env_cfg(play=play)
  _use_clean_scan(cfg)
  return cfg


def unitree_go2_waves_g1cmd_clean_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """G1Cmd-recipe Waves grid, actor scan noise-free."""
  cfg = unitree_go2_waves_g1cmd_env_cfg(play=play)
  _use_clean_scan(cfg)
  return cfg
