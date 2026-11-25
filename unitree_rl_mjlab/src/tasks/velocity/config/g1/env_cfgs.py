"""Unitree G1 velocity environment configurations."""

from dataclasses import replace

from src.assets.robots import (
  G1_ACTION_SCALE,
  get_g1_robot_cfg,
)
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, RayCastSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.terrains import (
  BoxInvertedPyramidStairsTerrainCfg,
  BoxPyramidStairsTerrainCfg,
  TerrainGeneratorCfg,
)
from src.tasks.velocity.config.terrain_subset import (
  TRAIN_TERRAIN_ROWS,
  _set_play_levels,
  terrain_subset_env_cfg,
)
from src.tasks.velocity.terrain_cfgs import ISAACLAB_ROUGH_TERRAINS_CFG
from src.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

from .noisy_scan import (
  height_scan_noise_sigma,
  height_scan_noisy,
  height_scan_noisy_v2,
)


def unitree_g1_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1 rough terrain velocity configuration."""
  cfg = make_velocity_env_cfg()

  cfg.sim.mujoco.ccd_iterations = 500
  cfg.sim.contact_sensor_maxmatch = 500
  # Marginless rough cell raises peak contacts above the old 48 (~49 measured).
  cfg.sim.nconmax = 70

  cfg.scene.entities = {"robot": get_g1_robot_cfg()}

  # Set raycast sensor frame to G1 pelvis.
  for sensor in cfg.scene.sensors or ():
    if sensor.name == "terrain_scan":
      assert isinstance(sensor, RayCastSensorCfg)
      sensor.frame.name = "pelvis"

  site_names = ("left_foot", "right_foot")
  geom_names = tuple(
    f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 8)
  )

  feet_ground_cfg = ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="subtree",
      pattern=r"^(left_ankle_roll_link|right_ankle_roll_link)$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    track_air_time=True,
  )
  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    feet_ground_cfg,
    self_collision_cfg,
  )

  if cfg.scene.terrain is not None and cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.curriculum = True

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = G1_ACTION_SCALE

  cfg.viewer.body_name = "torso_link"

  twist_cmd = cfg.commands["twist"]
  assert isinstance(twist_cmd, UniformVelocityCommandCfg)
  # Thesis benchmark contract: low-level G1 locomotion is forward/yaw only.
  # Play configs may widen this for manual steering, but train/eval runs keep
  # lateral commands disabled so PPO/REPPO/FastSAC/FastTD3 are comparable.
  #
  # Setting the ranges is NOT sufficient on its own: the base rough recipe
  # installs a "command_vel" curriculum term whose stage 0 reassigns all three
  # axes at runtime, after the config is built, silently restoring lateral to
  # (-0.5, 0.5). karam_mjlab pops that term here; our fork carried only the
  # lin_vel_y line, so the contract never held. Mirrors
  # karam_mjlab/src/tasks/velocity/config/g1/env_cfgs.py:153-156.
  twist_cmd.ranges.lin_vel_x = (0.0, 1.0)
  twist_cmd.ranges.lin_vel_y = (0.0, 0.0)
  twist_cmd.ranges.ang_vel_z = (-1.0, 1.0)
  cfg.curriculum.pop("command_vel", None)
  twist_cmd.viz.z_offset = 1.15

  cfg.observations["critic"].terms["foot_height"].params[
    "asset_cfg"
  ].site_names = site_names

  cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
  cfg.events["base_com"].params["asset_cfg"].body_names = ("torso_link",)

  # Rationale for std values:
  # - Knees/hip_pitch get the loosest std to allow natural leg bending during stride.
  # - Hip roll/yaw stay tighter to prevent excessive lateral sway and keep gait stable.
  # - Ankle roll is very tight for balance; ankle pitch looser for foot clearance.
  # - Waist roll/pitch stay tight to keep the torso upright and stable.
  # - Shoulders/elbows get moderate freedom for natural arm swing during walking.
  # - Wrists are loose (0.3) since they don't affect balance much.
  # Running values are ~1.5-2x walking values to accommodate larger motion range.
  cfg.rewards["pose"].params["std_standing"] = {".*": 0.05}
  cfg.rewards["pose"].params["std_walking"] = {
    # Lower body.
    r".*hip_pitch.*": 0.5,
    r".*hip_roll.*": 0.15,
    r".*hip_yaw.*": 0.15,
    r".*knee.*": 0.5,
    r".*ankle_pitch.*": 0.15,
    r".*ankle_roll.*": 0.1,
    # Waist.
    r".*waist_yaw.*": 0.15,
    r".*waist_roll.*": 0.1,
    r".*waist_pitch.*": 0.1,
    # Arms.
    r".*shoulder_pitch.*": 0.15,
    r".*shoulder_roll.*": 0.1,
    r".*shoulder_yaw.*": 0.1,
    r".*elbow.*": 0.1,
    r".*wrist.*": 0.1,
  }
  cfg.rewards["pose"].params["std_running"] = {
    # Lower body.
    r".*hip_pitch.*": 0.5,
    r".*hip_roll.*": 0.25,
    r".*hip_yaw.*": 0.25,
    r".*knee.*": 0.5,
    r".*ankle_pitch.*": 0.25,
    r".*ankle_roll.*": 0.1,
    # Waist.
    r".*waist_yaw.*": 0.25,
    r".*waist_roll.*": 0.1,
    r".*waist_pitch.*": 0.1,
    # Arms.
    r".*shoulder_pitch.*": 0.25,
    r".*shoulder_roll.*": 0.1,
    r".*shoulder_yaw.*": 0.1,
    r".*elbow.*": 0.1,
    r".*wrist.*": 0.1,
  }

  cfg.rewards["body_orientation_l2"].params["asset_cfg"].body_names = ("torso_link",)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = ("torso_link",)
  cfg.rewards["foot_clearance"].params["asset_cfg"].site_names = site_names
  cfg.rewards["foot_slip"].params["asset_cfg"].site_names = site_names
  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-1.0,
    params={"sensor_name": self_collision_cfg.name, "force_threshold": 10.0},
  )

  # Align with IsaacLab's G1 rough recipe: forward-first command ranges,
  # rebalanced rewards, and capped terrain difficulty. Without these the policy
  # learns to stand still on hard terrain instead of tracking the command.

  # Reward rebalance.
  cfg.rewards["track_angular_velocity"].weight = 2.0
  cfg.rewards["foot_clearance"].weight = -0.25
  cfg.rewards["angular_momentum"].weight = -0.01
  cfg.rewards["stand_still"].weight = -0.5

  # Cap terrain difficulty and start easy.
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.max_init_terrain_level = 2
  if cfg.scene.terrain.terrain_generator is not None:
    cfg.scene.terrain.terrain_generator.difficulty_range = (0.0, 0.6)

  # Apply play mode overrides.
  if play:
    # Effectively infinite episode length.
    cfg.episode_length_s = int(1e9)

    # viser's slider builder rejects a max below 0.1, so widen the pinned
    # ranges for interactive steering.
    twist_cmd.ranges.lin_vel_x = (0.0, 1.0)
    twist_cmd.ranges.lin_vel_y = (-0.5, 0.5)
    twist_cmd.ranges.ang_vel_z = (-1.0, 1.0)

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


# TRAIN_TERRAIN_ROWS and _set_play_levels live in the robot-generic module now
# (src.tasks.velocity.config.terrain_subset, H-E27 Phase D); they are re-exported
# here because trudi/mjlab.py imports the row count from this path.


def _terrain_subset_env_cfg(
  keyword: str, play: bool = False, play_levels: tuple[int, int] | None = None
) -> ManagerBasedRlEnvCfg:
  """G1 rough recipe restricted to sub-terrains matching `keyword`, difficulty 0-1.

  Specialist-teacher envs: each terrain family gets its own fine-tune of the
  g1_velocity teacher, later distilled together into one student. The rough
  recipe's 0.6 difficulty cap is lifted so the curriculum reaches max difficulty.

  The subset mechanics (keyword filter, difficulty span, contact budget,
  play-level spanning) live in the robot-generic
  :func:`src.tasks.velocity.config.terrain_subset.terrain_subset_env_cfg`; this
  wrapper only pins the G1 base recipe. Resolved output is unchanged -- a
  scaldp golden test compares the G1 Stairs cfg against its pre-factor-out
  capture (H-E27 Phase D).

  Args:
    keyword: Substring selecting the sub-terrains to keep.
    play: Build the play variant (no curriculum, 5x5 grid, infinite episodes).
    play_levels: (first, last) training curriculum levels to span. Play only.
  """
  return terrain_subset_env_cfg(
    unitree_g1_rough_env_cfg, keyword, play=play, play_levels=play_levels
  )


def unitree_g1_stairs_env_cfg(
  play: bool = False, play_levels: tuple[int, int] | None = None
) -> ManagerBasedRlEnvCfg:
  """Pyramid stairs only (up + inverted)."""
  return _terrain_subset_env_cfg("stairs", play=play, play_levels=play_levels)


def _use_noisy_scan(cfg: ManagerBasedRlEnvCfg, func, **params) -> None:
  """Point the actor's height scan at a structured corruption model.

  The model replaces the term's iid Unoise; the critic keeps the clean
  privileged scan. See :mod:`.noisy_scan` for the available models.
  """
  term = cfg.observations["actor"].terms["height_scan"]
  term.func = func
  term.params = {"sensor_name": "terrain_scan", **params}
  term.noise = None


def _use_clean_scan(cfg: ManagerBasedRlEnvCfg) -> None:
  """Strip ALL noise from the actor's height scan, leaving the privileged reading.

  The bare tasks are NOT noise-free: their actor `height_scan` carries
  `Unoise(-0.1, 0.1)` on every one of the 187 rays, which is the headline `Unoise`
  contract. This helper is the fourth mode -- the genuinely clean reference the
  documents used to mean when they said "clean" (ADR 2026-08-18, D19).

  It is the falsifier for any noise model: the gap between a specialist here and the
  same specialist under `Unoise` or v1 is what that noise model actually costs. The
  critic term is untouched, because it was already clean.
  """
  term = cfg.observations["actor"].terms["height_scan"]
  term.noise = None


def unitree_g1_stairs_noisy_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Stairs grid, actor scan corrupted by the iid FFS reconstructor error model.

  Identical to :func:`unitree_g1_stairs_env_cfg` except for the scan corruption
  (:func:`.noisy_scan.height_scan_noisy`).
  """
  cfg = unitree_g1_stairs_env_cfg(play=play)
  _use_noisy_scan(cfg, height_scan_noisy)
  return cfg


def unitree_g1_stairs_noisy2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Stairs grid, actor scan corrupted by the temporally-persistent error model.

  Identical to :func:`unitree_g1_stairs_env_cfg` except for the scan corruption
  (:func:`.noisy_scan.height_scan_noisy_v2`).
  """
  cfg = unitree_g1_stairs_env_cfg(play=play)
  _use_noisy_scan(cfg, height_scan_noisy_v2)
  return cfg


def unitree_g1_rough_noisy_student_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Generalist student env: full mixed rough grid, persistently corrupted scan.

  Identical to :func:`unitree_g1_rough_env_cfg` except the actor sees the
  v2-corrupted scan plus a per-ray sigma channel describing the injected
  corruption — the train-time stand-in for the FFS reconstructor's calibrated
  uncertainty head. The critic stays privileged and clean.
  """
  cfg = unitree_g1_rough_env_cfg(play=play)
  _use_noisy_scan(cfg, height_scan_noisy_v2)
  # Appended last so it sits at the end of the actor vector (98 + 187 + 187);
  # since the v2 rework the term owns its per-episode state, so declaration
  # order no longer carries the old requirement.
  cfg.observations["actor"].terms["scan_sigma"] = ObservationTermCfg(
    func=height_scan_noise_sigma,
    params={"sensor_name": "terrain_scan"},
    scale=2.0,  # sigma 0-0.5 m -> 0-1
  )
  return cfg


def unitree_g1_slopes_env_cfg(
  play: bool = False, play_levels: tuple[int, int] | None = None
) -> ManagerBasedRlEnvCfg:
  """Pyramid slopes only (up + inverted)."""
  return _terrain_subset_env_cfg("slope", play=play, play_levels=play_levels)


def unitree_g1_random_rough_env_cfg(
  play: bool = False, play_levels: tuple[int, int] | None = None
) -> ManagerBasedRlEnvCfg:
  """Random uniform rough only."""
  return _terrain_subset_env_cfg("random_rough", play=play, play_levels=play_levels)


def unitree_g1_waves_env_cfg(
  play: bool = False, play_levels: tuple[int, int] | None = None
) -> ManagerBasedRlEnvCfg:
  """Wave terrain only."""
  return _terrain_subset_env_cfg("wave", play=play, play_levels=play_levels)


# The v1 (memoryless) noisy counterparts of the three remaining specialist
# terrains. Stairs already had one; without these, three of the four experts have
# no environment matching the noise model they are trained and evaluated under.
# The BARE tasks above are the iid-`Unoise` condition -- the headline contract, not a
# noise-free one. So "v1 vs Unoise" is a task-id swap rather than a config change. The
# genuinely noise-free mode is the `-Clean` suffix below.


def unitree_g1_slopes_noisy_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Slopes grid, actor scan corrupted by the iid FFS reconstructor error model."""
  cfg = unitree_g1_slopes_env_cfg(play=play)
  _use_noisy_scan(cfg, height_scan_noisy)
  return cfg


def unitree_g1_random_rough_noisy_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Random-rough grid, actor scan corrupted by the iid FFS reconstructor error model."""
  cfg = unitree_g1_random_rough_env_cfg(play=play)
  _use_noisy_scan(cfg, height_scan_noisy)
  return cfg


def unitree_g1_waves_noisy_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Wave grid, actor scan corrupted by the iid FFS reconstructor error model."""
  cfg = unitree_g1_waves_env_cfg(play=play)
  _use_noisy_scan(cfg, height_scan_noisy)
  return cfg


# The v2 (temporally persistent) counterparts. Stairs already had one; these three
# complete the mode axis so every family carries every mode, which is what makes a
# robustness table a table rather than a ragged set of cells.


def unitree_g1_slopes_noisy2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Slopes grid, actor scan corrupted by the temporally-persistent error model."""
  cfg = unitree_g1_slopes_env_cfg(play=play)
  _use_noisy_scan(cfg, height_scan_noisy_v2)
  return cfg


def unitree_g1_random_rough_noisy2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Random-rough grid, actor scan corrupted by the temporally-persistent error model."""
  cfg = unitree_g1_random_rough_env_cfg(play=play)
  _use_noisy_scan(cfg, height_scan_noisy_v2)
  return cfg


def unitree_g1_waves_noisy2_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Wave grid, actor scan corrupted by the temporally-persistent error model."""
  cfg = unitree_g1_waves_env_cfg(play=play)
  _use_noisy_scan(cfg, height_scan_noisy_v2)
  return cfg


# The noise-free counterparts -- the fourth mode, registered 2026-08-18 per D19.
# NOT a training condition: the headline contract stays `Unoise` on the bare ids.
# These exist so the cost of a noise model can be read off directly instead of
# argued, and they are diagnostics until Chris says otherwise (ADR 2026-08-18).


def unitree_g1_stairs_clean_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Stairs grid, actor scan noise-free."""
  cfg = unitree_g1_stairs_env_cfg(play=play)
  _use_clean_scan(cfg)
  return cfg


def unitree_g1_slopes_clean_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Slopes grid, actor scan noise-free."""
  cfg = unitree_g1_slopes_env_cfg(play=play)
  _use_clean_scan(cfg)
  return cfg


def unitree_g1_random_rough_clean_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Random-rough grid, actor scan noise-free."""
  cfg = unitree_g1_random_rough_env_cfg(play=play)
  _use_clean_scan(cfg)
  return cfg


def unitree_g1_waves_clean_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Wave grid, actor scan noise-free."""
  cfg = unitree_g1_waves_env_cfg(play=play)
  _use_clean_scan(cfg)
  return cfg


def unitree_g1_moe_env_cfg(
  policy_paths: dict[str, str], play: bool = False, blend: bool = False
) -> ManagerBasedRlEnvCfg:
  """Teacher-side MoE env: the action picks between frozen terrain specialists.

  The specialists become the action space — the policy emits one score each and
  the chosen (or blended) specialist produces the joint targets, the way the
  navigation task holds its low-level walker. Reward and terminations stay the
  plain velocity ones, so a high-level router is *trained* by the ordinary
  reward rather than routed by hand outside the env.

  The specialists' own input is a dedicated observation group: the actor group
  with its ``actions`` entry swapped for ``last_specialist_action`` and
  corruption disabled — the specialists expect the joint targets they last
  emitted, not the high-level score vector. Build that group here and nowhere
  else; the action term asserts the width at construction, but a wrong-meaning
  obs at the right width would fail silently.
  """
  from copy import deepcopy

  from src.tasks.velocity.mdp.specialist_action import (
    SpecialistSelectActionCfg,
    last_specialist_action,
  )

  cfg = unitree_g1_rough_env_cfg(play=play)

  specialists = deepcopy(cfg.observations["actor"])
  specialists.enable_corruption = False
  specialists.terms["actions"] = ObservationTermCfg(
    func=last_specialist_action, params={"action_term": "specialists"}
  )
  cfg.observations["specialists"] = specialists

  cfg.actions = {
    "specialists": SpecialistSelectActionCfg(
      entity_name="robot",
      policy_paths=policy_paths,
      blend=blend,
      low_level_action_scale=G1_ACTION_SCALE,
    )
  }
  return cfg


def unitree_g1_isaaclab_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1 IsaacLab-style rough terrain velocity configuration.

  Same G1 setup as ``unitree_g1_rough_env_cfg`` but swaps the terrain mix for the
  softer IsaacLab rough set (gentle slopes / random-rough / boxes) used by the
  depth-perception env for demos. A fresh ``replace`` copy is taken so per-env
  curriculum/play mutations do not leak into the shared module-level config.
  """
  cfg = unitree_g1_rough_env_cfg(play=play)
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_generator = replace(ISAACLAB_ROUGH_TERRAINS_CFG)
  cfg.scene.terrain.terrain_generator.curriculum = not play
  if play:
    cfg.scene.terrain.terrain_generator.num_cols = 5
    cfg.scene.terrain.terrain_generator.num_rows = 5
    cfg.scene.terrain.terrain_generator.border_width = 10.0
  return cfg


def unitree_g1_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1 flat terrain velocity configuration."""
  cfg = unitree_g1_rough_env_cfg(play=play)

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


def unitree_g1_rough_blind_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Rough-terrain velocity config with proprioception-only ("blind") observations.

  Same rough terrain generator, terrain-level curriculum, and perturbation events as
  ``unitree_g1_rough_env_cfg``, but with the exteroceptive ``terrain_scan`` raycast
  sensor and its ``height_scan`` observation removed from BOTH the actor and the
  critic. The resulting actor observation is the 98-D proprioceptive vector — byte-for-
  byte the same contract as the flat walker — so this policy is a drop-in low-level
  controller for the proprio-only navigation action term (``PreTrainedPolicyAction``),
  while having learned to stay upright on uneven terrain.

  Design choice: blind actor + blind critic (fully non-exteroceptive rough-training
  condition). Dropping the scan from the critic is a deliberate choice, not a
  requirement for nav drop-in compatibility (only the actor must remain 98-D); a
  privileged-critic variant (scan kept on the critic only) is a possible alternative.
  """
  cfg = unitree_g1_rough_env_cfg(play=play)

  # Blind: drop the raycast sensor and its height-scan observation (actor + critic).
  # Unlike the flat cfg, the rough terrain generator and curriculum are kept.
  cfg.scene.sensors = tuple(
    s for s in (cfg.scene.sensors or ()) if s.name != "terrain_scan"
  )
  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]

  return cfg


def _g1_pyramid_terrain_generator(inverted: bool) -> TerrainGeneratorCfg:
  """Build a fresh single-type box-stairs pyramid terrain generator.

  A new ``TerrainGeneratorCfg`` (and sub-terrain) is constructed on every call so
  that mutations on one task never leak into another (the fresh-object rule). Step
  height is interpolated by difficulty, so the terrain-level curriculum scales the
  staircase across difficulty rows. Params mirror ``ALL_TERRAINS_CFG``'s single-type
  pyramid entry (``step_height_range=(0.0, 0.2)``).

  Args:
    inverted: If True, build an inverted pyramid (steps descend toward a central
      pit); otherwise a regular pyramid (steps ascend toward a central platform).
  """
  cls = BoxInvertedPyramidStairsTerrainCfg if inverted else BoxPyramidStairsTerrainCfg
  key = "pyramid_stairs_inv" if inverted else "pyramid_stairs"
  return TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    add_lights=True,
    sub_terrains={
      key: cls(
        proportion=1.0,
        step_height_range=(0.0, 0.2),  # interpolated by difficulty (curriculum)
        step_width=0.3,
        platform_width=3.0,
        border_width=1.0,
      )
    },
  )


def _g1_single_terrain_env_cfg(
  inverted: bool, play: bool = False
) -> ManagerBasedRlEnvCfg:
  """Create a G1 velocity cfg on a single-type pyramid terrain.

  Reuses ``unitree_g1_rough_env_cfg`` (G1 robot, pelvis terrain-scan sensor,
  foot/self-collision contacts, the ``height_scan`` observation, and all reward
  tuning) and only swaps the rough terrain mix for a single pyramid sub-terrain so
  the height-scan sensor and curriculum stay valid.

  Args:
    inverted: Build an inverted pyramid if True, else a regular pyramid.
    play: Apply play/eval overrides (mirrors rough's play terrain overrides).
  """
  cfg = unitree_g1_rough_env_cfg(play=play)  # inherit everything from rough
  gen = _g1_pyramid_terrain_generator(inverted)
  if play:  # mirror rough's play overrides
    gen.curriculum = False
    gen.num_cols, gen.num_rows, gen.border_width = 5, 5, 10.0
  else:
    gen.curriculum = True
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_generator = gen  # replace the rough mix
  return cfg


def unitree_g1_pyramid_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1 regular-pyramid box-stairs velocity configuration."""
  return _g1_single_terrain_env_cfg(inverted=False, play=play)


def unitree_g1_inverted_pyramid_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1 inverted-pyramid box-stairs velocity configuration."""
  return _g1_single_terrain_env_cfg(inverted=True, play=play)
