"""Unitree G1 navigation environment configurations."""

import os

import mjlab.terrains as terrain_gen
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg, GridPatternCfg, ObjRef, RayCastSensorCfg
from mjlab.tasks.velocity.mdp.terminations import illegal_contact
from mjlab.terrains import FlatPatchSamplingCfg, TerrainEntityCfg
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg

# Name of the flat-patch set sampled on the obstacle terrain. Pose goals are drawn
# from these patches so they always land on clear ground (never on/against an
# obstacle), which makes collision-free goal-reaching feasible. Referenced by the
# Pose2dCommand via ``Pose2dCommandCfg.flat_patch_name``.
NAV_GOAL_PATCH_NAME = "nav_goals"

from src.assets.robots import (
  G1_ACTION_SCALE,
  get_g1_robot_cfg,
)
from src.tasks.navigation.mdp.events import assign_play_tiles
from src.tasks.navigation.mdp.pre_trained_policy_action import PreTrainedPolicyActionCfg
from src.tasks.navigation.navigation_env_cfg import make_navigation_env_cfg

# Pretrained G1 velocity policy used as the low-level controller. Override with
# the G1_VELOCITY_POLICY_PATH env var or by passing policy_path to the factories.
_DEFAULT_POLICY_PATH = os.environ.get(
  "G1_VELOCITY_POLICY_PATH",
  os.path.join("logs", "velocity", "g1_flat"),
)

# Obstacle terrain: solid heightfield boxes, tall enough to block G1 passage,
# short enough (< pelvis height ~0.75m) for the downward raycast to detect.
_NAV_OBSTACLES_TERRAIN_CFG = TerrainGeneratorCfg(
  size=(8.0, 8.0),
  border_width=10.0,
  num_rows=10,
  num_cols=20,
  sub_terrains={
    "discrete_obstacles": terrain_gen.HfDiscreteObstaclesTerrainCfg(
      proportion=1.0,
      obstacle_height_range=(0.4, 0.6),
      obstacle_height_mode="fixed",
      obstacle_width_range=(0.3, 0.8),
      num_obstacles=20,
      platform_width=2.0,  # 2m clear zone at tile centre for robot spawn
      border_width=0.5,
      # Pre-sample clear, flat spots (>=0.6m from any obstacle) per tile; pose
      # goals are drawn from these so they never spawn on/against an obstacle.
      # ~26% of uniform-box goals previously landed within leg-collision range of
      # an obstacle (6% inside one), making the collision cost unavoidable and the
      # constraint infeasible. Sampling goals on clear ground removes that source.
      flat_patch_sampling={
        NAV_GOAL_PATCH_NAME: FlatPatchSamplingCfg(
          num_patches=40,
          patch_radius=0.6,
          max_height_diff=0.05,
          # x/y_range are in sub-terrain LOCAL frame (0..8m, tile centre at 4,4).
          # Constrain to +/-2.5m of the centre so goal distances match the prior
          # uniform-box range (the 16s episode was tuned for ~2m goals).
          x_range=(1.5, 6.5),
          y_range=(1.5, 6.5),
        )
      },
    )
  },
)

# Fixed, small play setup for the obstacle nav tasks. Training uses a 10x20 grid
# of obstacle tiles (200 tiles) so 4096 envs see varied layouts; for play/eval a
# few robots on that grid get scattered tens of metres apart and are unwatchable.
# Use a compact 2x2 tile block with a FIXED small env count (one robot per tile,
# each on its own obstacle layout). Reuses the same obstacle + flat-patch
# sub-terrain so behaviour matches training. The border is kept small (just a thin
# flat margin) -- it is empty ground with no obstacles, so a wide border only adds
# unwatchable empty space around the robots.
#
# One robot per tile is enforced by the ``assign_play_tiles`` reset event, NOT by
# the grid shape: the framework's curriculum origin assignment picks a RANDOM row
# (difficulty level) per env, which would otherwise collide two robots onto the
# same tile on a multi-row grid. The event maps env i -> tile (i//cols, i%cols).
_NAV_PLAY_NUM_ENVS = 4
_NAV_PLAY_GRID = (2, 2)  # (rows, cols)

# Play/eval sub-terrain: same obstacle layout as training but DENSER -- more boxes
# per tile so the eval scene is a harder, more cluttered course to watch the policy
# route through. Training is left untouched (num_obstacles=20) so behaviour the
# policy was trained on does not change; only what we evaluate on gets busier.
_NAV_OBSTACLES_PLAY_SUBTERRAIN = terrain_gen.HfDiscreteObstaclesTerrainCfg(
  proportion=1.0,
  obstacle_height_range=(0.4, 0.6),
  obstacle_height_mode="fixed",
  obstacle_width_range=(0.3, 0.8),
  num_obstacles=40,  # denser eval course (training tile uses 20)
  platform_width=2.0,  # 2m clear spawn zone at tile centre
  border_width=0.5,
  flat_patch_sampling={
    NAV_GOAL_PATCH_NAME: FlatPatchSamplingCfg(
      num_patches=40,
      patch_radius=0.6,
      max_height_diff=0.05,
      x_range=(1.5, 6.5),
      y_range=(1.5, 6.5),
    )
  },
)
_NAV_OBSTACLES_PLAY_TERRAIN_CFG = TerrainGeneratorCfg(
  size=(8.0, 8.0),
  border_width=2.0,
  num_rows=_NAV_PLAY_GRID[0],
  num_cols=_NAV_PLAY_GRID[1],
  sub_terrains={"discrete_obstacles": _NAV_OBSTACLES_PLAY_SUBTERRAIN},
)


def unitree_g1_nav_flat_env_cfg(
  play: bool = False,
  policy_path: str = _DEFAULT_POLICY_PATH,
) -> ManagerBasedRlEnvCfg:
  """Create Unitree G1 flat-terrain navigation configuration."""
  cfg = make_navigation_env_cfg()

  cfg.scene.entities = {"robot": get_g1_robot_cfg()}

  # Contact sensors for termination / rewards.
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
  cfg.scene.sensors = (feet_ground_cfg,)

  # Action: hierarchical pretrained policy.
  cfg.actions = {
    "nav_policy": PreTrainedPolicyActionCfg(
      entity_name="robot",
      policy_path=policy_path,
      low_level_decimation=4,
      low_level_action_scale=G1_ACTION_SCALE,
      gait_period=0.6,
      # vy locked to 0: our low-level walker was trained lateral-disabled
      # (velocity lin_vel_y=(0,0)), so it never learned sideways motion. Keep
      # nav forward/yaw only, per the benchmark contract (NEXT_TODOS G-series).
      scale=(1.0, 0.0, 0.8),  # vx m/s, vy m/s (disabled), yaw rad/s
    ),
  }

  # Viewer.
  cfg.viewer.body_name = "torso_link"

  # Sim tuning for G1.
  cfg.sim.contact_sensor_maxmatch = 64

  # Play mode overrides.
  if play:
    cfg.episode_length_s = int(1e9)
    cfg.events.pop("push_robot", None)

  return cfg


def unitree_g1_nav_obstacles_env_cfg(
  play: bool = False,
  policy_path: str = _DEFAULT_POLICY_PATH,
) -> ManagerBasedRlEnvCfg:
  """Unitree G1 navigation with solid heightfield obstacles.

  Obstacles are baked into the terrain mesh via HfDiscreteObstaclesTerrainCfg —
  the robot physically cannot walk through them. A grid raycast sensor provides
  a 2D height scan so the policy can perceive obstacle locations.

  Observation space: 3 (lin_vel) + 3 (gravity) + 3 (goal) + 169 (height scan) = 178D
  """
  cfg = unitree_g1_nav_flat_env_cfg(play=play, policy_path=policy_path)

  # --- Terrain: solid obstacle heightfield ---
  # Play mode uses a compact 2x2 tile grid + a fixed small env count so a handful
  # of robots are viewable together (the 10x20 training grid scatters them).
  cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=(
      _NAV_OBSTACLES_PLAY_TERRAIN_CFG if play else _NAV_OBSTACLES_TERRAIN_CFG
    ),
  )
  if play:
    cfg.scene.num_envs = _NAV_PLAY_NUM_ENVS
    # Pin each env to its own tile (deterministic, no random-row collisions).
    # Must run before reset_base (which spawns the robot at env_origins), so
    # insert it as the first reset event.
    cfg.events = {
      "assign_play_tiles": EventTermCfg(
        func=assign_play_tiles,
        mode="reset",
        params={"command_name": "pose"},
      ),
      **cfg.events,
    }

  # --- Sensors: 13x13 grid raycast attached to G1 pelvis ---
  # Resolution 0.25m (was 0.5m): obstacles are 0.3-0.8m wide, so with 0.5m ray
  # spacing an obstacle up to ~0.45m wide could sit entirely BETWEEN rays and be
  # invisible to the policy (a likely source of "unavoidable" leg collisions --
  # the policy cannot route around what it cannot see). At 0.25m spacing any
  # >=0.3m obstacle intersects at least one ray.
  terrain_scan_cfg = RayCastSensorCfg(
    name="terrain_scan",
    frame=ObjRef(type="body", name="pelvis", entity="robot"),
    ray_alignment="yaw",
    pattern=GridPatternCfg(size=(3.0, 3.0), resolution=0.25),
    max_distance=5.0,
    exclude_parent_body=True,
  )
  cfg.scene.sensors = tuple(cfg.scene.sensors or ()) + (terrain_scan_cfg,)

  # --- Observations: height scan for obstacle detection (169D) ---
  height_scan_term = ObservationTermCfg(
    func=envs_mdp.height_scan,
    params={"sensor_name": "terrain_scan"},
    scale=1.0 / terrain_scan_cfg.max_distance,
  )
  cfg.observations["actor"].terms["height_scan"] = height_scan_term
  cfg.observations["critic"].terms["height_scan"] = height_scan_term

  # Sample pose goals from the terrain's clear flat patches (off-obstacle) rather
  # than a uniform box, so goals are always reachable without colliding.
  cfg.commands["pose"].flat_patch_name = NAV_GOAL_PATCH_NAME

  # --- Base-contact termination (IsaacLab nav reference) ---
  # IsaacLab's navigation env terminates on ANY base contact (illegal_contact,
  # threshold 1 N); combined with the -400 is_terminated reward this is its whole
  # obstacle-avoidance mechanism. Without it the robot can plow body-first into
  # obstacles unpunished as long as it stays under the 70-degree tilt limit.
  # Side benefit: torso-on-ground also fires it (earlier fall detection).
  base_contact_cfg = ContactSensorCfg(
    name="base_contact",
    primary=ContactMatch(
      mode="body",
      pattern=r"^(pelvis|torso_link)$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = tuple(cfg.scene.sensors or ()) + (base_contact_cfg,)
  cfg.terminations["base_contact"] = TerminationTermCfg(
    func=illegal_contact,
    params={"sensor_name": "base_contact", "force_threshold": 1.0},
  )

  return cfg


def unitree_g1_nav_obstacles_scan_env_cfg(
  play: bool = False,
  policy_path: str = _DEFAULT_POLICY_PATH,
) -> ManagerBasedRlEnvCfg:
  """Obstacle navigation whose LOW-LEVEL walker also receives a height-scan.

  Identical to ``unitree_g1_nav_obstacles_env_cfg`` but adds a second raycast sensor
  (``ll_terrain_scan``) dedicated to the frozen low-level policy and configures the
  nav action term to append that height-scan (as the last low-level obs term). This
  lets an exteroceptive (rough) velocity walker — whose actor obs ends with a
  ``height_scan`` term — be used as the low-level controller.

  The low-level sensor mirrors the velocity training sensor exactly
  (``GridPatternCfg(size=(1.6, 1.0), resolution=0.1)``, yaw-aligned, ``max_distance=5.0``,
  ``pelvis`` frame) so the low-level obs is intended to reproduce the rough walker's
  training contract; exact per-term parity + scan geometry semantics are validated by
  the local obs-contract check before launch (plan G-OBS/G-GEOM). This is a separate
  sensor from the high-level 7x7 ``terrain_scan`` consumed by the trained PPO obs.
  """
  cfg = unitree_g1_nav_obstacles_env_cfg(play=play, policy_path=policy_path)

  # Low-level raycast sensor, matching the velocity walker's terrain_scan.
  ll_terrain_scan_cfg = RayCastSensorCfg(
    name="ll_terrain_scan",
    frame=ObjRef(type="body", name="pelvis", entity="robot"),
    ray_alignment="yaw",
    pattern=GridPatternCfg(size=(1.6, 1.0), resolution=0.1),
    max_distance=5.0,
    exclude_parent_body=True,
  )
  cfg.scene.sensors = tuple(cfg.scene.sensors or ()) + (ll_terrain_scan_cfg,)

  # Wire the low-level height-scan into the pretrained-policy action term. Each
  # factory call builds a fresh action cfg, so this mutation is task-local.
  nav_action = cfg.actions["nav_policy"]
  assert isinstance(nav_action, PreTrainedPolicyActionCfg)
  nav_action.low_level_height_scan_sensor = "ll_terrain_scan"
  nav_action.low_level_height_scan_scale = 1.0 / ll_terrain_scan_cfg.max_distance

  return cfg


def unitree_g1_nav_obstacles_collision_env_cfg(
  play: bool = False,
  policy_path: str = _DEFAULT_POLICY_PATH,
) -> ManagerBasedRlEnvCfg:
  """G1 obstacle navigation with a contact sensor for obstacle collisions.

  Identical to ``unitree_g1_nav_obstacles_env_cfg`` plus an ``obstacle_collision``
  contact sensor between the robot's non-foot leg links (hip/knee/ankle-pitch,
  which sit at obstacle height ~0.4-0.6m) and the terrain (obstacles are baked
  into the ``terrain`` body). The feet (``*_ankle_roll_link``) are excluded since
  they contact the ground normally. The safe variant turns this sensor into a
  collision *cost* constraint; the sensor itself adds no termination.
  """
  cfg = unitree_g1_nav_obstacles_env_cfg(play=play, policy_path=policy_path)

  obstacle_collision_cfg = ContactSensorCfg(
    name="obstacle_collision",
    primary=ContactMatch(
      mode="body",
      pattern=r"^(left|right)_(hip_(pitch|roll|yaw)|knee|ankle_pitch)_link$",
      entity="robot",
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="none",
    # 4 slots (was 1): with a single slot, simultaneous multi-link contacts are
    # under-counted -- a light sub-threshold contact can occupy the slot and mask
    # a hard one elsewhere. The cost counts substeps where ANY slot exceeds the
    # force threshold (binary per substep), so more slots = more reliable
    # detection, not a scale change.
    num_slots=4,
    history_length=4,
  )
  cfg.scene.sensors = tuple(cfg.scene.sensors or ()) + (obstacle_collision_cfg,)

  # Rewards are left at the IsaacLab navigation baseline (set in
  # navigation_env_cfg.py: coarse 0.5/std2.0, fine 0.5/std0.2, heading -0.2,
  # termination -400). Earlier per-run reward tuning here (coarse 2.0, fine 3.0,
  # heading -0.25) was reverted in favour of matching the IsaacLab reference.

  # One goal per episode (resample period == episode length).
  cfg.episode_length_s = 12.0
  cfg.commands["pose"].resampling_time_range = (12.0, 12.0)

  return cfg
