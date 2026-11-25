"""Classic forward-run environment configurations (Ant and Humanoid).

Each robot gets the same four variants: flat plane (training), a flat-and-ramps
course, randomized gravity, and the shared procedural rough terrain.
"""

import math
from dataclasses import replace

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.terrains import (
  BoxFlatTerrainCfg,
  HfPyramidSlopedTerrainCfg,
  TerrainEntityCfg,
  TerrainGeneratorCfg,
)

from src.tasks.classic import mdp
from src.tasks.classic.ant_env_cfg import make_ant_env_cfg
from src.tasks.classic.humanoid_env_cfg import make_humanoid_env_cfg
from src.tasks.velocity.terrain_cfgs import ISAACLAB_ROUGH_TERRAINS_CFG

# A test course of nothing but flat patches and sloped ramps (up + down).
# curriculum=False => every patch is independently sampled, so the grid is a
# random mix of flat ground and pyramid ramps of varying steepness.
FLAT_RAMP_TERRAINS_CFG = TerrainGeneratorCfg(
  size=(8.0, 8.0),
  border_width=5.0,
  num_rows=10,
  num_cols=10,
  curriculum=False,
  color_scheme="height",
  sub_terrains={
    "flat": BoxFlatTerrainCfg(proportion=0.5),
    # Coarse horizontal_scale (0.25 m/cell) keeps the number of capsule-vs-
    # heightfield contacts under MuJoCo-Warp's per-pair cap; the ramps are broad
    # slopes so the lower resolution is not visible.
    "ramp_up": HfPyramidSlopedTerrainCfg(
      proportion=0.25,
      slope_range=(0.1, 0.4),
      platform_width=2.0,
      border_width=0.25,
      horizontal_scale=0.25,
    ),
    "ramp_down": HfPyramidSlopedTerrainCfg(
      proportion=0.25,
      slope_range=(0.1, 0.4),
      platform_width=2.0,
      border_width=0.25,
      horizontal_scale=0.25,
      inverted=True,
    ),
  },
)


def _apply_play(cfg: ManagerBasedRlEnvCfg) -> None:
  """Shrink the arena and disable observation corruption for play/eval."""
  cfg.scene.num_envs = 32
  for group in cfg.observations.values():
    group.enable_corruption = False


def ant_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Classic Ant on a flat plane (closest to Gym / IsaacLab Ant)."""
  cfg = make_ant_env_cfg()
  if play:
    _apply_play(cfg)
  return cfg


def ant_ramp_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Classic Ant on a flat-and-ramps test course.

  Identical observations / rewards / actions to ``Ant-Flat`` (obs dim 48), so a
  policy trained on flat ground loads and can be evaluated here directly. Only
  the terrain differs: a random mix of flat patches and sloped ramps. The
  absolute torso-height termination is swapped for an orientation termination
  (torso z varies with the ramp, so the fixed 0.31 m threshold is meaningless).
  """
  cfg = make_ant_env_cfg()

  # Heightfield contact needs more headroom than the flat plane.
  cfg.sim.nconmax = 200
  cfg.sim.njmax = 400
  cfg.sim.mujoco.ccd_iterations = 100

  assert cfg.scene.terrain is not None
  cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=replace(FLAT_RAMP_TERRAINS_CFG),
    max_init_terrain_level=None,
  )

  cfg.terminations.pop("torso_too_low", None)
  cfg.terminations["flipped"] = TerminationTermCfg(
    func=mdp.bad_orientation, params={"limit_angle": math.radians(80.0)}
  )

  if play:
    _apply_play(cfg)
  return cfg


def ant_gravity_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Classic Ant on a flat plane, but with a randomized gravity strength.

  Identical observations / rewards / actions to ``Ant-Flat`` (obs dim 48), so a
  flat-trained policy loads and can be stress-tested here directly. An interval
  event re-samples the (global) gravity every 2-4 s: the pull stays straight
  down (gx = gy = 0) and only its magnitude varies in [1, 30] m/s^2. Because
  MuJoCo-Warp's ``opt.gravity`` is one vector shared by all worlds, every env
  feels the same gravity at a given instant -- it varies over time, not across
  the batch.
  """
  cfg = make_ant_env_cfg()

  cfg.events["randomize_gravity"] = EventTermCfg(
    func=mdp.randomize_gravity,
    mode="interval",
    interval_range_s=(2.0, 4.0),
    is_global_time=True,
    # max_tilt_deg=0 -> only the downward (z) component changes.
    params={"magnitude_range": (1.0, 30.0), "max_tilt_deg": 0.0},
  )

  # Weak gravity makes the fixed 0.31 m torso-height cutoff misleading; bound the
  # episode with an orientation ("flipped") termination instead.
  cfg.terminations.pop("torso_too_low", None)
  cfg.terminations["flipped"] = TerminationTermCfg(
    func=mdp.bad_orientation, params={"limit_angle": math.radians(80.0)}
  )

  if play:
    _apply_play(cfg)
  return cfg


def ant_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Classic Ant on the shared IsaacLab-style rough terrain.

  Reuses the same procedural terrain generator as the Unitree velocity tasks.
  The absolute torso-height termination is dropped (it would false-trigger on
  raised tiles); the orientation ("flipped") termination keeps the episode
  bounded.
  """
  cfg = make_ant_env_cfg()

  assert cfg.scene.terrain is not None
  cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=replace(ISAACLAB_ROUGH_TERRAINS_CFG),
    max_init_terrain_level=3,
  )

  # Absolute torso-height termination would false-trigger on raised tiles; use
  # an orientation ("flipped") termination to keep episodes bounded instead.
  cfg.terminations.pop("torso_too_low", None)
  cfg.terminations["flipped"] = TerminationTermCfg(
    func=mdp.bad_orientation, params={"limit_angle": math.radians(80.0)}
  )

  if play:
    _apply_play(cfg)
  return cfg


##
# Humanoid.
##


def _use_flipped_termination(cfg: ManagerBasedRlEnvCfg) -> None:
  """Swap the absolute torso-height termination for an orientation one."""
  cfg.terminations.pop("torso_too_low", None)
  cfg.terminations["flipped"] = TerminationTermCfg(
    func=mdp.bad_orientation, params={"limit_angle": math.radians(60.0)}
  )


def humanoid_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Classic Humanoid on a flat plane (closest to Gym / IsaacLab Humanoid)."""
  cfg = make_humanoid_env_cfg()
  if play:
    _apply_play(cfg)
  return cfg


def humanoid_ramp_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Classic Humanoid on a flat-and-ramps test course.

  Identical observations / rewards / actions to ``Humanoid-Flat`` (obs dim 87),
  so a policy trained on flat ground loads and can be evaluated here directly.
  Only the terrain differs: a random mix of flat patches and sloped ramps.
  """
  cfg = make_humanoid_env_cfg()

  # Heightfield contact needs more headroom than the flat plane, and the
  # Humanoid carries 19 collision geoms to the Ant's 13.
  cfg.sim.nconmax = 300
  cfg.sim.njmax = 600
  cfg.sim.mujoco.ccd_iterations = 100

  assert cfg.scene.terrain is not None
  cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=replace(FLAT_RAMP_TERRAINS_CFG),
    max_init_terrain_level=None,
  )

  # Torso z varies with the ramp, so the fixed 0.8 m threshold is meaningless.
  _use_flipped_termination(cfg)

  if play:
    _apply_play(cfg)
  return cfg


def humanoid_gravity_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Classic Humanoid on a flat plane, but with a randomized gravity strength.

  Identical observations / rewards / actions to ``Humanoid-Flat`` (obs dim 87),
  so a flat-trained policy loads and can be stress-tested here directly. See
  ``ant_gravity_env_cfg`` for how the (globally shared) gravity is re-sampled.
  """
  cfg = make_humanoid_env_cfg()

  cfg.events["randomize_gravity"] = EventTermCfg(
    func=mdp.randomize_gravity,
    mode="interval",
    interval_range_s=(2.0, 4.0),
    is_global_time=True,
    # max_tilt_deg=0 -> only the downward (z) component changes.
    params={"magnitude_range": (1.0, 30.0), "max_tilt_deg": 0.0},
  )

  # Weak gravity makes the fixed 0.8 m torso-height cutoff misleading.
  _use_flipped_termination(cfg)

  if play:
    _apply_play(cfg)
  return cfg


def humanoid_rough_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Classic Humanoid on the shared IsaacLab-style rough terrain.

  Reuses the same procedural terrain generator as the Unitree velocity tasks.
  """
  cfg = make_humanoid_env_cfg()

  cfg.sim.nconmax = 300
  cfg.sim.njmax = 600
  cfg.sim.mujoco.ccd_iterations = 100

  assert cfg.scene.terrain is not None
  cfg.scene.terrain = TerrainEntityCfg(
    terrain_type="generator",
    terrain_generator=replace(ISAACLAB_ROUGH_TERRAINS_CFG),
    max_init_terrain_level=3,
  )

  # Absolute torso-height termination would false-trigger on raised tiles.
  _use_flipped_termination(cfg)

  if play:
    _apply_play(cfg)
  return cfg
