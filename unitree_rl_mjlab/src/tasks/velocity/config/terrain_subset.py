"""Robot-generic terrain-subset factory (H-E27 Phase D).

The specialist envs are a robot's rough recipe restricted to one sub-terrain
family (stairs, slopes, random rough, waves). The subset mechanics -- keyword
filter, difficulty span, contact budget, play-grid level spanning -- are
robot-independent: they only need a factory for the robot's base rough cfg.
The G1 path delegates here unchanged (the resolved cfg is pinned byte-identical
by a scaldp golden test); the Go2 Stairs envs are the second consumer.
"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg


TRAIN_TERRAIN_ROWS = 10
"""Rows in the training grid; each row is one curriculum level."""


def _set_play_levels(cfg: ManagerBasedRlEnvCfg, first: int, last: int) -> None:
  """Span the play grid over training curriculum levels `first`..`last`.

  Leaves play's curriculum off, so each cell draws its own difficulty from the
  range and the robot crosses levels while walking a single episode.
  """
  assert cfg.scene.terrain is not None
  tg = cfg.scene.terrain.terrain_generator
  assert tg is not None
  if not 0 <= first <= last < TRAIN_TERRAIN_ROWS:
    raise ValueError(
      f"levels {first}..{last} outside the trained grid 0..{TRAIN_TERRAIN_ROWS - 1}"
    )
  lo, hi = tg.difficulty_range
  span = (hi - lo) / TRAIN_TERRAIN_ROWS
  tg.difficulty_range = (lo + span * first, lo + span * (last + 1))


def terrain_subset_env_cfg(
  base_env_cfg,
  keyword: str,
  play: bool = False,
  play_levels: tuple[int, int] | None = None,
) -> ManagerBasedRlEnvCfg:
  """Rough recipe restricted to sub-terrains matching `keyword`, difficulty 0-1.

  Specialist-teacher envs: each terrain family gets its own fine-tune of the
  robot's rough teacher, later distilled together into one student. The rough
  recipe's difficulty cap is lifted so the curriculum reaches max difficulty.

  Args:
    base_env_cfg: Factory for the robot's rough cfg; called with the `play`
      flag. Every robot-specific choice (rewards, sensors, commands) stays in
      that factory.
    keyword: Substring selecting the sub-terrains to keep.
    play: Build the play variant (no curriculum, 5x5 grid, infinite episodes).
    play_levels: (first, last) training curriculum levels to span. Play only.
  """
  cfg = base_env_cfg(play=play)
  assert cfg.scene.terrain is not None
  tg = cfg.scene.terrain.terrain_generator
  assert tg is not None
  tg.sub_terrains = {k: v for k, v in tg.sub_terrains.items() if keyword in k}
  assert tg.sub_terrains, f"no sub-terrains matching {keyword!r}"
  tg.difficulty_range = (0.0, 1.0)
  # The rough recipes' nconmax (70 G1, 35 Go2) assumes the mixed grid; an
  # all-heightfield grid peaks higher at init (G1: random_rough needs >=90,
  # waves >=71 measured). The budget is terrain-driven, not robot-driven, so
  # the raise applies to every robot.
  cfg.sim.nconmax = max(cfg.sim.nconmax or 0, 140)
  # Divergence from karam@ecae408, deliberate: upstream caps
  # cfg.sim.mujoco.ccd_iterations at min(.., 250) here to bound EPA scratch
  # (num_envs * nconmax * ccd_iterations) for heightfield grids at high env
  # counts. We keep 500 in training and play — rejected 2026-08-17, approval
  # item 1.1 (memory-driven value, not a physics choice). If heightfield
  # specialists OOM at launch, lower num_envs or scope a play-only cap behind a
  # fresh decision; do not adopt the unconditional cap here.
  if play:
    # Denser than the training grid's measured 140 peak (G1 slopes level 4 hit 180).
    cfg.sim.nconmax = max(cfg.sim.nconmax or 0, 512)
  if play_levels is not None:
    assert play, "play_levels only applies to the play variant"
    _set_play_levels(cfg, *play_levels)
    # Restore the trained lin_vel_y=0 (the G1 family contract; the only
    # play_levels consumer today); play only widens it for viser's slider.
    twist = cfg.commands["twist"]
    assert isinstance(twist, UniformVelocityCommandCfg)
    twist.ranges.lin_vel_y = (0.0, 0.0)
  return cfg
