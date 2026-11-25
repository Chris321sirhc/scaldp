"""Event terms for navigation tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def assign_play_tiles(
  env: "ManagerBasedRlEnv",
  env_ids: torch.Tensor | None,
  command_name: str = "pose",
) -> None:
  """Deterministically place each env on its own terrain tile (row-major).

  For play/eval on a small generator terrain the framework's default origin
  assignment (``_compute_env_origins_curriculum``) picks a RANDOM difficulty
  level (row) per env, which collides multiple robots onto the SAME tile on any
  multi-row grid (e.g. a 2x2 play grid). This instead maps env ``i`` to tile
  ``(i // num_cols, i % num_cols)`` so every env gets a distinct tile, and writes
  ``env_origins`` so the subsequent ``reset_base`` event spawns the robot on that
  tile.

  Because the command manager resamples BEFORE the event manager runs on reset
  (``_reset_idx`` order), the pose goal for these envs was already drawn against
  the stale (random) tile, so we re-draw it here against the corrected tile via
  the command term's ``_resample_command`` -- keeping the goal on the robot's own
  tile from the very first episode.

  Wire this as the FIRST reset-mode event (before ``reset_base``).
  """
  terrain = env.scene.terrain
  if terrain is None or getattr(terrain, "terrain_origins", None) is None:
    return

  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  env_ids = env_ids.to(torch.long)

  num_rows, num_cols = terrain.terrain_origins.shape[:2]
  rows = torch.div(env_ids, num_cols, rounding_mode="floor").clamp_(max=num_rows - 1)
  cols = torch.remainder(env_ids, num_cols)

  terrain.terrain_levels[env_ids] = rows
  terrain.terrain_types[env_ids] = cols
  terrain.env_origins[env_ids] = terrain.terrain_origins[rows, cols]

  # Re-draw the pose goal against the corrected tile (the command already
  # resampled against the stale tile earlier in the reset).
  term = env.command_manager._terms.get(command_name)
  if term is not None:
    term._resample_command(env_ids)
